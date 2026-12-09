from __future__ import annotations

import time
from typing import Optional

from src.llm_client import LocalLLMClient
from src.schemas import (
    BlindQuestionPayload,
    BlindSubmission,
    DraftScore,
    Evidence,
    GraderLLMOutput,
    RunLogEntry,
)


def _deterministic_grader_fallback(q: BlindQuestionPayload, reason: str) -> DraftScore:
    """
    Graceful fallback when the local 3B model is offline, times out, or fails JSON repair.
    Never guesses a low mark; uses deterministic tool signals where reliable and flags for professor check.
    """
    max_m = q.rubric_bands[0].max_marks if q.rubric_bands else (20 if q.question_id in ("Q1", "Q4") else 30)
    penalty = 3.0 if (q.question_id == "Q1" and q.word_count > 200) else 0.0

    suggested = 0.0
    band = "Needs Review"
    quote = q.answer_text.strip().splitlines()[0][:120] if q.answer_text.strip() else "No text"

    if q.question_id in ("Q2", "Q3") and q.code_check and q.code_check.parsed_ok:
        cc = q.code_check
        if cc.timed_out:
            band = "Partial"
            suggested = 10.0
        elif cc.tests_total > 0 and cc.tests_passed == cc.tests_total:
            if q.question_id == "Q3" and cc.uses_counter_only:
                band = "Partial"
                suggested = 15.0
            elif q.question_id == "Q2" and cc.creates_new_nodes_in_reverse:
                band = "Good"
                suggested = 22.0
            else:
                band = "Excellent"
                suggested = float(max_m - 2)
        elif cc.tests_passed > 0:
            band = "Partial"
            suggested = 14.0
        else:
            band = "Needs Review"
            suggested = 0.0

    final_m = max(0.0, suggested - penalty)
    return DraftScore(
        blind_id=q.blind_id,
        question_id=q.question_id,
        band=band,
        suggested_marks=suggested,
        max_marks=max_m,
        penalty_applied=penalty,
        final_suggested_marks=final_m,
        reason_quote=quote if len(quote) >= 3 else "Fallback quote unavailable",
        explanation=f"Fallback rule-assisted score ({reason}). Professor must review.",
        confidence=0.35,
        needs_professor_check=True,
        verifier_note=f"Fallback active: {reason}",
        evidences=[Evidence(source_file=q.blind_id, locator=q.question_id, quote=quote, confidence=0.35)],
    )


def _apply_deterministic_rubric_guards(
    q: BlindQuestionPayload,
    llm_out: GraderLLMOutput,
    max_m: int,
) -> tuple[float, float, str, bool, str]:
    """
    Code-enforced rubric checks on top of the 3B model's score:
    - Clamp marks to [0, max_marks]
    - Apply Q1 >200 word limit penalty (-3) in code
    - Enforce Q3 counter-only cap (max 15 per rubric.csv)
    - Enforce Q2 non-in-place cap (cannot be Excellent >25)
    - Flag low confidence (<0.70) or quote mismatch for Professor Check
    """
    marks = min(float(max_m), max(0.0, float(llm_out.suggested_marks)))
    band = llm_out.band
    notes: list[str] = []
    needs_check = llm_out.confidence < 0.70

    if needs_check:
        notes.append(f"Low model confidence ({llm_out.confidence:.2f} < 0.70) -> professor to check.")

    penalty = 0.0
    if q.question_id == "Q1" and q.word_count > 200:
        penalty = 3.0
        notes.append(f"Rule 3.3 code check: Q1 word count is {q.word_count} (>200) -> -3 marks deducted.")

    if q.code_check:
        cc = q.code_check
        if cc.timed_out:
            if marks > 17.0:
                marks = 14.0
                band = "Partial"
                notes.append("Sandbox timeout (infinite loop) -> capped to Partial band.")
            needs_check = True
        if q.question_id == "Q3" and cc.uses_counter_only and marks > 15.0:
            marks = 15.0
            band = "Partial"
            notes.append("AST check: counter-only solution without stack -> capped at 15 per rubric.")
        if q.question_id == "Q2" and cc.creates_new_nodes_in_reverse and marks > 25.0:
            marks = 23.0
            band = "Good"
            notes.append("AST check: creates new Node() in reverse_list (not in-place) -> capped to Good (<=25).")
        if cc.tests_total > 0 and cc.tests_passed == 0 and marks >= 18.0:
            needs_check = True
            notes.append("Score/test mismatch: 0 deterministic tests passed -> professor to check.")

    # Quote grounding check
    ans_norm = " ".join(q.answer_text.lower().split())
    quote_words = [w for w in llm_out.reason_quote.lower().split() if len(w) > 2]
    if quote_words:
        hits = sum(1 for w in quote_words[:6] if w in ans_norm)
        if hits == 0:
            needs_check = True
            notes.append("Reason quote did not match student answer text verbatim -> professor to check.")

    final_m = max(0.0, marks - penalty)
    return marks, penalty, band, needs_check, " ".join(notes) if notes else "Passed deterministic verification."


def grade_blind_submission(
    blind: BlindSubmission,
    llm: LocalLLMClient,
    run_id: str,
) -> tuple[list[DraftScore], list[RunLogEntry]]:
    """
    Agent 2: Blind Rubric Grader Agent.
    Architectural guarantee: accepts ONLY BlindSubmission (zero PII).
    Grades ONE question at a time for reliable small-model accuracy.
    """
    scores: list[DraftScore] = []
    logs: list[RunLogEntry] = []

    for qid in ("Q1", "Q2", "Q3", "Q4"):
        t0 = time.perf_counter()
        q = blind.questions[qid]
        max_m = q.rubric_bands[0].max_marks if q.rubric_bands else (20 if qid in ("Q1", "Q4") else 30)

        # Case 1: Missing question -> deterministic 0 (no wasted LLM call)
        if not q.present or not q.answer_text.strip():
            ds = DraftScore(
                blind_id=blind.blind_id,
                question_id=qid,
                band="Missing",
                suggested_marks=0.0,
                max_marks=max_m,
                penalty_applied=0.0,
                final_suggested_marks=0.0,
                reason_quote="Question not attempted in submission",
                explanation=f"{qid} was not found in the student's submission.",
                confidence=1.0,
                needs_professor_check=False,
                verifier_note="Deterministic missing-question check.",
                evidences=[Evidence(source_file=blind.blind_id, locator=qid, quote="not_present", confidence=1.0)],
            )
            scores.append(ds)
            logs.append(
                RunLogEntry(
                    run_id=run_id,
                    agent_name="BlindRubricGraderAgent",
                    item_id=f"{blind.blind_id}:{qid}",
                    input_summary="Question missing",
                    output_summary="0 marks (Missing)",
                    duration_ms=int((time.perf_counter() - t0) * 1000),
                    checks_passed=True,
                )
            )
            continue

        # Case 2: Handwritten image not yet transcribed -> never guess or auto-zero
        if q.needs_manual_transcription:
            ds = DraftScore(
                blind_id=blind.blind_id,
                question_id=qid,
                band="Needs Review",
                suggested_marks=0.0,
                max_marks=max_m,
                penalty_applied=0.0,
                final_suggested_marks=0.0,
                reason_quote=q.answer_text[:120],
                explanation="Handwritten image uploaded; awaiting TA/Professor review or transcription.",
                confidence=0.0,
                needs_professor_check=True,
                verifier_note="Handwritten image routed to professor check (never auto-penalized).",
                evidences=[Evidence(source_file=blind.blind_id, locator=qid, quote="handwritten_image", confidence=0.5)],
            )
            scores.append(ds)
            logs.append(
                RunLogEntry(
                    run_id=run_id,
                    agent_name="BlindRubricGraderAgent",
                    item_id=f"{blind.blind_id}:{qid}",
                    input_summary="Handwritten image",
                    output_summary="Routed to professor review (conf=0.0)",
                    duration_ms=int((time.perf_counter() - t0) * 1000),
                    checks_passed=True,
                )
            )
            continue

        # Case 3: Single-question structured grading with local 3B model
        rubric_text = "\n".join(
            f"- {r.band} ({r.marks_min}..{r.marks_max}): {r.descriptor}" for r in q.rubric_bands
        )
        tool_facts = f"Word count: {q.word_count}." if qid == "Q1" else ""
        if q.code_check:
            cc = q.code_check
            tool_facts += (
                f" Code AST/sandbox check: parsed={cc.parsed_ok}, timed_out={cc.timed_out}, "
                f"tests_passed={cc.tests_passed}/{cc.tests_total}, uses_stack={cc.uses_stack_structure}, "
                f"counter_only={cc.uses_counter_only}, creates_new_nodes={cc.creates_new_nodes_in_reverse}, "
                f"details={cc.details}"
            )

        sys_prompt = (
            "You are a fair, blind university teaching assistant grading ONE question against a rubric.\n"
            "Rules:\n"
            "1. Output MUST match the JSON schema.\n"
            "2. Quote a short verbatim snippet from the student's answer in reason_quote.\n"
            "3. Trust deterministic AST/sandbox test facts when grading Python code.\n"
            "4. If the answer is ambiguous or you are unsure, set confidence below 0.65 rather than guessing."
        )
        user_prompt = (
            f"Blind ID: {blind.blind_id}\n"
            f"Question: {qid} (Max Marks: {max_m})\n"
            f"Rubric:\n{rubric_text}\n\n"
            f"Deterministic Tool Facts: {tool_facts or 'None'}\n\n"
            f"Student Answer:\n{q.answer_text[:2200]}"
        )

        llm_out, meta = llm.generate_structured(sys_prompt, user_prompt, GraderLLMOutput)
        if llm_out is None:
            ds = _deterministic_grader_fallback(q, "; ".join(meta.errors) or "model unavailable")
            scores.append(ds)
            logs.append(
                RunLogEntry(
                    run_id=run_id,
                    agent_name="BlindRubricGraderAgent",
                    item_id=f"{blind.blind_id}:{qid}",
                    input_summary=f"{qid} ({len(q.answer_text)} chars)",
                    output_summary=f"FALLBACK {ds.final_suggested_marks}/{max_m} ({ds.band})",
                    duration_ms=int((time.perf_counter() - t0) * 1000),
                    checks_passed=False,
                    errors=meta.errors,
                    used_fallback=True,
                )
            )
            continue

        if llm.simulate_failure == "low_confidence":
            llm_out.confidence = 0.42

        marks, penalty, band, needs_check, v_note = _apply_deterministic_rubric_guards(q, llm_out, max_m)
        final_m = max(0.0, marks - penalty)
        ds = DraftScore(
            blind_id=blind.blind_id,
            question_id=qid,
            band=band,
            suggested_marks=marks,
            max_marks=max_m,
            penalty_applied=penalty,
            final_suggested_marks=final_m,
            reason_quote=llm_out.reason_quote[:200],
            explanation=llm_out.explanation[:350],
            confidence=llm_out.confidence,
            needs_professor_check=needs_check,
            verifier_note=v_note,
            evidences=[
                Evidence(
                    source_file=blind.blind_id,
                    locator=qid,
                    quote=llm_out.reason_quote[:160],
                    confidence=llm_out.confidence,
                )
            ],
        )
        scores.append(ds)
        logs.append(
            RunLogEntry(
                run_id=run_id,
                agent_name="BlindRubricGraderAgent",
                item_id=f"{blind.blind_id}:{qid}",
                input_summary=f"{qid} ({len(q.answer_text)} chars), repaired={meta.repaired}",
                output_summary=f"{ds.final_suggested_marks}/{max_m} ({ds.band}), conf={ds.confidence:.2f}, prof_check={ds.needs_professor_check}",
                duration_ms=int((time.perf_counter() - t0) * 1000),
                checks_passed=not meta.used_fallback,
                errors=meta.errors,
                used_fallback=False,
            )
        )

    return scores, logs
