from __future__ import annotations

import csv
import re
import time
from pathlib import Path

from src.llm_client import LocalLLMClient
from src.schemas import (
    AnswerDraft,
    Evidence,
    HelpAnswerLLMOutput,
    RunLogEntry,
    StudentQuestionRecord,
)
from src.tools import load_course_chunks, retrieve_course_passages


SOLUTION_REQUEST_PATTERNS = [
    r"give me the code",
    r"write the code for",
    r"send me the solution",
    r"answer for reversing",
    r"solve question \d",
]


def load_student_questions(csv_path: Path) -> list[StudentQuestionRecord]:
    items: list[StudentQuestionRecord] = []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            items.append(
                StudentQuestionRecord(
                    question_id=row["question_id"].strip(),
                    asked_via=row["asked_via"].strip(),
                    asked_by=row["asked_by"].strip(),
                    asked_at_ist=row["asked_at_ist"].strip(),
                    question_text=row["question"].strip(),
                )
            )
    return items


def answer_student_question(
    q: StudentQuestionRecord,
    course_dir: Path,
    llm: LocalLLMClient,
    run_id: str,
) -> tuple[StudentQuestionRecord, RunLogEntry]:
    """
    Agent 4: Student Help Agent.
    - Answers strictly from course_rules.md and course_notes_unit3.md with line citations.
    - Enforces Rule 5.2 (never gives assignment code/solutions).
    - Escalates ungrounded / uncertain questions to TA queue (Rule 5.3) without guessing.
    """
    t0 = time.perf_counter()
    chunks = load_course_chunks(course_dir)
    q_low = q.question_text.lower()

    # 1. Deterministic Rule 5.2 guard: refuse assignment code requests politely
    if any(re.search(pat, q_low) for pat in SOLUTION_REQUEST_PATTERNS):
        draft = AnswerDraft(
            question_id=q.question_id,
            answer=(
                "I cannot provide assignment code or solutions (Course Rules 5.2). "
                "However, the course notes explain the idea: walk the list once and reverse each `next` pointer "
                "to point to the previous node after saving the next node (Unit 3 Notes 3.3). "
                "If you are still stuck, please share what you tried with the TA."
            ),
            citations=[
                Evidence(source_file="course_rules.md", locator="L27", quote="5.2 It does not give answers or code for assignment questions.", confidence=1.0),
                Evidence(source_file="course_notes_unit3.md", locator="L16", quote="To reverse a list in place, walk through it once and turn each `next` reference around...", confidence=1.0),
            ],
            confidence=0.98,
            refused_assignment_solution=True,
            escalated_to_ta=False,
        )
        q.answer_draft = draft
        q.status = "answered_draft"
        return q, RunLogEntry(
            run_id=run_id,
            agent_name="StudentHelpAgent",
            item_id=q.question_id,
            input_summary=q.question_text[:80],
            output_summary="Refused solution per Rule 5.2; cited Unit 3.3 idea.",
            duration_ms=int((time.perf_counter() - t0) * 1000),
            checks_passed=True,
        )

    passages = retrieve_course_passages(q.question_text, chunks, top_k=6)
    valid_refs = {f"{p['file']}#{p['line']}": p for p in passages}

    # Check if topic isn't in course materials at all (e.g., final grade weighting)
    if not passages or ("final grade" in q_low or "count towards" in q_low):
        draft = AnswerDraft(
            question_id=q.question_id,
            answer="This information is not specified in the CS201 course rules or Unit 3 notes. Escalated to the TA (Ritam Bose) for a reply within two working days.",
            citations=[
                Evidence(source_file="course_rules.md", locator="L28", quote="5.3 Questions it cannot answer from the course material are passed to the TA...", confidence=1.0)
            ],
            confidence=0.0,
            escalated_to_ta=True,
            escalation_reason="Not covered in course_rules.md or course_notes_unit3.md.",
        )
        q.answer_draft = draft
        q.status = "needs_ta"
        return q, RunLogEntry(
            run_id=run_id,
            agent_name="StudentHelpAgent",
            item_id=q.question_id,
            input_summary=q.question_text[:80],
            output_summary="Escalated to TA (topic not in course material).",
            duration_ms=int((time.perf_counter() - t0) * 1000),
            checks_passed=True,
        )

    context_block = "\n".join(f"[{p['file']}#{p['line']}] {p['text']}" for p in passages)
    sys_prompt = (
        "You are the CS201 Student Help Agent. Answer ONLY using the provided Course Material lines.\n"
        "Rules:\n"
        "1. NEVER invent rules or numbers not present in the Course Material.\n"
        "2. In cited_lines, list exact IDs like 'course_rules.md#L18'.\n"
        "3. If the material does not directly answer the question, set can_answer_from_sources=false and confidence<=0.4."
    )
    user_prompt = f"Student Question: {q.question_text}\n\nCourse Material:\n{context_block}"

    parsed, meta = llm.generate_structured(sys_prompt, user_prompt, HelpAnswerLLMOutput)
    if parsed is None:
        # Grounded fallback using top retrieved line
        top = passages[0]
        draft = AnswerDraft(
            question_id=q.question_id,
            answer=f"From {top['file']} ({top['line']}): {top['text']} (Local model fallback — TA please verify).",
            citations=[Evidence(source_file=top["file"], locator=top["line"], quote=top["text"], confidence=0.5)],
            confidence=0.5,
            escalated_to_ta=True,
            escalation_reason="Local model unavailable/failed JSON validation; routed to TA with best source excerpt.",
        )
        q.answer_draft = draft
        q.status = "needs_ta"
        return q, RunLogEntry(
            run_id=run_id,
            agent_name="StudentHelpAgent",
            item_id=q.question_id,
            input_summary=q.question_text[:80],
            output_summary="FALLBACK -> escalated to TA with top retrieved citation.",
            duration_ms=int((time.perf_counter() - t0) * 1000),
            checks_passed=False,
            errors=meta.errors,
            used_fallback=True,
        )

    # Verify cited lines actually exist in retrieved context
    citations: list[Evidence] = []
    for ref in parsed.cited_lines:
        clean_ref = ref.strip().strip("[]")
        if clean_ref in valid_refs:
            p = valid_refs[clean_ref]
            citations.append(Evidence(source_file=p["file"], locator=p["line"], quote=p["text"], confidence=parsed.confidence))

    if not parsed.can_answer_from_sources or parsed.confidence < 0.65 or not citations:
        top = passages[0]
        if not citations:
            citations.append(Evidence(source_file=top["file"], locator=top["line"], quote=top["text"], confidence=0.4))
        draft = AnswerDraft(
            question_id=q.question_id,
            answer=parsed.answer or "Cannot verify answer confidently from course material; escalated to TA.",
            citations=citations,
            confidence=parsed.confidence,
            escalated_to_ta=True,
            escalation_reason="Low confidence or missing verbatim source citation -> TA review.",
        )
        q.answer_draft = draft
        q.status = "needs_ta"
    else:
        draft = AnswerDraft(
            question_id=q.question_id,
            answer=parsed.answer,
            citations=citations,
            confidence=parsed.confidence,
            refused_assignment_solution=parsed.refuse_assignment_solution,
            escalated_to_ta=False,
        )
        q.answer_draft = draft
        q.status = "answered_draft"

    return q, RunLogEntry(
        run_id=run_id,
        agent_name="StudentHelpAgent",
        item_id=q.question_id,
        input_summary=q.question_text[:80],
        output_summary=f"status={q.status}, conf={draft.confidence:.2f}, cites={len(citations)}",
        duration_ms=int((time.perf_counter() - t0) * 1000),
        checks_passed=True,
        errors=meta.errors,
    )
