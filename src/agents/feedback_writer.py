from __future__ import annotations

import time
from collections import Counter

from src.llm_client import LocalLLMClient
from src.schemas import (
    ClassSummaryDraft,
    DraftScore,
    FeedbackDraft,
    FeedbackLLMOutput,
    RunLogEntry,
    SubmissionRecord,
)


def draft_student_feedback(
    record: SubmissionRecord,
    scores: list[DraftScore],
    llm: LocalLLMClient,
    run_id: str,
) -> tuple[FeedbackDraft, RunLogEntry]:
    """
    Agent 3 (Part A): Drafts 2-3 kind, specific lines of feedback for one submission.
    Computes totals and late penalties deterministically in Python code.
    """
    t0 = time.perf_counter()
    raw_total = round(sum(s.final_suggested_marks for s in scores), 2)
    if record.late_penalty_pct >= 100:
        after_late = 0.0
    else:
        after_late = round(raw_total * (1.0 - record.late_penalty_pct / 100.0), 2)

    score_lines = "\n".join(
        f"- {s.question_id}: {s.final_suggested_marks}/{s.max_marks} ({s.band}) — {s.explanation}"
        for s in scores
    )
    sys_prompt = (
        "You are writing kind, specific, encouraging assignment feedback for a student based ONLY on the question scores below. "
        "Write 2 to 3 concise lines: mention one strength and one concrete improvement."
    )
    user_prompt = (
        f"Scores:\n{score_lines}\n"
        f"Late status: {record.deadline_status.value} ({record.late_penalty_pct}% penalty)\n"
        "Return JSON with 2-3 lines."
    )

    parsed, meta = llm.generate_structured(sys_prompt, user_prompt, FeedbackLLMOutput)
    if parsed is not None:
        lines = parsed.lines[:3]
        used_fb = False
    else:
        # Clean deterministic fallback
        best = max(scores, key=lambda s: s.final_suggested_marks / max(1, s.max_marks), default=None)
        weak = min(scores, key=lambda s: s.final_suggested_marks / max(1, s.max_marks), default=None)
        lines = [
            f"Good effort overall ({after_late:.1f}/100 after any applicable late adjustment).",
            f"Strongest section: {best.question_id} ({best.final_suggested_marks}/{best.max_marks}) — {best.explanation}" if best else "Clear structure.",
            f"Area to review: {weak.question_id} ({weak.final_suggested_marks}/{weak.max_marks}) — {weak.verifier_note}" if weak else "Double-check edge cases.",
        ]
        used_fb = True

    draft = FeedbackDraft(
        submission_key=record.submission_key,
        blind_id=record.blind_id,
        lines=lines,
        total_before_late_penalty=raw_total,
        late_penalty_pct=record.late_penalty_pct,
        total_after_late_penalty=after_late,
        approved_by_professor=False,
        sent=False,
    )
    log = RunLogEntry(
        run_id=run_id,
        agent_name="FeedbackWriterAgent",
        item_id=record.blind_id,
        input_summary=f"{len(scores)} question scores, raw_total={raw_total}",
        output_summary=f"after_late={after_late}, lines={len(lines)}",
        duration_ms=int((time.perf_counter() - t0) * 1000),
        checks_passed=not used_fb,
        errors=meta.errors,
        used_fallback=used_fb,
    )
    return draft, log


def build_class_summary(
    records: list[SubmissionRecord],
    all_scores: list[DraftScore],
) -> ClassSummaryDraft:
    """Deterministic aggregation of class-wide common mistakes for professor review."""
    issue_counts: Counter[str] = Counter()
    for s in all_scores:
        if s.band == "Missing":
            issue_counts[f"{s.question_id}: Question skipped by student"] += 1
        elif s.needs_professor_check and "handwritten" in s.verifier_note.lower():
            issue_counts[f"{s.question_id}: Handwritten image pending verification"] += 1
        elif "not in-place" in s.verifier_note.lower():
            issue_counts["Q2: Created new Node objects instead of reversing in-place"] += 1
        elif "timeout" in s.verifier_note.lower():
            issue_counts["Q2: Pointer update bug causing infinite loop"] += 1
        elif "counter-only" in s.verifier_note.lower():
            issue_counts["Q3: Counted brackets instead of using a stack"] += 1
        elif s.question_id == "Q1" and s.penalty_applied > 0:
            issue_counts["Q1: Exceeded the 200-word limit (-3 penalty)"] += 1
        elif s.question_id == "Q4" and s.final_suggested_marks < 14:
            issue_counts["Q4: Incorrect stack space complexity (claimed O(1) instead of O(n))"] += 1

    common = [f"{issue} ({cnt}x)" for issue, cnt in issue_counts.most_common(5)]
    if not common:
        common = ["No recurring errors detected across assessed submissions yet."]
    summary_text = (
        f"Across {len(records)} tracked submissions, the main patterns observed were: "
        + "; ".join(common)
        + "."
    )
    return ClassSummaryDraft(
        assignment_id="A3",
        total_submissions=len(records),
        common_mistakes=common,
        summary_paragraph=summary_text,
        approved_by_professor=False,
    )
