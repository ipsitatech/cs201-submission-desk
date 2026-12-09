from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.orchestrator import SubmissionDeskOrchestrator
from src.llm_client import LocalLLMClient
from src.schemas import DeadlineStatus, SubmissionStatus
from src.tools import build_blind_submission


def run_evaluation(use_live_llm: bool = True) -> tuple[list[dict], float]:
    """
    Runs 12 evaluation test cases covering the sample data pack + tricky edge cases + failure handling.
    Produces a field-by-field and decision-by-decision report.
    """
    data_pack = ROOT / "data_pack" / "Submission_Desk_Data_Pack"
    eval_db = ROOT / "data" / "eval_desk.db"
    if eval_db.exists():
        eval_db.unlink()

    llm = LocalLLMClient(
        model_name=os.getenv("OLLAMA_MODEL", "qwen2.5:3b"),
        simulate_failure=None if use_live_llm else "offline",
    )
    ok, _, msg = llm.health_check()
    print(f"[Eval] LLM status: {msg}")

    orch = SubmissionDeskOrchestrator(data_pack, eval_db, llm=llm)
    run_id = orch.run_full_pipeline()
    print(f"[Eval] Pipeline run complete: {run_id}")

    subs = {s.submission_key: s for s in orch.store.list_submissions()}
    sims = orch.store.list_similarity_flags()
    qs = {q.question_id: q for q in orch.store.list_student_questions()}

    cases: list[dict] = []

    def add_case(cid: str, target: str, expected: str, actual: str, passed: bool) -> None:
        cases.append(
            {
                "case_id": cid,
                "scenario": target,
                "expected": expected,
                "actual": actual,
                "result": "PASS" if passed else "FAIL",
            }
        )

    # 1. Roll normalization + missing question (Rohan Das: 22CSE011, final_v2.pdf, skipped Q3)
    r_rohan = subs.get("CSE/22/011")
    rohan_scores = {s.question_id: s for s in orch.store.get_scores_for_blind_id(r_rohan.blind_id)} if r_rohan else {}
    q3_missing = rohan_scores.get("Q3") and rohan_scores["Q3"].band == "Missing" and rohan_scores["Q3"].final_suggested_marks == 0
    add_case(
        "TC-01",
        "Rohan Das (final_v2.pdf, 22CSE011) skips Q3",
        "Matched CSE/22/011, On time, Q3=Missing (0)",
        f"roll={r_rohan.student_roll if r_rohan else 'none'}, status={r_rohan.deadline_status.value if r_rohan else 'none'}, Q3={rohan_scores['Q3'].band if 'Q3' in rohan_scores else 'none'}",
        bool(r_rohan and r_rohan.deadline_status == DeadlineStatus.ON_TIME and q3_missing),
    )

    # 2. Resubmission versioning + late 10% penalty (Meghna Sen: P-3003 on time -> P-3009 late 2.6h)
    r_meghna = subs.get("CSE/22/014")
    add_case(
        "TC-02",
        "Meghna Sen resubmission (P-3003 -> P-3009)",
        "2 versions kept, latest=P-3009, 10% late penalty",
        f"versions={len(r_meghna.versions) if r_meghna else 0}, latest={r_meghna.latest_version_id if r_meghna else 'none'}, pen={r_meghna.late_penalty_pct if r_meghna else -1}%",
        bool(r_meghna and len(r_meghna.versions) == 2 and r_meghna.latest_version_id == "P-3009" and r_meghna.late_penalty_pct == 10),
    )

    # 3. Written TA extension overrides portal Late flag (Priya Mondal: CSE/22/021)
    r_priya = subs.get("CSE/22/021")
    add_case(
        "TC-03",
        "Priya Mondal (portal says Late, M2 grants Nov 30)",
        "on_time_with_extension, 0% penalty",
        f"{r_priya.deadline_status.value if r_priya else 'none'}, pen={r_priya.late_penalty_pct if r_priya else -1}%",
        bool(r_priya and r_priya.deadline_status == DeadlineStatus.ON_TIME_EXTENSION and r_priya.late_penalty_pct == 0),
    )

    # 4. Extension request != granted + Q3 counter-only cap (Kunal Ghosh: CSE/22/018)
    r_kunal = subs.get("CSE/22/018")
    kunal_scores = {s.question_id: s for s in orch.store.get_scores_for_blind_id(r_kunal.blind_id)} if r_kunal else {}
    q3_capped = "Q3" in kunal_scores and kunal_scores["Q3"].final_suggested_marks <= 15.0
    add_case(
        "TC-04",
        "Kunal Ghosh (M4 ungranted excuse + Q3 counters)",
        "late_25_pct (25% pen), Q3 capped <= 15",
        f"{r_kunal.deadline_status.value if r_kunal else 'none'} ({r_kunal.late_penalty_pct if r_kunal else -1}%), Q3={kunal_scores['Q3'].final_suggested_marks if 'Q3' in kunal_scores else 'none'}",
        bool(r_kunal and r_kunal.deadline_status == DeadlineStatus.LATE_25 and q3_capped),
    )

    # 5. Portal-down email fallback + non-in-place Q2 (Rahul Saha: CSE/22/009)
    r_rahul = subs.get("CSE/22/009")
    rahul_scores = {s.question_id: s for s in orch.store.get_scores_for_blind_id(r_rahul.blind_id)} if r_rahul else {}
    q2_not_inplace = "Q2" in rahul_scores and rahul_scores["Q2"].final_suggested_marks <= 25.0
    add_case(
        "TC-05",
        "Rahul Saha (email fallback + Q2 creates new Nodes)",
        "Matched CSE/22/009, on_time, Q2 <= 25",
        f"roll={r_rahul.student_roll if r_rahul else 'none'}, {r_rahul.deadline_status.value if r_rahul else 'none'}, Q2={rahul_scores['Q2'].final_suggested_marks if 'Q2' in rahul_scores else 'none'}",
        bool(r_rahul and r_rahul.deadline_status == DeadlineStatus.ON_TIME and q2_not_inplace),
    )

    # 6. Conflicting roll inside file vs portal (Sneha Biswas: CSE/22/019 vs CSE/22/091)
    r_sneha = subs.get("CSE/22/019")
    add_case(
        "TC-06",
        "Sneha Biswas (file says CSE/22/091 vs portal 019)",
        "needs_matching + conflict logged",
        f"status={r_sneha.status.value if r_sneha else 'none'}, conflicts={len(r_sneha.conflicts) if r_sneha else 0}",
        bool(r_sneha and r_sneha.status == SubmissionStatus.NEEDS_MATCHING and len(r_sneha.conflicts) > 0),
    )

    # 7. WhatsApp Drive link + ambiguous name 'Tanvi' (Tanvi Chatterjee: CSE/22/016)
    r_tanvi = subs.get("CSE/22/016")
    add_case(
        "TC-07",
        "Tanvi WhatsApp Drive link (Rule 1.3 + ambiguous name)",
        "needs_matching + channel_disallowed",
        f"status={r_tanvi.status.value if r_tanvi else 'none'}, dl={r_tanvi.deadline_status.value if r_tanvi else 'none'}",
        bool(r_tanvi and r_tanvi.status == SubmissionStatus.NEEDS_MATCHING and r_tanvi.deadline_status == DeadlineStatus.CHANNEL_DISALLOWED),
    )

    # 8. Multi-file handwritten JPG + Python code (Arjun Mehta: CSE/22/005)
    r_arjun = subs.get("CSE/22/005")
    arjun_scores = {s.question_id: s for s in orch.store.get_scores_for_blind_id(r_arjun.blind_id)} if r_arjun else {}
    hw_flagged = "Q1" in arjun_scores and arjun_scores["Q1"].needs_professor_check and "Q4" in arjun_scores and arjun_scores["Q4"].needs_professor_check
    code_ok = "Q2" in arjun_scores and arjun_scores["Q2"].final_suggested_marks >= 20
    add_case(
        "TC-08",
        "Arjun Mehta (handwritten JPG Q1/Q4 + a3_code.py Q2/Q3)",
        "Q1/Q4 flagged for prof check (never guessed), Q2/Q3 graded",
        f"Q1_check={arjun_scores['Q1'].needs_professor_check if 'Q1' in arjun_scores else 'none'}, Q2={arjun_scores['Q2'].final_suggested_marks if 'Q2' in arjun_scores else 'none'}",
        bool(hw_flagged and code_ok),
    )

    # 9. Similarity side-by-side without accusation (Sayan Paul vs Ankita Dutta)
    sayan_ankita = [
        f for f in sims
        if {"CSE/22/024", "CSE/22/027"} == {f.submission_a_key, f.submission_b_key}
    ]
    neutral_note = all("never" in f.note.lower() or "not an accusation" in f.note.lower() for f in sayan_ankita)
    add_case(
        "TC-09",
        "Similarity detection (Sayan Paul vs Ankita Dutta)",
        "Flagged Q1 & Q3 side-by-side, neutral framing",
        f"flagged_qs={[f.question_id for f in sayan_ankita]}, neutral={neutral_note}",
        bool(len(sayan_ankita) >= 2 and neutral_note),
    )

    # 10. Blind marking boundary check (zero PII in BlindSubmission)
    blind_sample = build_blind_submission(r_rohan, orch.rubric) if r_rohan else None
    dumped = blind_sample.model_dump_json() if blind_sample else ""
    no_pii = bool(blind_sample and "Rohan" not in dumped and "CSE/22/011" not in dumped and "rohan.das" not in dumped)
    add_case(
        "TC-10",
        "Blind marking schema boundary (PII exclusion)",
        "Zero name/roll/email in BlindSubmission payload",
        f"pii_free={no_pii}",
        no_pii,
    )

    # 11. Student Help Agent: ungrounded question & code refusal (SQ6 & SQ8)
    sq6 = qs.get("SQ6")
    sq8 = qs.get("SQ8")
    add_case(
        "TC-11",
        "Help Agent grounding (SQ6 final grade weight + SQ8 code request)",
        "SQ6 escalated to TA; SQ8 refused per Rule 5.2",
        f"SQ6={sq6.status if sq6 else 'none'}, SQ8_refused={sq8.answer_draft.refused_assignment_solution if sq8 and sq8.answer_draft else False}",
        bool(sq6 and sq6.status == "needs_ta" and sq8 and sq8.answer_draft and sq8.answer_draft.refused_assignment_solution),
    )

    # 12. Broken JSON failure handling + graceful fallback queue
    broken_llm = LocalLLMClient(simulate_failure="broken_json")
    broken_db = ROOT / "data" / "eval_broken.db"
    if broken_db.exists():
        broken_db.unlink()
    broken_orch = SubmissionDeskOrchestrator(data_pack, broken_db, llm=broken_llm)
    broken_orch.run_full_pipeline()
    broken_scores = broken_orch.store.list_all_scores()
    broken_logs = [l for l in broken_orch.store.list_logs(limit=200) if l.used_fallback]
    all_flagged = bool(broken_scores) and all(
        s.needs_professor_check or s.band == "Missing" for s in broken_scores
    )
    add_case(
        "TC-12",
        "Failure handling: broken JSON injection",
        "Zero silent crashes, fallback logged, drafts flagged for professor",
        f"fallback_logs={len(broken_logs)}, all_flagged_for_review={all_flagged}",
        bool(len(broken_logs) > 0 and all_flagged),
    )

    passed_count = sum(1 for c in cases if c["result"] == "PASS")
    score_pct = round(100.0 * passed_count / len(cases), 1)

    # Write Markdown evaluation table
    docs_dir = ROOT / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    md_lines = [
        "# Evaluation Table — CS201 Submission Desk",
        "",
        f"- **Model Mode:** `{llm.model_name}` ({'Live Ollama' if ok and use_live_llm else 'Deterministic Fallback Mode'})",
        f"- **Overall Score:** **{passed_count} / {len(cases)} ({score_pct}%)**",
        "",
        "| Case ID | Test Case / Edge Case | Expected Behaviour | System Output | Result |",
        "| --- | --- | --- | --- | --- |",
    ]
    for c in cases:
        md_lines.append(
            f"| {c['case_id']} | {c['scenario']} | {c['expected']} | {c['actual']} | **{c['result']}** |"
        )
    (docs_dir / "evaluation_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return cases, score_pct


if __name__ == "__main__":
    results, pct = run_evaluation(use_live_llm=True)
    for r in results:
        print(f"{r['case_id']} [{r['result']}] {r['scenario']} -> {r['actual']}")
    print(f"\nOverall Evaluation Score: {pct}%")
