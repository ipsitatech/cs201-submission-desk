from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.orchestrator import SubmissionDeskOrchestrator
from src.llm_client import LocalLLMClient
from src.schemas import SubmissionStatus
from src.tools import build_blind_submission, count_words, normalize_roll, verify_python_code

DATA_PACK = ROOT / "data_pack" / "Submission_Desk_Data_Pack"


def test_roll_normalization():
    assert normalize_roll("CSE/22/045") == "CSE/22/045"
    assert normalize_roll("22cse45") == "CSE/22/045"
    assert normalize_roll("cse-22-014") == "CSE/22/014"
    assert normalize_roll("cse22024") == "CSE/22/024"
    assert normalize_roll("cse/22/07") == "CSE/22/007"
    assert normalize_roll("22CSE09") == "CSE/22/009"


def test_code_verifier_catches_bugs():
    # Infinite loop (missing nxt = curr.next)
    bad_q2 = """
class Node:
    def __init__(self, value, next=None):
        self.value = value
        self.next = next
def reverse_list(head):
    prev = None
    curr = head
    while curr != None:
        curr.next = prev
        prev = curr
    return prev
"""
    res = verify_python_code("Q2", bad_q2)
    assert res.parsed_ok is True
    assert res.timed_out is True

    # Counter-only Q3
    counter_q3 = """
def is_balanced(s):
    r = s.count('(') - s.count(')')
    return r == 0
"""
    res3 = verify_python_code("Q3", counter_q3)
    assert res3.parsed_ok is True
    assert res3.uses_counter_only is True


def test_idempotency_and_human_approval_gate(tmp_path):
    db = tmp_path / "test_desk.db"
    llm = LocalLLMClient(simulate_failure="offline")
    orch = SubmissionDeskOrchestrator(DATA_PACK, db, llm=llm)

    orch.run_full_pipeline()
    first_count = len(orch.store.list_submissions())
    assert first_count == 12  # 10 unique portal students (Meghna's 2 versions grouped) + 1 email + 1 WhatsApp

    # Approve Rohan Das
    orch.professor_approve_submission("CSE/22/011", {"Q1": 17, "Q2": 26, "Q3": 0, "Q4": 10}, ["Good work."])
    orch.professor_send_feedback("CSE/22/011")

    # Re-run pipeline twice: must NOT duplicate submissions or overwrite FEEDBACK_SENT
    orch.run_full_pipeline()
    assert len(orch.store.list_submissions()) == first_count
    rohan = orch.store.get_submission("CSE/22/011")
    assert rohan is not None
    assert rohan.status == SubmissionStatus.FEEDBACK_SENT


def test_blind_schema_excludes_pii(tmp_path):
    db = tmp_path / "blind.db"
    llm = LocalLLMClient(simulate_failure="offline")
    orch = SubmissionDeskOrchestrator(DATA_PACK, db, llm=llm)
    orch.run_full_pipeline()

    rohan = orch.store.get_submission("CSE/22/011")
    assert rohan is not None
    blind = build_blind_submission(rohan, orch.rubric)
    payload = blind.model_dump_json()
    assert "Rohan" not in payload
    assert "CSE/22/011" not in payload
    assert "rohan.das22" not in payload


def test_word_counter():
    assert count_words("one two three four") == 4


def test_custom_submission_ingest(tmp_path):
    db = tmp_path / "custom.db"
    llm = LocalLLMClient(simulate_failure="offline")
    orch = SubmissionDeskOrchestrator(DATA_PACK, db, llm=llm)
    rec = orch.ingest_custom_submission(
        file_name="aditi.txt",
        file_bytes=None,
        pasted_text="Question 1\nLinked list insert at front is O(1).\n\nQuestion 4\nTime O(n), Space O(n), Undo stack.",
        channel_value="portal",
        received_at_ist="2026-11-27 22:00:00",
        roll_hint="22cse01",
    )
    assert rec.student_roll == "CSE/22/001"
    assert rec.status == SubmissionStatus.DRAFT_READY
    assert len(orch.store.get_scores_for_blind_id(rec.blind_id)) == 4
