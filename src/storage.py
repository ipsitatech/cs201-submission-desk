from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Optional

from src.schemas import (
    ClassSummaryDraft,
    DraftScore,
    FeedbackDraft,
    MessageRecord,
    ReviewDecision,
    RunLogEntry,
    SimilarityFlag,
    StudentQuestionRecord,
    SubmissionRecord,
    SubmissionStatus,
)


class DeskStore:
    """SQLite-backed state store ensuring idempotency, auditability, and human-decision persistence."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS submissions (
                    submission_key TEXT PRIMARY KEY,
                    student_roll TEXT NOT NULL,
                    blind_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    message_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS draft_scores (
                    blind_id TEXT NOT NULL,
                    question_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    PRIMARY KEY (blind_id, question_id)
                );
                CREATE TABLE IF NOT EXISTS feedback_drafts (
                    submission_key TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS class_summaries (
                    assignment_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS similarity_flags (
                    flag_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS student_questions (
                    question_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS review_decisions (
                    decision_id TEXT PRIMARY KEY,
                    item_type TEXT NOT NULL,
                    item_id TEXT NOT NULL,
                    decided_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS run_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    agent_name TEXT NOT NULL,
                    item_id TEXT NOT NULL,
                    checks_passed INTEGER NOT NULL,
                    used_fallback INTEGER NOT NULL,
                    payload_json TEXT NOT NULL
                );
                """
            )

    def reset_all(self) -> None:
        """Clear all runtime tables (useful for clean demo/test re-runs)."""
        with self._connect() as conn:
            for tbl in (
                "submissions",
                "messages",
                "draft_scores",
                "feedback_drafts",
                "class_summaries",
                "similarity_flags",
                "student_questions",
                "review_decisions",
                "run_logs",
            ):
                conn.execute(f"DELETE FROM {tbl}")

    # --- Submissions ---
    def get_submission(self, submission_key: str) -> Optional[SubmissionRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM submissions WHERE submission_key = ?",
                (submission_key,),
            ).fetchone()
        return SubmissionRecord.model_validate_json(row["payload_json"]) if row else None

    def list_submissions(self) -> list[SubmissionRecord]:
        with self._connect() as conn:
            rows = conn.execute("SELECT payload_json FROM submissions ORDER BY submission_key").fetchall()
        return [SubmissionRecord.model_validate_json(r["payload_json"]) for r in rows]

    def upsert_submission(self, record: SubmissionRecord, preserve_human_state: bool = True) -> SubmissionRecord:
        existing = self.get_submission(record.submission_key)
        if existing and preserve_human_state:
            existing_hashes = {v.content_hash for v in existing.versions}
            incoming_hashes = {v.content_hash for v in record.versions}
            if existing_hashes == incoming_hashes and existing.status in (
                SubmissionStatus.APPROVED,
                SubmissionStatus.FEEDBACK_SENT,
            ):
                # Safe re-run: never regress already approved/sent records for identical inputs
                return existing
            if existing.student_roll != "unknown" and record.student_roll == "unknown":
                record.student_roll = existing.student_roll
                record.student_name = existing.student_name
                record.needs_ta_review = existing.needs_ta_review
                record.status = existing.status

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO submissions (submission_key, student_roll, blind_id, status, payload_json)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(submission_key) DO UPDATE SET
                    student_roll = excluded.student_roll,
                    blind_id = excluded.blind_id,
                    status = excluded.status,
                    payload_json = excluded.payload_json
                """,
                (
                    record.submission_key,
                    record.student_roll,
                    record.blind_id,
                    record.status.value,
                    record.model_dump_json(),
                ),
            )
        return record

    # --- Messages ---
    def upsert_message(self, msg: MessageRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO messages (message_id, payload_json) VALUES (?, ?)
                ON CONFLICT(message_id) DO UPDATE SET payload_json = excluded.payload_json
                """,
                (msg.message_id, msg.model_dump_json()),
            )

    def list_messages(self) -> list[MessageRecord]:
        with self._connect() as conn:
            rows = conn.execute("SELECT payload_json FROM messages ORDER BY message_id").fetchall()
        return [MessageRecord.model_validate_json(r["payload_json"]) for r in rows]

    # --- Draft Scores ---
    def upsert_draft_score(self, score: DraftScore) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO draft_scores (blind_id, question_id, payload_json) VALUES (?, ?, ?)
                ON CONFLICT(blind_id, question_id) DO UPDATE SET payload_json = excluded.payload_json
                """,
                (score.blind_id, score.question_id, score.model_dump_json()),
            )

    def get_scores_for_blind_id(self, blind_id: str) -> list[DraftScore]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM draft_scores WHERE blind_id = ? ORDER BY question_id",
                (blind_id,),
            ).fetchall()
        return [DraftScore.model_validate_json(r["payload_json"]) for r in rows]

    def list_all_scores(self) -> list[DraftScore]:
        with self._connect() as conn:
            rows = conn.execute("SELECT payload_json FROM draft_scores ORDER BY blind_id, question_id").fetchall()
        return [DraftScore.model_validate_json(r["payload_json"]) for r in rows]

    # --- Feedback & Class Summary ---
    def upsert_feedback_draft(self, draft: FeedbackDraft, preserve_sent: bool = True) -> FeedbackDraft:
        existing = self.get_feedback_draft(draft.submission_key)
        if existing and preserve_sent and (existing.sent or existing.approved_by_professor):
            return existing
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO feedback_drafts (submission_key, payload_json) VALUES (?, ?)
                ON CONFLICT(submission_key) DO UPDATE SET payload_json = excluded.payload_json
                """,
                (draft.submission_key, draft.model_dump_json()),
            )
        return draft

    def get_feedback_draft(self, submission_key: str) -> Optional[FeedbackDraft]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM feedback_drafts WHERE submission_key = ?",
                (submission_key,),
            ).fetchone()
        return FeedbackDraft.model_validate_json(row["payload_json"]) if row else None

    def list_feedback_drafts(self) -> list[FeedbackDraft]:
        with self._connect() as conn:
            rows = conn.execute("SELECT payload_json FROM feedback_drafts ORDER BY submission_key").fetchall()
        return [FeedbackDraft.model_validate_json(r["payload_json"]) for r in rows]

    def upsert_class_summary(self, summary: ClassSummaryDraft) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO class_summaries (assignment_id, payload_json) VALUES (?, ?)
                ON CONFLICT(assignment_id) DO UPDATE SET payload_json = excluded.payload_json
                """,
                (summary.assignment_id, summary.model_dump_json()),
            )

    def get_class_summary(self, assignment_id: str = "A3") -> Optional[ClassSummaryDraft]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM class_summaries WHERE assignment_id = ?",
                (assignment_id,),
            ).fetchone()
        return ClassSummaryDraft.model_validate_json(row["payload_json"]) if row else None

    # --- Similarity Flags ---
    def upsert_similarity_flag(self, flag: SimilarityFlag) -> None:
        existing = self.get_similarity_flag(flag.flag_id)
        if existing and existing.reviewed:
            flag.reviewed = True
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO similarity_flags (flag_id, payload_json) VALUES (?, ?)
                ON CONFLICT(flag_id) DO UPDATE SET payload_json = excluded.payload_json
                """,
                (flag.flag_id, flag.model_dump_json()),
            )

    def get_similarity_flag(self, flag_id: str) -> Optional[SimilarityFlag]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM similarity_flags WHERE flag_id = ?", (flag_id,)
            ).fetchone()
        return SimilarityFlag.model_validate_json(row["payload_json"]) if row else None

    def list_similarity_flags(self) -> list[SimilarityFlag]:
        with self._connect() as conn:
            rows = conn.execute("SELECT payload_json FROM similarity_flags ORDER BY flag_id").fetchall()
        return [SimilarityFlag.model_validate_json(r["payload_json"]) for r in rows]

    # --- Student Questions ---
    def upsert_student_question(self, q: StudentQuestionRecord, preserve_human_state: bool = True) -> StudentQuestionRecord:
        existing = self.get_student_question(q.question_id)
        if existing and preserve_human_state and existing.status in ("approved", "sent"):
            return existing
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO student_questions (question_id, payload_json) VALUES (?, ?)
                ON CONFLICT(question_id) DO UPDATE SET payload_json = excluded.payload_json
                """,
                (q.question_id, q.model_dump_json()),
            )
        return q

    def get_student_question(self, question_id: str) -> Optional[StudentQuestionRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM student_questions WHERE question_id = ?", (question_id,)
            ).fetchone()
        return StudentQuestionRecord.model_validate_json(row["payload_json"]) if row else None

    def list_student_questions(self) -> list[StudentQuestionRecord]:
        with self._connect() as conn:
            rows = conn.execute("SELECT payload_json FROM student_questions ORDER BY question_id").fetchall()
        return [StudentQuestionRecord.model_validate_json(r["payload_json"]) for r in rows]

    # --- Human Review Decisions ---
    def record_decision(self, decision: ReviewDecision) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO review_decisions (decision_id, item_type, item_id, decided_at, payload_json)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(decision_id) DO UPDATE SET payload_json = excluded.payload_json
                """,
                (
                    decision.decision_id,
                    decision.item_type,
                    decision.item_id,
                    decision.decided_at,
                    decision.model_dump_json(),
                ),
            )

    def list_decisions(self) -> list[ReviewDecision]:
        with self._connect() as conn:
            rows = conn.execute("SELECT payload_json FROM review_decisions ORDER BY decided_at DESC").fetchall()
        return [ReviewDecision.model_validate_json(r["payload_json"]) for r in rows]

    # --- Run Trace Logs ---
    def append_log(self, entry: RunLogEntry) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO run_logs (run_id, timestamp, agent_name, item_id, checks_passed, used_fallback, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.run_id,
                    entry.timestamp,
                    entry.agent_name,
                    entry.item_id,
                    int(entry.checks_passed),
                    int(entry.used_fallback),
                    entry.model_dump_json(),
                ),
            )

    def list_logs(self, limit: int = 200) -> list[RunLogEntry]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM run_logs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [RunLogEntry.model_validate_json(r["payload_json"]) for r in rows]

    def export_trace_markdown(self, run_id: Optional[str] = None) -> str:
        logs = self.list_logs(limit=500)
        if run_id:
            logs = [l for l in logs if l.run_id == run_id]
        logs = list(reversed(logs))
        lines = ["# Submission Desk — Execution Trace", ""]
        for l in logs:
            status = "PASS" if l.checks_passed else "WARN/FAIL"
            fb = " [FALLBACK]" if l.used_fallback else ""
            lines.append(
                f"- `{l.timestamp}` | **{l.agent_name}** on `{l.item_id}` -> **{status}{fb}** ({l.duration_ms} ms)"
            )
            lines.append(f"  - In: {l.input_summary}")
            lines.append(f"  - Out: {l.output_summary}")
            if l.errors:
                lines.append(f"  - Errors: {json.dumps(l.errors)}")
        return "\n".join(lines)
