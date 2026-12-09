from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from src.agents.blind_grader import grade_blind_submission
from src.agents.feedback_writer import build_class_summary, draft_student_feedback
from src.agents.intake_matcher import run_intake_and_matcher
from src.agents.student_help import answer_student_question, load_student_questions
from src.llm_client import LocalLLMClient
from src.schemas import (
    DeadlineStatus,
    Evidence,
    ReviewDecision,
    RunLogEntry,
    StudentQuestionRecord,
    SubmissionRecord,
    SubmissionStatus,
)
from src.storage import DeskStore
from src.tools import (
    build_blind_submission,
    count_words,
    detect_similarities,
    evaluate_deadline,
    load_class_list,
    load_rubric,
    split_questions,
)


class SubmissionDeskOrchestrator:
    """
    State-aware orchestrator connecting the 4 specialized agents, deterministic tools,
    SQLite state store, and Human-in-the-Loop (HITL) gates.
    """

    def __init__(
        self,
        data_pack_dir: Path,
        db_path: Path,
        llm: Optional[LocalLLMClient] = None,
    ) -> None:
        self.data_pack_dir = Path(data_pack_dir)
        self.store = DeskStore(db_path)
        self.llm = llm or LocalLLMClient()
        self.students = load_class_list(self.data_pack_dir / "class_list.csv")
        self.rubric = load_rubric(self.data_pack_dir / "course" / "rubric.csv")

    def run_full_pipeline(
        self,
        grade_needs_matching: bool = False,
        force_regrade: bool = False,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> str:
        """
        Idempotent end-to-end orchestration:
        1. Intake & Match (messages + 3 submission channels)
        2. Blind Rubric Grading (strict PII-free BlindSubmission boundary)
        3. Feedback Drafting & Class Summary
        4. Similarity Detection (neutral side-by-side excerpts)
        5. Student Help Desk (grounded Q&A + TA escalation)
        Returns run_id.
        """
        run_id = f"RUN-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        if progress_cb:
            progress_cb(0.05, "Step 1/4: Reading messages & matching submissions...")

        # Step 1: Intake & Match (fast idempotent skip if all records & messages already loaded)
        existing_msgs = self.store.list_messages()
        existing_subs = self.store.list_submissions()
        if existing_msgs and existing_subs and not force_regrade:
            persisted_records = existing_subs
            self.store.append_log(
                RunLogEntry(
                    run_id=run_id,
                    agent_name="IntakeMatcherAgent",
                    item_id="ALL",
                    input_summary=f"{len(existing_subs)} submissions already in store",
                    output_summary="Idempotent skip: inputs unchanged.",
                    duration_ms=0,
                    checks_passed=True,
                )
            )
        else:
            messages, records, intake_logs = run_intake_and_matcher(
                self.data_pack_dir, self.students, self.llm, run_id
            )
            for m in messages:
                self.store.upsert_message(m)
            for l in intake_logs:
                self.store.append_log(l)

            persisted_records = []
            for rec in records:
                existing = self.store.get_submission(rec.submission_key)
                if (
                    existing
                    and not force_regrade
                    and {v.content_hash for v in existing.versions} == {v.content_hash for v in rec.versions}
                    and existing.status != SubmissionStatus.RECEIVED
                ):
                    persisted_records.append(existing)
                else:
                    saved = self.store.upsert_submission(rec, preserve_human_state=True)
                    persisted_records.append(saved)

        # Step 2 & 3: Blind Grading + Feedback Drafting
        all_scores = []
        total_recs = max(1, len(persisted_records))
        for idx, rec in enumerate(persisted_records, start=1):
            if progress_cb:
                progress_cb(
                    0.15 + 0.60 * (idx / total_recs),
                    f"Step 2/4: Checking {rec.blind_id} ({idx}/{total_recs})...",
                )
            existing_scores = self.store.get_scores_for_blind_id(rec.blind_id)
            if not force_regrade and rec.status in (
                SubmissionStatus.DRAFT_READY,
                SubmissionStatus.APPROVED,
                SubmissionStatus.FEEDBACK_SENT,
            ) and existing_scores:
                all_scores.extend(existing_scores)
                self.store.append_log(
                    RunLogEntry(
                        run_id=run_id,
                        agent_name="Orchestrator",
                        item_id=rec.submission_key,
                        input_summary=f"status={rec.status.value}",
                        output_summary="Idempotent skip: unchanged submission already assessed.",
                        duration_ms=0,
                        checks_passed=True,
                    )
                )
                continue
            if rec.status == SubmissionStatus.NEEDS_MATCHING and not grade_needs_matching:
                self.store.append_log(
                    RunLogEntry(
                        run_id=run_id,
                        agent_name="Orchestrator",
                        item_id=rec.submission_key,
                        input_summary=f"status={rec.status.value}",
                        output_summary="Paused grading — waiting in TA matching/review queue.",
                        duration_ms=0,
                        checks_passed=True,
                    )
                )
                continue

            blind_view = build_blind_submission(rec, self.rubric)
            scores, grade_logs = grade_blind_submission(blind_view, self.llm, run_id)
            for s in scores:
                self.store.upsert_draft_score(s)
            for l in grade_logs:
                self.store.append_log(l)
            all_scores.extend(scores)

            fb_draft, fb_log = draft_student_feedback(rec, scores, self.llm, run_id)
            self.store.upsert_feedback_draft(fb_draft, preserve_sent=not force_regrade)
            self.store.append_log(fb_log)

            if rec.status == SubmissionStatus.READY_TO_ASSESS or (force_regrade and rec.status != SubmissionStatus.NEEDS_MATCHING):
                rec.status = SubmissionStatus.DRAFT_READY
                self.store.upsert_submission(rec, preserve_human_state=False)

        # Class-wide summary
        if progress_cb:
            progress_cb(0.80, "Step 3/4: Checking pairwise similarity & class summary...")
        summary = build_class_summary(persisted_records, all_scores)
        self.store.upsert_class_summary(summary)

        # Step 4: Similarity detection (side-by-side neutral flags)
        sim_flags = detect_similarities(persisted_records)
        for sf in sim_flags:
            self.store.upsert_similarity_flag(sf)

        # Step 5: Student Help Desk
        if progress_cb:
            progress_cb(0.88, "Step 4/4: Running Student Help Desk...")
        questions_csv = self.data_pack_dir / "student_questions.csv"
        if questions_csv.exists():
            for q in load_student_questions(questions_csv):
                existing = self.store.get_student_question(q.question_id)
                if not force_regrade and existing and existing.status in ("answered_draft", "needs_ta", "approved", "sent"):
                    continue
                answered_q, q_log = answer_student_question(
                    q, self.data_pack_dir / "course", self.llm, run_id
                )
                self.store.upsert_student_question(answered_q, preserve_human_state=not force_regrade)
                self.store.append_log(q_log)

        if progress_cb:
            progress_cb(1.0, "Complete!")
        return run_id

    def regrade_single_submission(self, submission_key: str) -> SubmissionRecord:
        """Re-grade one submission live (fast ~30-60s demo of local 3B model)."""
        rec = self.store.get_submission(submission_key)
        if not rec:
            raise ValueError(f"Unknown submission_key: {submission_key}")
        run_id = f"SINGLE-{uuid.uuid4().hex[:6]}"
        blind_view = build_blind_submission(rec, self.rubric)
        scores, grade_logs = grade_blind_submission(blind_view, self.llm, run_id)
        for s in scores:
            self.store.upsert_draft_score(s)
        for l in grade_logs:
            self.store.append_log(l)
        fb_draft, fb_log = draft_student_feedback(rec, scores, self.llm, run_id)
        self.store.upsert_feedback_draft(fb_draft, preserve_sent=False)
        self.store.append_log(fb_log)
        if rec.status == SubmissionStatus.READY_TO_ASSESS:
            rec.status = SubmissionStatus.DRAFT_READY
            self.store.upsert_submission(rec, preserve_human_state=False)
        return rec

    def ingest_custom_submission(
        self,
        file_name: str,
        file_bytes: Optional[bytes],
        pasted_text: str,
        channel_value: str,
        received_at_ist: str,
        roll_hint: str = "",
        name_hint: str = "",
        email_hint: str = "",
        uploads_dir: Optional[Path] = None,
    ) -> SubmissionRecord:
        """
        Ingests a live user-submitted file or pasted text through the full 4-agent pipeline:
        match -> rules/AST check -> blind grading (or TA matching queue) -> feedback draft -> similarity check.
        """
        from src.schemas import ChannelType, QuestionAnswerExtract, SubmissionVersion
        from src.tools import extract_file_text, match_student, sha256_text, verify_python_code

        run_id = f"CUSTOM-{uuid.uuid4().hex[:6]}"
        channel = ChannelType(channel_value)
        save_dir = uploads_dir or (self.store.db_path.parent / "custom_uploads")
        save_dir.mkdir(parents=True, exist_ok=True)

        extracted_text = pasted_text.strip()
        is_img = False
        saved_file_ref = file_name or "pasted_submission.txt"

        if file_bytes is not None and file_name:
            dest = save_dir / f"{uuid.uuid4().hex[:6]}_{Path(file_name).name}"
            dest.write_bytes(file_bytes)
            txt, is_img, _ = extract_file_text(dest)
            if not is_img and txt:
                extracted_text = txt
            saved_file_ref = str(dest) if is_img else dest.name

        q_extracts: dict[str, QuestionAnswerExtract] = {}
        if is_img:
            for qid in ("Q1", "Q4"):
                q_extracts[qid] = QuestionAnswerExtract(
                    question_id=qid,
                    present=True,
                    answer_text=f"[Handwritten image uploaded: {file_name} — awaiting TA verification]",
                    word_count=0,
                    is_handwritten=True,
                    needs_manual_transcription=True,
                    source_file=saved_file_ref,
                    evidences=[Evidence(source_file=file_name, locator="image_upload", quote=file_name, confidence=0.5)],
                )
        else:
            qs = split_questions(extracted_text)
            for qid, qbody in qs.items():
                wc = count_words(qbody) if qid == "Q1" else 0
                code_chk = verify_python_code(qid, qbody) if qid in ("Q2", "Q3") else None
                q_extracts[qid] = QuestionAnswerExtract(
                    question_id=qid,
                    present=bool(qbody.strip()),
                    answer_text=qbody,
                    word_count=wc,
                    is_handwritten=False,
                    needs_manual_transcription=False,
                    source_file=saved_file_ref,
                    code_check=code_chk,
                    evidences=[Evidence(source_file=saved_file_ref, locator=qid, quote=qbody[:120], confidence=0.95)],
                )

        student, match_conf, conflicts, match_evs = match_student(
            self.students,
            roll_hint=roll_hint,
            email_hint=email_hint,
            name_hint=name_hint,
            body_text=extracted_text,
            source_file=saved_file_ref,
        )
        key = student.roll_no if student else f"CUSTOM-{uuid.uuid4().hex[:6]}"
        existing = self.store.get_submission(key)
        blind_id = existing.blind_id if existing else f"BLIND-{len(self.store.list_submissions()) + 1:03d}"

        ver_id = f"CUSTOM-{datetime.now().strftime('%H%M%S')}-{uuid.uuid4().hex[:4]}"
        version = SubmissionVersion(
            version_id=ver_id,
            channel=channel,
            received_at_ist=received_at_ist,
            files=[Path(saved_file_ref).name],
            raw_roll_text=roll_hint or "unknown",
            raw_name_text=name_hint or "unknown",
            raw_email_text=email_hint or "unknown",
            extracted_text=extracted_text,
            questions_answered=sorted(q_extracts.keys()),
            question_extracts=q_extracts,
            content_hash=sha256_text(extracted_text + "|" + ver_id),
            evidences=match_evs,
        )

        if existing:
            rec = existing
            rec.versions.append(version)
            rec.latest_version_id = ver_id
            rec.conflicts.extend(c for c in conflicts if c not in rec.conflicts)
        else:
            rec = SubmissionRecord(
                submission_key=key,
                student_roll=student.roll_no if student else "unknown",
                student_name=student.name if student else "unknown",
                blind_id=blind_id,
                latest_version_id=ver_id,
                versions=[version],
                match_confidence=match_conf,
                conflicts=conflicts,
                evidences=match_evs,
            )

        d_status, pen_pct, d_reason = evaluate_deadline(received_at_ist, channel, rec.extension_granted_until)
        rec.deadline_status = d_status
        rec.late_penalty_pct = pen_pct
        rec.evidences.append(Evidence(source_file="course_rules.md", locator="deadline_check", quote=d_reason, confidence=1.0))

        if rec.student_roll == "unknown" or rec.match_confidence < 0.8 or conflicts or channel.value == "whatsapp_drive_link":
            rec.needs_ta_review = True
            rec.ta_review_reason = "; ".join(conflicts) if conflicts else "Custom submission needs TA verification."
            rec.status = SubmissionStatus.NEEDS_MATCHING
            self.store.upsert_submission(rec, preserve_human_state=False)
        else:
            rec.needs_ta_review = False
            rec.status = SubmissionStatus.READY_TO_ASSESS
            self.store.upsert_submission(rec, preserve_human_state=False)
            blind_view = build_blind_submission(rec, self.rubric)
            scores, grade_logs = grade_blind_submission(blind_view, self.llm, run_id)
            for s in scores:
                self.store.upsert_draft_score(s)
            for l in grade_logs:
                self.store.append_log(l)
            fb_draft, fb_log = draft_student_feedback(rec, scores, self.llm, run_id)
            self.store.upsert_feedback_draft(fb_draft, preserve_sent=False)
            self.store.append_log(fb_log)
            rec.status = SubmissionStatus.DRAFT_READY
            self.store.upsert_submission(rec, preserve_human_state=False)

        for sf in detect_similarities(self.store.list_submissions()):
            self.store.upsert_similarity_flag(sf)

        self.store.append_log(
            RunLogEntry(
                run_id=run_id,
                agent_name="IntakeMatcherAgent",
                item_id=ver_id,
                input_summary=f"Custom upload: {Path(saved_file_ref).name} via {channel.value}",
                output_summary=f"key={rec.submission_key}, status={rec.status.value}, qs={version.questions_answered}",
                duration_ms=5,
                checks_passed=True,
                errors=conflicts,
            )
        )
        return rec

    # --- Human-in-the-Loop (HITL) Actions ---
    def ta_resolve_match(
        self,
        submission_key: str,
        resolved_roll: str,
        accept_channel: bool = True,
        reviewer: str = "TA Ritam Bose",
        notes: str = "",
    ) -> SubmissionRecord:
        rec = self.store.get_submission(submission_key)
        if not rec:
            raise ValueError(f"Unknown submission_key: {submission_key}")
        stu = next((s for s in self.students if s.roll_no == resolved_roll), None)
        if not stu:
            raise ValueError(f"Roll number {resolved_roll} not found in class_list.csv")

        rec.student_roll = stu.roll_no
        rec.student_name = stu.name
        rec.match_confidence = 1.0
        rec.needs_ta_review = False
        rec.ta_review_reason = ""
        rec.conflicts = [f"Resolved by {reviewer}: confirmed {stu.roll_no} ({stu.name}). {notes}".strip()]
        if accept_channel and rec.deadline_status == DeadlineStatus.CHANNEL_DISALLOWED:
            latest = next((v for v in rec.versions if v.version_id == rec.latest_version_id), rec.versions[-1])
            d_status, pen, reason = evaluate_deadline(
                latest.received_at_ist,
                latest.channel if False else __import__("src.schemas", fromlist=["ChannelType"]).ChannelType.PORTAL,
                rec.extension_granted_until,
            )
            rec.deadline_status = d_status
            rec.late_penalty_pct = pen
            rec.evidences.append(Evidence(source_file="HITL", locator="channel_override", quote=reason, confidence=1.0))

        rec.status = SubmissionStatus.READY_TO_ASSESS
        self.store.upsert_submission(rec, preserve_human_state=False)

        # Immediately grade & draft feedback once cleared for assessment
        run_id = f"HITL-{uuid.uuid4().hex[:6]}"
        blind_view = build_blind_submission(rec, self.rubric)
        scores, grade_logs = grade_blind_submission(blind_view, self.llm, run_id)
        for s in scores:
            self.store.upsert_draft_score(s)
        for l in grade_logs:
            self.store.append_log(l)
        fb_draft, fb_log = draft_student_feedback(rec, scores, self.llm, run_id)
        self.store.upsert_feedback_draft(fb_draft, preserve_sent=False)
        self.store.append_log(fb_log)

        rec.status = SubmissionStatus.DRAFT_READY
        self.store.upsert_submission(rec, preserve_human_state=False)
        self.store.record_decision(
            ReviewDecision(
                decision_id=f"DEC-{uuid.uuid4().hex[:8]}",
                item_type="matching",
                item_id=submission_key,
                reviewer=reviewer,
                action="resolve_match",
                notes=notes,
                payload={"resolved_roll": resolved_roll, "accept_channel": accept_channel},
            )
        )
        return rec

    def ta_transcribe_handwritten(
        self,
        submission_key: str,
        transcribed_text: str,
        reviewer: str = "TA Ritam Bose",
    ) -> SubmissionRecord:
        """Allow TA/Professor to enter transcription for a handwritten JPG and re-grade cleanly."""
        rec = self.store.get_submission(submission_key)
        if not rec or not rec.versions:
            raise ValueError(f"Unknown submission_key: {submission_key}")
        latest = next((v for v in rec.versions if v.version_id == rec.latest_version_id), rec.versions[-1])
        qs = split_questions(transcribed_text)
        for qid, body in qs.items():
            if qid in latest.question_extracts:
                ext = latest.question_extracts[qid]
                ext.answer_text = body
                ext.word_count = count_words(body) if qid == "Q1" else 0
                ext.needs_manual_transcription = False
                ext.evidences.append(
                    Evidence(source_file="TA_transcription", locator=qid, quote=body[:120], confidence=1.0)
                )
        self.store.upsert_submission(rec, preserve_human_state=False)

        run_id = f"TRANS-{uuid.uuid4().hex[:6]}"
        blind_view = build_blind_submission(rec, self.rubric)
        scores, grade_logs = grade_blind_submission(blind_view, self.llm, run_id)
        for s in scores:
            self.store.upsert_draft_score(s)
        for l in grade_logs:
            self.store.append_log(l)
        fb_draft, fb_log = draft_student_feedback(rec, scores, self.llm, run_id)
        self.store.upsert_feedback_draft(fb_draft, preserve_sent=False)
        self.store.append_log(fb_log)
        self.store.record_decision(
            ReviewDecision(
                decision_id=f"DEC-{uuid.uuid4().hex[:8]}",
                item_type="submission",
                item_id=submission_key,
                reviewer=reviewer,
                action="edit",
                notes="Transcribed handwritten image",
            )
        )
        return rec

    def professor_approve_submission(
        self,
        submission_key: str,
        updated_scores: dict[str, float],
        updated_feedback_lines: list[str],
        waive_late_penalty: bool = False,
        reviewer: str = "Prof. S. Mitra",
    ) -> SubmissionRecord:
        rec = self.store.get_submission(submission_key)
        if not rec:
            raise ValueError(f"Unknown submission_key: {submission_key}")

        scores = self.store.get_scores_for_blind_id(rec.blind_id)
        for s in scores:
            if s.question_id in updated_scores:
                s.final_suggested_marks = max(0.0, min(float(s.max_marks), float(updated_scores[s.question_id])))
                s.needs_professor_check = False
                self.store.upsert_draft_score(s)

        if waive_late_penalty:
            rec.late_penalty_pct = 0
            rec.deadline_status = DeadlineStatus.ON_TIME_EXTENSION
            rec.evidences.append(
                Evidence(source_file="HITL", locator="waive_penalty", quote=f"Late penalty waived by {reviewer}", confidence=1.0)
            )

        raw_total = round(sum(s.final_suggested_marks for s in scores), 2)
        after_late = 0.0 if rec.late_penalty_pct >= 100 else round(raw_total * (1.0 - rec.late_penalty_pct / 100.0), 2)

        fb = self.store.get_feedback_draft(submission_key)
        if fb:
            fb.lines = [l.strip() for l in updated_feedback_lines if l.strip()]
            fb.total_before_late_penalty = raw_total
            fb.late_penalty_pct = rec.late_penalty_pct
            fb.total_after_late_penalty = after_late
            fb.approved_by_professor = True
            fb.professor_edited = True
            self.store.upsert_feedback_draft(fb, preserve_sent=False)

        rec.status = SubmissionStatus.APPROVED
        self.store.upsert_submission(rec, preserve_human_state=False)
        self.store.record_decision(
            ReviewDecision(
                decision_id=f"DEC-{uuid.uuid4().hex[:8]}",
                item_type="submission",
                item_id=submission_key,
                reviewer=reviewer,
                action="approve",
                payload={"updated_scores": updated_scores, "waive_late_penalty": waive_late_penalty, "final_total": after_late},
            )
        )
        return rec

    def professor_send_feedback(self, submission_key: str, reviewer: str = "Prof. S. Mitra") -> SubmissionRecord:
        """Final human-gated send step: refuses to send unless already APPROVED."""
        rec = self.store.get_submission(submission_key)
        if not rec:
            raise ValueError(f"Unknown submission_key: {submission_key}")
        if rec.status != SubmissionStatus.APPROVED:
            raise PermissionError("Human approval gate: Professor must approve marks and feedback before sending.")

        fb = self.store.get_feedback_draft(submission_key)
        if fb:
            fb.sent = True
            self.store.upsert_feedback_draft(fb, preserve_sent=False)

        rec.status = SubmissionStatus.FEEDBACK_SENT
        self.store.upsert_submission(rec, preserve_human_state=False)
        self.store.record_decision(
            ReviewDecision(
                decision_id=f"DEC-{uuid.uuid4().hex[:8]}",
                item_type="submission",
                item_id=submission_key,
                reviewer=reviewer,
                action="send_feedback",
            )
        )
        return rec

    def ta_approve_question(
        self,
        question_id: str,
        edited_answer: str,
        reviewer: str = "TA Ritam Bose",
    ) -> StudentQuestionRecord:
        q = self.store.get_student_question(question_id)
        if not q or not q.answer_draft:
            raise ValueError(f"Unknown question_id: {question_id}")
        q.answer_draft.answer = edited_answer.strip()
        q.answer_draft.escalated_to_ta = False
        q.status = "approved"
        self.store.upsert_student_question(q, preserve_human_state=False)
        self.store.record_decision(
            ReviewDecision(
                decision_id=f"DEC-{uuid.uuid4().hex[:8]}",
                item_type="student_question",
                item_id=question_id,
                reviewer=reviewer,
                action="approve",
                payload={"answer": q.answer_draft.answer},
            )
        )
        return q
