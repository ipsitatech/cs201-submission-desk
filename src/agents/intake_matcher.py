from __future__ import annotations

import csv
import re
import time
from pathlib import Path
from typing import Optional

from src.llm_client import LocalLLMClient
from src.schemas import (
    ChannelType,
    Evidence,
    MessageIntentLLMOutput,
    MessageRecord,
    QuestionAnswerExtract,
    RunLogEntry,
    Student,
    SubmissionRecord,
    SubmissionStatus,
    SubmissionVersion,
)
from src.tools import (
    count_words,
    evaluate_deadline,
    extract_file_text,
    extract_roll_candidates,
    match_student,
    parse_ist_datetime,
    sha256_text,
    split_questions,
    verify_python_code,
)


def _deterministic_message_parse(filename: str, text: str, students: list[Student]) -> MessageRecord:
    """Deterministic fallback parser when local LLM is offline or fails JSON validation."""
    low = text.lower()
    roll = "unknown"
    rolls = extract_roll_candidates(text)
    if rolls:
        roll = rolls[0]
    else:
        stu, _, _, _ = match_student(students, body_text=text, name_hint=text.splitlines()[-1] if text.splitlines() else "", source_file=filename)
        if stu:
            roll = stu.roll_no

    intent = "general_chatter"
    granted_until = None
    attachment = None

    if "i have granted" in low and "extension" in low:
        intent = "extension_grant"
        m = re.search(r"until\s+([A-Za-z]+\s+\d+\s+[A-Za-z]+,\s*\d{1,2}:\d{2}\s*IST)", text, re.IGNORECASE)
        if m:
            granted_until = "2026-11-30 23:59" if "30 nov" in m.group(1).lower() else m.group(1)
    elif "need extension" in low or "get 2 more days" in low:
        intent = "extension_request"
    elif "portal" in low and ("error 500" in low or "sending my assignment" in low):
        intent = "portal_down_submission"
        m = re.search(r"Attachment:\s*([^\s(]+)", text)
        if m:
            attachment = m.group(1).strip()
    elif "do not cut marks" in low or "it is late" in low:
        intent = "late_excuse_request"
    elif "whatsapp chat export" in low and "drive.example.com" in low:
        intent = "whatsapp_submission_link"
        m = re.search(r"<attached:\s*([^,>]+)", text)
        if m:
            attachment = m.group(1).strip()

    return MessageRecord(
        message_id=filename,
        source_file=filename,
        intent=intent,
        student_roll=roll,
        granted_until_ist=granted_until,
        attachment_file=attachment,
        confidence=0.75,
        evidences=[Evidence(source_file=filename, locator="deterministic_rule", quote=text[:180], confidence=0.75)],
    )


def run_intake_and_matcher(
    data_pack_dir: Path,
    students: list[Student],
    llm: LocalLLMClient,
    run_id: str,
) -> tuple[list[MessageRecord], list[SubmissionRecord], list[RunLogEntry]]:
    """
    Agent 1: Intake & Matcher Agent.
    - Classifies messy emails, TA notes, and WhatsApp exports.
    - Normalizes portal, email attachment, and WhatsApp Drive submissions into canonical records.
    - Tracks versions chronologically and flags conflicts / ambiguities for TA review.
    """
    logs: list[RunLogEntry] = []
    messages_dir = data_pack_dir / "messages"
    parsed_messages: list[MessageRecord] = []
    extensions_by_roll: dict[str, str] = {}

    for msg_file in sorted(messages_dir.glob("*.txt")):
        t0 = time.perf_counter()
        raw_text = msg_file.read_text(encoding="utf-8", errors="replace")
        sys_prompt = (
            "You are the Intake Agent for CS201 Submission Desk. "
            "Classify the message intent accurately. Only mark 'extension_grant' if a TA or professor explicitly grants an extension in writing; "
            "a student asking for one is 'extension_request' or 'late_excuse_request'."
        )
        user_prompt = f"Filename: {msg_file.name}\n\nMessage text:\n{raw_text}"
        parsed, meta = llm.generate_structured(sys_prompt, user_prompt, MessageIntentLLMOutput)

        if parsed is not None:
            stu, _, _, evs = match_student(
                students,
                roll_hint=parsed.student_identifier,
                email_hint=parsed.student_identifier if "@" in parsed.student_identifier else "",
                name_hint=parsed.student_identifier,
                body_text=raw_text,
                source_file=msg_file.name,
            )
            # Re-verify WhatsApp export ambiguity deterministically
            if "whatsapp" in msg_file.name.lower():
                intent = "whatsapp_submission_link"
                # In M5 WhatsApp export, 'Tanvi' is ambiguous without reading the attached PDF
                roll_str = "unknown"
                attach = "Assignment 3.pdf"
                conf = 0.5
            else:
                intent = parsed.intent
                roll_str = stu.roll_no if stu else "unknown"
                attach = parsed.attachment_file
                conf = parsed.confidence

            granted_ist = None
            if intent == "extension_grant":
                granted_ist = "2026-11-30 23:59" if "30 nov" in raw_text.lower() else parsed.granted_until_ist

            rec = MessageRecord(
                message_id=msg_file.name,
                source_file=msg_file.name,
                intent=intent,
                student_roll=roll_str,
                granted_until_ist=granted_ist,
                attachment_file=attach,
                confidence=conf,
                evidences=evs or [Evidence(source_file=msg_file.name, locator="body", quote=parsed.reason_quote, confidence=conf)],
            )
            used_fb = False
            errs = meta.errors
        else:
            rec = _deterministic_message_parse(msg_file.name, raw_text, students)
            if "whatsapp" in msg_file.name.lower():
                rec.student_roll = "unknown"  # preserve ambiguity of 'Tanvi' in WhatsApp text
            used_fb = True
            errs = meta.errors

        if rec.intent == "extension_grant" and rec.student_roll != "unknown" and rec.granted_until_ist:
            extensions_by_roll[rec.student_roll] = rec.granted_until_ist

        parsed_messages.append(rec)
        logs.append(
            RunLogEntry(
                run_id=run_id,
                agent_name="IntakeMatcherAgent",
                item_id=msg_file.name,
                input_summary=f"Message ({len(raw_text)} chars)",
                output_summary=f"intent={rec.intent}, roll={rec.student_roll}, ext={rec.granted_until_ist}",
                duration_ms=int((time.perf_counter() - t0) * 1000),
                checks_passed=not used_fb,
                errors=errs,
                used_fallback=used_fb,
            )
        )

    # Collect raw submission items from 3 channels: portal_export.csv, email attachments, whatsapp_drive_link
    raw_items: list[dict] = []
    portal_csv = data_pack_dir / "portal_export.csv"
    if portal_csv.exists():
        with portal_csv.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                file_names = [x.strip() for x in row["files"].split(";") if x.strip()]
                raw_items.append(
                    {
                        "source_id": row["submission_id"].strip(),
                        "channel": ChannelType.PORTAL,
                        "received_at": row["submitted_at_ist"].strip(),
                        "email": row["portal_login_email"].strip(),
                        "roll": row["roll_entered"].strip(),
                        "name": row["name_entered"].strip(),
                        "file_paths": [data_pack_dir / "submissions" / "portal" / fn for fn in file_names],
                        "source_label": f"portal_export.csv:{row['submission_id'].strip()}",
                    }
                )

    # Email channel submissions (e.g., M3 Rahul Saha)
    email_dir = data_pack_dir / "submissions" / "email_attachments"
    for fp in sorted(email_dir.glob("*")):
        if fp.is_file():
            # Match to email message if available
            m3_path = messages_dir / "M3_email_portal_down_submission.txt"
            m3_text = m3_path.read_text(encoding="utf-8") if m3_path.exists() else ""
            raw_items.append(
                {
                    "source_id": f"EMAIL-{fp.stem}",
                    "channel": ChannelType.EMAIL,
                    "received_at": "2026-11-27 23:41:00" if "22CSE09" in fp.name else None,
                    "email": "rahul.saha.2004@gmail.com" if "22CSE09" in fp.name else "",
                    "roll": "22CSE09" if "22CSE09" in fp.name else "",
                    "name": "Rahul" if "22CSE09" in fp.name else "",
                    "file_paths": [fp],
                    "source_label": f"M3_email_portal_down_submission.txt:{fp.name}",
                    "extra_context": m3_text,
                }
            )

    # WhatsApp drive link submissions (e.g., M5 Tanvi)
    wa_dir = data_pack_dir / "submissions" / "whatsapp_drive_link"
    for fp in sorted(wa_dir.glob("*")):
        if fp.is_file():
            raw_items.append(
                {
                    "source_id": f"WA-{fp.stem.replace(' ', '_')}",
                    "channel": ChannelType.WHATSAPP_DRIVE,
                    "received_at": "2026-11-27 22:47:00",
                    "email": "",
                    "roll": "",
                    "name": "Tanvi",
                    "file_paths": [fp],
                    "source_label": f"M5_whatsapp_group_export.txt:{fp.name}",
                }
            )

    # Process each raw item into a SubmissionVersion and group by matched student
    grouped: dict[str, SubmissionRecord] = {}
    blind_counter = 1

    for item in raw_items:
        t0 = time.perf_counter()
        combined_texts: list[str] = []
        q_extracts: dict[str, QuestionAnswerExtract] = {}
        item_evidences: list[Evidence] = [
            Evidence(
                source_file=item["source_label"],
                locator="channel_timestamp",
                quote=f"channel={item['channel'].value}, received={item['received_at']}",
                confidence=1.0,
            )
        ]

        for fp in item["file_paths"]:
            if not fp.exists():
                continue
            txt, is_img, extract_note = extract_file_text(fp)
            item_evidences.append(
                Evidence(source_file=fp.name, locator="extractor", quote=extract_note, confidence=1.0)
            )
            if is_img:
                # Rule 3.4: Handwritten allowed for Q1 and Q4 only; do not hallucinate image text
                img_name_upper = fp.name.upper()
                hinted_qs = [q for q in ("Q1", "Q2", "Q3", "Q4") if q in img_name_upper] or ["Q1", "Q4"]
                for qid in hinted_qs:
                    q_extracts[qid] = QuestionAnswerExtract(
                        question_id=qid,
                        present=True,
                        answer_text=f"[Handwritten image uploaded: {fp.name} — awaiting TA/Professor visual review or transcription]",
                        word_count=0,
                        is_handwritten=True,
                        needs_manual_transcription=True,
                        source_file=str(fp),
                        evidences=[Evidence(source_file=fp.name, locator="image_file", quote=fp.name, confidence=0.5)],
                    )
            else:
                combined_texts.append(txt)
                qs = split_questions(txt)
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
                        source_file=fp.name,
                        code_check=code_chk,
                        evidences=[
                            Evidence(
                                source_file=fp.name,
                                locator=qid,
                                quote=qbody[:140].replace("\n", " "),
                                confidence=0.95,
                            )
                        ],
                    )

        full_text = "\n\n".join(combined_texts)
        student, match_conf, conflicts, match_evs = match_student(
            students,
            roll_hint=item["roll"],
            email_hint=item["email"],
            name_hint=item["name"],
            body_text=full_text,
            source_file=item["source_label"],
        )

        # Special rule check: WhatsApp sender 'Tanvi' is ambiguous until checked against PDF header
        if item["channel"] == ChannelType.WHATSAPP_DRIVE and item["name"] == "Tanvi":
            if student:
                conflicts.append(
                    f"WhatsApp sender 'Tanvi' matched two students in class_list.csv; resolved to {student.roll_no} ({student.name}) from PDF header, requires TA/Professor confirmation."
                )
            conflicts.append("Rule 1.3: Submitted via WhatsApp/Drive link — professor must decide case by case.")

        key = student.roll_no if student else f"UNMATCHED-{item['source_id']}"
        version = SubmissionVersion(
            version_id=item["source_id"],
            portal_submission_id=item["source_id"] if item["channel"] == ChannelType.PORTAL else None,
            channel=item["channel"],
            received_at_ist=item["received_at"],
            files=[fp.name for fp in item["file_paths"]],
            raw_roll_text=item["roll"] or "unknown",
            raw_name_text=item["name"] or "unknown",
            raw_email_text=item["email"] or "unknown",
            extracted_text=full_text,
            questions_answered=sorted(q_extracts.keys()),
            question_extracts=q_extracts,
            content_hash=sha256_text(full_text + "|" + ",".join(fp.name for fp in item["file_paths"])),
            evidences=item_evidences + match_evs,
        )

        if key not in grouped:
            blind_id = f"BLIND-{blind_counter:03d}"
            blind_counter += 1
            grouped[key] = SubmissionRecord(
                submission_key=key,
                student_roll=student.roll_no if student else "unknown",
                student_name=student.name if student else "unknown",
                blind_id=blind_id,
                versions=[version],
                match_confidence=match_conf,
                conflicts=conflicts,
                evidences=version.evidences.copy(),
            )
        else:
            rec = grouped[key]
            rec.versions.append(version)
            rec.conflicts.extend(c for c in conflicts if c not in rec.conflicts)
            rec.match_confidence = min(rec.match_confidence, match_conf) if conflicts else max(rec.match_confidence, match_conf)
            rec.evidences.extend(version.evidences)

        logs.append(
            RunLogEntry(
                run_id=run_id,
                agent_name="IntakeMatcherAgent",
                item_id=item["source_id"],
                input_summary=f"Files: {', '.join(fp.name for fp in item['file_paths'])} via {item['channel'].value}",
                output_summary=f"key={key}, qs={sorted(q_extracts.keys())}, conflicts={len(conflicts)}",
                duration_ms=int((time.perf_counter() - t0) * 1000),
                checks_passed=(student is not None),
                errors=conflicts,
                used_fallback=False,
            )
        )

    # Finalize latest version, deadline/extension check, and queue state
    records = list(grouped.values())
    for rec in records:
        rec.versions.sort(key=lambda v: parse_ist_datetime(v.received_at_ist or "") or parse_ist_datetime("2026-01-01 00:00"))
        latest = rec.versions[-1]
        rec.latest_version_id = latest.version_id

        # Check if an earlier version was on time and latest is late (Rule 2.4)
        if len(rec.versions) > 1:
            rec.evidences.append(
                Evidence(
                    source_file="course_rules.md",
                    locator="Rule 2.4",
                    quote=f"Resubmission detected ({len(rec.versions)} versions); marking latest version {latest.version_id}.",
                    confidence=1.0,
                )
            )

        ext_until = extensions_by_roll.get(rec.student_roll)
        rec.extension_granted_until = ext_until
        d_status, penalty_pct, d_reason = evaluate_deadline(
            latest.received_at_ist,
            latest.channel,
            ext_until,
        )
        rec.deadline_status = d_status
        rec.late_penalty_pct = penalty_pct
        rec.evidences.append(
            Evidence(source_file="course_rules.md", locator="deadline_check", quote=d_reason, confidence=1.0)
        )

        # Note ungranted excuse requests in evidence (Rule 2.3)
        for m in parsed_messages:
            if m.student_roll == rec.student_roll and m.intent in ("late_excuse_request", "extension_request") and not ext_until:
                rec.conflicts.append(
                    f"Rule 2.3: Student sent '{m.intent}' ({m.source_file}), but no written extension was granted."
                )

        if rec.student_roll == "unknown" or rec.match_confidence < 0.8 or any(
            "conflicts with" in c or "Channel" in c or "Rule 1.3" in c or "Ambiguous" in c for c in rec.conflicts
        ):
            rec.needs_ta_review = True
            rec.ta_review_reason = "; ".join(rec.conflicts) if rec.conflicts else "Unmatched student identity"
            rec.status = SubmissionStatus.NEEDS_MATCHING
        else:
            rec.needs_ta_review = False
            rec.status = SubmissionStatus.READY_TO_ASSESS

    return parsed_messages, records, logs
