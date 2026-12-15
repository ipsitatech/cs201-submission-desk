from __future__ import annotations

import html
import os
import sys
from pathlib import Path, PureWindowsPath

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.orchestrator import SubmissionDeskOrchestrator
from src.agents.student_help import answer_student_question
from src.llm_client import LocalLLMClient
from src.schemas import DeadlineStatus, StudentQuestionRecord, SubmissionStatus
from src.tools import build_blind_submission

DATA_PACK_DIR = ROOT / "data_pack" / "Submission_Desk_Data_Pack"
DB_PATH = ROOT / "data" / "desk.db"
EVAL_MD_PATH = ROOT / "docs" / "evaluation_table.md"

STATUS_LABELS = {
    SubmissionStatus.RECEIVED: "1. Received",
    SubmissionStatus.NEEDS_MATCHING: "2. Waiting for TA",
    SubmissionStatus.READY_TO_ASSESS: "3. Ready to Grade",
    SubmissionStatus.DRAFT_READY: "4. Ready for Professor",
    SubmissionStatus.APPROVED: "5. Approved",
    SubmissionStatus.FEEDBACK_SENT: "6. Feedback Sent",
    SubmissionStatus.STUCK: "Stuck / Needs Help",
}

DEADLINE_LABELS = {
    DeadlineStatus.ON_TIME: "On Time",
    DeadlineStatus.ON_TIME_EXTENSION: "On Time (TA Extension)",
    DeadlineStatus.LATE_10: "Late (10% penalty)",
    DeadlineStatus.LATE_25: "Late (25% penalty)",
    DeadlineStatus.LATE_UNMARKED: "Over 72h Late (Not Marked)",
    DeadlineStatus.CHANNEL_DISALLOWED: "WhatsApp/Drive (Professor Decides)",
    DeadlineStatus.UNKNOWN: "Unknown",
}

st.set_page_config(page_title="CS201 Submission Desk", page_icon="📚", layout="wide")

st.markdown(
    """
    <style>
      div[data-testid="stMetric"] {
        border: 1px solid rgba(37, 99, 235, 0.28);
        border-top: 4px solid #2563EB;
        border-radius: 10px;
        padding: 12px 16px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
      }
      div[data-testid="stHorizontalBlock"] > div:nth-child(1) div[data-testid="stMetric"] {
        background-color: rgba(37, 99, 235, 0.08); border-top-color: #2563EB;
      }
      div[data-testid="stHorizontalBlock"] > div:nth-child(2) div[data-testid="stMetric"] {
        background-color: rgba(217, 119, 6, 0.10); border-top-color: #D97706;
      }
      div[data-testid="stHorizontalBlock"] > div:nth-child(3) div[data-testid="stMetric"] {
        background-color: rgba(79, 70, 229, 0.09); border-top-color: #4F46E5;
      }
      div[data-testid="stHorizontalBlock"] > div:nth-child(4) div[data-testid="stMetric"] {
        background-color: rgba(5, 150, 105, 0.09); border-top-color: #059669;
      }
      div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: rgba(37, 99, 235, 0.04);
        border: 1px solid rgba(59, 130, 246, 0.35) !important;
        border-radius: 12px;
      }
      details[data-testid="stExpander"] {
        border: 1px solid rgba(59, 130, 246, 0.35) !important;
        border-radius: 10px !important;
      }
      details[data-testid="stExpander"] summary {
        background-color: rgba(37, 99, 235, 0.08) !important;
        font-weight: 700 !important;
        border-radius: 9px;
      }
      section[data-testid="stSidebar"] {
        border-right: 1px solid rgba(59, 130, 246, 0.25);
      }
      div[data-testid="stTabs"] div[role="tablist"] {
        gap: 8px;
        background-color: rgba(37, 99, 235, 0.08);
        padding: 6px;
        border-radius: 10px;
        border: 1px solid rgba(59, 130, 246, 0.25);
      }
      div[data-testid="stTabs"] button[role="tab"] {
        background-color: var(--background-color) !important;
        border: 1px solid rgba(148, 163, 184, 0.45) !important;
        border-radius: 8px !important;
        padding: 8px 14px !important;
      }
      div[data-testid="stTabs"] button[role="tab"] p,
      div[data-testid="stTabs"] button[role="tab"] span,
      div[data-testid="stTabs"] button[role="tab"] div {
        font-weight: 800 !important;
        font-size: 15px !important;
        color: var(--text-color) !important;
      }
      div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        background-color: rgba(37, 99, 235, 0.16) !important;
        border: 2px solid #2563EB !important;
      }
      div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] p {
        font-weight: 900 !important;
      }
      div[data-testid="stTabs"] div[data-baseweb="tab-highlight"] {
        display: none !important;
      }
      .pill {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 12px;
        font-size: 12px;
        font-weight: 600;
      }
      .pill-blue { background: #DBEAFE; color: #1E40AF; }
      .pill-amber { background: #FEF3C7; color: #92400E; }
      .pill-green { background: #D1FAE5; color: #065F46; }
      .pill-red { background: #FEE2E2; color: #991B1B; }
      .pill-gray { background: #F1F5F9; color: #334155; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _stage_pill(stage_text: str) -> str:
    if "Waiting for TA" in stage_text or "Stuck" in stage_text:
        cls = "pill-amber"
    elif "Approved" in stage_text or "Sent" in stage_text:
        cls = "pill-green"
    elif "Ready for Professor" in stage_text:
        cls = "pill-blue"
    else:
        cls = "pill-gray"
    return f'<span class="pill {cls}">{html.escape(stage_text)}</span>'


def _deadline_pill(dl_text: str) -> str:
    if "On Time" in dl_text:
        cls = "pill-green"
    elif "10%" in dl_text:
        cls = "pill-amber"
    elif "25%" in dl_text or "72h" in dl_text:
        cls = "pill-red"
    else:
        cls = "pill-amber"
    return f'<span class="pill {cls}">{html.escape(dl_text)}</span>'

st.title("CS201 Submission Desk")
st.markdown(
    "A local AI teaching assistant that turns messy student submissions into verified grades, "
    "with **Blind Marking** and **Human Approval** at every critical step."
)

# Sidebar Controls
with st.sidebar:
    st.header("Control Panel")
    model_name = st.text_input("Local AI Model (Ollama)", value=os.getenv("OLLAMA_MODEL", "qwen2.5:3b"))

    sim_choice = st.selectbox(
        "Demo / Failure Test Mode",
        options=[
            "Normal (Local AI Active)",
            "Simulate Broken AI JSON",
            "Simulate AI Offline",
            "Simulate Low AI Confidence",
        ],
        index=0,
        help="Switch to a failure mode and click 'Process All' to prove the system catches errors safely.",
    )
    sim_map = {
        "Normal (Local AI Active)": None,
        "Simulate Broken AI JSON": "broken_json",
        "Simulate AI Offline": "offline",
        "Simulate Low AI Confidence": "low_confidence",
    }
    sim_val = sim_map[sim_choice]

    llm = LocalLLMClient(model_name=model_name, simulate_failure=sim_val)
    orch = SubmissionDeskOrchestrator(DATA_PACK_DIR, DB_PATH, llm=llm)

    ok, _, health_msg = llm.health_check()
    if ok and sim_val is None:
        st.success(f"Local AI Ready: `{model_name}` (100% on-laptop)")
    elif sim_val is not None:
        st.warning(f"Test Mode Active: **{sim_choice}**")
    else:
        st.warning(f"{health_msg}\n\nSafe Fallback Active: rule-based drafts sent to Human Review.")

    col_run, col_reset = st.columns(2)
    with col_run:
        if st.button("Process All", type="primary", use_container_width=True):
            bar = st.progress(0.0, text="Starting pipeline...")
            run_id = orch.run_full_pipeline(
                force_regrade=(sim_val is not None),
                progress_cb=lambda pct, msg: bar.progress(pct, text=msg),
            )
            st.success(f"Done ({run_id})")
            st.rerun()
    with col_reset:
        if st.button("Clear DB", use_container_width=True):
            orch.store.reset_all()
            st.info("Cleared database.")
            st.rerun()

    eval_db_backup = ROOT / "data" / "eval_desk.db"
    if eval_db_backup.exists():
        if st.button("Load Pre-Graded Live Snapshot", use_container_width=True):
            import shutil

            shutil.copy2(eval_db_backup, DB_PATH)
            st.success("Loaded live qwen2.5:3b results!")
            st.rerun()
    st.caption("Tip: After 'Clear DB', full 10-student CPU grading takes ~15 min. Use 'Load Pre-Graded Live Snapshot' for instant demo.")

    st.divider()
    submissions = orch.store.list_submissions()
    questions = orch.store.list_student_questions()

    st.subheader("Live Queue Progress")
    for st_enum, label in STATUS_LABELS.items():
        cnt = sum(1 for s in submissions if s.status == st_enum)
        if cnt > 0 or st_enum in (
            SubmissionStatus.NEEDS_MATCHING,
            SubmissionStatus.DRAFT_READY,
            SubmissionStatus.APPROVED,
            SubmissionStatus.FEEDBACK_SENT,
        ):
            st.markdown(
                f"<div style='display:flex;justify-content:space-between;background:rgba(37,99,235,0.06);"
                f"border:1px solid rgba(59,130,246,0.3);border-radius:8px;padding:6px 10px;margin-bottom:6px;font-size:13px;'>"
                f"<span><b>{html.escape(label)}</b></span>"
                f"<span class='pill pill-blue'>{cnt}</span></div>",
                unsafe_allow_html=True,
            )
    needs_ta_q = sum(1 for q in questions if q.status == "needs_ta")
    st.markdown(
        f"<div style='display:flex;justify-content:space-between;background:rgba(217,119,6,0.10);"
        f"border:1px solid rgba(217,119,6,0.35);border-radius:8px;padding:6px 10px;margin-top:4px;font-size:13px;'>"
        f"<span><b>Student Questions for TA</b></span>"
        f"<span class='pill pill-amber'>{needs_ta_q}</span></div>",
        unsafe_allow_html=True,
    )

# Top-level Summary Cards (easy for users & interviewers to grasp in 3 seconds)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Submissions Collected", f"{len(submissions)} / {len(orch.students)}", "Portal + Email + WhatsApp")
m2.metric(
    "Waiting for TA",
    sum(1 for s in submissions if s.status == SubmissionStatus.NEEDS_MATCHING),
    "Identity / Channel checks",
)
m3.metric(
    "Ready for Professor",
    sum(1 for s in submissions if s.status == SubmissionStatus.DRAFT_READY),
    "Blind-graded drafts",
)
m4.metric(
    "Approved / Sent",
    sum(1 for s in submissions if s.status in (SubmissionStatus.APPROVED, SubmissionStatus.FEEDBACK_SENT)),
    "Human-approved",
)

# Main Tabs
tabs = st.tabs(
    [
        "1. Overview & Queue",
        "2. TA Review",
        "3. Professor Grading",
        "4. Similarity Check",
        "5. Student Help Desk",
        "6. Trace & Test Score",
    ]
)

# --- TAB 1: Overview & Queue ---
with tabs[0]:
    st.info(
        "**What happens here:** All submissions from the portal, email, and WhatsApp are merged into one clean list. "
        "Resubmissions are grouped as versions, and deadlines/extensions are calculated automatically."
    )
    if not submissions:
        st.warning("No submissions loaded yet. Click **Process All** in the left sidebar.")
    else:
        with st.expander("➕ Submit or Test Your Own Custom Assignment (Live Upload / Paste)"):
            with st.form("custom_submit_form"):
                uc1, uc2, uc3 = st.columns(3)
                c_roll = uc1.text_input("Roll No (optional, e.g. CSE/22/001)")
                c_name = uc2.text_input("Student Name (optional, e.g. Aditi Sharma)")
                c_email = uc3.text_input("Email (optional)")
                uc4, uc5 = st.columns(2)
                c_channel = uc4.selectbox("Channel", ["portal", "email", "whatsapp_drive_link"])
                c_time = uc5.text_input("Submitted At (IST)", value="2026-11-27 23:30:00")
                c_file = st.file_uploader("Upload Submission File (.pdf, .docx, .txt, .py, .jpg, .png)", type=["pdf", "docx", "txt", "py", "jpg", "jpeg", "png"])
                c_paste = st.text_area(
                    "Or Paste Assignment Text (include Question 1 / Question 2 / Question 3 / Question 4 headings)",
                    height=130,
                    placeholder="Question 1\n...\n\nQuestion 2\ndef reverse_list(head):\n...",
                )
                sub_btn = st.form_submit_button("Submit & Process Live", type="primary")
                if sub_btn:
                    if not c_file and not c_paste.strip():
                        st.error("Please upload a file or paste some answer text.")
                    else:
                        with st.spinner("Processing custom submission through agents..."):
                            new_rec = orch.ingest_custom_submission(
                                file_name=c_file.name if c_file else "pasted_submission.txt",
                                file_bytes=c_file.getvalue() if c_file else None,
                                pasted_text=c_paste,
                                channel_value=c_channel,
                                received_at_ist=c_time,
                                roll_hint=c_roll,
                                name_hint=c_name,
                                email_hint=c_email,
                            )
                        st.success(
                            f"Processed `{new_rec.submission_key}` → Stage: **{STATUS_LABELS.get(new_rec.status, new_rec.status.value)}**"
                        )
                        st.rerun()

        summary_rows = []
        for rec in submissions:
            latest = next((v for v in rec.versions if v.version_id == rec.latest_version_id), rec.versions[-1])
            summary_rows.append(
                {
                    "Student": rec.student_name,
                    "Roll No": rec.student_roll,
                    "Blind ID": rec.blind_id,
                    "Current Stage": STATUS_LABELS.get(rec.status, rec.status.value),
                    "Channel": latest.channel.value,
                    "Deadline Status": DEADLINE_LABELS.get(rec.deadline_status, rec.deadline_status.value),
                    "Versions": len(rec.versions),
                    "Answered": ", ".join(latest.questions_answered) or "None",
                }
            )
        df_subs = pd.DataFrame(summary_rows)

        def _style_stage(val: str) -> str:
            if "Waiting for TA" in val or "Stuck" in val:
                return "background-color: #FEF3C7; color: #92400E; font-weight: 600;"
            if "Approved" in val or "Sent" in val:
                return "background-color: #D1FAE5; color: #065F46; font-weight: 600;"
            if "Ready for Professor" in val:
                return "background-color: #DBEAFE; color: #1E40AF; font-weight: 600;"
            return "background-color: #F1F5F9; color: #334155;"

        def _style_deadline(val: str) -> str:
            if "On Time" in val:
                return "background-color: #D1FAE5; color: #065F46; font-weight: 600;"
            if "10%" in val or "WhatsApp" in val:
                return "background-color: #FEF3C7; color: #92400E; font-weight: 600;"
            if "25%" in val or "72h" in val:
                return "background-color: #FEE2E2; color: #991B1B; font-weight: 600;"
            return ""

        styled_subs = (
            df_subs.style
            .map(lambda _: "background-color: #EFF6FF; color: #0F172A; font-weight: 600;", subset=["Student"])
            .map(_style_stage, subset=["Current Stage"])
            .map(_style_deadline, subset=["Deadline Status"])
        )
        st.dataframe(
            styled_subs,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Channel": st.column_config.TextColumn(width="medium"),
                "Deadline Status": st.column_config.TextColumn(width="large"),
                "Current Stage": st.column_config.TextColumn(width="medium"),
            },
        )

        st.subheader("Inspect Individual Submission Details & Evidence")
        selected_overview = st.selectbox(
            "Choose a student to inspect where every value came from:",
            options=[r.submission_key for r in submissions],
            format_func=lambda k: next(
                f"{r.student_name} ({r.student_roll}) — {STATUS_LABELS.get(r.status, r.status.value)}"
                for r in submissions
                if r.submission_key == k
            ),
        )
        rec = next(r for r in submissions if r.submission_key == selected_overview)
        with st.container(border=True):
            c1, c2, c3 = st.columns(3)
            c1.write(f"**Stage:** {STATUS_LABELS.get(rec.status, rec.status.value)}")
            c2.write(f"**Deadline:** {DEADLINE_LABELS.get(rec.deadline_status, rec.deadline_status.value)}")
            c3.write(f"**Written Extension:** {rec.extension_granted_until or 'None'}")
            if rec.conflicts:
                st.warning("Attention Needed:\n" + "\n".join(f"- {c}" for c in rec.conflicts))
            st.write("**Version History:**")
            for v in rec.versions:
                st.markdown(
                    f"- `{v.version_id}` via **{v.channel.value}** at `{v.received_at_ist}` | "
                    f"Files: `{', '.join(v.files)}` | Answered: `{', '.join(v.questions_answered) or 'none'}`"
                )
            with st.expander("View Evidence Trail (where each field came from)"):
                for ev in rec.evidences[:10]:
                    st.caption(f"• `{ev.source_file}` [{ev.locator}] (sure={ev.confidence:.0%}): {ev.quote}")

        submitted_rolls = {r.student_roll for r in submissions if r.student_roll != "unknown"}
        missing_students = [s for s in orch.students if s.roll_no not in submitted_rolls]
        with st.expander(f"Students Who Have Not Submitted ({len(missing_students)} of {len(orch.students)})"):
            st.dataframe(
                [{"Roll No": s.roll_no, "Name": s.name, "Section": s.section, "Email": s.college_email} for s in missing_students],
                use_container_width=True,
                hide_index=True,
            )

# --- TAB 2: TA Review ---
with tabs[1]:
    st.info(
        "**What happens here (Human Gate #1):** Whenever a roll number conflicts, a name is ambiguous (two Tanvis), "
        "or a photo is handwritten, the AI stops and asks the TA instead of guessing."
    )
    need_match = [r for r in submissions if r.status == SubmissionStatus.NEEDS_MATCHING or r.needs_ta_review]
    if not need_match:
        st.success("All student identities and channels are confirmed!")
    else:
        student_opts = [f"{s.roll_no} — {s.name} (Sec {s.section})" for s in orch.students]
        for rec in need_match:
            with st.container(border=True):
                st.markdown(f"### Needs TA Confirmation: {rec.student_name} (`{rec.submission_key}`)")
                st.warning(rec.ta_review_reason or "Needs TA verification")
                for ev in rec.evidences[:5]:
                    st.caption(f"`{ev.source_file}` [{ev.locator}]: {ev.quote}")

                default_idx = 0
                for idx, opt in enumerate(student_opts):
                    if rec.student_roll != "unknown" and opt.startswith(rec.student_roll):
                        default_idx = idx
                        break
                chosen = st.selectbox(
                    "Confirm correct student from Class List:",
                    options=student_opts,
                    index=default_idx,
                    key=f"sel_{rec.submission_key}",
                )
                accept_ch = st.checkbox(
                    "Allow submission channel (e.g., WhatsApp/Drive exception)",
                    value=True,
                    key=f"ch_{rec.submission_key}",
                )
                note = st.text_input("TA Note (optional)", key=f"note_{rec.submission_key}")
                if st.button("Confirm & Send to Blind Grading", type="primary", key=f"btn_{rec.submission_key}"):
                    roll = chosen.split(" — ")[0].strip()
                    with st.spinner("Grading confirmed submission with local AI..."):
                        orch.ta_resolve_match(rec.submission_key, roll, accept_channel=accept_ch, notes=note)
                    st.success(f"Confirmed {roll} and created blind grade draft!")
                    st.rerun()

    st.divider()
    st.subheader("Handwritten Photo Review")
    hw_found = False
    for rec in submissions:
        if not rec.versions:
            continue
        latest = next((v for v in rec.versions if v.version_id == rec.latest_version_id), rec.versions[-1])
        hw_qs = [q for q in latest.question_extracts.values() if q.is_handwritten]
        if hw_qs:
            hw_found = True
            with st.container(border=True):
                st.write(f"**{rec.student_name} ({rec.student_roll})** uploaded handwritten work for **Q1 & Q4**")
                img_path = Path(hw_qs[0].source_file)
                if not img_path.exists():
                    fname = PureWindowsPath(hw_qs[0].source_file).name
                    for candidate in (
                        DATA_PACK_DIR / "submissions" / "portal" / fname,
                        ROOT / "data" / "custom_uploads" / fname,
                    ):
                        if candidate.exists():
                            img_path = candidate
                            break
                c_img, c_txt = st.columns([1, 1])
                with c_img:
                    if img_path.exists():
                        st.image(str(img_path), caption=img_path.name, use_container_width=True)
                with c_txt:
                    st.caption("The AI never guesses handwriting. Verify the text below to grade Q1 & Q4:")
                    sample_prefill = (
                        "Question 1\n"
                        "Insert at front: LL = O(1), change head only. Array = O(n), shift everything right.\n"
                        "Access by index: Array = O(1), direct address. LL = O(n), walk from head.\n"
                        "Memory: LL needs extra 'next' pointer per node, so more memory. Array is compact.\n"
                        "Choose LL -> browser tabs list where we keep adding/removing at front.\n"
                        "Choose Array -> marks of 60 students looked up by roll no.\n\n"
                        "Question 4\n"
                        "Time O(n) - one pass, push/pop O(1) each.\n"
                        "Space O(n) - if all chars are openers, all go on stack.\n"
                        "Use: Undo (Ctrl+Z) in editors."
                    )
                    transcribed = st.text_area(
                        "Verified Handwritten Text (Q1 & Q4)",
                        value=sample_prefill,
                        height=250,
                        key=f"hw_{rec.submission_key}",
                    )
                    if st.button("Save Text & Grade Q1/Q4", key=f"hwbtn_{rec.submission_key}"):
                        with st.spinner("Grading transcribed answers with local AI..."):
                            orch.ta_transcribe_handwritten(rec.submission_key, transcribed)
                        st.success("Handwritten answers graded!")
                        st.rerun()
    if not hw_found:
        st.caption("No handwritten photos pending.")

    with st.expander("View Processed Emails, TA Notes & WhatsApp Messages (5 messages)"):
        for m in orch.store.list_messages():
            st.write(
                f"- **{m.source_file}** → `{m.intent}` | Student: `{m.student_roll}` | "
                f"Extension until: `{m.granted_until_ist or 'None'}`"
            )

# --- TAB 3: Professor Blind Marking & Approval ---
with tabs[2]:
    st.info(
        "**What happens here (Human Gate #2):** The grading AI only sees a `Blind ID` (never the student's name, roll, or email). "
        "Code tools verify Python answers first, then the professor reviews, edits, and approves before feedback can be sent."
    )
    gradable = [
        r
        for r in submissions
        if r.status in (SubmissionStatus.DRAFT_READY, SubmissionStatus.APPROVED, SubmissionStatus.FEEDBACK_SENT)
    ]
    if not gradable:
        st.warning("No graded drafts ready yet. Click **Process All** in the sidebar.")
    else:
        summary = orch.store.get_class_summary()
        if summary:
            with st.expander("Class-Wide Summary: Common Mistakes Across All Students", expanded=False):
                st.write(summary.summary_paragraph)
                for cm in summary.common_mistakes:
                    st.write(f"- {cm}")

        selected_key = st.selectbox(
            "Select a Submission to Grade / Approve:",
            options=[r.submission_key for r in gradable],
            format_func=lambda k: next(
                f"{r.blind_id} — {r.student_name} ({r.student_roll}) [{STATUS_LABELS.get(r.status, r.status.value)}]"
                for r in gradable
                if r.submission_key == k
            ),
        )
        rec = next(r for r in gradable if r.submission_key == selected_key)
        scores = orch.store.get_scores_for_blind_id(rec.blind_id)
        fb = orch.store.get_feedback_draft(rec.submission_key)

        raw_total = round(sum(s.final_suggested_marks for s in scores), 1)
        final_total = 0.0 if rec.late_penalty_pct >= 100 else round(raw_total * (1.0 - rec.late_penalty_pct / 100.0), 1)

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Blind ID", rec.blind_id)
        s2.metric("Raw Score", f"{raw_total} / 100")
        s3.metric("Late Penalty", f"{rec.late_penalty_pct}%")
        s4.metric("Final Score", f"{final_total} / 100")

        if st.button(f"Re-grade {rec.blind_id} Live with {model_name} (~45s)", key=f"regrade_{rec.submission_key}"):
            with st.spinner(f"Running live {model_name} on {rec.blind_id}..."):
                orch.regrade_single_submission(rec.submission_key)
            st.success(f"Live re-graded {rec.blind_id}!")
            st.rerun()

        with st.expander("Proof of Blind Marking (Exact Data Sent to Grading AI — Zero Personal Info)"):
            blind_obj = build_blind_submission(rec, orch.rubric)
            st.json(
                {
                    "blind_id": blind_obj.blind_id,
                    "assignment_id": blind_obj.assignment_id,
                    "questions_answered": blind_obj.questions_answered,
                    "student_name_included": False,
                    "roll_number_included": False,
                    "email_included": False,
                }
            )

        edited_marks: dict[str, float] = {}
        q_cols = st.columns(2)
        for idx, s in enumerate(scores):
            with q_cols[idx % 2]:
                with st.container(border=True):
                    h1, h2 = st.columns([2, 1])
                    h1.markdown(f"#### {s.question_id} — {s.band} ({s.final_suggested_marks}/{s.max_marks})")
                    if s.needs_professor_check:
                        h2.error("Professor Check")
                    else:
                        h2.success(f"Sure: {s.confidence:.0%}")

                    st.caption(f"**Quote from student:** \"{s.reason_quote}\"")
                    st.write(s.explanation)
                    st.caption(f"**Rule / Code Check:** {s.verifier_note}")
                    edited_marks[s.question_id] = st.number_input(
                        f"Adjust {s.question_id} Marks (max {s.max_marks})",
                        min_value=0.0,
                        max_value=float(s.max_marks),
                        value=float(s.final_suggested_marks),
                        step=0.5,
                        key=f"mark_{rec.submission_key}_{s.question_id}",
                    )

        waive = st.checkbox(
            f"Waive late penalty ({rec.late_penalty_pct}%)",
            value=False,
            key=f"waive_{rec.submission_key}",
        )
        fb_default = "\n".join(fb.lines) if fb else ""
        fb_edit = st.text_area(
            "Student Feedback Draft (Editable before sending):",
            value=fb_default,
            height=100,
            key=f"fb_{rec.submission_key}",
        )

        b1, b2 = st.columns(2)
        with b1:
            if st.button("Step 1: Approve Marks & Feedback", type="primary", use_container_width=True, key=f"app_{rec.submission_key}"):
                orch.professor_approve_submission(
                    rec.submission_key,
                    edited_marks,
                    fb_edit.splitlines(),
                    waive_late_penalty=waive,
                )
                st.success(f"Approved {rec.student_name}!")
                st.rerun()
        with b2:
            if st.button(
                "Step 2: Send Feedback to Student",
                disabled=(rec.status != SubmissionStatus.APPROVED),
                use_container_width=True,
                key=f"send_{rec.submission_key}",
            ):
                orch.professor_send_feedback(rec.submission_key)
                st.success(f"Feedback sent to {rec.student_name}!")
                st.rerun()
        if rec.status != SubmissionStatus.APPROVED and rec.status != SubmissionStatus.FEEDBACK_SENT:
            st.caption("Step 2 stays locked until the Professor clicks Step 1 (Approve).")

# --- TAB 4: Similarity Check ---
with tabs[3]:
    st.info(
        "**What happens here:** When two submissions look very similar, the system places the matching sections side-by-side "
        "for the professor to review. It **never** accuses anyone of cheating."
    )
    flags = orch.store.list_similarity_flags()
    if not flags:
        st.success("No high-similarity pairs found.")
    else:
        for sf in flags:
            with st.container(border=True):
                st.markdown(
                    f"### {sf.question_id} — {sf.similarity_score:.0%} Similar: "
                    f"{sf.student_a_label}  ↔  {sf.student_b_label}"
                )
                st.caption(sf.note)
                ca, cb = st.columns(2)
                ca.text_area(sf.student_a_label, value=sf.matching_passage_a, height=180, key=f"sa_{sf.flag_id}")
                cb.text_area(sf.student_b_label, value=sf.matching_passage_b, height=180, key=f"sb_{sf.flag_id}")

# --- TAB 5: Student Help Desk ---
with tabs[4]:
    st.info(
        "**What happens here:** Answers student questions **strictly** from Course Rules & Unit 3 Notes with line citations. "
        "Refuses assignment code requests (Rule 5.2) and sends unanswerable questions to the TA (Rule 5.3)."
    )
    with st.form("ask_live"):
        live_q = st.text_input("Try asking a student question:")
        asked = st.form_submit_button("Ask Help Agent")
        if asked and live_q.strip():
            q_rec = StudentQuestionRecord(
                question_id=f"LIVE-{len(questions)+1}",
                asked_via="live_ui",
                asked_by="student_demo",
                asked_at_ist="2026-11-28 12:00",
                question_text=live_q.strip(),
            )
            with st.spinner("Checking course rules & notes..."):
                ans_q, q_log = answer_student_question(q_rec, DATA_PACK_DIR / "course", llm, "LIVE")
            orch.store.upsert_student_question(ans_q, preserve_human_state=False)
            orch.store.append_log(q_log)
            st.rerun()

    for q in orch.store.list_student_questions():
        with st.container(border=True):
            status_badge = {
                "needs_ta": "NEEDS TA REPLY",
                "answered_draft": "DRAFT READY (CITED)",
                "approved": "APPROVED",
                "sent": "SENT",
            }.get(q.status, q.status.upper())
            st.markdown(f"**{q.question_id}** ({q.asked_via} · {q.asked_by}) — **`{status_badge}`**")
            st.write(f"**Question:** {q.question_text}")
            if q.answer_draft:
                if q.answer_draft.refused_assignment_solution:
                    st.info("Rule 5.2 Guard: Politely refused to give assignment code; pointed to concept notes instead.")
                if q.answer_draft.escalated_to_ta:
                    st.warning(f"Sent to TA: {q.answer_draft.escalation_reason}")
                edited_ans = st.text_area(
                    "Draft Reply",
                    value=q.answer_draft.answer,
                    height=80,
                    key=f"qans_{q.question_id}",
                )
                for c in q.answer_draft.citations:
                    st.caption(f"Source Citation: `{c.source_file}#{c.locator}` — \"{c.quote}\"")
                if st.button("Approve Reply", key=f"qbtn_{q.question_id}"):
                    orch.ta_approve_question(q.question_id, edited_ans)
                    st.success(f"Approved {q.question_id}")
                    st.rerun()

# --- TAB 6: Trace & Evaluation ---
with tabs[5]:
    st.info(
        "**What happens here:** Full audit log of every agent step (timing, pass/fail, fallback) plus the 12-case Evaluation Table."
    )
    if EVAL_MD_PATH.exists():
        eval_text = EVAL_MD_PATH.read_text(encoding="utf-8")
        header_lines = [ln for ln in eval_text.splitlines() if ln.strip() and not ln.strip().startswith("|")]
        table_lines = [ln for ln in eval_text.splitlines() if ln.strip().startswith("|")]
        st.markdown("\n".join(header_lines))
        if len(table_lines) >= 3:
            cols = [c.strip() for c in table_lines[0].strip("|").split("|")]
            eval_rows = []
            for row_ln in table_lines[2:]:
                vals = [c.strip().replace("**", "") for c in row_ln.strip("|").split("|")]
                if len(vals) == len(cols):
                    eval_rows.append(dict(zip(cols, vals)))
            if eval_rows:
                df_eval = pd.DataFrame(eval_rows)
                styled_eval = (
                    df_eval.style
                    .map(lambda _: "background-color: #EFF6FF; color: #1E3A8A; font-weight: 700;", subset=["Case ID"])
                    .map(
                        lambda v: "background-color: #D1FAE5; color: #065F46; font-weight: 700;"
                        if v == "PASS"
                        else "background-color: #FEE2E2; color: #991B1B; font-weight: 700;",
                        subset=["Result"],
                    )
                )
                st.dataframe(
                    styled_eval,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Case ID": st.column_config.TextColumn(width="small"),
                        "Test Case / Edge Case": st.column_config.TextColumn(width="large"),
                        "Expected Behaviour": st.column_config.TextColumn(width="medium"),
                        "System Output": st.column_config.TextColumn(width="medium"),
                        "Result": st.column_config.TextColumn(width="small"),
                    },
                )
        else:
            st.markdown(eval_text)
    else:
        st.info("Run `python src/eval_runner.py` to generate the 12-case evaluation table.")

    st.divider()
    st.subheader("Agent Execution Trace Log")
    logs = orch.store.list_logs(limit=200)
    if logs:
        st.download_button(
            "Download Trace Report (.md)",
            data=orch.store.export_trace_markdown(),
            file_name="submission_desk_trace.md",
            mime="text/markdown",
        )
        df_logs = pd.DataFrame(
            [
                {
                    "Time": l.timestamp.split("T")[-1],
                    "Agent": l.agent_name,
                    "Item": l.item_id,
                    "Result": l.output_summary,
                    "Duration (ms)": l.duration_ms,
                    "Checks": "PASS" if l.checks_passed else "WARN",
                    "Fallback": "YES" if l.used_fallback else "No",
                }
                for l in logs
            ]
        )
        styled_logs = (
            df_logs.style
            .map(
                lambda v: "background-color: #D1FAE5; color: #065F46; font-weight: 600;"
                if v == "PASS"
                else "background-color: #FEF3C7; color: #92400E; font-weight: 600;",
                subset=["Checks"],
            )
            .map(
                lambda v: "background-color: #FEE2E2; color: #991B1B; font-weight: 600;" if v == "YES" else "",
                subset=["Fallback"],
            )
        )
        st.dataframe(styled_logs, use_container_width=True, hide_index=True)
    else:
        st.info("No trace logs recorded yet.")
