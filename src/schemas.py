from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class SubmissionStatus(str, Enum):
    RECEIVED = "received"
    NEEDS_MATCHING = "needs_matching"
    READY_TO_ASSESS = "ready_to_assess"
    DRAFT_READY = "draft_ready"
    APPROVED = "approved"
    FEEDBACK_SENT = "feedback_sent"
    STUCK = "stuck"


class ChannelType(str, Enum):
    PORTAL = "portal"
    EMAIL = "email"
    WHATSAPP_DRIVE = "whatsapp_drive_link"
    UNKNOWN = "unknown"


class DeadlineStatus(str, Enum):
    ON_TIME = "on_time"
    ON_TIME_EXTENSION = "on_time_with_extension"
    LATE_10 = "late_10_pct"
    LATE_25 = "late_25_pct"
    LATE_UNMARKED = "late_over_72h_unmarked"
    CHANNEL_DISALLOWED = "channel_disallowed_professor_review"
    UNKNOWN = "unknown"


class Evidence(BaseModel):
    """Provenance pointer back to the exact source file, line/field, and quote."""
    source_file: str
    locator: str = "unknown"
    quote: str = ""
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class Course(BaseModel):
    course_id: str = "CS201"
    title: str = "CS201 Data Structures"
    semester: str = "Autumn 2026"
    professor: str = "Prof. S. Mitra"
    ta: str = "Ritam Bose"


class RubricCriterion(BaseModel):
    question_id: str  # Q1, Q2, Q3, Q4
    max_marks: int
    band: str
    marks_min: int
    marks_max: int
    descriptor: str


class Assignment(BaseModel):
    assignment_id: str = "A3"
    course_id: str = "CS201"
    title: str = "Assignment 3: Linked Lists and Stacks"
    deadline_ist: str = "2026-11-27T23:59:00+05:30"
    total_marks: int = 100
    questions: list[str] = Field(default_factory=lambda: ["Q1", "Q2", "Q3", "Q4"])
    rubric: list[RubricCriterion] = Field(default_factory=list)


class IdAlias(BaseModel):
    alias_value: str
    alias_type: Literal["roll_variant", "email", "name_variant"]
    source: str


class Student(BaseModel):
    roll_no: str
    name: str
    college_email: str
    section: str
    aliases: list[IdAlias] = Field(default_factory=list)


class CodeVerificationResult(BaseModel):
    """Deterministic AST + sandbox execution check for Q2/Q3 Python code."""
    question_id: str
    parsed_ok: bool = False
    ran_ok: bool = False
    timed_out: bool = False
    uses_stack_structure: Optional[bool] = None
    uses_counter_only: Optional[bool] = None
    creates_new_nodes_in_reverse: Optional[bool] = None
    tests_passed: int = 0
    tests_total: int = 0
    details: str = ""


class QuestionAnswerExtract(BaseModel):
    question_id: str
    present: bool = False
    answer_text: str = ""
    word_count: int = 0
    is_handwritten: bool = False
    needs_manual_transcription: bool = False
    source_file: str = "unknown"
    code_check: Optional[CodeVerificationResult] = None
    evidences: list[Evidence] = Field(default_factory=list)


class SubmissionVersion(BaseModel):
    version_id: str
    portal_submission_id: Optional[str] = None
    channel: ChannelType
    received_at_ist: Optional[str] = None
    files: list[str] = Field(default_factory=list)
    raw_roll_text: str = "unknown"
    raw_name_text: str = "unknown"
    raw_email_text: str = "unknown"
    extracted_text: str = ""
    questions_answered: list[str] = Field(default_factory=list)
    question_extracts: dict[str, QuestionAnswerExtract] = Field(default_factory=dict)
    content_hash: str = ""
    evidences: list[Evidence] = Field(default_factory=list)


class SubmissionRecord(BaseModel):
    """Canonical submission record per student/unmatched item with version history."""
    submission_key: str
    assignment_id: str = "A3"
    student_roll: str = "unknown"
    student_name: str = "unknown"
    blind_id: str
    status: SubmissionStatus = SubmissionStatus.RECEIVED
    deadline_status: DeadlineStatus = DeadlineStatus.UNKNOWN
    late_penalty_pct: int = 0
    extension_granted_until: Optional[str] = None
    latest_version_id: Optional[str] = None
    versions: list[SubmissionVersion] = Field(default_factory=list)
    match_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    conflicts: list[str] = Field(default_factory=list)
    needs_ta_review: bool = False
    ta_review_reason: str = ""
    evidences: list[Evidence] = Field(default_factory=list)


class BlindQuestionPayload(BaseModel):
    """PII-free single-question payload passed to the Blind Grader Agent."""
    blind_id: str
    assignment_id: str
    question_id: str
    present: bool
    answer_text: str
    word_count: int
    is_handwritten: bool
    needs_manual_transcription: bool
    code_check: Optional[CodeVerificationResult] = None
    rubric_bands: list[RubricCriterion] = Field(default_factory=list)


class BlindSubmission(BaseModel):
    """
    Strictly PII-free view enforced by type boundary.
    Contains NO student_name, roll_no, email, gender, section, or original filename.
    """
    blind_id: str
    assignment_id: str
    questions: dict[str, BlindQuestionPayload] = Field(default_factory=dict)
    questions_answered: list[str] = Field(default_factory=list)


class GraderLLMOutput(BaseModel):
    """Strict JSON schema expected from the 3B local model for ONE question."""
    band: Literal["Excellent", "Good", "Partial", "Poor", "Missing", "Needs Review"]
    suggested_marks: float = Field(ge=0.0)
    reason_quote: str = Field(min_length=3)
    explanation: str = Field(min_length=5)
    confidence: float = Field(ge=0.0, le=1.0)


class DraftScore(BaseModel):
    blind_id: str
    question_id: str
    band: str
    suggested_marks: float
    max_marks: int
    penalty_applied: float = 0.0
    final_suggested_marks: float
    reason_quote: str
    explanation: str
    confidence: float = Field(ge=0.0, le=1.0)
    needs_professor_check: bool = False
    verifier_note: str = ""
    evidences: list[Evidence] = Field(default_factory=list)

    @field_validator("final_suggested_marks")
    @classmethod
    def clamp_marks(cls, v: float) -> float:
        return round(max(0.0, v), 2)


class FeedbackLLMOutput(BaseModel):
    lines: list[str] = Field(min_length=2, max_length=4)


class FeedbackDraft(BaseModel):
    submission_key: str
    blind_id: str
    lines: list[str]
    total_before_late_penalty: float
    late_penalty_pct: int
    total_after_late_penalty: float
    approved_by_professor: bool = False
    professor_edited: bool = False
    sent: bool = False


class ClassSummaryDraft(BaseModel):
    assignment_id: str = "A3"
    total_submissions: int
    common_mistakes: list[str]
    summary_paragraph: str
    approved_by_professor: bool = False


class SimilarityFlag(BaseModel):
    flag_id: str
    submission_a_key: str
    submission_b_key: str
    student_a_label: str
    student_b_label: str
    question_id: str
    similarity_score: float = Field(ge=0.0, le=1.0)
    matching_passage_a: str
    matching_passage_b: str
    note: str = "High overlap detected — side-by-side excerpts for professor review (not an accusation)."
    reviewed: bool = False


class MessageIntentLLMOutput(BaseModel):
    intent: Literal[
        "extension_request",
        "extension_grant",
        "portal_down_submission",
        "late_excuse_request",
        "whatsapp_submission_link",
        "general_chatter",
    ]
    student_identifier: str = "unknown"
    granted_until_ist: Optional[str] = None
    attachment_file: Optional[str] = None
    reason_quote: str
    confidence: float = Field(ge=0.0, le=1.0)


class MessageRecord(BaseModel):
    message_id: str
    source_file: str
    intent: str
    student_roll: str = "unknown"
    granted_until_ist: Optional[str] = None
    attachment_file: Optional[str] = None
    confidence: float = 0.0
    evidences: list[Evidence] = Field(default_factory=list)


class HelpAnswerLLMOutput(BaseModel):
    can_answer_from_sources: bool
    refuse_assignment_solution: bool = False
    answer: str
    cited_lines: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)


class AnswerDraft(BaseModel):
    question_id: str
    answer: str
    citations: list[Evidence] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    refused_assignment_solution: bool = False
    escalated_to_ta: bool = False
    escalation_reason: str = ""


class StudentQuestionRecord(BaseModel):
    question_id: str
    asked_via: str
    asked_by: str
    asked_at_ist: str
    question_text: str
    status: Literal["new", "answered_draft", "needs_ta", "approved", "sent"] = "new"
    answer_draft: Optional[AnswerDraft] = None


class ReviewDecision(BaseModel):
    decision_id: str
    item_type: Literal["submission", "matching", "student_question", "class_summary", "similarity"]
    item_id: str
    reviewer: str
    action: Literal["approve", "edit", "resolve_match", "waive_penalty", "reject", "send_feedback"]
    notes: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)
    decided_at: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


class RunLogEntry(BaseModel):
    run_id: str
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    agent_name: str
    item_id: str
    input_summary: str
    output_summary: str
    duration_ms: int
    checks_passed: bool
    errors: list[str] = Field(default_factory=list)
    used_fallback: bool = False
