# System Design — CS201 Submission Desk (1 Page)

## 1. Entity Sketch & Data Shapes (`src/schemas.py`)

```mermaid
erDiagram
    Course ||--o{ Assignment : offers
    Assignment ||--o{ RubricCriterion : defines
    Course ||--o{ Student : enrolls
    Student ||--o{ IdAlias : has_aliases
    Student ||--o{ SubmissionRecord : owns
    SubmissionRecord ||--|{ SubmissionVersion : tracks_versions
    SubmissionRecord ||--o{ Evidence : backed_by
    SubmissionRecord ||--|| BlindSubmission : projects_to_PII_free
    BlindSubmission ||--o{ DraftScore : graded_into
    SubmissionRecord ||--o| FeedbackDraft : drafts
    SubmissionRecord ||--o{ SimilarityFlag : compared_with
    StudentQuestionRecord ||--o| AnswerDraft : answered_by
    ReviewDecision }o--|| SubmissionRecord : approves_or_resolves
    RunLogEntry }o--|| SubmissionRecord : traces
```

- **State Machine (`SubmissionStatus`):** `received` → `needs_matching` (TA conflict/ambiguity queue) → `ready_to_assess` → `draft_ready` (Professor review pause) → `approved` → `feedback_sent` (or `stuck`).
- **Blind Marking Guarantee (`BlindSubmission`):** The `BlindRubricGraderAgent` function signature accepts **only** `BlindSubmission` (`blind_id`, `assignment_id`, `BlindQuestionPayload` for Q1–Q4). `student_name`, `student_roll`, `email`, `section`, and raw filenames do not exist on that Pydantic type, making PII leakage structurally impossible.

## 2. Agent Flow, Code Tools & Human-in-the-Loop Gates

```mermaid
flowchart TD
    IN["Messy Inputs: portal_export.csv, PDF/DOCX/PY/TXT/JPG, M1-M5 messages, student_questions.csv"] --> A1
    A1["Agent 1: IntakeMatcherAgent\n(Ollama 3B + Regex Roll Normalizer + Deadline/Extension Rules)"]
    A1 -->|Conflict / Ambiguous / WhatsApp| TAQ["Human Gate 1: TA Review Queue\n(Sneha 091 vs 019, Tanvi WhatsApp, Handwritten JPG)"]
    TAQ -->|TA resolves match / transcribes| A2
    A1 -->|Clean Match| A2["Deterministic Tools (Code, Not LLM)\n- AST + 2s Sandbox Test Runner (Q2/Q3)\n- Q1 Word Count (>200 -> -3)\n- Pairwise Similarity Detector (side-by-side)\n- Build PII-free BlindSubmission"]
    A2 --> A3["Agent 2: BlindRubricGraderAgent\n(Grades 1 Question at a time + Repair Retry + Code Rubric Guards)"]
    A3 -->|Low conf < 0.70 or Fallback| PROF["Human Gate 2: Professor Approval\n(Edit Marks, Waive Penalty, Review Similarity, Approve & Send)"]
    A3 --> A4["Agent 3: FeedbackWriterAgent\n(2-3 kind lines + Class Summary)"]
    A4 --> PROF
    PROF -->|Explicit Approve + Send| OUT["SQLite DeskStore + Exportable Trace + Sent Feedback"]

    SQ["8 Student Questions"] --> A5["Agent 4: StudentHelpAgent\n(Line-Cited Retrieval from course_rules.md & course_notes_unit3.md)"]
    A5 -->|Rule 5.2 Code Request| REF["Refusal + Unit 3.3 Idea Citation"]
    A5 -->|Topic missing / Conf < 0.65| TAHELP["TA Help Escalation Queue"]
    A5 -->|Grounded Citation| TAHELP
```

## 3. Code vs. Local Model Separation
| Responsibility | Handled By | Why |
| --- | --- | --- |
| Roll normalization (`22CSE09` → `CSE/22/009`), conflict detection | Python code | Exact, repeatable, zero hallucination |
| IST deadline math, Rule 2.2 penalties, Rule 2.3 written-only extensions | Python code | Business rules must never be guessed |
| Python AST inspection & 2s sandbox execution (`Q2`, `Q3`) | Python code | Catches infinite loops (`Sneha`, `Meghna v1`) & counter-only `Q3` (`Kunal`) deterministically |
| Q1 word count (`> 200` → `-3`) & pairwise similarity (`Sayan` ↔ `Ankita`) | Python code | Small LLMs miscount words and cannot compare 12 submissions reliably |
| Blind rubric scoring (`1 question/call`), kind feedback drafting, message intent, grounded Q&A | Local `qwen2.5:3b` + Pydantic repair | Language ambiguity, nuanced explanation, and student tone |
