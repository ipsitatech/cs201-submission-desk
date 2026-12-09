# CS201 Submission Desk — Agentic Teaching Assistant (Scenario A)

A local-first, state-aware agentic desk for **Prof. S. Mitra** and **TA Ritam Bose** (`CS201 Data Structures`). It ingests messy multi-channel student submissions and messages, enforces **blind marking by data schema**, pairs a self-hosted 3B local model (**Ollama `qwen2.5:3b`**) with deterministic Python verification tools, and gates every grade and outgoing message behind human approval.

## Path & Local Model Choice
- **Path:** **Host and build** (Ollama serving local open-weights model + Python 3.13 / Pydantic v2 / SQLite / Streamlit).
- **Model:** `qwen2.5:3b` (4-bit `Q4_K_M`, ~1.9 GB) via Ollama — chosen because the target machine has **8 GB RAM**, where 1–4B 4-bit models run reliably without swapping.
- **Zero Cloud Fallback:** All core flows run 100% locally. If Ollama is offline or produces invalid JSON, the harness catches it, attempts targeted JSON repair, and degrades gracefully to deterministic rule-assisted drafts routed to the **Human Review Queue**.

## Quickstart (3 Commands on a Fresh Laptop)

> Prerequisite: Install [Ollama](https://ollama.com/download) and Python 3.11+, then `cd submission-desk`.

**Windows (PowerShell):**
```powershell
ollama pull qwen2.5:3b
python -m venv .venv; .\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\streamlit run src/app.py
```

**macOS / Linux:**
```bash
ollama pull qwen2.5:3b
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run src/app.py
```

Then open `http://localhost:8501` in your browser and click **Process All** in the sidebar.

*(Optional checks: run `.venv/bin/pytest tests/test_desk.py -v` or `.\.venv\Scripts\pytest tests/test_desk.py -v` for unit/integration tests, and `python src/eval_runner.py` to regenerate `docs/evaluation_table.md`.)*

## Architecture at a Glance
- **Data First (`src/schemas.py`):** Pydantic models define every record, state transition, evidence pointer, and the `BlindSubmission` boundary (physically omits `student_name`, `student_roll`, `email`, `section`, and filenames).
- **4 Specialized Agents + Orchestrator (`src/agents/`):**
  1. `IntakeMatcherAgent`: classifies messy emails/TA notes/WhatsApp exports, merges multi-channel submissions, tracks resubmissions as versions, and routes conflicts/ambiguities to the TA queue.
  2. `BlindRubricGraderAgent`: accepts ONLY `BlindSubmission`, grades **one question at a time** against `rubric.csv` using deterministic AST/sandbox test results, enforces rubric caps/word-limit penalties, and flags low confidence (`< 0.70`) for `"Professor to Check"`.
  3. `FeedbackWriterAgent`: drafts 2–3 kind, specific lines per student + class-wide common mistakes summary, paused at the Professor approval gate.
  4. `StudentHelpAgent`: answers from `course_rules.md` and `course_notes_unit3.md` with exact line citations, refuses assignment code requests (Rule 5.2), and escalates ungrounded questions to the TA (Rule 5.3).
- **Deliverables in `docs/`:**
  - `docs/system_design.md` — 1-page entity sketch & agent hand-off diagram
  - `docs/evaluation_table.md` — 12-case evaluation table
  - `docs/honest_review.md` — half-page honest review (small model limits, code vs LLM split, next steps, AI tools used)
