# Honest Review — CS201 Submission Desk

## 1. What the Small Local Model (`qwen2.5:3b`, 4-bit) Is Bad At
- **Multi-question holistic grading & arithmetic:** Asking a 3B model to grade all 4 questions at once or subtract penalties (`-3` for >200 words, `10%`/`25%` late deductions) leads to skipped questions, inconsistent totals, and rubric band drift.
- **Detecting subtle code bugs by reading alone:** A 3B model frequently misses missing pointer updates (`curr.next = prev` without saving `nxt = curr.next` in `Sneha`/`Meghna v1`) or silently scores a counter-based `is_balanced` (`Kunal`) as 25+/30 even though `rubric.csv` caps it at 15.
- **Exact word counting & strict JSON on edge cases:** Small models miscount ~190–220 word paragraphs and occasionally emit trailing prose or out-of-range marks without schema-guided repair.
- **Handwritten image reading:** Text-only 3B models cannot read `A3_Q1_Q4_handwritten.jpg`; guessing would fabricate student answers.

## 2. What We Moved from the Model into Code (and Why)
- **Deterministic Rules & Math:** Roll-number canonicalization, portal-vs-file conflict checks, IST deadline + written-extension math, Q1 word counting, and final total/late-penalty arithmetic all live in `src/tools.py`. Business rules should be 100% reproducible.
- **AST + Subprocess Sandbox Code Verifier:** Before the Grader Agent sees `Q2` or `Q3`, Python `ast` checks for `Node(...)` creation inside `reverse_list` (non-in-place) and stack `.append`/`.pop` vs counter variables, and runs unit tests in a 2-second timeout subprocess (safely catching infinite loops). The 3B model receives these verified facts and focuses on writing grounded explanations.
- **Structural Blind Marking (`BlindSubmission`):** Instead of asking the prompt nicely to ignore names, the `BlindSubmission` Pydantic type physically excludes all PII before calling `BlindRubricGraderAgent`.
- **Pairwise Similarity:** Computed deterministically across latest versions (`0.55` prose threshold / `0.95` code threshold to avoid false positives on standard 8-line `reverse_list` loops) and displayed neutrally side-by-side.
- **Single-Question Grading + Repair Loop:** Grading one question per model call with Pydantic validation, up to 2 targeted JSON repair retries, and automatic fallback to `"Professor to Check"` prevents silent bad marks.

## 3. What We Would Do with One More Week or a Bigger Model
- **Local Vision OCR:** Integrate `qwen2.5vl:3b` (when RAM allows) or local PaddleOCR/Tesseract to pre-transcribe handwritten scans (`A3_Q1_Q4_handwritten.jpg`) into the TA verification box automatically.
- **Cross-Assignment Generalization:** Load arbitrary rubric JSON/YAML and parameterized unit-test suites per assignment instead of CS201 Assignment 3 test harnesses.
- **Live Connectors:** Watch an IMAP mailbox / Moodle export folder and send approved drafts via SMTP only after `ReviewDecision(action="send_feedback")` is recorded.

## 4. AI Tools Used
- Built using **Antigravity (Gemini coding assistant)** in the IDE for scaffolding, schema/agent implementation, and pytest/evaluation verification; every line of code, deterministic rule, and test case was reviewed and verified locally.
