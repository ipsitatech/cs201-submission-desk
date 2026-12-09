from __future__ import annotations

import ast
import csv
import difflib
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from docx import Document
from pypdf import PdfReader

from src.schemas import (
    BlindQuestionPayload,
    BlindSubmission,
    ChannelType,
    CodeVerificationResult,
    DeadlineStatus,
    Evidence,
    IdAlias,
    QuestionAnswerExtract,
    RubricCriterion,
    SimilarityFlag,
    Student,
    SubmissionRecord,
)

IST = timezone(timedelta(hours=5, minutes=30))
ASSIGNMENT_DEADLINE_IST = datetime(2026, 11, 27, 23, 59, 0, tzinfo=IST)

NODE_BOILERPLATE_RE = re.compile(
    r"class\s+Node\s*:\s*def\s+__init__\(self,\s*value,\s*next=None\):\s*self\.value\s*=\s*value\s*self\.next\s*=\s*next",
    re.MULTILINE,
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]


def load_class_list(csv_path: Path) -> list[Student]:
    students: list[Student] = []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            roll = row["roll_no"].strip()
            name = row["name"].strip()
            email = row["college_email"].strip().lower()
            section = row["section"].strip()
            aliases = [
                IdAlias(alias_value=roll, alias_type="roll_variant", source="class_list.csv"),
                IdAlias(alias_value=email, alias_type="email", source="class_list.csv"),
                IdAlias(alias_value=name, alias_type="name_variant", source="class_list.csv"),
            ]
            students.append(
                Student(
                    roll_no=roll,
                    name=name,
                    college_email=email,
                    section=section,
                    aliases=aliases,
                )
            )
    return students


def load_rubric(csv_path: Path) -> list[RubricCriterion]:
    criteria: list[RubricCriterion] = []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rng = row["marks_range"].strip()
            if "-" in rng and not rng.startswith("-"):
                lo, hi = rng.split("-", 1)
                m_min, m_max = int(lo), int(hi)
            else:
                val = int(rng)
                m_min, m_max = val, val
            criteria.append(
                RubricCriterion(
                    question_id=row["question"].strip(),
                    max_marks=int(row["max_marks"].strip()),
                    band=row["band"].strip(),
                    marks_min=m_min,
                    marks_max=m_max,
                    descriptor=row["descriptor"].strip(),
                )
            )
    return criteria


def normalize_roll(raw: str) -> Optional[str]:
    """
    Deterministically normalize roll variants:
    'CSE/22/045', '22cse45', 'cse-22-014', 'cse22024', 'cse/22/07', '22CSE09' -> 'CSE/22/009'.
    """
    if not raw:
        return None
    s = raw.strip().upper()
    m1 = re.search(r"CSE\s*[/\-]?\s*22\s*[/\-]?\s*(\d{1,3})", s)
    if m1:
        return f"CSE/22/{int(m1.group(1)):03d}"
    m2 = re.search(r"22\s*[/\-]?\s*CSE\s*[/\-]?\s*(\d{1,3})", s)
    if m2:
        return f"CSE/22/{int(m2.group(1)):03d}"
    return None


def extract_roll_candidates(text: str) -> list[str]:
    found: list[str] = []
    for pat in (
        r"CSE\s*[/\-]?\s*22\s*[/\-]?\s*\d{1,3}",
        r"22\s*[/\-]?\s*CSE\s*[/\-]?\s*\d{1,3}",
    ):
        for m in re.finditer(pat, text, flags=re.IGNORECASE):
            norm = normalize_roll(m.group(0))
            if norm and norm not in found:
                found.append(norm)
    return found


def match_student(
    students: list[Student],
    roll_hint: str = "",
    email_hint: str = "",
    name_hint: str = "",
    body_text: str = "",
    source_file: str = "unknown",
) -> tuple[Optional[Student], float, list[str], list[Evidence]]:
    """
    Deterministic multi-signal student matcher with explicit conflict & ambiguity detection.
    Never guesses silently when two students share a first name or when file roll conflicts with portal roll.
    """
    by_roll = {s.roll_no: s for s in students}
    by_email = {s.college_email.lower(): s for s in students}
    conflicts: list[str] = []
    evidences: list[Evidence] = []

    portal_student: Optional[Student] = None
    body_student: Optional[Student] = None

    # 1. Email lookup
    if email_hint and email_hint.strip().lower() in by_email:
        portal_student = by_email[email_hint.strip().lower()]
        evidences.append(
            Evidence(
                source_file=source_file,
                locator="email",
                quote=email_hint.strip(),
                confidence=1.0,
            )
        )

    # 2. Explicit roll hint lookup
    norm_hint = normalize_roll(roll_hint)
    if norm_hint and norm_hint in by_roll:
        roll_stu = by_roll[norm_hint]
        evidences.append(
            Evidence(
                source_file=source_file,
                locator="roll_entered",
                quote=f"{roll_hint} -> {norm_hint}",
                confidence=0.98,
            )
        )
        if portal_student and portal_student.roll_no != roll_stu.roll_no:
            conflicts.append(
                f"Email matched {portal_student.roll_no} ({portal_student.name}) "
                f"but entered roll matched {roll_stu.roll_no} ({roll_stu.name})."
            )
        elif not portal_student:
            portal_student = roll_stu

    # 3. Roll inside body/header text (first 600 chars)
    header_slice = body_text[:600]
    body_rolls = extract_roll_candidates(header_slice)
    for br in body_rolls:
        if br in by_roll:
            body_student = by_roll[br]
            evidences.append(
                Evidence(
                    source_file=source_file,
                    locator="file_header_roll",
                    quote=br,
                    confidence=0.95,
                )
            )
            break
        else:
            conflicts.append(
                f"File header roll '{br}' does not exist in class_list.csv (portal/email says "
                f"{portal_student.roll_no if portal_student else 'unknown'})."
            )

    if portal_student and body_student and portal_student.roll_no != body_student.roll_no:
        conflicts.append(
            f"File header roll {body_student.roll_no} ({body_student.name}) conflicts with "
            f"portal/email {portal_student.roll_no} ({portal_student.name})."
        )

    # 4. Name matching fallback (checks ambiguity like 'Tanvi')
    matched = portal_student or body_student
    if matched:
        conf = 0.72 if conflicts else 0.98
        return matched, conf, conflicts, evidences

    clean_name = re.sub(r"[^a-z\s]", " ", (name_hint or "").lower()).strip()
    if clean_name:
        exact_matches = [s for s in students if s.name.lower() == clean_name]
        if len(exact_matches) == 1:
            s = exact_matches[0]
            evidences.append(
                Evidence(source_file=source_file, locator="name_exact", quote=name_hint, confidence=0.9)
            )
            return s, 0.9, conflicts, evidences
        first_tok = clean_name.split()[0]
        partial = [s for s in students if s.name.lower().startswith(first_tok)]
        if len(partial) == 1:
            s = partial[0]
            evidences.append(
                Evidence(source_file=source_file, locator="name_prefix", quote=name_hint, confidence=0.8)
            )
            return s, 0.8, conflicts, evidences
        if len(partial) > 1:
            names = ", ".join(f"{s.name} ({s.roll_no})" for s in partial)
            conflicts.append(f"Ambiguous name '{name_hint}' matches multiple students: {names}.")
            evidences.append(
                Evidence(source_file=source_file, locator="name_ambiguous", quote=name_hint, confidence=0.4)
            )
            return None, 0.4, conflicts, evidences

    return None, 0.0, conflicts, evidences


def extract_file_text(file_path: Path) -> tuple[str, bool, str]:
    """
    Returns (extracted_text, is_image, note).
    Never invents text for images.
    """
    suffix = file_path.suffix.lower()
    if suffix in (".txt", ".py", ".md"):
        return file_path.read_text(encoding="utf-8", errors="replace"), False, "text_read"
    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip(), False, f"pdf_pages={len(reader.pages)}"
    if suffix == ".docx":
        doc = Document(str(file_path))
        paras = [p.text for p in doc.paragraphs]
        return "\n".join(paras).strip(), False, f"docx_paragraphs={len(paras)}"
    if suffix in (".jpg", ".jpeg", ".png"):
        return "", True, "handwritten_image_requires_vision_or_ta_transcription"
    return "", False, f"unsupported_extension:{suffix}"


def split_questions(text: str) -> dict[str, str]:
    """
    Deterministically split a submission text into Q1, Q2, Q3, Q4 segments.
    Handles headings like 'Question 1', '=== Question 2 ===', '# ---------- Q3 ----------'.
    """
    heading_re = re.compile(
        r"(?im)^(?:#\s*-*\s*)?(?:===\s*)?(?:Question|Q)\s*([1-4])(?:\s*\(\d+\s*marks\))?\s*(?:-*\s*|===|\s*:|\s*$)"
    )
    matches = list(heading_re.finditer(text))
    if not matches:
        return {}
    sections: dict[str, str] = {}
    for idx, m in enumerate(matches):
        qid = f"Q{m.group(1)}"
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if qid in sections:
            sections[qid] = (sections[qid] + "\n" + body).strip()
        else:
            sections[qid] = body
    return sections


def count_words(text: str) -> int:
    # Strip triple quotes if someone wrapped Q1 in a Python docstring
    cleaned = text.strip().strip('"').strip("'").strip()
    return len(re.findall(r"\b[\w']+\b", cleaned))


def _extract_python_code(raw: str) -> str:
    """Clean minor prose/test lines around Python functions for safe AST + test execution."""
    lines = raw.splitlines()
    code_lines: list[str] = []
    started = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith(("class ", "def ", "import ", "from ", "#")):
            started = True
        if started:
            # Stop if prose Question explanation starts after code
            if stripped.startswith(("Question ", "Time", "Space", "Use:")):
                break
            code_lines.append(line)
    candidate = "\n".join(code_lines).strip()
    return candidate if candidate else raw.strip()


def _strip_top_level_calls_for_sandbox(code: str) -> str:
    """Keep class/def definitions so student prints/asserts don't fail or pollute stdout during our harness."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    kept_segments: list[str] = []
    lines = code.splitlines()
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.Import, ast.ImportFrom)):
            seg = "\n".join(lines[node.lineno - 1 : node.end_lineno])
            kept_segments.append(seg)
    return "\n\n".join(kept_segments) if kept_segments else code


def verify_python_code(question_id: str, answer_text: str) -> CodeVerificationResult:
    """
    Deterministic AST inspection + 2-second timeout sandboxed unit tests for Q2 and Q3.
    Catches infinite loops, non-in-place node creation, and counter-instead-of-stack solutions.
    """
    code = _extract_python_code(answer_text)
    if not code:
        return CodeVerificationResult(question_id=question_id, details="No Python code found.")

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return CodeVerificationResult(
            question_id=question_id,
            parsed_ok=False,
            details=f"SyntaxError: {exc.msg} (line {exc.lineno})",
        )

    uses_stack_structure: Optional[bool] = None
    uses_counter_only: Optional[bool] = None
    creates_new_nodes: Optional[bool] = None

    if question_id == "Q2":
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "reverse_list":
                calls = [
                    n.func.id
                    for n in ast.walk(node)
                    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                ]
                creates_new_nodes = "Node" in calls
    elif question_id == "Q3":
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "is_balanced":
                attr_calls = [
                    n.func.attr
                    for n in ast.walk(node)
                    if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                ]
                has_append_pop = "append" in attr_calls and "pop" in attr_calls
                has_list_literal = any(isinstance(n, ast.List) for n in ast.walk(node))
                uses_stack_structure = bool(has_append_pop and has_list_literal)
                uses_counter_only = not uses_stack_structure

    safe_defs = _strip_top_level_calls_for_sandbox(code)

    if question_id == "Q2":
        harness = f"""
{safe_defs}
if "Node" not in globals():
    class Node:
        def __init__(self, value, next=None):
            self.value = value
            self.next = next

def _mk(vals):
    h = None
    for v in reversed(vals):
        h = Node(v, h)
    return h

def _to(h):
    out = []
    steps = 0
    while h is not None:
        out.append(h.value)
        h = h.next
        steps += 1
        if steps > 100:
            raise RuntimeError("Cycle or runaway pointer detected")
    return out

cases = [([1, 2, 3, 4], [4, 3, 2, 1]), ([], []), ([7], [7])]
passed = 0
notes = []
for inp, exp in cases:
    try:
        res = _to(reverse_list(_mk(inp)))
        if res == exp:
            passed += 1
        else:
            notes.append(f"input={{inp}} got={{res}} exp={{exp}}")
    except Exception as e:
        notes.append(f"input={{inp}} err={{e}}")
print(f"RESULT:{{passed}}/{{len(cases)}}|" + "; ".join(notes))
"""
    elif question_id == "Q3":
        harness = f"""
{safe_defs}
cases = [("([]{{}})", True), ("([)]", False), (")(", False), ("(((", False), ("", True)]
passed = 0
notes = []
for s, exp in cases:
    try:
        res = bool(is_balanced(s))
        if res == exp:
            passed += 1
        else:
            notes.append(f"input={{s!r}} got={{res}} exp={{exp}}")
    except Exception as e:
        notes.append(f"input={{s!r}} err={{e}}")
print(f"RESULT:{{passed}}/{{len(cases)}}|" + "; ".join(notes))
"""
    else:
        return CodeVerificationResult(question_id=question_id, parsed_ok=True, details="AST parsed.")

    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", harness],
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        stdout = proc.stdout.strip()
        if "RESULT:" in stdout:
            res_part = stdout.split("RESULT:", 1)[1]
            counts, detail = res_part.split("|", 1)
            p_str, t_str = counts.split("/")
            p_int, t_int = int(p_str), int(t_str)
            flags = []
            if creates_new_nodes:
                flags.append("AST: creates new Node() inside reverse_list (not in-place)")
            if uses_counter_only:
                flags.append("AST: uses counters instead of a stack (rubric cap 15)")
            if detail:
                flags.append(detail)
            return CodeVerificationResult(
                question_id=question_id,
                parsed_ok=True,
                ran_ok=(proc.returncode == 0),
                timed_out=False,
                uses_stack_structure=uses_stack_structure,
                uses_counter_only=uses_counter_only,
                creates_new_nodes_in_reverse=creates_new_nodes,
                tests_passed=p_int,
                tests_total=t_int,
                details=" | ".join(flags) if flags else "All deterministic checks passed.",
            )
        return CodeVerificationResult(
            question_id=question_id,
            parsed_ok=True,
            ran_ok=False,
            details=f"Runtime stderr: {proc.stderr.strip()[:250]}",
        )
    except subprocess.TimeoutExpired:
        return CodeVerificationResult(
            question_id=question_id,
            parsed_ok=True,
            ran_ok=False,
            timed_out=True,
            uses_stack_structure=uses_stack_structure,
            uses_counter_only=uses_counter_only,
            creates_new_nodes_in_reverse=creates_new_nodes,
            tests_passed=0,
            tests_total=3 if question_id == "Q2" else 5,
            details="Execution timed out (>2s) — likely infinite loop (e.g. missing nxt = curr.next).",
        )


def parse_ist_datetime(raw: str) -> Optional[datetime]:
    if not raw:
        return None
    cleaned = raw.strip().replace("IST", "").strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%a, %d %b %Y %H:%M", "%d %b %Y, %H:%M"):
        try:
            return datetime.strptime(cleaned, fmt).replace(tzinfo=IST)
        except ValueError:
            continue
    try:
        dt = datetime.fromisoformat(cleaned)
        return dt if dt.tzinfo else dt.replace(tzinfo=IST)
    except ValueError:
        return None


def evaluate_deadline(
    received_at_ist: Optional[str],
    channel: ChannelType,
    extension_until_ist: Optional[str] = None,
) -> tuple[DeadlineStatus, int, str]:
    """
    Deterministic deadline & penalty calculation per course_rules.md Section 1 & 2.
    Never trusts portal_status blindly.
    """
    if channel == ChannelType.WHATSAPP_DRIVE:
        return (
            DeadlineStatus.CHANNEL_DISALLOWED,
            0,
            "Rule 1.3: WhatsApp/Drive links are not accepted automatically; professor decides case by case.",
        )

    dt = parse_ist_datetime(received_at_ist or "")
    if dt is None:
        return DeadlineStatus.UNKNOWN, 0, "Submission timestamp missing or unparseable."

    ext_dt = parse_ist_datetime(extension_until_ist or "") if extension_until_ist else None
    effective_deadline = ext_dt if ext_dt and ext_dt > ASSIGNMENT_DEADLINE_IST else ASSIGNMENT_DEADLINE_IST

    hours_late = (dt - effective_deadline).total_seconds() / 3600.0
    if hours_late <= 0:
        if ext_dt:
            return (
                DeadlineStatus.ON_TIME_EXTENSION,
                0,
                f"Submitted at {dt.strftime('%Y-%m-%d %H:%M IST')} within written extension until {ext_dt.strftime('%Y-%m-%d %H:%M IST')}.",
            )
        return DeadlineStatus.ON_TIME, 0, f"Submitted on time at {dt.strftime('%Y-%m-%d %H:%M IST')}."
    if hours_late <= 24:
        return (
            DeadlineStatus.LATE_10,
            10,
            f"Rule 2.2: {hours_late:.1f}h late (<=24h) -> 10% total penalty.",
        )
    if hours_late <= 72:
        return (
            DeadlineStatus.LATE_25,
            25,
            f"Rule 2.2: {hours_late:.1f}h late (24-72h) -> 25% total penalty.",
        )
    return (
        DeadlineStatus.LATE_UNMARKED,
        100,
        f"Rule 2.2: {hours_late:.1f}h late (>72h) -> not marked.",
    )


def _normalize_for_similarity(text: str) -> str:
    stripped = NODE_BOILERPLATE_RE.sub("", text)
    stripped = re.sub(r"\s+", " ", stripped).strip().lower()
    return stripped


def detect_similarities(records: list[SubmissionRecord], prose_threshold: float = 0.55, code_threshold: float = 0.95) -> list[SimilarityFlag]:
    """
    Pairwise similarity check across students' latest versions per question.
    Uses a tighter threshold (0.95) for short textbook code (Q2/Q3) to avoid flagging
    standard iterative pointer-reversal solutions, and 0.55 for prose (Q1/Q4).
    Produces neutral side-by-side passages for the professor — NEVER labels anything as cheating.
    """
    flags: list[SimilarityFlag] = []
    eligible = [r for r in records if r.latest_version_id and r.versions]
    for i in range(len(eligible)):
        for j in range(i + 1, len(eligible)):
            ra, rb = eligible[i], eligible[j]
            if ra.student_roll != "unknown" and ra.student_roll == rb.student_roll:
                continue
            va = next((v for v in ra.versions if v.version_id == ra.latest_version_id), ra.versions[-1])
            vb = next((v for v in rb.versions if v.version_id == rb.latest_version_id), rb.versions[-1])
            for qid in ("Q1", "Q2", "Q3", "Q4"):
                ea = va.question_extracts.get(qid)
                eb = vb.question_extracts.get(qid)
                if not ea or not eb or not ea.present or not eb.present:
                    continue
                na = _normalize_for_similarity(ea.answer_text)
                nb = _normalize_for_similarity(eb.answer_text)
                if len(na) < 60 or len(nb) < 60:
                    continue
                ratio = difflib.SequenceMatcher(None, na, nb).ratio()
                thresh = code_threshold if qid in ("Q2", "Q3") else prose_threshold
                if ratio >= thresh:
                    flag_id = f"SIM-{ra.blind_id}-{rb.blind_id}-{qid}"
                    flags.append(
                        SimilarityFlag(
                            flag_id=flag_id,
                            submission_a_key=ra.submission_key,
                            submission_b_key=rb.submission_key,
                            student_a_label=f"{ra.student_name} ({ra.student_roll})",
                            student_b_label=f"{rb.student_name} ({rb.student_roll})",
                            question_id=qid,
                            similarity_score=round(ratio, 3),
                            matching_passage_a=ea.answer_text.strip()[:700],
                            matching_passage_b=eb.answer_text.strip()[:700],
                        )
                    )
    return flags


def build_blind_submission(record: SubmissionRecord, rubric: list[RubricCriterion]) -> BlindSubmission:
    """
    Enforce blind marking by data schema boundary.
    Returns ONLY blind_id and per-question payloads — zero PII or filenames.
    """
    latest = next(
        (v for v in record.versions if v.version_id == record.latest_version_id),
        record.versions[-1] if record.versions else None,
    )
    rubric_by_q: dict[str, list[RubricCriterion]] = {}
    for c in rubric:
        rubric_by_q.setdefault(c.question_id, []).append(c)

    q_payloads: dict[str, BlindQuestionPayload] = {}
    answered: list[str] = []
    for qid in ("Q1", "Q2", "Q3", "Q4"):
        ext = latest.question_extracts.get(qid) if latest else None
        if ext and ext.present:
            answered.append(qid)
            q_payloads[qid] = BlindQuestionPayload(
                blind_id=record.blind_id,
                assignment_id=record.assignment_id,
                question_id=qid,
                present=True,
                answer_text=ext.answer_text,
                word_count=ext.word_count,
                is_handwritten=ext.is_handwritten,
                needs_manual_transcription=ext.needs_manual_transcription,
                code_check=ext.code_check,
                rubric_bands=rubric_by_q.get(qid, []),
            )
        else:
            q_payloads[qid] = BlindQuestionPayload(
                blind_id=record.blind_id,
                assignment_id=record.assignment_id,
                question_id=qid,
                present=False,
                answer_text="",
                word_count=0,
                is_handwritten=False,
                needs_manual_transcription=False,
                code_check=None,
                rubric_bands=rubric_by_q.get(qid, []),
            )

    return BlindSubmission(
        blind_id=record.blind_id,
        assignment_id=record.assignment_id,
        questions=q_payloads,
        questions_answered=answered,
    )


def load_course_chunks(course_dir: Path) -> list[dict[str, str]]:
    """Load course_notes_unit3.md and course_rules.md into line-cited chunks for grounded RAG."""
    chunks: list[dict[str, str]] = []
    for fname in ("course_rules.md", "course_notes_unit3.md"):
        fpath = course_dir / fname
        if not fpath.exists():
            continue
        lines = fpath.read_text(encoding="utf-8").splitlines()
        for idx, line in enumerate(lines, start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("# "):
                continue
            chunks.append(
                {
                    "file": fname,
                    "line": f"L{idx}",
                    "text": stripped,
                }
            )
    return chunks


def retrieve_course_passages(question: str, chunks: list[dict[str, str]], top_k: int = 8) -> list[dict[str, str]]:
    """Deterministic keyword + synonym overlap retrieval over course_rules.md and course_notes_unit3.md."""
    q_low = question.lower()
    # Expand common student shorthand
    expansions = {
        "q1": ["question 1", "200-word", "word limit"],
        "q2": ["question 2", "reverse", "linked list"],
        "q3": ["question 3", "compulsory", "four questions"],
        "q4": ["question 4"],
        "java": ["python 3", "other languages"],
        "photo": ["handwritten", "photo", "scan"],
        "handwritten": ["handwritten", "scan", "photo", "typed"],
        "late": ["late", "penalty", "24 hours", "deadline"],
        "push": ["append", "amortised", "resizes", "dynamic array", "python list"],
        "grade": ["final grade", "weight", "percentage"],
        "code": ["code", "does not give answers"],
    }
    tokens = set(re.findall(r"[a-z0-9]+", q_low))
    for k, extra in expansions.items():
        if k in q_low:
            for e in extra:
                tokens.update(re.findall(r"[a-z0-9]+", e))

    stopwords = {"the", "is", "it", "in", "a", "an", "to", "for", "of", "on", "i", "am", "can", "my", "just"}
    tokens = {t for t in tokens if t not in stopwords and len(t) > 1}

    scored: list[tuple[int, dict[str, str]]] = []
    for ch in chunks:
        c_tokens = set(re.findall(r"[a-z0-9]+", ch["text"].lower()))
        overlap = len(tokens & c_tokens)
        if overlap > 0:
            scored.append((overlap, ch))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:top_k]]
