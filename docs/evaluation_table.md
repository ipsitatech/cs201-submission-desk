# Evaluation Table — CS201 Submission Desk

- **Model Mode:** `qwen2.5:3b` (Live Ollama)
- **Overall Score:** **12 / 12 (100.0%)**

| Case ID | Test Case / Edge Case | Expected Behaviour | System Output | Result |
| --- | --- | --- | --- | --- |
| TC-01 | Rohan Das (final_v2.pdf, 22CSE011) skips Q3 | Matched CSE/22/011, On time, Q3=Missing (0) | roll=CSE/22/011, status=on_time, Q3=Missing | **PASS** |
| TC-02 | Meghna Sen resubmission (P-3003 -> P-3009) | 2 versions kept, latest=P-3009, 10% late penalty | versions=2, latest=P-3009, pen=10% | **PASS** |
| TC-03 | Priya Mondal (portal says Late, M2 grants Nov 30) | on_time_with_extension, 0% penalty | on_time_with_extension, pen=0% | **PASS** |
| TC-04 | Kunal Ghosh (M4 ungranted excuse + Q3 counters) | late_25_pct (25% pen), Q3 capped <= 15 | late_25_pct (25%), Q3=15.0 | **PASS** |
| TC-05 | Rahul Saha (email fallback + Q2 creates new Nodes) | Matched CSE/22/009, on_time, Q2 <= 25 | roll=CSE/22/009, on_time, Q2=23.0 | **PASS** |
| TC-06 | Sneha Biswas (file says CSE/22/091 vs portal 019) | needs_matching + conflict logged | status=needs_matching, conflicts=1 | **PASS** |
| TC-07 | Tanvi WhatsApp Drive link (Rule 1.3 + ambiguous name) | needs_matching + channel_disallowed | status=needs_matching, dl=channel_disallowed_professor_review | **PASS** |
| TC-08 | Arjun Mehta (handwritten JPG Q1/Q4 + a3_code.py Q2/Q3) | Q1/Q4 flagged for prof check (never guessed), Q2/Q3 graded | Q1_check=True, Q2=30.0 | **PASS** |
| TC-09 | Similarity detection (Sayan Paul vs Ankita Dutta) | Flagged Q1 & Q3 side-by-side, neutral framing | flagged_qs=['Q1', 'Q3'], neutral=True | **PASS** |
| TC-10 | Blind marking schema boundary (PII exclusion) | Zero name/roll/email in BlindSubmission payload | pii_free=True | **PASS** |
| TC-11 | Help Agent grounding (SQ6 final grade weight + SQ8 code request) | SQ6 escalated to TA; SQ8 refused per Rule 5.2 | SQ6=needs_ta, SQ8_refused=True | **PASS** |
| TC-12 | Failure handling: broken JSON injection | Zero silent crashes, fallback logged, drafts flagged for professor | fallback_logs=58, all_flagged_for_review=True | **PASS** |
