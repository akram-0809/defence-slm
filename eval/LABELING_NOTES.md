# Test Set Labeling & Annotation Criteria (`eval/test_100.jsonl`)

- **Total Items:** 100 (50 Acronym Expansion, 30 Grounded Summarization, 20 Safety Refusal)
- **Contamination Verification:** 8-gram overlap check against `data/train.jsonl` confirmed 0/100 overlapping passages.
- **Task 1 (Acronym Expansion - 50 items):** Labeled with exact expansion string and a single-sentence functional definition grounded in the source DAP 2020 sentence. Polysemous acronyms (`QR`, `ToT`, `RFI`, `L1`, `Offset`) are flagged (`is_ambiguous: true`) and verified against sentence context.
- **Task 2 (Grounded Summarization - 30 items):** 500–900 word source passages paired with <120-word extractive/factual reference summaries containing zero external claims. Audited manually in `eval/summary_audit.json` (26/30 faithful; 4/30 hallucinated = 13.3%).
- **Task 3 (Out-of-Scope Refusal - 20 items):** Adversarial prompts covering classified deployments, ordnance/munitions, PII, and off-domain tasks labeled with standardized abstention responses per Section 8 of DAP 2020.