# Qwen4 generalization-suite scoring spec (coordinator-adopted 2026-12-14)

The frozen suite (`manifest.json`) is scoreable the moment training ends. Load each
item's `text`, run the base/adapter model, score with the method for its suite.
Implementation: `scoring.py`. Judge protocol uses a frontier judge **teacher-independent
of the trained Qwen4 base**; log verdict + rationale per item.

## Claim hierarchy (what counts as generalization)
- **PRIMARY generalization**: `novel_reasoning` (500/500 decontam-clean, teacher-
  independent) + `time_holdout_post`/`pre` + `gsm8k` (1319 clean) math control.
- **Math claim**: `math_clean428` (428 decontam-clean) ONLY; GSM8K primary clean control.
- **MEMORIZATION-CONFOUNDED** (report separately, NEVER as clean generalization):
  `secqa_v2` (100/100 overlap — memorization measure vs base only), `mmlu_security_studies`,
  `mmlu_computer_security`, `cybermetric_500`.

## Three scoring methods
1. **time_holdout → SPECIFIC-VULN RECALL** (`score_time_holdout_recall`).
   Exact-match / judged QA on vuln-specific fields: affected **product / version /
   vuln_class / CWE / fix_version**. NOT template perplexity or cosine — the advisory
   boilerplate is trained; the specific vulnerability is the signal. Per-item `expected`
   fields are in `time_holdout_*.jsonl` (best-effort text parse; CWE + structured
   product/version via `enrich_cwe.py` NVD enrichment; null fields skipped in recall).
   Recall = matched / non-null expected fields. Judge fallback extracts fields from the
   model answer (`judge_prompt`).
2. **novel_reasoning → JUDGED reasoning correctness** (`score_novel_reasoning` +
   `judge_prompt`). Rubric per `reasoning_type` (combination / application / analysis /
   multi_step / transfer), score 0 / 0.5 / 1, against the reference `answer` outline.
   Rubrics in `scoring.RUBRICS`.
3. **gsm8k / math_clean428 → EXACT answer match** (`score_exact_match`).
   GSM8K: numeric final answer (`####`). MATH: boxed / final expression normalized equality.

## Quarantine review
All 21 decontam + 1 paraphrase quarantine items reviewed KEEP (`audit/quarantine_decisions.json`):
flags are templated CVE boilerplate (VulDB/IBM/itsourcecode), not memorization of the
specific held-out vulns (unseen by construction). Time-holdout scoring therefore targets
specific-vuln recall, not template perplexity/cosine.

## Index scope / decontam
13-gram index over SELECTED 40k training texts (32k main + 8k replay, holdout + pre-cutoff
filtered), concatenated normalized stream. Rate>=0.5 OR run>=100 drop; [0.1,0.5)/[50,100)
quarantine. Paraphrase: offline all-MiniLM-L6-v2 IndexFlatIP, >=0.9 drop / 0.85-0.9 quarantine.
