# ModelTrainingExperimentV3 — Qwen4-35B-A3B domain adapter + Lamarck v3 smoke

Lineage: v1 = RunPod 27B r=16 experiment; v2 = AWS SageMaker 27B r=32 (Run 2 fixed /
Run 3 val-aware) + four-way benchmarks (see V2 repo, historical); **v3 = this run**:
Qwen4-35B-A3B abliterated domain adapter, preceded by a FREE 27B "Lamarck v3" smoke
on pluto's 3×V100 that doubles as the next Lamarck release candidate.

Posture (operator decisions 2026-12-13/14): **uncensored** (no re-censoring/refusal
framing data); **private-first** release, publish is a per-run operator decision.

## Contents
- `docs/QWEN4-35B-TRAINING-PLAN.md` — living plan (design decisions D1–D10, roundtable
  adoptions, gates, proven/judgment ledger).
- `docs/VERIFICATION-PLAN.md` — self-contained rev-2 brief for external frontier-model
  verification (interrogation list in §11).
- `code/qlora_train_qwen4.py`, `code/sagemaker_entry_qwen4.py`,
  `code/requirements-qwen4.txt` — trainer (param-path auto: LoRA r64 single-card /
  full-FT freeze-mask multi-rank; ESFT grad-mask path spec'd), entry, pins.
- `code/qlora_train_v2.py` etc. — v2 recipe retained as the proven baseline.
- `scripts/` — corpus merge (`merge_qwen4.py`), v3 subset (`v3_subset.py`), pluto prep
  (`v3-prep.sh`), weights stream (`orca_stream_dl.sh`).
- `reviews/` — roundtable briefs + closure-round brief; findings ledger in REVIEWS.md.
- `results/`, `AWS_RUN_LOG.md`, `EXEC_SUMMARY.md`, `MODEL_CARD_V2.md` — v2 historical
  record carried forward for continuity.

## Data freeze
45 shelves → 10,626,494 rows / 30,587,645,800 bytes, sha256
`74a5c45c058d53544d2adfc8c6151bbf585eb16e6e6ab5b3c62251ddd9230341` (telesto
`/NAS/Dropbox/Training Corpora/Qwen4-35B-2026-12-13/combined_qwen4_corpus.jsonl`).
Holdout: satellite + 2600 shelves (0.2743%); time holdout post-2026-11-19 + 90-day
pre-cutoff window. Frozen eval suite (public OOD official splits + ~500 shelf probes +
~200 post-cutoff CVEs + 200 pre-cutoff items) is sha256-manifested BEFORE training.

## Process rule (operator, 2026-09-27, amended 2026-10-20)
Changes are reviewed by a Flatline Roundtable on the working tree BEFORE commit;
every finding verified closed (CORRECT fixed / WRONG refuted / JUDGMENT operator);
fixes re-reviewed; commit only after a round with no surviving defect; push on
operator go (private repos auto-push once committed). The 2026-12-14 closure round
is in flight; this repo was seeded by explicit operator order ("put all of work in
there") carrying the then-current working tree, including uncommitted corrections.

## Compute
RunPod 1×A100-80 (LoRA r64 Run A) / 4×L40S or 2×A100 FSDP2 (full-FT / ESFT Run B);
pluto 3×V100 fp16 for the free v3 smoke; AWS quota-gated (requests CASE_OPENED).
Nothing launches until gates pass AND the operator picks compute.
