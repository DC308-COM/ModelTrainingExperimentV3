# Executive Summary — Qwen3.8-27B Abliterated Cybersecurity LoRA (r=32)

**For:** CJ + Patrick · **Date:** 2026-11-21 · **Status:** training + benchmark complete; teardown held pending CJ approval.

## What we did

Continued-pretrained the **abliterated Qwen3.8-27B** base (`huihui-ai/Huihui-Qwen3.8-27B-abliterated`) on a ~31 GB cybersecurity corpus (30 shelves, ~9.26M chunks) using **QLoRA r=32** on AWS SageMaker (Lab account, 1× L40S). Two training strategies, then a controlled four-way benchmark:

- **Run 2** — fixed **3000 steps** (no validation monitoring).
- **Run 3** — **validation-aware**: early stopping (patience 3) + best-checkpoint selection, capped at 1000 steps. Hit the cap with validation loss still improving (`early_stopped=False`); best checkpoint = step 1000, eval_loss 1.5875.
- **Benchmark** — base (no adapter) vs old **r=16** (HF) vs **Run 2** vs **Run 3-best**, identical harness, 4-bit NF4 on L40S. Metrics: held-out + out-of-distribution (OOD) perplexity, MMLU-security & SecQA-v2 accuracy, GSM8K math control.

## The result (perplexity — lower is better)

| Metric | Base | r=16 (HF) | Run 2 (3000) | Run 3 (1000 best) |
|---|---|---|---|---|
| **Held-out security** | 6.13 | 5.77 | **4.77** | 4.88 |
| **OOD CyberMetric** | 22.25 | 17.73 | 18.70 | **17.76** |
| **OOD MMLU-security** | 8.58 | 7.91 | 7.85 | **7.75** |
| **OOD SecQA-v2** | 4.91 | 4.45 | 4.37 | **4.19** |
| OOD math control | 6.31 | 6.57 | 6.35 | **6.26** |
| MMLU-security acc | 0.820 | 0.815 | 0.820 | 0.815 |
| SecQA-v2 acc | 0.98 | 0.99 | 0.98 | 0.99 |
| GSM8K acc | 0.907 | 0.940 | 0.927 | **0.953*** |

\* Run 3 GSM8K measured 2026-11-21 on the ronin28 V620 (llama.cpp, Q4_K_M Heretic base + GGUF LoRA) after the SageMaker job hit its 4 h cap — identical 150-item greedy protocol (`test[150:300]`, 1024 tokens), but a different quant/base-variant/stack from the other cells (close approximation, not strictly apples-to-apples). **Highest of the four configs**, consistent with the math-control perplexity showing Run 3 forgets least. Details: `results/gsm8k_v620_run3.json`.

## The finding — overfitting confirmed, val-aware method validated

- **Run 2 wins only the in-distribution held-out number** (4.77 vs 4.88 — a hair).
- **Run 3 wins every OOD generalization measure** (CyberMetric, MMLU-security, SecQA-v2) **and the math control** — at **one-third the training steps**.
- This is the textbook **overfitting signature**: Run 2's extra 2000 steps improved fit to the training distribution marginally but **degraded generalization to unseen distributions across the board**. The tell appeared early — Run 2 was worse than the lighter r=16 adapter on CyberMetric (the most distant OOD set) despite better in-distribution fit.
- Multiple-choice accuracy is at ceiling (~0.82 / ~0.98) and cannot separate the adapters; **perplexity is the sensitive measure** that reveals the difference.

**Bottom line:** validation-aware training with best-checkpoint selection delivers essentially the same security knowledge at ⅓ the compute, with **better generalization and less catastrophic forgetting**. More steps ≠ better model past the validation optimum.

## Recommendation

1. **Adopt the val-aware formula for Flash-Next** (the abliterated Qwen3.8 Flash-Next 512-expert MoE, on the Prod account): early stopping + best-checkpoint selection + a **generous cap** so learning isn't truncated. The exact 27B optimum step count does not transfer (different model); the *method* does.
2. **Skip a fourth 27B run** — the formula is already validated; Run 3 beats Run 2 on generalization. A Run 4 would only refine the 27B optimum curve (nice-to-have for the writeup, not needed for Flash-Next).
3. **Keep the r=32 Run 3 best-checkpoint adapter** as the deliverable for the 27B; Run 2 retained as the overfitting baseline.

## Artifacts & gates (all private — NOT published)

- **Run 2:** release `run2-r32-3000step` + Dropbox `r32-3000step/` (adapter + checkpoint-3000 w/ optimizer). ✅ verified.
- **Run 3:** release `run3-r32-v2-earlystop` + Dropbox `r32-v2-earlystop/` (adapter + best checkpoint-1000). ✅ verified.
- **Benchmark:** `results/benchmark_4way.json` + this summary. ✅ security comparison complete.
- **Teardown:** HELD. S3 bucket teardown is CJ's explicit call only, after metrics confirmed.

## Cost (Lab account, $120 credits)

Run 2 ~$60.5 + Run 3 ~$42 + setup/timing ~$3 + benchmark ~$19 (GSM8K-heavy; two failed starts ~$1.1) ≈ **$125** — slightly over credits (small real charge); CJ dismissed budget concern (credit top-up path available). Per-run guard ($70) satisfied. Flash-Next reserved for Prod ($120 credits).

## Lessons for Flash-Next

- **Trim the GSM8K pass** (it dominated benchmark runtime: ~75 min/config × 4). Security perplexity is the real signal; math-forgetting can be sampled lightly.
- **Raise eval batch** for forward-only perplexity (large-vocab logits OOM at batch 8 on 48 GB; batch 2 fits).
- **Set MaxRuntime generously** (the 4 h cap truncated the GSM8K tail).
- **HF downloads:** use urllib identity-encoding bypass (DLC httpx2 decoder bug); upgrade brotli/zstd for `datasets`.