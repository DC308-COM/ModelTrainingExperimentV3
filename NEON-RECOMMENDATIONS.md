# NEON Recommendations — Qwen3.8-27B LoRA on 3× Tesla V100 (32 GiB)

Audit date: 2026-12-14  
Target: `ModelTrainingExperimentV3` — Qwen3.8-27B continued pre-training (CPT) LoRA on `pluto` (3× 32 GiB Tesla V100, `sm_70`, PCIe, no NVLink, no native BF16/FlashAttention-2).

---

## 1. Blocking Logic & Procedural Errors (Fix Before Launch)

### 1.1 Neither existing trainer works for Qwen3.8-27B on 3× V100
- **`code/qlora_train_v2.py`** is hardcoded to single-GPU NF4 + **BF16** (`bnb_4bit_compute_dtype=torch.bfloat16`, `torch_dtype=torch.bfloat16`, `bf16=True`, `device_map="cuda"`). V100 (`sm_70`) lacks native BF16 (`bf16=True` fails), and the script has no multi-GPU sharding or v3 replay/holdout wiring.
- **`code/qlora_train_qwen4.py`** is hardcoded to **Qwen4-35B-A3B MoE** (`Qwen4MoeForConditionalGeneration`), whereas Qwen3.8-27B uses `Qwen3_5ForConditionalGeneration` (`code/qlora_train_v2.py`, `code/common.py`).
- **MLP target regex misses all 48 dense MLP layers on 27B:** `LORA_TARGETS` in `qlora_train_qwen4.py` matches `mlp\.shared_expert\.(?:gate|up|down)_proj`. Dense 27B uses `mlp.(gate|up|down)_proj` (no `shared_expert`), so running the v3 script on 27B skips every MLP projection.
- **Hardcoded BF16 in FSDP2:** `fsdp2_wrap()` sets `MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)` unconditionally, ignoring `--dtype fp16`.
- **Qwen4-only preflight aborts on 27B:**
  - `--ple-on-cpu` defaults to `True` → `apply_ple_cpu_hook()` raises `RuntimeError` because 27B has no `Qwen4MoeTextNGramEmbedding`.
  - `ram_preflight()` aborts if `MemAvailable < 76.3 GiB` (Qwen4's 128-shard PLE concat peak), which does not apply to 27B.
- **Multi-GPU silently defaults to `full_ft`:** `param_path = args.param_path or ("full_ft" if multi else "lora")` launches full fine-tuning on 3 GPUs unless `--param-path lora` is passed explicitly.
- **PEFT + FSDP2 wrap order is inverted:** `qlora_train_qwen4.py` calls `fsdp2_wrap()` (`checkpoint_wrapper` + `fully_shard`) *before* `SFTTrainer` applies `peft_config`. `checkpoint_wrapper` injects `_checkpoint_wrapped_module` into module paths, breaking the anchored `LORA_TARGETS` regex, and applying PEFT post-sharding leaves LoRA weights unmanaged by FSDP2. Apply `get_peft_model()` **before** `checkpoint_wrapper`/`fully_shard`, and omit `peft_config` from `SFTTrainer`.
- **DeepSpeed ZeRO-3 vs. FSDP2 mismatch:** `docs/VERIFICATION-PLAN.md` §10 and `docs/QWEN4-35B-TRAINING-PLAN.md` Stage 0 specify ZeRO-3 on pluto, but neither `scripts/v3-prep.sh` nor `code/requirements-qwen4.txt` installs `deepspeed`, and the trainer uses manual FSDP2.
- **Consider 4-bit NF4 + FP16 DDP for 27B on 3× V100:** NF4 was withdrawn solely because Qwen4-35B's fused 3D MoE experts and PLE table cannot be quantized (`bitsandbytes#1849`). Dense Qwen3.8-27B has neither. 4-bit NF4 with `bnb_4bit_compute_dtype=torch.float16` (~14–16 GB weights) fits on each V100 with DDP, avoiding PCIe-heavy FSDP2/ZeRO-3 all-gathers and FSDP2+FP16 `GradScaler` fragility. (Still smoke-test FP16 activation overflow on Qwen3.8 before committing.)
- **Tokens-per-step math on 3 GPUs:** `docs/VERIFICATION-PLAN.md` §4 lists `seq1024/b1/accum8` for V100, which on 3 ranks is `3 × 1 × 8 × 1024 = 24,576` tokens/step (3× target). `qlora_train_qwen4.py` resolves `grad_accum = round(8192 / 3072) = 3` → **9,216 tokens/step**. Either accept 9,216 (and log it) or adjust `seq_len`/`batch_size` intentionally.

### 1.2 Data & Evaluation Pipeline Errors
- **`scripts/v3_subset.py` OOMs host RAM:** Reads the entire 30.6 GB `combined_qwen4_corpus.jsonl` into `rows` and simultaneously reads the entire ~30 GB `combined_corpus.jsonl` into `rep` (~90–100+ GB Python RSS) even though `merge_qwen4.py` already globally shuffled the file with `seed=42`. Replace with streaming / reservoir sampling.
- **Train/val leakage & missing filters in `v3_subset.py`:**
  - `REPLAY` (`Qwen3.8-27B-2026-11-12/combined_corpus.jsonl`) is a subset of `SRC` (`combined_qwen4_corpus.jsonl`), and `v3_subset.py` does not deduplicate `rep` against `val` or `train`, nor filter `satellite`/`2600` or the 90-day pre-cutoff NVD CVE window (`2026-09-01..2026-11-19`) out of `rep` (or pre-cutoff CVEs out of `rows`).
  - `v3_subset.py` does not check for `MERGE_QWEN4_DONE`.
- **Broken handoff between `v3_subset.py` and `qlora_train_qwen4.py`:** `qlora_train_qwen4.py` has no `--val-corpus` argument. Feeding `v3_train.jsonl` as `--corpus` crashes `filter_holdout(..., abort_on_zero=True)` (because `satellite`/`2600` were already removed) and re-carves a second validation set out of `v3_train.jsonl` while ignoring `v3_val.jsonl`.
- **"General replay" is cybersecurity data:** D1/D4 specify 20% general replay to prevent catastrophic forgetting, but `REPLAY` points to the old cybersecurity corpus (`combined_corpus.jsonl`), not a general-domain corpus (e.g., FineWeb-Edu / Dolma / general instruction mix).
- **Weighted curriculum (D1) is unimplemented:** Neither `v3_subset.py` nor `qlora_train_qwen4.py` applies the planned shelf weights (3× `libsec`/`phrack`, 2× CVE/NVD/ATT&CK/CWE/`libcs`, etc.).
- **Base-variant mismatch vs. v2:** `scripts/v3-prep.sh` syncs `Qwen3.8-27B-Heretic-Abliterated-Uncensored`, whereas v2's benchmarked 27B baseline (`EXEC_SUMMARY.md`) was `huihui-ai/Huihui-Qwen3.8-27B-abliterated`. Re-baseline Heretic before comparing v3 against v2 metrics.

### 1.3 Trainer Runtime Bugs (`qlora_train_qwen4.py`, `sagemaker_entry_qwen4.py`, `v3-prep.sh`)
- **`eval_steps=100` vs. `save_steps=50` crashes `Trainer.__init__`:** With `load_best_model_at_end=True`, HuggingFace requires `save_steps % eval_steps == 0`.
- **`CadenceCallback` bugs:**
  1. `full_every=250` never runs at step 250 because `on_step_end` returns early when `global_step % eval_steps != 0` (`eval_steps=100` → only multiples of 500).
  2. Calling `trainer.evaluate()` inside `on_step_end` triggers `on_evaluate` for `EarlyStoppingCallback` before `last_general_ppl` is populated, and duplicates Trainer's own scheduled eval on the same step.
  3. `general_512 = val_ds.select(range(512))` is in-domain cybersecurity data, not a general-capability control set.
  4. `RouterLoadHook` never resets `self.counts` between evals (cumulative average dominated by early steps; attaches to 0 modules on dense 27B).
- **`TMaxTrainer` hardcodes `t_max = 2000`:** Breaks cosine decay and warmup fraction for 600-step or 1,000-step runs; `meta["max_steps"]` and `meta["early_stopped"]` also check uncapped `args.max_steps` instead of `eff_max_steps`.
- **FSDP2 checkpoint & multi-rank races:** `TrainableOnlySave` leaves full FSDP shards on disk; final `trainable_state_dict()` saves only rank-local DTensor shards; `shutil.rmtree` and final saves run on every rank without a `RANK == 0` guard or barrier.
- **CPU batch in `fused_head_gate()`:** `batch = next(iter(dl))` is not moved to CUDA before `trainer.model(**inputs)` in `--setup-only` / `--time-step`.
- **`sagemaker_entry_qwen4.py` overrides `full_ft` LR to `2e-4`:** Unconditionally passes `--lr str(hp.get("lr", "2e-4"))`, clobbering `2e-5` auto-LR for `full_ft`.
- **`scripts/v3-prep.sh` swallows kernel smoke failures:** The inline Python check catches `Exception` and exits 0.

---

## 2. Underutilized & Recent LoRA Optimization Techniques (2025–2026)

Your current recipe uses standard Kaiming/zero LoRA (`alpha=2r`, `dropout=0.05`, cosine decay, uniform LR across `A` and `B`). Several low-friction techniques—most already built into your pinned **`peft==0.22.0`**—directly address CPT convergence, rank scaling, and catastrophic forgetting:

### 2.1 Initialization & Parameterization (Built into `peft==0.22.0`)
1. **NoRA (`init_lora_weights="nora"`) — *New in PEFT 0.22.0* (arXiv:2608.31036):**
   - Normalizes each column of randomly initialized `A` along the rank axis while keeping `B = 0` (exact no-op at step 0).
   - **Why use it:** Zero extra trainable parameters, zero calibration cost, zero inference overhead, faster convergence, better training stability (helpful under FP16 on V100), and reduced catastrophic forgetting.
   - **Config note:** Set `lora_alpha = r` when using `init_lora_weights="nora"`.
2. **Astra (`init_lora_weights="astra"`) or EVA (`init_lora_weights="eva"`) — *Data-aware initialization*:**
   - **Astra (new in PEFT 0.22.0):** Runs a small calibration pass (`preprocess_astra`) to estimate output-activation covariance and initializes LoRA in the **tail-eigenvector** (lowest-variance) subspace—explicitly avoiding high-variance pretrained directions to preserve base capabilities.
   - **EVA (`EvaConfig(rho=2.0)`):** Uses activation SVD and automatically **redistributes rank across layers** under the same parameter budget (e.g., giving more rank to high-adaptation MLP/SSM layers and less to saturated layers). Very useful on hybrid 36-SSM / 12-attention architectures like Qwen3.8-27B where optimal rank differs by layer type.
3. **rsLoRA (`use_rslora=True`) — *Rank-Stabilized LoRA*:**
   - Scales updates by `alpha / sqrt(r)` instead of `alpha / r`. At higher ranks (`r=32` or `r=64`), standard `alpha / r` under-scales updates or requires retuning LR whenever `r` changes.
   - **Stability pre-flight check:** Recent multi-seed PEFT auditing (AACL 2026) shows effective adapter LR `lr_eff = lr * alpha / sqrt(r)` is the primary predictor of collapse—calibrate LR carefully if enabling `use_rslora=True` (typically lower `lr` or set `alpha = r` / `alpha = 2*sqrt(r)` so initial update magnitude matches your proven v2 baseline).
4. **Skip DoRA (`use_dora=True`) on V100:**
   - Naive DoRA materializes dense `BA` to compute row norms (heavy transient VRAM overhead on 32 GiB V100s), slows step time, and multi-seed audits (AACL 2026) found no consistent gain over well-tuned vanilla LoRA.

### 2.2 Optimization & Schedule
5. **LoRA+ (Asymmetric Learning Rates for `A` vs. `B`):**
   - Built into PEFT (`peft.optimizers.create_loraplus_optimizer`). Uses a higher LR on `B` than `A` (typically `loraplus_lr_ratio` = 4–8× for CPT; 16× is common for SFT).
   - Fixes the mathematical asymmetry where `A` and `B` need different step sizes for optimal feature learning, consistently accelerating convergence at zero VRAM cost.
6. **WSD (Warmup–Stable–Decay) LR Schedule instead of fixed Cosine `T_max`:**
   - Standard practice in late-2025/2026 CPT. Warm up (3–5%), hold a flat constant LR while monitoring validation/forgetting, then run a short cooldown decay (linear or 1-sqrt over the final 10–20% of steps) from the best plateau checkpoint.
   - Completely eliminates the cosine `T_max` guessing game (and fixes the `TMaxTrainer` bug) when early stopping determines the real horizon.
7. **LoRA Dropout = `0.0` during CPT (and light weight decay):**
   - With 40k+ diverse CPT chunks and <1 epoch of exposure (never repeating samples), `lora_dropout=0.05` adds noise without preventing memorization. Setting `lora_dropout=0.0` in Stage 1 CPT (saving `0.05` for multi-epoch Stage 2 SFT) speeds convergence and simplifies gradient checkpointing.
8. **Hybrid SSM / Attention LR Hygiene:**
   - On Qwen3.8-27B (36 DeltaNet + 12 full-attn), keeping LoRA on `self_attn`, `linear_attn`, and dense `mlp` is right, while keeping raw recurrent state scalars (`A_log`, `dt_bias`, `conv1d`) frozen (already your policy—keep it).
9. **LoRA-Pro (optional, higher complexity):**
   - Continuously adjusts the gradients of `A` and `B` at every optimization step to approximate the full fine-tuning gradient (unlike init-only LoRA-GA), improving convergence speed and final loss without materializing full-weight gradients at init.
   - Adds per-step `B^T B` and `A A^T` matrix inversions and extra compute—worth testing only after validating the zero-overhead NoRA + LoRA+ baseline.

### 2.3 Post-Training & Merging Techniques
10. **Checkpoint Averaging (SWA / Model Soups) before final export:**
    - Instead of shipping only a single noisy best checkpoint, average the LoRA weights of the top 3–5 validation checkpoints (or an EMA of the final cooldown checkpoints). Costs zero extra training/inference time and reliably improves OOD perplexity and reduces forgetting.
11. **Clean Two-Stage Adapter Hygiene (CPT → Merge → Fresh SFT LoRA):**
    - Merge the Stage 1 CPT LoRA into the BF16 base weights *before* Stage 2 SFT, then train a fresh, lower-rank SFT LoRA (`r=16–32`, `lora_dropout=0.05`, `lr=5e-5–1e-4`) on top—rather than continuing the same CPT adapter directly into SFT. This prevents CPT optimizer momentum/subspace saturation from fighting instruction-following updates.
12. **Real General-Domain Replay + Forgetting Eval:**
    - Swap `REPLAY` from the old cybersecurity corpus to a true general-domain mix (e.g., FineWeb-Edu + math/code/general chat) at 10–20%, and point the `>2%` forgetting hard-stop at a fixed general-domain validation set (e.g., 256–512 held-out FineWeb/GSM8K/MMLU-general texts), not `val_ds[:512]`.

> **Evidence caveat (multi-seed PEFT auditing):** Recent paired multi-seed audits (AACL 2026) found that most published LoRA variants fail to beat well-tuned vanilla LoRA consistently across architectures. Treat every LoRA modification above as a hypothesis to verify in a cheap 50–100 step paired pilot (`seed=42`, identical data) before committing to a full run.

---

## 3. Recommended Action Plan for 3× V100 27B LoRA

1. **Build a dedicated `code/lora_train_27b_v100.py`** (don't overload `qlora_train_qwen4.py`):
   - `Qwen3_5ForConditionalGeneration`, `LORA_TARGETS` covering `self_attn|linear_attn|mlp`.
   - Start with **4-bit NF4 + `fp16` compute + DDP across 3× V100** (fast, no PCIe weight all-gathers, ~18–22 GiB/card) as the primary path; keep FSDP2 `fp16` as fallback only if NF4+FP16 shows quant degradation.
   - Enable `init_lora_weights="nora"` (`lora_alpha=r`), `lora_dropout=0.0` for CPT, `create_loraplus_optimizer(loraplus_lr_ratio=4.0)`, and a WSD schedule.
2. **Fix `scripts/v3_subset.py`:** Stream/reservoir-sample without loading 60 GB into RAM, enforce `MERGE_QWEN4_DONE`, filter `HOLD` + 90-day pre-cutoff CVEs from *both* main and replay, deduplicate replay vs. val, and swap replay to a real general-domain corpus.
3. **Fix `scripts/v3-prep.sh`:** Make the `sm_70` kernel smoke test exit non-zero on failure, and add a 1-step FP16 forward/backward overflow check on the actual 27B model.
4. **Run a 50–100 step pilot on pluto** comparing vanilla LoRA vs. NoRA + LoRA+ on identical `seed=42` data before committing the full 600-step run, then average the top-3 cooldown checkpoints into the final adapter.


## 4. Citations (appended 2026-12-14 by Dix; URLs supplied by the author, verified HTTP 200 same day)

- AACL 2026 PEFT stability audit: *Auditing PEFT Claims: A Stability Probe Unifying Three LoRA-Variant Fragility Patterns* (Nov 2026) — https://aclanthology.org/2026.aacl-short.32.pdf
- NoRA: *Normalized Low-Rank Adaptation* (arXiv:2608.31036, Aug 2026) — https://arxiv.org/abs/2608.31036
- PEFT 0.22.0 release notes (NoRA #3908, Astra #3725, PaCA #3927) — https://github.com/huggingface/peft/releases
- LoRA-Pro: *Are Low-Rank Adapters Properly Optimized?* — https://openreview.net/forum?id=gTwRMU3lJ5

Per the author's own caveat and operator rule: treat every LoRA modification as a
hypothesis until a cheap paired pilot (seed 42, identical data, 50-100 steps)
confirms it on OUR stack. Author concessions recorded 2026-12-14: (a) dense-27B
full-FT unfreezes ~25B+ params (~200 GB fp32 AdamW) -> the two-arm capacity
comparison is physically impossible on 3xV100; single modern-LoRA smoke +
baselines on pluto, capacity question moved to Qwen4 on 4 cards; (b) frozen-suite
never evaluated and missing selection-hash gate conceded as real misses.
