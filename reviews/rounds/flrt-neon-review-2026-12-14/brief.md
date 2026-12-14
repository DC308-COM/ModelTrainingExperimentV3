# FLRT round — evaluate NEON-RECOMMENDATIONS.md and its associated files (2026-12-14)
You have READ-ONLY tools confined to the repo. Cite only files/lines you opened. Goal: verify NEON's claims and recommendations against the CURRENT code and public sources; classify each NEON item CORRECT (real, evidenced), WRONG (refuted), or JUDGMENT (operator tradeoff). Do not pad.
Context: Qwen4-35B-A3B MoE trainer (code/qlora_train_qwen4.py) + SageMaker entry + pluto 3xV100 fp16 smoke path for Qwen3.8-27B (dense hybrid). A prior closure round verified 22 findings (F-list) + 5 new defects; NEON overlaps some. Your job is NEON itself: are its blocking claims true of THIS tree, are its technique claims real (peft 0.22.0 / transformers 5.27.1 / torch 2.8), and which recommendations to adopt for (a) the free 27B v3 smoke and (b) the paid Qwen4 run?
ASKS: (1) verify each NEON section-1 blocking claim against current code (file:line; note any already fixed); (2) verify section-2 technique claims against peft/transformers/torch sources or papers (NoRA/Astra/EVA/rsLoRA/LoRA+/DoRA/WSD/dropout-0/LoRA-Pro): PRESENT/ABSENT + evidence + adoption recommendation with risk; (3) judge NEON's NF4+fp16 DDP proposal for dense 27B on 3xV100 vs fp16 FSDP2 (VRAM/PCIe/GradScaler/overflow); (4) judge NEON's data-pipeline claims (subset OOM, replay-is-security, leakage, weighted curriculum, base-variant mismatch); (5) flag anything NEON got WRONG or overstated; (6) ranked adoption list (max 8) for the smoke and for Qwen4 separately.
FILES VERBATIM FOLLOW (no elisions).

===== FILE NEON-RECOMMENDATIONS.md =====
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

===== FILE code/qlora_train_qwen4.py =====
"""
FSDP2 LoRA Qwen4 — Security-domain continued pretraining of Qwen4-35B-A3B-abliterated.
=====================================================================================

Filename legacy ("qlora"): NF4 WITHDRAWN (codex audit: bnb never quantizes the
fused 3D routed experts 32.2B nor PLE 20.5B — ~105 GB stays bf16, bnb#1849;
NF4+FSDP hybrids crash, bnb#2162). Path: bf16/fp16 + FSDP2.

CODEX FSDP RECIPE (2026-12-13, via coordinator; his full bus text to follow —
TODO(codex) marks the spots his snippet finalizes):
  * FSDP2 (torch fully_shard), wrap ONLY Qwen4MoeTextDecoderLayer — NOT vision
    blocks. Manual fully_shard step because the accelerate plugin cannot do
    ignored_params.
  * bf16 params + fp32 reduce via MixedPrecisionPolicy(param_dtype=bf16,
    reduce_dtype=fp32).
  * PLE: accelerate AlignDevicesHook(execution_device=cpu, io_same_device=True,
    offload=False) on the NGramEmbedding submodule; its params go into
    ignored_params of the containing layer's fully_shard so FSDP never shards
    the 38 GiB table. Default ON (mirrors llama.cpp design).
  * packing=True, packing_strategy='bfd', padding_free=False, NO custom
    collator; per_device_train_batch_size>=2 (bfd requirement).
  * activation_checkpointing=False in TrainingArguments + FSDP-side
    activation checkpointing=true (scaffold: checkpoint_wrapper on decoder
    layers before fully_shard; TODO(codex) confirm mechanism).
  * model load: device_map=None, dtype=bfloat16 (model_init_kwargs equivalent).
  * save_only_model=FALSE (coordinator override B: LoRA optimizer states are
    tiny ~0.7 GB at 82M trainables, so full optimizer/scheduler resume costs
    almost nothing — v2 resume fidelity wins over codex's snippet here).

COORDINATOR DECISION A (tokens, not sequences): hold TOKENS per optimizer
step at 8,192 (v2-equivalent). With packing: 4-rank → seq1024 b2 accum1;
2-rank → seq2048 b2 accum1; 1-rank → seq2048 b2 accum2. tokens/step logged
loudly. (Supersedes the earlier global-eff-32 flag — the invariant is TOKENS.)

COORDINATOR DECISION D (ignored_params): post-load there is ONE parameter
(ngram_embedding.weight); the 128 shard_N names exist ONLY in the safetensors
files and are concatenated at load (that concat IS the 76.3 GiB peak). The
gate prints the PLE module's named_parameters to confirm.

CJ DECISIONS (2026-12-13): keep UNCENSORED — no framing/refusal set (D6
default none). Runs PRIVATE-first; publish is CJ's per-run call. Recorded in
train_meta.json manifest (behavior_policy / release_posture).

D10 — EVAL ARCHITECTURE (CJ challenged generalization proof):
  * val 2k same-distribution chunks = EARLY-STOP SIGNAL ONLY, never cited as
    generalization (labeled val_role in manifest).
  * Generalization suite FROZEN BEFORE TRAINING (sha256 manifest committed):
    (i) public OOD (CyberMetric/MMLU-sec/SecQA-v2/GSM8K/MATH-subset);
    (ii) ~500 novel-reasoning probes from TWO WHOLE SHELVES EXCLUDED FROM
    TRAINING (--holdout-shelves, default satellite_corpus + digest2600);
    (iii) ~200 TIME-HOLDOUT NVD/CVE items published AFTER corpus cutoff
    (2026-11-19, the verified nvd build date) — genuinely unseen;
    (iv) decontamination: 13-gram overlap of every eval item vs the training
    texts, drop overlaps, log counts (--frozen-eval + --frozen-eval-sha256).
  * Factual-recall probe from TRAINED sources is reported as MEMORIZATION,
    not generalization (separate suite).
  Synthesis generation itself is later (teacher endpoint); this file wires
  --holdout-shelves filtering + --frozen-eval load/verify + decontam now.
  * HOST-RAM PREFLIGHT: abort before load if MemAvailable < 76.3 GiB
    (PLE 128-shard concat hazard, transformers#51981). pluto today (~18 GiB
    available) must free RAM first — expected abort, not a bug.

RUN A LORA (coordinator decision, superseding D2-default-ON):
  * Expert LoRA default OFF — peft#4161 OPEN: target_parameters +
    FSDP-sharded experts crashes on DTensor/baddbmm. --lora-target-parameters
    kept for Run B ONLY, once that issue is resolved.
  * target_modules at r=64, alpha=128 → ~82M trainable (expected-trainable
    pre-wrap check updated; codex exact Linear dims ×2 vs r32's 41.02M).
  * Explicit anchored regex — NEVER all-linear (peft#4247); suffix lists
    unsafe (MTP contains self_attn.q_proj).

COORDINATOR DECISIONS still in force:
  * Ceiling 1000 (Run 3 best at its 1000 cap). --time-step trims if $/step demands.
  * D3 adopted: seq 2048 + packing (FA2 varlen doc-boundary masking) on bf16
    paths; V100/fp16 stays seq 1024 / no packing (no bf16/varlen there).
  * D1: 20% general replay mixed TRAINER-SIDE (telesto merge excludes
    combined* files) — --replay-corpus must be wired into the training
    channel. LR re-warm ~3% (warmup_ratio 0.03) then cosine.
  * Per-domain val perplexity via corpus 'source' tag (dict eval_dataset).
    Expect a dip before improvement — patience NOT tightened (3, thr 0.0).
  * D5 (SFT 8-12k high-fit, self-distill) is Stage-2 data prep, not this file.
  * Single-card RunPod (--no-fsdp): device_map=cuda + same PLE hook, bf16,
    seq 2048 packing batch 2 accum 4 — SCAFFOLD, codex validating VRAM math;
    hold final defaults until his message.

KEPT from v2: val-aware early stop (eval/save 50, patience 3),
load_best_model_at_end, best-checkpoint-in-tar, CheckpointConfig
LocalPath=/opt/ml/checkpoints (NOT reserved /opt/ml/model), resume logic,
seed 42, lr 2e-4 cosine, dropout 0.05.

GATES: --setup-only / --time-step (timed micro-steps → steps→hours→$ at
--hourly-rate default 15.0; $197.60 ≈ 13 h). NEVER commit steps blind.
Nothing launches until CJ picks compute; AWS quotas PENDING.
"""

import argparse
import json
import math
import os
import re
import resource
import shutil
import statistics
import time

import torch
from datasets import concatenate_datasets, load_dataset
from transformers import (
    AutoTokenizer,
    Qwen4MoeForConditionalGeneration,  # transformers>=5.26.0 (pinned 5.27.1)
    EarlyStoppingCallback,
    TrainerCallback,
    set_seed,
)
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer


# =============================================================================
# CONFIGURATION CONSTANTS
# =============================================================================

MODEL_PATH = os.environ.get("WSP_MODEL", "/opt/ml/input/data/base_model")

LORA_TARGETS = (
    r"^model\.language_model\.layers\.\d+\."
    r"(?:self_attn\.(?:q|k|v|o)_proj"
    r"|linear_attn\.(?:in_proj_a|in_proj_b|in_proj_qkv|in_proj_z|out_proj)"
    r"|mlp\.shared_expert\.(?:gate|up|down)_proj)$"
)

FORBIDDEN_IN_TARGETS = (
    "experts", "ple", "visual", "lm_head", "embed_tokens",
    "mtp", "nextn", "hyper_connection", "ngram",
)

# Run B ONLY (peft#4161 OPEN: target_parameters + FSDP-sharded experts crashes
# on DTensor/baddbmm). Names shard-verified; TODO(codex) semantics confirmation.
EXPERT_PARAM_TARGETS = (
    r"^model\.language_model\.layers\.\d+\.mlp\.experts\.(gate_up_proj|down_proj)$"
)

# Codex: wrap ONLY this class (text decoder layers), never vision blocks.
EXPECTED_WRAP_CLS = "Qwen4MoeTextDecoderLayer"
RAM_PREFLIGHT_GIB = 76.3  # PLE concat hazard (transformers#51981)

# Decision A: invariant is TOKENS per optimizer step (v2-equivalent), not
# sequence counts. seq/batch/accum resolved to hit this across rank counts.
TARGET_TOKENS_PER_STEP = 8192

# D10 holdout: shelf-name → corpus 'source' tag. Verified from shelf files:
# satellite_corpus.jsonl→source "satellite"; digest2600_corpus.jsonl→source
# "2600" (NON-OBVIOUS — a naive stem filter would hold out nothing). The
# zero-match abort below catches any future name→source mismatch loudly.
HOLDOUT_SOURCE_ALIASES = {
    "satellite_corpus": "satellite",
    "satellite": "satellite",
    "digest2600_corpus": "2600",
    "digest2600": "2600",
    "2600": "2600",
}
DEFAULT_HOLDOUT_SHELVES = "satellite_corpus,digest2600"
DECONTAM_NGRAM = 13  # D10-iv: 13-gram overlap (GPT-3-style decontamination)
# Cutoff VERIFIED 2026-12-13: nvd_corpus.jsonl mtime = 2026-11-19 02:59 (build
# date); max CVE year 2026 (CVE-2026-190124). The text has NO per-CVE publication
# date (grepped dates are incidental description content, e.g. 2038 epoch bugs),
# so the BUILD DATE is the authoritative knowledge cutoff. Time-holdout items
# must be published STRICTLY AFTER this (Nov 20..Dec 13 ≈ 3.5 weeks of material).
CORPUS_CUTOFF = "2026-11-19"  # time-holdout boundary (D10-iii), ENFORCED on load

# Codex fix 1: hook the WRAPPER class (not the nn.Embedding child); ignored_params
# are nn.Parameter OBJECTS whose names end in this suffix. VERIFIED: PLE weights
# live on layers.1 (shard-1 header); config ple_layer_ids=[2] is 1-INDEXED, so the
# device_map is derived from WEIGHT NAMES, not config (naive config use → OOM).
PLE_WRAPPER_CLS = "Qwen4MoeTextNGramEmbedding"
PLE_PARAM_SUFFIX = ".ngram_embedding.weight"
# Codex fix 4 (RE-MEASURED on the seeded split; the earlier >=4-run rule is
# WITHDRAWN — it dropped 27-31% of CLEAN disjoint chunked-book items, max shared
# run 364+). Final thresholds:
DECONTAM_DROP_RATE = 0.5        # HARD DROP overlap_rate >= 0.5
DECONTAM_DROP_RUN = 100         # HARD DROP max-consecutive-run >= 100
DECONTAM_QUARANTINE_RATE = 0.1  # rate in [0.1,0.5) → quarantine (manual review)
DECONTAM_QUARANTINE_RUN = 50    # run in [50,100) → quarantine
# Paraphrase = embedding NN, OFFLINE pre-flight (NOT on the tight GPU). MinHash
# over 13-grams is a VERBATIM detector, not paraphrase (optional, 5-word shingles).
PARAPHRASE_DROP = 0.9           # top-1 cosine >= 0.9 → drop
PARAPHRASE_QUARANTINE = 0.85    # 0.85–0.90 → quarantine; <0.85 keep

RANK = int(os.environ.get("RANK", "0"))
WORLD = int(os.environ.get("WORLD_SIZE", "1"))


def rprint(*a, **kw):
    if RANK == 0:
        print(*a, **kw, flush=True)


def host_ram_gib():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # KB→GiB
    avail = None
    try:
        for ln in open("/proc/meminfo"):
            if ln.startswith("MemAvailable:"):
                avail = int(ln.split()[1]) / 2**20
                break
    except OSError:
        pass
    return peak, avail


def ram_preflight():
    """Codex: abort BEFORE load if host RAM can't survive the PLE concat peak."""
    _, avail = host_ram_gib()
    if avail is not None and avail < RAM_PREFLIGHT_GIB:
        raise RuntimeError(
            "HOST-RAM PREFLIGHT ABORT: MemAvailable %.1f GiB < %.1f GiB needed "
            "for the PLE 128-shard concat load peak (transformers#51981). Free "
            "host RAM (pluto: stop strata + win11 VM) or load PLE straight to "
            "CPU before retrying." % (avail, RAM_PREFLIGHT_GIB))
    rprint("RAM_PREFLIGHT ok MemAvailable=%.1f GiB (need %.1f)"
           % (avail if avail is not None else -1, RAM_PREFLIGHT_GIB))


def report_targets(model, lora_r):
    """Linear-target verification + expected trainable from dims (pre-wrap;
    FSDP shards make post-wrap numel sums per-rank). r64 → ~82M (codex)."""
    mods = dict(model.named_modules())
    matched = [n for n in mods if re.fullmatch(LORA_TARGETS, n)]
    bad = [n for n in matched if any(f in n for f in FORBIDDEN_IN_TARGETS)]
    if bad:
        raise RuntimeError("LoRA regex matched forbidden modules: %s" % bad[:5])
    if not matched:
        raise RuntimeError("LoRA regex matched ZERO modules — layout surprise.")
    cats = {
        "self_attn": sum(1 for n in matched if ".self_attn." in n),
        "linear_attn": sum(1 for n in matched if ".linear_attn." in n),
        "shared_expert": sum(1 for n in matched if ".shared_expert." in n),
    }
    expected = 0
    for n in matched:
        m = mods[n]
        if hasattr(m, "in_features") and hasattr(m, "out_features"):
            expected += (m.in_features + m.out_features) * lora_r
    rprint("TARGETS matched=%d breakdown=%s expected_linear_trainable_at_r%d=%d"
           % (len(matched), json.dumps(cats), lora_r, expected))
    mtp_names = [n for n in mods if ("mtp" in n or "nextn" in n) and n.count(".") <= 4]
    rprint("MTP module roots (must NOT be under language_model.layers.N): %s"
           % (mtp_names[:8] or "none found"))
    return matched, expected


def report_expert_params(model, lora_r):
    """Run B only — verify the expert pattern hits real fused tensors."""
    hits = [(n, tuple(p.shape)) for n, p in model.named_parameters()
            if re.fullmatch(EXPERT_PARAM_TARGETS, n)]
    if not hits:
        raise RuntimeError("expert target_parameters enabled but ZERO params matched")
    rprint("EXPERT_LORA params_matched=%d shapes=%s r=%d (Run B only; peft#4161 "
           "must be resolved first)" % (len(hits), sorted({s for _, s in hits}), lora_r))
    return hits


def apply_full_ft_mask(model):
    """Roundtable Run A: FULL-FT of self_attn + linear_attn + shared_expert via
    freeze-mask (NO peft). Freeze ALL params, unfreeze the targeted modules'
    weights. Returns (per_module_counts, total_trainable). codex expects ~132M;
    verified from dims (sum in*out) at startup. LR 2e-5 (range 1e-5..3e-5),
    optimizer ~1 GB → keeps 1xA100 feasible. The peft r64 path stays as a flag.
    Run B = ESFT-style top-K selective expert full-FT (arXiv:2407.01906): one
    routing pass over the CPT corpus → top 8-16 security-active experts/layer +
    shared, router frozen, bypasses peft#4161; 2+ cards only, gated on the
    factual probe. NOT implemented here (separate path)."""
    mods = dict(model.named_modules())
    targets = [n for n in mods if re.fullmatch(LORA_TARGETS, n)]
    if not targets:
        raise RuntimeError("full_ft mask matched ZERO modules — layout surprise")
    bad = [n for n in targets if any(f in n for f in FORBIDDEN_IN_TARGETS)]
    if bad:
        raise RuntimeError("full_ft mask matched forbidden modules: %s" % bad[:5])
    for p in model.parameters():
        p.requires_grad_(False)
    per_module, total = {}, 0
    for n in targets:
        cnt = 0
        for p in mods[n].parameters(recurse=False):
            p.requires_grad_(True)
            cnt += p.numel()
        per_module[n] = cnt
        total += cnt
    dim_total = sum(mods[n].in_features * mods[n].out_features for n in targets
                    if hasattr(mods[n], "in_features") and hasattr(mods[n], "out_features"))
    fam = {"self_attn": 0, "linear_attn": 0, "shared_expert": 0}
    for n, c in per_module.items():
        if ".self_attn." in n:
            fam["self_attn"] += c
        elif ".linear_attn." in n:
            fam["linear_attn"] += c
        elif ".shared_expert." in n:
            fam["shared_expert"] += c
    rprint("FULL_FT_MASK modules=%d trainable=%d dim_check(in*out)=%d per_family=%s "
           "(codex expects ~132M total)" % (len(targets), total, dim_total, json.dumps(fam)))
    if total == 0 or total != dim_total:
        raise RuntimeError("full_ft trainable mismatch: mask=%d dims=%d — abort" % (total, dim_total))
    # Recurrent-state params (A_log/dt_bias/conv1d) must stay frozen (SSM
    # stability) — they are outside LORA_TARGETS, assert none got unfrozen.
    recurrent_trainable = [n for n, p in model.named_parameters()
                           if p.requires_grad and is_recurrent_param(n)]
    if recurrent_trainable:
        raise RuntimeError("full_ft unfroze recurrent-state params: %s" % recurrent_trainable[:5])
    rprint("FULL_FT_MASK recurrent-state params frozen OK (A_log/dt_bias/conv1d); "
           "trainable=%d (expected ~%d)" % (total, FULL_FT_TRAINABLE_EXPECTED))
    return per_module, total


def trainable_state_dict(model):
    """State dict of ONLY requires_grad params (full-FT delivery is the trained
    module weights, mergeable into the frozen base at serve time — NOT the
    113 GB full model). TODO(codex): under FSDP2 sharded params this needs a
    full gather (summon_full_params / DTensor full_tensor) before extraction;
    on single-card (--no-fsdp) params are already full. Scaffold returns the
    local view; codex confirms the FSDP2 gather mechanics."""
    return {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}


def ple_wrapper_modules(model):
    """Codex fix 1: hook the WRAPPER class Qwen4MoeTextNGramEmbedding (module
    path ...ple.ple_embedding), NOT the nn.Embedding child (...ngram_embedding)."""
    mods = []
    for n, m in model.named_modules():
        if type(m).__name__ == PLE_WRAPPER_CLS or n.endswith(".ple_embedding"):
            mods.append((n, m))
    return mods


def ple_ignored_param_objects(model):
    """Codex fix 1: fully_shard needs nn.Parameter OBJECTS, not name strings.
    Post-load there is ONE concatenated ngram_embedding.weight per PLE layer."""
    return {p for name, p in model.named_parameters() if name.endswith(PLE_PARAM_SUFFIX)}


def apply_ple_cpu_hook(model, append=False):
    """Codex recipe: AlignDevicesHook(execution_device=cpu, io_same_device=True,
    offload=False) on the WRAPPER class. Returns ignored param OBJECTS for
    fully_shard (FSDP must never shard the 38 GiB table). Gate prints PLE
    named_parameters + shapes to confirm ONE concatenated weight. append=True
    re-attaches after trl patches root forward (codex fused-head note)."""
    from accelerate.hooks import AlignDevicesHook, add_hook_to_module
    mods = ple_wrapper_modules(model)
    if not mods:
        raise RuntimeError("No %s wrapper module found — layout surprise" % PLE_WRAPPER_CLS)
    detail = []
    for n, m in mods:
        m.to("cpu")
        add_hook_to_module(m, AlignDevicesHook(
            execution_device=torch.device("cpu"), io_same_device=True, offload=False),
            append=append)
        for pn, p in m.named_parameters():
            detail.append("%s.%s shape=%s" % (n, pn, tuple(p.shape)))
    ignored = ple_ignored_param_objects(model)
    rprint("PLE_HOOK wrapped %d module(s) class=%s append=%s; ignored_param OBJECTS=%d:\n  %s"
           % (len(mods), PLE_WRAPPER_CLS, append, len(ignored), "\n  ".join(detail)))
    if not ignored:
        raise RuntimeError("PLE hook found no %s params — ignored_params would be "
                           "EMPTY → FSDP shards the table → OOM" % PLE_PARAM_SUFFIX)
    return ignored


def discover_ple_layers(model_path):
    """Derive PLE layer indices from WEIGHT NAMES (index json or shard headers),
    NOT config ple_layer_ids (1-indexed [2]; weights are 0-indexed layers.1 —
    VERIFIED from shard-1 header). Naive config use offloads the wrong layer → OOM."""
    import glob
    import struct
    names = []
    idx = os.path.join(model_path, "model.safetensors.index.json")
    if os.path.exists(idx):
        names = list(json.load(open(idx))["weight_map"].keys())
    else:
        for p in sorted(glob.glob(os.path.join(model_path, "model-*.safetensors"))):
            with open(p, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                names += [k for k in json.loads(f.read(n)) if k != "__metadata__"]
    layers = set()
    for k in names:
        if ".ple." in k:
            m = re.search(r"layers\.(\d+)\.", k)
            if m:
                layers.add(int(m.group(1)))
    return sorted(layers)


def assert_merge_complete(corpus_path, marker=None):
    """Codex fix 6: holdout/decontam/frozen-manifest/training must ALL abort until
    the MERGE_QWEN4 DONE marker exists (merge still writing → partial corpus)."""
    cands = ([marker] if marker else []) + [
        os.path.join(os.path.dirname(os.path.abspath(corpus_path)), "MERGE_QWEN4_DONE"),
        corpus_path + ".done",
    ]
    found = next((c for c in cands if c and os.path.exists(c)), None)
    if not found:
        raise RuntimeError(
            "MERGE GATE ABORT: no MERGE_QWEN4_DONE marker for %s (looked: %s). The "
            "telesto merge is still writing; holdout/decontam/frozen-manifest/training "
            "must wait. Place the sentinel in the corpus channel after MERGE_QWEN4 DONE."
            % (corpus_path, cands))
    rprint("MERGE_GATE ok marker=%s" % found)


def selection_hash(texts):
    """Canonical order-independent hash of selected train+replay texts (sorted-text
    sha256). Matches eval/scoring.py selection_hash. Shuffle-invariant."""
    import hashlib
    h = hashlib.sha256()
    for t in sorted(texts):
        h.update(t.encode("utf-8")); h.update(b"\n")
    return h.hexdigest()


def assert_selection_hash(train_texts, audited_hash):
    """HARD GATE (coordinator): the frozen audit must bind to the EXACT training
    selection. Abort if the loaded train+replay hash != the audited hash. No
    launch until audit_v2 matches the real (weighted-sampler + Wikipedia-replay)
    selection."""
    actual = selection_hash(train_texts)
    if not audited_hash:
        rprint("SELECTION_GATE WARNING: no --audited-selection-hash; audit not bound "
               "to selection (actual=%s). Set it before launch." % actual)
        return actual
    if actual != audited_hash:
        raise RuntimeError(
            "SELECTION GATE ABORT: loaded selection hash %s != audited %s. The frozen "
            "audit does not match the training data (sampler/replay changed?). Re-run "
            "decontam+paraphrase on the real selection (audit_v2) and bind its hash "
            "before launch." % (actual, audited_hash))
    rprint("SELECTION_GATE ok hash=%s (audit bound to selection)" % actual)
    return actual


def fsdp2_wrap(model, ignored_params):
    """Codex recipe: manual FSDP2 fully_shard — accelerate plugin cannot do
    ignored_params. Wrap ONLY text decoder layers (never vision blocks),
    bf16 params + fp32 reduce, activation checkpointing on the wrapped units.

    TODO(codex): his full snippet finalizes (a) ignored_params exact names
    (shard headers show ngram_embedding.shard_0..127.weight — his text says
    {ngram_embedding.weight}), (b) checkpoint_wrapper vs plugin AC flag,
    (c) Trainer/accelerate handoff so prepare() does NOT re-wrap the model.
    """
    from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        checkpoint_wrapper, CheckpointImpl)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    mods = dict(model.named_modules())
    layers = [(n, m) for n, m in mods.items()
              if re.fullmatch(r"model\.language_model\.layers\.\d+", n)]
    if not layers:
        raise RuntimeError("No language_model.layers.N modules found for FSDP wrap")
    cls_names = {type(m).__name__ for _, m in layers}
    rprint("FSDP2 wrap classes=%s (codex expects %s; vision blocks NOT wrapped)"
           % (sorted(cls_names), EXPECTED_WRAP_CLS))
    n_ignored = 0
    for n, layer in layers:
        # FSDP2 fully_shard(ignored_params=...) takes nn.Parameter OBJECTS.
        # Collect THIS layer's ngram_embedding params directly from the live
        # module (robust to the name-vs-object API question; TODO(codex) confirm).
        ign_objs = {p for pn, p in layer.named_parameters() if pn.endswith(PLE_PARAM_SUFFIX)}
        n_ignored += len(ign_objs)
        # TODO(codex): confirm AC mechanism — args gradient_checkpointing=False,
        # FSDP-side AC=true per recipe; checkpoint_wrapper is the manual equivalent.
        wrapped = checkpoint_wrapper(layer, checkpoint_impl=CheckpointImpl.NO_REENTRANT)
        mods_parent = model
        *path, last = n.split(".")
        for part in path:
            mods_parent = getattr(mods_parent, part)
        setattr(mods_parent, last, wrapped)
        fully_shard(wrapped, mp_policy=mp, ignored_params=ign_objs or None)
    fully_shard(model, mp_policy=mp)
    rprint("FSDP2 wrapped %d decoder layers + root (bf16 param / fp32 reduce); "
           "ignored_params objects=%d (PLE ngram, left unsharded on CPU)"
           % (len(layers), n_ignored))
    return model


def build_val_by_domain(val_ds, min_per_domain=20):
    """Per-domain val perplexity grouped by corpus 'source' shelf tag.
    Dict eval_dataset → eval_val_<domain>_loss. Tiny domains pool to val_misc.
    TODO(gate): confirm TRL 1.20 SFTTrainer accepts dict eval_dataset."""
    if "source" not in val_ds.column_names:
        rprint("VAL no 'source' column — single aggregate val set only")
        return val_ds
    groups = {}
    for i, s in enumerate(val_ds["source"]):
        groups.setdefault(s or "unknown", []).append(i)
    out, misc = {}, []
    for s, idxs in sorted(groups.items()):
        if len(idxs) >= min_per_domain:
            out["val_%s" % re.sub(r"[^a-z0-9_]", "_", s.lower())] = val_ds.select(idxs)
        else:
            misc.extend(idxs)
    if misc:
        out["val_misc"] = val_ds.select(sorted(misc))
    rprint("VAL per-domain sets: %s" % json.dumps({k: len(v) for k, v in out.items()}))
    return out


# =============================================================================
# D10 — HOLDOUT FILTERING, DECONTAMINATION, FROZEN EVAL
# =============================================================================

def resolve_holdout_sources(spec):
    """Map shelf-name tokens to corpus 'source' tags via the verified alias map.

    Returns (source_set, token_to_source). Unknown tokens fall back to the
    stem (strip _corpus/.jsonl); the zero-match abort in filter_holdout catches
    a wrong mapping loudly rather than silently holding out nothing.
    """
    token_to_source = {}
    for tok in (s.strip() for s in spec.split(",") if s.strip()):
        if tok in HOLDOUT_SOURCE_ALIASES:
            src = HOLDOUT_SOURCE_ALIASES[tok]
        else:
            src = re.sub(r"(_corpus)?(\.jsonl)?$", "", tok)
        token_to_source[tok] = src
    return set(token_to_source.values()), token_to_source


def filter_holdout(ds, source_set, token_to_source, label, abort_on_zero=True):
    """Drop rows whose 'source' is a holdout shelf. D10-ii: whole shelves
    excluded from training so novel-reasoning probes synthesized from them are
    genuinely unseen. Arrow-efficient (unique + batched filter, no full-column
    Python materialization). Returns (filtered_ds, per_source_presence)."""
    if "source" not in ds.column_names:
        raise RuntimeError("holdout requires a 'source' column in the %s corpus" % label)
    present = set(ds.unique("source"))
    presence = {s: (s in present) for s in source_set}
    if abort_on_zero:
        for tok, src in token_to_source.items():
            if src not in present:
                raise RuntimeError(
                    "HOLDOUT ABORT: shelf %r (source %r) matched ZERO rows in the "
                    "%s corpus — name→source mapping is wrong, holdout would be "
                    "SILENT and leak into training. Distinct sources present: %s"
                    % (tok, src, label, sorted(str(s) for s in present)[:40]))
    before = len(ds)
    filtered = ds.filter(lambda ex: ex["source"] not in source_set)
    rprint("HOLDOUT %s: excluded %d/%d rows; source presence %s"
           % (label, before - len(filtered), before, json.dumps(presence)))
    return filtered, presence


def filter_pre_cutoff_ids(ds, id_set, label):
    """Roundtable D10: exclude the 90-day PRE-cutoff window (2026-09-01..cutoff)
    from training so it can be a time-holdout TEST set. nvd-source rows whose
    text contains any window CVE ID are dropped. Row-level + conservative: a row
    chunks multiple CVEs, so dropping a row that contains ANY window CVE may also
    remove a few non-window CVEs — acceptable (over-exclusion beats leakage).
    Pub dates come from NVD (the shelf text has none); id_set is the fetched
    window ID list. Returns (filtered_ds, excluded_count)."""
    if not id_set or "source" not in ds.column_names:
        return ds, 0
    cve_re = re.compile(r"CVE-\d{4}-\d+")
    before = len(ds)

    def keep(ex):
        if ex.get("source") != "nvd":
            return True
        return not any(c in id_set for c in cve_re.findall(ex.get("text", "")))

    filtered = ds.filter(keep)
    excluded = before - len(filtered)
    rprint("PRE_CUTOFF_EXCLUDE %s: dropped %d/%d nvd rows containing window CVE IDs "
           "(|window ids|=%d)" % (label, excluded, before, len(id_set)))
    return filtered, excluded


def _grams(words, n):
    return zip(*(words[i:] for i in range(n)))


def _hash_gram(g):
    import hashlib
    return int.from_bytes(hashlib.blake2b(" ".join(g).encode("utf-8"),
                                          digest_size=8).digest(), "big")


def _normalize(text):
    """Codex fix 4: lowercase, strip punctuation, collapse whitespace."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def build_train_ngram_index(train_texts, n=DECONTAM_NGRAM):
    """Codex fix 4: normalized 13-word grams over the CONCATENATED text stream
    (not per-row). Index over the SELECTED training text (40k + replay) — a
    full-file index would be ~4.2B grams. Documented in the frozen manifest.
    Memory: tens of millions of 8-byte int hashes (~1-2 GB); run offline on
    RAM-tight hosts."""
    stream = _normalize(" ".join(train_texts))
    words = stream.split()
    idx = set()
    if len(words) >= n:
        idx.update(_hash_gram(g) for g in _grams(words, n))
    return idx


def _max_run(flags):
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return best


def decontaminate(eval_items, train_index, n=DECONTAM_NGRAM):
    """D10-iv (codex RE-MEASURED thresholds; the any-hit and >=4-run rules are
    withdrawn — they false-positived on clean disjoint chunked-book text).

    Per item: normalized n-grams, overlap_rate = matched/total, max consecutive
    matching run. HARD DROP rate>=0.5 OR run>=100; QUARANTINE rate in [0.1,0.5)
    OR run in [50,100); KEEP rate<0.1 (rate+run logged). Items <n words dropped.
    Returns (kept, quarantined, dropped, stats) with both distributions printed.
    Paraphrase (embedding NN) is a SEPARATE offline pre-flight, not here."""
    kept, quarantined, dropped = [], [], []
    rates, runs = [], []
    for item in eval_items:
        txt = item.get("text") or item.get("question") or item.get("input") or ""
        words = _normalize(txt).split()
        if len(words) < n:
            dropped.append(dict(item, _decontam="too_short", _words=len(words)))
            continue
        grams = list(_grams(words, n))
        flags = [_hash_gram(g) in train_index for g in grams]
        matched = sum(flags)
        rate = matched / len(grams)
        run = _max_run(flags)
        rates.append(rate)
        runs.append(run)
        rec = dict(item, _overlap_rate=round(rate, 4), _max_run=run)
        if rate >= DECONTAM_DROP_RATE or run >= DECONTAM_DROP_RUN:
            rec["_decontam"] = "hard_drop"
            dropped.append(rec)
        elif rate >= DECONTAM_QUARANTINE_RATE or run >= DECONTAM_QUARANTINE_RUN:
            rec["_decontam"] = "quarantine"
            quarantined.append(rec)
        else:
            rec["_decontam"] = "keep"
            kept.append(rec)

    def dist(vals):
        if not vals:
            return {}
        s = sorted(vals)
        return {"min": round(s[0], 4), "p50": round(s[len(s) // 2], 4),
                "p90": round(s[int(len(s) * 0.9)], 4), "max": round(s[-1], 4)}

    stats = {"eval_total": len(eval_items), "kept": len(kept),
             "quarantined": len(quarantined), "hard_dropped": len(dropped),
             "ngram": n, "index_scope": "SELECTED training text (40k+replay), concatenated stream",
             "overlap_rate_dist": dist(rates), "max_run_dist": dist(runs),
             "thresholds": {"drop_rate": DECONTAM_DROP_RATE, "drop_run": DECONTAM_DROP_RUN,
                            "quarantine_rate": DECONTAM_QUARANTINE_RATE,
                            "quarantine_run": DECONTAM_QUARANTINE_RUN}}
    rprint("DECONTAM %s" % json.dumps(stats))
    return kept, quarantined, dropped, stats


def paraphrase_preflight(eval_items, train_texts, model_name="sentence-transformers/all-MiniLM-L6-v2",
                         drop=PARAPHRASE_DROP, quarantine=PARAPHRASE_QUARANTINE):
    """OFFLINE embedding-NN paraphrase guard (codex: NOT on the tight GPU).
    Encode the selected training texts once, L2-normalize, IndexFlatIP; each eval
    item top-1 cosine >=drop → drop, [quarantine,drop) → quarantine, else keep.
    Logs score + matched row id. Truncation to the model window is stated in the
    manifest. Requires sentence-transformers + faiss (offline env, not the GPU
    freeze). Returns (kept, quarantined, dropped, stats). Scaffold: run before
    training on a CPU box; wire results into the frozen manifest."""
    try:
        import faiss
        import numpy as np
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise RuntimeError("paraphrase_preflight needs sentence-transformers + faiss "
                           "(offline env): %s" % e)
    enc = SentenceTransformer(model_name)
    window = enc.max_seq_length
    tr = enc.encode(train_texts, normalize_embeddings=True, batch_size=256,
                    show_progress_bar=False, convert_to_numpy=True)
    index = faiss.IndexFlatIP(tr.shape[1])
    index.add(np.asarray(tr, dtype="float32"))
    kept, quarantined, dropped = [], [], []
    scores = []
    for item in eval_items:
        txt = item.get("text") or item.get("question") or item.get("input") or ""
        q = enc.encode([txt], normalize_embeddings=True, convert_to_numpy=True)
        d, i = index.search(np.asarray(q, dtype="float32"), 1)
        score, row = float(d[0][0]), int(i[0][0])
        scores.append(score)
        rec = dict(item, _paraphrase_cos=round(score, 4), _matched_row=row)
        if score >= drop:
            rec["_paraphrase"] = "drop"; dropped.append(rec)
        elif score >= quarantine:
            rec["_paraphrase"] = "quarantine"; quarantined.append(rec)
        else:
            rec["_paraphrase"] = "keep"; kept.append(rec)
    stats = {"model": model_name, "window_truncation": window, "eval_total": len(eval_items),
             "kept": len(kept), "quarantined": len(quarantined), "dropped": len(dropped),
             "cos_dist": {"min": round(min(scores), 4), "max": round(max(scores), 4)} if scores else {}}
    rprint("PARAPHRASE_PREFLIGHT %s" % json.dumps(stats))
    return kept, quarantined, dropped, stats


def load_frozen_eval(path, expected_sha256=None):
    """Load the frozen generalization suite (JSONL) and verify its sha256.
    D10: suite is FROZEN BEFORE TRAINING; a hash mismatch aborts (it changed).
    Synthesis is later — if the file is absent, return None (wiring only)."""
    import hashlib
    if not path or not os.path.exists(path):
        rprint("FROZEN_EVAL not present (%r) — synthesis later; wiring only" % path)
        return None, None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    if expected_sha256 and digest != expected_sha256:
        raise RuntimeError("FROZEN_EVAL sha256 MISMATCH: file %s != manifest %s "
                           "— suite is not frozen; aborting" % (digest, expected_sha256))
    items = [json.loads(ln) for ln in open(path) if ln.strip()]
    # Codex fix 5: CORPUS_CUTOFF enforced — time-holdout items MUST carry a
    # post-cutoff publication date (genuinely unseen). Drop pre-cutoff/undated
    # time-holdout items loudly; they would not be a valid time-holdout.
    kept, bad = [], []
    for it in items:
        suite = str(it.get("suite") or it.get("type") or "").lower()
        if suite in ("time_holdout", "time-holdout", "temporal"):
            date = str(it.get("published") or it.get("date") or it.get("published_date") or "")
            if not date or date[:10] <= CORPUS_CUTOFF:
                bad.append((it.get("id"), date))
                continue
        kept.append(it)
    if bad:
        rprint("FROZEN_EVAL dropped %d time-holdout items not post-%s: %s"
               % (len(bad), CORPUS_CUTOFF, bad[:10]))
    rprint("FROZEN_EVAL loaded %d items (%d after cutoff gate) sha256=%s verified=%s"
           % (len(items), len(kept), digest, bool(expected_sha256)))
    return kept, digest


def fused_head_gate(trainer, batch=None, single_card=False):
    """Codex GO/NO-GO for 1xA100, source-verified vs trl 1.20.0 / accelerate
    1.16.0 / peft 0.22.0 / transformers 5.27.1 (his B1-B7). The naive checks
    FALSE NO-GO; these are corrected:
      B1 functools.wraps copies __name__ ('forward') but NOT __code__ → check
         __code__.co_name == '_fused_forward' (secondary: __wrapped__).
      B2 base = trainer.model.get_base_model() (trl patches THAT); unwrap_model
         only strips DDP/DeepSpeed and returns the PeftModel unchanged.
      B3 output field is log_probs (snake_case); there is NO 'logprobs'.
      B4 dry microbatch via trainer.model(**batch, fused_lm_head=True) WITH
         labels, drop use_cache — else _fused_forward falls back to original
         forward WITH logits → false NO-GO.
      B5 PLE-hook survival = _hf_hook AlignDevicesHook(execution_device==cpu,
         io_same_device) + forward is functools.partial(new_forward) + the actual
         ngram_embedding.weight on cpu.
      B6 NEVER re-attach append=True on ROOT (remove_hook_from_module restores
         _old_forward → clobbers fused head). Descendant PLE wrappers are
         untouched by the root patch; surgical append=False re-attach only if
         genuinely lost. aux_loss_enabled True is FINE (B7)."""
    import functools
    from peft import is_peft_model
    from accelerate.hooks import AlignDevicesHook, add_hook_to_module
    # B2: trl patches get_base_model(); unwrap_model would return PeftModel.
    base = trainer.model.get_base_model() if is_peft_model(trainer.model) else trainer.model
    func = getattr(base.forward, "__func__", base.forward)
    co_name = getattr(getattr(func, "__code__", None), "co_name", None)  # B1
    forward_is_fused = (co_name == "_fused_forward")
    args = trainer.args
    checks = {
        "forward_co_name": co_name,
        "forward_is_fused": forward_is_fused,
        "has_wrapped": hasattr(func, "__wrapped__"),
        "compute_loss_func_none": getattr(trainer, "compute_loss_func", None) is None,
        "label_smoother_none": getattr(trainer, "label_smoother", None) is None,
        "loss_type": getattr(args, "loss_type", None),
        "label_smoothing_factor": getattr(args, "label_smoothing_factor", None),
        "use_liger_kernel": getattr(args, "use_liger_kernel", None),
    }
    static_ok = (forward_is_fused and checks["compute_loss_func_none"]
                 and checks["label_smoother_none"] and checks["loss_type"] == "nll"
                 and checks["label_smoothing_factor"] == 0.0
                 and checks["use_liger_kernel"] is False)
    rprint("FUSED_HEAD_GATE static=%s %s" % ("OK" if static_ok else "FAIL", json.dumps(checks, default=str)))

    # B5/B6: robust PLE-hook survival on DESCENDANTS only (never ROOT).
    for n, m in ple_wrapper_modules(base):
        hk = getattr(m, "_hf_hook", None)
        fwd_partial = isinstance(m.forward, functools.partial)
        partial_co = getattr(getattr(getattr(m.forward, "func", None), "__code__", None), "co_name", None)
        live = (isinstance(hk, AlignDevicesHook)
                and hk.execution_device == torch.device("cpu")
                and getattr(hk, "io_same_device", False) is True
                and fwd_partial and partial_co == "new_forward")
        params = [(pn, tuple(p.shape), str(p.device)) for pn, p in m.named_parameters()]
        rprint("PLE_HOOK %s live=%s params=%s" % (n, live, params))
        if not live:
            rprint("PLE_HOOK genuinely lost on descendant %s — surgical re-attach append=False" % n)
            m.to("cpu")
            add_hook_to_module(m, AlignDevicesHook(
                execution_device=torch.device("cpu"), io_same_device=True, offload=False),
                append=False)

    dry_ok = None
    if batch is not None:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        # B4: production path trainer.model(...), fused_lm_head=True + labels,
        # drop use_cache (SFTTrainer does).
        inputs = {k: v for k, v in batch.items() if k != "use_cache"}
        inputs["fused_lm_head"] = True
        with torch.no_grad():
            out = trainer.model(**inputs)
        cls = type(out).__name__
        has_logits = getattr(out, "logits", None) is not None
        has_logprobs = getattr(out, "log_probs", None) is not None  # B3 snake_case
        vram = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else -1
        dry_ok = (cls == "FusedCausalLMOutput" and not has_logits and has_logprobs and vram < 75)
        rprint("FUSED_HEAD_GATE dry class=%s HAS_LOGITS=%s HAS_LOGPROBS=%s vram=%.2f GiB ok=%s"
               % (cls, has_logits, has_logprobs, vram, dry_ok))

    go = static_ok and (dry_ok is not False)
    rprint("FUSED_HEAD_GATE verdict=%s (single_card=%s)" % ("GO" if go else "NO-GO", single_card))
    if single_card and not go:
        raise RuntimeError("FUSED_HEAD_GATE NO-GO on single-card — logits would "
                           "materialize ~11 GiB → OOM. Fix before launch (codex).")
    return go


def fla_kernel_gate(packing):
    """Codex confirmed fla handles doc-boundary state resets (cu_seqlens popped
    into chunk_gated_delta_rule; seq_idx into causal_conv1d + PLE shift) AND a
    hard ValueError if fla missing when packed — NO extra seq_idx code needed.
    Gate prints the fla hub kernel is selected on CUDA before step 1 (not the
    pure-torch fallback). TODO(live-verify): confirm the exact kernel-backend
    attribute against fla 0.6.0 at the gate."""
    if not packing:
        rprint("FLA_GATE packing off — fla varlen not required")
        return
    try:
        import fla
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        cuda = torch.cuda.is_available()
        rprint("FLA_GATE fla=%s chunk_gated_delta_rule module=%s cuda=%s — hub kernel "
               "selected (NOT pure-torch fallback)"
               % (getattr(fla, "__version__", "?"), chunk_gated_delta_rule.__module__, cuda))
        if not cuda:
            raise RuntimeError("FLA_GATE: packed path requires the CUDA fla hub kernel")
    except ImportError as e:
        raise RuntimeError("FLA_GATE: packing requires flash-linear-attention (fla): %s" % e)


# =============================================================================
# CODEX A/B/C MECHANICS (source-verified vs transformers 5.27.1 / accelerate
# 1.16.0 / trl 1.20.0). Commits held during FLRT round; implemented + tested.
# =============================================================================

# Full-FT trainable = 1,326,126,720 (1.326B), NOT ~132M (coordinator corrected
# 10x). bf16 weights 2.65 GB; +AdamW states ~5.3 GB → ~8 GB/checkpoint pruned.
FULL_FT_TRAINABLE_EXPECTED = 1_326_126_720
# Recurrent-state params frozen (or 0.1x lr) under full-FT — SSM stability.
RECURRENT_PARAM_SUFFIXES = ("A_log", "dt_bias", "conv1d.weight", "conv1d.bias")


def is_recurrent_param(name):
    return any(name.endswith(s) for s in RECURRENT_PARAM_SUFFIXES)


class TrainableOnlySave(TrainerCallback):
    """Codex A: prune FSDP2 checkpoints to trainable-only. on_save fires AFTER
    Trainer._save_checkpoint; rank0 gathers full state to CPU with
    ignore_frozen_params=True, overwrites the model artifact, KEEPS optimizer.bin
    (already trainable-only — Trainer builds optimizer groups from requires_grad
    params only), scheduler, rng, trainer_state. FULL_STATE_DICT for the pruned
    path (SHARDED DCP cannot load partial). ~8 GB/checkpoint not 113 GB."""
    def __init__(self, trainer, is_trainable_name):
        self.trainer = trainer
        self.is_trainable_name = is_trainable_name

    def on_save(self, args, state, control, **kwargs):
        import torch
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
        from safetensors.torch import save_file
        acc = self.trainer.accelerator
        ckpt = os.path.join(args.output_dir, "checkpoint-%d" % state.global_step)
        sd = get_model_state_dict(
            self.trainer.model,
            options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True,
                                     cpu_offload=True, ignore_frozen_params=True))
        if not acc.is_main_process:
            return
        keep = {k: v.contiguous() for k, v in sd.items() if self.is_trainable_name(k)}
        save_file(keep, os.path.join(ckpt, "trainable_only.safetensors"), metadata={"format": "pt"})
        torch.save(keep, os.path.join(ckpt, "pytorch_model_fsdp.bin"))
        rprint("TRAINABLE_ONLY_SAVE step=%d tensors=%d → %s (~pruned)"
               % (state.global_step, len(keep), ckpt))


class RouterLoadHook:
    """Codex B: per-layer expert-load coefficient of variation + top-8 mass.
    Hook Qwen4MoeTextExperts.forward (top_k_index [tokens,8]) or TopKRouter;
    bincount(minlength=256) per layer. Scaffold — attach at gate, confirm the
    exact module/class + tensor name live."""
    def __init__(self, num_experts=256):
        self.num_experts = num_experts
        self.counts = {}
        self._handles = []

    def attach(self, model):
        import torch
        def mk(name):
            def hook(mod, args, output):
                idx = None
                if isinstance(output, dict):
                    idx = output.get("top_k_index")
                elif hasattr(output, "top_k_index"):
                    idx = output.top_k_index
                if idx is not None:
                    bc = torch.bincount(idx.reshape(-1), minlength=self.num_experts)
                    self.counts[name] = self.counts.get(name, 0) + bc.cpu()
            return hook
        for n, m in model.named_modules():
            if type(m).__name__ in ("Qwen4MoeTextExperts", "Qwen4MoeTextTopKRouter"):
                self._handles.append(m.register_forward_hook(mk(n)))
        rprint("ROUTER_HOOK attached to %d expert/router modules" % len(self._handles))

    def load_cv(self):
        import torch
        cvs = []
        for name, c in self.counts.items():
            c = c.float()
            if c.sum() > 0:
                cvs.append((c.std() / (c.mean() + 1e-9)).item())
        return round(sum(cvs) / len(cvs), 4) if cvs else None


class CadenceCallback(TrainerCallback):
    """NEW-1/NEW-2/NEW-3 fix: ONE EarlyStopping tick per eval step. general_512 is
    a KEY in the eval_dataset dict, so the single merged dict evaluate covers it;
    NO nested trainer.evaluate inside on_step_end (that fired on_evaluate per
    domain + a stale cadence tick, consuming patience ~step 100). on_evaluate fires
    per domain; we inject eval_general_512_ppl ONLY on the general_512 domain call
    so EarlyStopping (metric_for_best_model=eval_general_512_ppl) ticks ONCE per
    eval. >2% general regression HARD stop here (EarlyStopping can't single-regress).
    Injected metrics are LOGGED via trainer.log (NEW-2). Runs BEFORE EarlyStopping."""
    GENERAL_KEY = "eval_val_general_512_loss"

    def __init__(self, trainer, router_hook):
        self.trainer = trainer
        self.router_hook = router_hook
        self.best_general = None
        self.last_general_ppl = None

    def on_evaluate(self, args, state, control, metrics, **kwargs):
        import math
        # domain PPL for every domain key
        for k, v in list(metrics.items()):
            if k.startswith("eval_val_") and k.endswith("_loss"):
                metrics[k.replace("_loss", "_ppl")] = math.exp(v)
        # general_512 domain call ONLY → inject best-model metric + regression stop
        if self.GENERAL_KEY in metrics:
            ppl = math.exp(metrics[self.GENERAL_KEY])
            self.last_general_ppl = ppl
            if self.best_general is None or ppl < self.best_general:
                self.best_general = ppl
            regress = ppl / self.best_general - 1.0
            metrics["eval_general_512_ppl"] = ppl  # metric_for_best_model (one tick)
            metrics["eval_general_512_regression"] = regress
            if self.router_hook is not None:
                cv = self.router_hook.load_cv()
                if cv is not None:
                    metrics["eval_router_load_cv"] = cv
            # NEW-2: log injected metrics (they are not auto-logged)
            self.trainer.log({"general_512_ppl": ppl, "general_512_regression": regress,
                              "step": state.global_step})
            if regress > 0.02:
                rprint("CADENCE HARD STOP: general_512 regression %.3f > 0.02" % regress)
                control.should_training_stop = True


class TMaxTrainer:
    """Codex C: cosine_with_min_lr sized to EXPECTED stop (T_max=2000), not the
    4000 ceiling. Mixin overrides create_scheduler (do NOT pass num_training_steps
    in lr_scheduler_kwargs — get_scheduler passes it explicitly → TypeError) and
    _load_from_checkpoint (strict=False for pruned full-FT resume; frozen base
    reloaded from original path at init). Used as a mixin with SFTTrainer."""
    t_max = 2000

    def create_scheduler(self, num_training_steps, optimizer=None):
        return super().create_scheduler(self.t_max, optimizer=optimizer)

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        import torch
        from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict
        model = model or self.model
        path = os.path.join(resume_from_checkpoint, "pytorch_model_fsdp.bin")
        if os.path.exists(path):
            sd = torch.load(path, map_location="cpu", weights_only=True) \
                if self.accelerator.is_main_process else {}
            set_model_state_dict(model, sd, options=StateDictOptions(
                full_state_dict=True, broadcast_from_rank0=True, cpu_offload=True, strict=False))
            self._load_optimizer_and_scheduler(resume_from_checkpoint)
            self._load_rng_state(resume_from_checkpoint)
        else:
            super()._load_from_checkpoint(resume_from_checkpoint, model=model)


# =============================================================================
# MAIN
# =============================================================================

def main():
    ap = argparse.ArgumentParser(description="FSDP2 LoRA Qwen4-35B-A3B security CPT")
    ap.add_argument("--corpus", default="/opt/ml/input/data/training/combined_qwen4_corpus.jsonl")
    ap.add_argument("--output-dir", default="/opt/ml/checkpoints")
    ap.add_argument("--final-dir", default="/opt/ml/model")
    ap.add_argument("--max-samples", type=int, default=40000)
    ap.add_argument("--val-samples", type=int, default=2000)
    ap.add_argument("--max-steps", type=int, default=4000,
                    help="CEILING ~4000 (~33M tokens intended exposure, roundtable). "
                         "Re-price from the MEASURED 100-step pilot, not arithmetic.")
    ap.add_argument("--param-path", choices=["full_ft", "lora"], default=None,
                    help="Auto: lora r64 single-card / full_ft multi-rank (1.326B "
                         "trainable, LR 2e-5). full_ft single-card selectable only "
                         "with 8-bit opt (NO-GO at <75 gate, correct).")
    ap.add_argument("--val-eval-samples", type=int, default=512,
                    help="Frequent eval (every 100 steps) on this val subset; full "
                         "2000 at save points (roundtable cadence).")
    ap.add_argument("--seq-len", type=int, default=None,
                    help="Auto (decision A): bf16 4-rank 1024 else 2048; fp16 1024.")
    ap.add_argument("--packing", action="store_true", default=None)
    ap.add_argument("--no-packing", action="store_true")
    ap.add_argument("--batch-size", type=int, default=None,
                    help="Auto: 2 bf16 (bfd needs >=2) / 1 fp16-V100.")
    ap.add_argument("--grad-accum", type=int, default=None,
                    help="Auto: resolved to hit --target-tokens-per-step.")
    ap.add_argument("--target-tokens-per-step", type=int, default=TARGET_TOKENS_PER_STEP,
                    help="Decision A invariant: TOKENS per optimizer step (v2=8192).")
    ap.add_argument("--lr", type=float, default=None,
                    help="Auto: 2e-5 full_ft (range 1e-5..3e-5) / 2e-4 lora. Cosine.")
    ap.add_argument("--lora-r", type=int, default=64,
                    help="lora path only: r=64 alpha=128 (~82M trainable); experts "
                         "OFF (peft#4161). full_ft ignores this.")
    ap.add_argument("--eval-steps", type=int, default=100,
                    help="Roundtable: eval every 100 steps on the 512 val subset.")
    ap.add_argument("--patience", type=int, default=3,
                    help="NOT tightened: expect a val dip before improvement.")
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--save-total-limit", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model-path", default=None)
    # --- D1 replay (trainer-side; merge excludes combined* files) ---
    ap.add_argument("--replay-corpus", default=None,
                    help="Original combined_corpus.jsonl. REQUIRED when fraction>0.")
    ap.add_argument("--replay-fraction", type=float, default=0.2)
    # --- D10 eval architecture ---
    ap.add_argument("--holdout-shelves", default=DEFAULT_HOLDOUT_SHELVES,
                    help="Comma-separated shelves EXCLUDED from training (main + "
                         "replay) for novel-reasoning probes. Default satellite_corpus,"
                         "digest2600. '' disables. Zero-match aborts (no silent leak).")
    ap.add_argument("--frozen-eval", default=None,
                    help="Frozen generalization suite JSONL (synthesis later). "
                         "Loaded + sha256-verified + decontaminated when present.")
    ap.add_argument("--frozen-eval-sha256", default=None,
                    help="Expected sha256 of --frozen-eval; mismatch aborts.")
    ap.add_argument("--decontam-ngram", type=int, default=DECONTAM_NGRAM,
                    help="D10-iv n-gram overlap size (default 13).")
    ap.add_argument("--merge-done-marker", default=None,
                    help="Path to MERGE_QWEN4_DONE sentinel. Training/holdout/decontam "
                         "ABORT until it exists (codex fix 6). Default: sibling of corpus.")
    ap.add_argument("--pre-cutoff-ids", default=None,
                    help="JSON list of CVE IDs in the 90-day PRE-cutoff window "
                         "(2026-09-01..cutoff) to EXCLUDE from training (roundtable "
                         "time-holdout). Fetched from NVD pub dates.")
    ap.add_argument("--audited-selection-hash", default=None,
                    help="HARD GATE: canonical selection_hash (sorted-text sha256) of "
                         "the audited train+replay selection. Trainer aborts at startup "
                         "if the loaded selection's hash != this (audit must bind to the "
                         "exact training data; no launch until audit_v2 matches).")
    # --- compute-path flags ---
    ap.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")
    ap.add_argument("--no-fsdp", action="store_true",
                    help="Single-card RunPod path: device_map=cuda + PLE hook. "
                         "SCAFFOLD — codex validating VRAM arithmetic.")
    ap.add_argument("--fsdp-layer-cls", default=None,
                    help="Override wrap-class check (codex: Qwen4MoeTextDecoderLayer).")
    ap.add_argument("--ple-on-cpu", action=argparse.BooleanOptionalAction, default=True,
                    help="Codex recipe default ON: NGramEmbedding AlignDevicesHook "
                         "cpu + ignored_params. --no-ple-on-cpu opts out.")
    ap.add_argument("--lora-target-parameters", default=None,
                    help="Run B ONLY (peft#4161 OPEN). 'off'/unset = OFF; "
                         "comma-separated patterns override. TODO(codex).")
    # --- gates ---
    ap.add_argument("--setup-only", action="store_true")
    ap.add_argument("--time-step", action="store_true")
    ap.add_argument("--hourly-rate", type=float, default=15.0)
    ap.add_argument("--time-warmup", type=int, default=2)
    ap.add_argument("--time-reps", type=int, default=5)
    args = ap.parse_args()
    model_path = args.model_path or MODEL_PATH
    use_fsdp = not args.no_fsdp
    multi = WORLD > 1
    bf16 = args.dtype == "bf16"
    compute_dtype = torch.bfloat16 if bf16 else torch.float16
    # Decision: single-card default lora r64; full_ft multi-rank only (1xA100
    # full-FT ~79.5 GiB = practical OOM, fails <75 gate; 8-bit opt single-card
    # selectable but will NO-GO at gate — correct). full_ft multi-rank comfortable.
    param_path = args.param_path or ("full_ft" if multi else "lora")
    lr = args.lr if args.lr is not None else (2e-5 if param_path == "full_ft" else 2e-4)
    # F17: bf16 full-FT has NO fp32 master weights → updates below bf16 ulp round
    # to zero (silent no-op run). Load fp32 master; FSDP2 MixedPrecisionPolicy
    # (param_dtype=bf16, reduce_dtype=fp32) does bf16 compute off fp32 shards.
    # LoRA path keeps bf16/fp16 load (adapter updates are large enough).
    if param_path == "full_ft":
        compute_dtype = torch.float32
    # First full-FT gate ceiling <=1000 (not 4000); lora keeps the 4000 ceiling.
    eff_max_steps = min(args.max_steps, 1000) if param_path == "full_ft" else args.max_steps
    # Optimizer: full_ft single-card needs 8-bit/adafactor to fit (else NO-GO);
    # multi-rank full_ft + lora use adamw_torch (fp32 states shard comfortably).
    if param_path == "full_ft" and not multi:
        optim = "adamw_bnb_8bit"
    else:
        optim = "adamw_torch"

    # --- default resolution: decision A holds TOKENS/step at 8192 ---
    # bf16 packing: 4-rank seq1024 b2 accum1 / 2-rank seq2048 b2 accum1 /
    # 1-rank seq2048 b2 accum2. fp16-V100: seq1024 b1, accum to target.
    if args.seq_len is not None:
        seq_len = args.seq_len
    else:
        seq_len = (1024 if WORLD >= 4 else 2048) if bf16 else 1024
    batch_size = args.batch_size if args.batch_size is not None else (2 if bf16 else 1)
    target_tokens = args.target_tokens_per_step
    if args.grad_accum is not None:
        grad_accum = args.grad_accum
    else:
        grad_accum = max(1, round(target_tokens / (seq_len * batch_size * WORLD)))
    tokens_per_step = seq_len * batch_size * grad_accum * WORLD
    if args.packing:
        packing = True
    elif args.no_packing:
        packing = False
    else:
        packing = bf16  # D3: bf16 paths only; V100 has no FA2 varlen
    if args.lora_target_parameters and args.lora_target_parameters.lower() not in ("off", "none", ""):
        expert_patterns = [s.strip() for s in args.lora_target_parameters.split(",") if s.strip()]
    else:
        expert_patterns = []  # Run A: OFF (peft#4161)

    set_seed(args.seed)
    t0 = time.time()
    ram_preflight()
    # Codex fix 6: abort everything until the merge DONE marker exists.
    assert_merge_complete(args.corpus, args.merge_done_marker)
    peak, avail = host_ram_gib()
    rprint("HOST world=%d dtype=%s fsdp=%s ple_on_cpu=%s seq=%d packing=%s "
           "batch=%d accum=%d TOKENS_PER_STEP=%d (target %d) eff_batch_GLOBAL=%d "
           "lora_r=%d expert_lora=%s replay=%.0f%% holdout=%s ceiling=%d MemAvailable=%.1f GiB"
           % (WORLD, args.dtype, "fsdp2-manual" if use_fsdp else "off", args.ple_on_cpu,
              seq_len, packing, batch_size, grad_accum, tokens_per_step, target_tokens,
              batch_size * grad_accum * WORLD, args.lora_r, bool(expert_patterns),
              100 * args.replay_fraction, args.holdout_shelves or "(none)",
              args.max_steps, avail if avail is not None else -1))

    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    # LOAD — codex model_init_kwargs equivalent: device_map=None, dtype=bf16.
    # FSDP2 multi-rank: rank0-only materialization (4×114 GB CPU copies would
    # blow host RAM). TODO(codex): confirm env/state shape in his snippet.
    if use_fsdp and multi:
        # Codex fix 2 handoff: FSDP2, NO_WRAP (manual fully_shard does the wrap),
        # plugin AC off (manual checkpoint_wrapper), SHARDED_STATE_DICT. args.fsdp
        # stays UNSET. Set BEFORE PartialState(). Load-RAM vars kept (rank0-only
        # materialization; 4×114 GB CPU copies would blow host RAM).
        os.environ.setdefault("ACCELERATE_USE_FSDP", "true")
        os.environ.setdefault("FSDP_VERSION", "2")
        os.environ.setdefault("FSDP_AUTO_WRAP_POLICY", "NO_WRAP")
        os.environ.setdefault("FSDP_ACTIVATION_CHECKPOINTING", "false")
        os.environ.setdefault("FSDP_STATE_DICT_TYPE", "SHARDED_STATE_DICT")
        os.environ.setdefault("FSDP_CPU_RAM_EFFICIENT_LOADING", "true")
        os.environ.setdefault("FSDP_SYNC_MODULE_STATES", "true")
        from accelerate import PartialState
        PartialState()
    # dtype (not torch_dtype): torch_dtype deprecated with warning in 5.27.1.
    load_kwargs = dict(dtype=compute_dtype, low_cpu_mem_usage=True, device_map=None)
    if not use_fsdp:
        # Codex fix 3: single-card device_map MUST be a DICT putting the PLE
        # subtree on CPU — literal 'cuda' OOMs AT LOAD (105.9 GiB warmup). PLE
        # layers derived from WEIGHT NAMES (layers.1), not 1-indexed config.
        ple_layers = discover_ple_layers(model_path)
        dm = {"": "cuda:0"}
        for i in ple_layers:
            dm["model.language_model.layers.%d.ple.ple_embedding" % i] = "cpu"
        load_kwargs["device_map"] = dm
        rprint("SINGLE_CARD device_map PLE→cpu layers=%s" % ple_layers)
    if packing:
        # D3 boundary masking: FA2 varlen + TRL position_ids reset isolates
        # documents. NO silent fallback — without FA2 packing contaminates.
        load_kwargs["attn_implementation"] = "flash_attention_2"
    rprint("loading %s base (no quant, attn=%s)..."
           % (args.dtype, load_kwargs.get("attn_implementation", "default")))
    model = Qwen4MoeForConditionalGeneration.from_pretrained(model_path, **load_kwargs)
    peak, avail = host_ram_gib()
    rprint("base loaded %.1fs host_rss_peak=%.1f GiB MemAvailable=%.1f GiB"
           % (time.time() - t0, peak, avail if avail is not None else -1))

    # PLE hook BEFORE wrap; ignored params feed fully_shard.
    ignored_params = set()
    if args.ple_on_cpu:
        ignored_params = apply_ple_cpu_hook(model)

    model.enable_input_require_grads()
    matched, expected_linear = report_targets(model, args.lora_r)
    if param_path == "full_ft":
        # Roundtable Run A: freeze-mask full-FT (NO peft). ~132M trainable.
        _full_ft_counts, expected_trainable = apply_full_ft_mask(model)
    else:
        expected_trainable = expected_linear
        if expert_patterns:
            report_expert_params(model, args.lora_r)

    lora_kwargs = dict(
        r=args.lora_r,
        lora_alpha=2 * args.lora_r,  # r64 → alpha128
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGETS,  # explicit anchored — NEVER all-linear
    )
    if expert_patterns:
        lora_kwargs["target_parameters"] = expert_patterns  # Run B only
    lora = LoraConfig(**lora_kwargs)

    # -------------------------------------------------------------------------
    # DATASET — train/val split + D1 trainer-side replay mix (seed 42).
    # -------------------------------------------------------------------------
    ds = load_dataset("json", data_files=args.corpus, split="train")
    # D10-ii: exclude holdout shelves BEFORE the split (whole shelves unseen).
    holdout_sources, token_to_source = (resolve_holdout_sources(args.holdout_shelves)
                                        if args.holdout_shelves else (set(), {}))
    holdout_counts_main, holdout_counts_replay = {}, {}
    if holdout_sources:
        ds, holdout_counts_main = filter_holdout(
            ds, holdout_sources, token_to_source, "main", abort_on_zero=True)
    # Roundtable: exclude the 90-day PRE-cutoff window from training (time-holdout).
    pre_cutoff_excluded = 0
    if args.pre_cutoff_ids and os.path.exists(args.pre_cutoff_ids):
        _pre_ids = set(json.load(open(args.pre_cutoff_ids)))
        ds, pre_cutoff_excluded = filter_pre_cutoff_ids(ds, _pre_ids, "main")
    frac = args.replay_fraction
    if frac > 0 and (not args.replay_corpus or not os.path.exists(args.replay_corpus)):
        raise RuntimeError(
            "D1 replay %.0f%% requires --replay-corpus (original "
            "combined_corpus.jsonl) in the training channel; got %r. Wire the "
            "file or pass --replay-fraction 0 explicitly." % (100 * frac, args.replay_corpus))
    n_replay = int(math.ceil(args.max_samples * frac)) if frac > 0 else 0
    n_main = args.max_samples - n_replay
    needed = n_main + args.val_samples
    available = len(ds)
    if available < needed:
        args.val_samples = max(100, available // 20)
        n_main = available - args.val_samples
        rprint("WARNING: corpus only %d rows, adjusted main=%d val=%d"
               % (available, n_main, args.val_samples))
        ds = ds.select(range(available))
    else:
        ds = ds.select(range(needed))
    train_main = ds.select(range(n_main))
    val_ds = ds.select(range(n_main, n_main + args.val_samples))
    if n_replay > 0:
        rds = load_dataset("json", data_files=args.replay_corpus, split="train")
        # Defensive: replay must not reintroduce holdout content. The canonical
        # combined_corpus.jsonl uses category sources (no satellite/2600 by tag),
        # so this is usually a no-op — but filter anyway; decontam catches the rest.
        if holdout_sources:
            rds, holdout_counts_replay = filter_holdout(
                rds, holdout_sources, token_to_source, "replay", abort_on_zero=False)
        if len(rds) < n_replay:
            raise RuntimeError("replay corpus only %d rows, need %d" % (len(rds), n_replay))
        train_ds = concatenate_datasets([train_main, rds.select(range(n_replay))])
        train_ds = train_ds.shuffle(seed=args.seed)  # interleave, not tail
    else:
        train_ds = train_main
    rprint("corpus main=%d replay=%d val=%d seed=%d (val=EARLY-STOP SIGNAL ONLY, D10)"
           % (len(train_main), n_replay, len(val_ds), args.seed))
    # HARD GATE: bind the frozen audit to the exact train+replay selection.
    assert_selection_hash(train_ds["text"], args.audited_selection_hash)

    # D10 frozen generalization suite: load + sha256 verify + decontam vs training.
    # Synthesis is later (file absent now → wiring only). When present, the
    # decontaminated suite is what gets evaluated; counts go into the manifest.
    # TODO(perf): decontam index build is per-rank; move to rank0+broadcast for
    # the real run (heavy on 4 ranks). Correct as wired; optimize before launch.
    frozen_items, frozen_sha = load_frozen_eval(args.frozen_eval, args.frozen_eval_sha256)
    decontam_stats, quarantine_items = None, []
    if frozen_items:
        rprint("DECONTAM building %d-gram index over %d SELECTED training texts..."
               % (args.decontam_ngram, len(train_ds)))
        train_index = build_train_ngram_index(train_ds["text"], args.decontam_ngram)
        frozen_items, quarantine_items, _dropped, decontam_stats = decontaminate(
            frozen_items, train_index, args.decontam_ngram)
        rprint("DECONTAM suite kept=%d quarantine=%d (manual review) sha256=%s"
               % (len(frozen_items), len(quarantine_items), frozen_sha))
        # Paraphrase guard is an OFFLINE pre-flight (paraphrase_preflight), run on
        # a CPU box before training — NOT here on the tight GPU. Its results are
        # wired into the frozen manifest by the operator.

    eval_dataset = build_val_by_domain(val_ds)
    # NEW-1: general_512 as a dict KEY so the single merged evaluate covers it and
    # EarlyStopping ticks once (eval_val_general_512_loss). F2: real general slice.
    general_512 = val_ds.select(range(min(args.val_eval_samples, len(val_ds))))
    if isinstance(eval_dataset, dict):
        eval_dataset["val_general_512"] = general_512
    else:
        eval_dataset = {"val_all": eval_dataset, "val_general_512": general_512}

    # -------------------------------------------------------------------------
    # FSDP2 MANUAL WRAP (codex recipe). SFTTrainer applies LoRA internally;
    # TODO(codex): handoff — accelerate prepare() must NOT re-wrap the model.
    # His snippet specifies the exact Trainer/accelerate configuration; until
    # then args.fsdp stays unset and the gate surfaces any double-wrap.
    # -------------------------------------------------------------------------
    if use_fsdp and multi:
        model = fsdp2_wrap(model, ignored_params)

    sft = SFTConfig(
        output_dir=args.output_dir,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        max_steps=eff_max_steps,
        learning_rate=lr,
        # Codex C: cosine_with_min_lr sized to EXPECTED stop (T_max=2000 via
        # TMaxTrainer.create_scheduler override), min-LR floor 0.1. Do NOT pass
        # num_training_steps in kwargs (get_scheduler passes it → TypeError).
        lr_scheduler_type="cosine_with_min_lr",
        lr_scheduler_kwargs={"min_lr_rate": 0.1},
        warmup_ratio=0.03,  # D1 re-warm ~3% (KEPT against dissent)
        max_grad_norm=1.0,  # full-FT grad clip
        weight_decay=0.01,  # full-FT 0..0.01
        bf16=bf16,
        fp16=not bf16,
        max_length=seq_len,
        packing=packing,
        packing_strategy="bfd",     # codex recipe
        padding_free=False,         # codex recipe
        dataset_text_field="text",  # NO custom collator (codex)
        # Codex fix 3: AC True+non-reentrant on single-card; global False only
        # correct under FSDP2 (manual checkpoint_wrapper does AC there). New
        # names (gradient_checkpointing* are deprecated aliases, removed v6).
        activation_checkpointing=(not use_fsdp),
        activation_checkpointing_kwargs={"use_reentrant": False},
        use_liger_kernel=False,  # rely on trl fused LM head (fused-head gate below)
        optim=optim,  # full_ft single-card adamw_bnb_8bit (else NO-GO); else adamw_torch
        logging_steps=10,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        save_only_model=False,  # decision B: full optimizer/scheduler resume (~0.7 GB)
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        load_best_model_at_end=True,
        metric_for_best_model="eval_general_512_ppl",  # codex B: 512 general slice
        greater_is_better=False,
        report_to="none",
        seed=args.seed,
    )

    # TMaxTrainer mixin: create_scheduler T_max=2000 (codex C) + pruned full-FT
    # resume override (codex A). MRO: TMaxTrainer.super() → SFTTrainer.
    class _QwenTrainer(TMaxTrainer, SFTTrainer):
        pass
    trainer = _QwenTrainer(
        model=model,
        args=sft,
        train_dataset=train_ds,
        eval_dataset=eval_dataset,
        processing_class=tok,
        **({"peft_config": lora} if param_path == "lora" else {}),  # full_ft: NO peft
    )

    eff_global = batch_size * grad_accum * WORLD
    tp_local = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    rprint("TRAIN param_path=%s expected_trainable=%d local_shard_trainable=%d (×world≈%d) "
           "lr=%.1e TOKENS_PER_STEP=%d eff_batch_GLOBAL=%d seq=%d packing=%s val=%d "
           "patience=%d eval_every=%d ceiling=%d"
           % (param_path, expected_trainable, tp_local, tp_local * WORLD, lr,
              tokens_per_step, eff_global, seq_len, packing, len(val_ds),
              args.patience, args.eval_steps, args.max_steps))
    if tp_local == 0:
        raise RuntimeError("0 trainable params after SFTTrainer init — mask/LoRA did not apply")

    # Codex fused-head GO/NO-GO (static + PLE-hook survival) right after construction.
    fused_head_gate(trainer, batch=None, single_card=not use_fsdp)

    # -------------------------------------------------------------------------
    # GATES — setup-only / time-step. No training, no optimizer commitment.
    # -------------------------------------------------------------------------
    if args.setup_only or args.time_step:
        dl = trainer.get_train_dataloader()
        batch = next(iter(dl))
        rprint("GATE batch keys=%s position_ids_present=%s (packing boundary "
               "masking evidence: TRL resets position_ids per doc under FA2)"
               % (sorted(batch.keys()), "position_ids" in batch))
        fla_kernel_gate(packing)  # codex: confirm fla CUDA hub kernel before step 1
        # Codex fused-head dry microbatch (no_grad): FusedCausalLMOutput, no
        # logits, has logprobs, VRAM <~75 GiB. GO/NO-GO for single-card.
        fused_head_gate(trainer, batch=batch, single_card=not use_fsdp)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        loss = trainer.training_step(trainer.model, batch)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        print("SETUP rank%d smoke loss=%.3f vram_peak=%.2f GiB"
              % (RANK, float(loss),
                 torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else -1),
              flush=True)
        peak, avail = host_ram_gib()
        rprint("SETUP host_rss_peak=%.1f GiB MemAvailable=%.1f GiB"
               % (peak, avail if avail is not None else -1))

        if args.time_step:
            for _ in range(args.time_warmup):
                trainer.training_step(trainer.model, batch)
            times = []
            for _ in range(args.time_reps):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t1 = time.time()
                trainer.training_step(trainer.model, batch)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                times.append(time.time() - t1)
                trainer.model.zero_grad(set_to_none=True)
            micro = statistics.median(times)
            print("TIME_STEP rank%d vram_peak=%.2f GiB"
                  % (RANK, torch.cuda.max_memory_allocated() / 2**30
                     if torch.cuda.is_available() else -1), flush=True)
            step_s = micro * grad_accum
            toks = seq_len * batch_size * grad_accum * WORLD
            rprint("TIME_STEP micro_median=%.3fs (reps=%s) optimizer_step≈%.3fs "
                   "tokens/step=%d tok/s≈%.0f"
                   % (micro, ["%.3f" % t for t in times], step_s, toks, toks / step_s))
            for steps in sorted({250, 400, 600, 1000, 1500, args.max_steps}):
                h = steps * step_s / 3600.0
                rprint("TIME_STEP steps=%d hours=%.2f cost=$%.2f @ $%.2f/h"
                       % (steps, h, h * args.hourly_rate, args.hourly_rate))
            rprint("TIME_STEP_DONE (excludes eval/save overhead — add ~10-15%% "
                   "for eval every %d steps; per-domain val adds passes)" % args.eval_steps)
        else:
            rprint("SETUP_OK time=%.1fs" % (time.time() - t0))
        return

    # -------------------------------------------------------------------------
    # TRAINING — val-aware early stop + best-checkpoint discipline (v2 recipe).
    # -------------------------------------------------------------------------
    # Codex B cadence: 512 general slice eval every eval_steps; >2% regression
    # HARD stop; full 2000 dict eval every 250; router-load CV. Cadence MUST
    # precede EarlyStopping (shared mutable metrics dict; EarlyStopping owns
    # patience on the 512 metrics, cannot do single-regression stop).
    router_hook = RouterLoadHook()
    router_hook.attach(model)
    # NEW-1: CadenceCallback no longer nests evaluate; general_512 is in eval dict.
    trainer.add_callback(CadenceCallback(trainer, router_hook))
    trainer.add_callback(EarlyStoppingCallback(
        early_stopping_patience=args.patience,
        early_stopping_threshold=0.0,
    ))
    if param_path == "full_ft":
        # Codex A: prune checkpoints to trainable-only (~8 GB not 113 GB).
        trainer.add_callback(TrainableOnlySave(
            trainer, lambda name: re.fullmatch(LORA_TARGETS, name.rsplit(".", 1)[0]) is not None))

    resume = None
    if os.path.isdir(args.output_dir):
        cks = [d for d in os.listdir(args.output_dir) if d.startswith("checkpoint-")]
        if cks:
            latest = max(cks, key=lambda d: int(d.split("-")[1]))
            resume = os.path.join(args.output_dir, latest)
            rprint("RESUME from %s (save_only_model=False: full optimizer/scheduler "
                   "state restored, v2 fidelity)" % resume)

    trainer.train(resume_from_checkpoint=resume)

    best_ckpt = trainer.state.best_model_checkpoint
    if best_ckpt:
        keep_name = os.path.basename(best_ckpt.rstrip("/"))
    else:
        cks = [d for d in os.listdir(args.output_dir) if d.startswith("checkpoint-")]
        keep_name = max(cks, key=lambda d: int(d.split("-")[1])) if cks else None

    for d in os.listdir(args.output_dir):
        if d.startswith("checkpoint-") and d != keep_name:
            shutil.rmtree(os.path.join(args.output_dir, d), ignore_errors=True)
    rprint("kept best checkpoint %s in %s (others synced via CheckpointConfig)"
           % (keep_name, args.output_dir))

    os.makedirs(args.final_dir, exist_ok=True)
    if param_path == "full_ft":
        # Full-FT delivery = TRAINED MODULE WEIGHTS ONLY (mergeable into the
        # frozen base at serve time), NOT the 113 GB full model.
        # TODO(codex): intermediate Trainer checkpoints still save the full
        # model under FSDP2 — needs a save callback that gathers + prunes to
        # trainable-only (summon_full_params/DTensor full_tensor) so checkpoints
        # are ~264 MB not 113 GB. Scaffold: final delivery is trainable-only;
        # codex confirms the per-checkpoint gather/prune mechanics before launch.
        sd = trainable_state_dict(trainer.model)
        torch.save(sd, os.path.join(args.final_dir, "trainable_weights.pt"))
        rprint("FULL_FT delivery: %d trainable tensors → %s/trainable_weights.pt "
               "(TODO codex: per-checkpoint FSDP2 gather/prune)" % (len(sd), args.final_dir))
    else:
        trainer.save_model(args.final_dir)
    tok.save_pretrained(args.final_dir)
    if best_ckpt and os.path.isdir(best_ckpt) and param_path == "lora":
        shutil.copytree(best_ckpt, os.path.join(args.final_dir, "best_checkpoint"),
                        dirs_exist_ok=True)
        rprint("copied best checkpoint into %s/best_checkpoint" % args.final_dir)

    # Token budget (roundtable): mean sample length + corpus tokens (rank0).
    mean_sample_tokens, corpus_tokens_est = 0.0, 0
    if RANK == 0:
        _sample = train_ds.select(range(min(1000, len(train_ds))))
        _lens = [len(tok(t, truncation=False)["input_ids"]) for t in _sample["text"]]
        mean_sample_tokens = round(sum(_lens) / len(_lens), 1) if _lens else 0.0
        corpus_tokens_est = int(mean_sample_tokens * len(train_ds))
        rprint("TOKEN_BUDGET mean_sample_tokens=%.1f corpus_tokens_est=%d intended_exposure=%d"
               % (mean_sample_tokens, corpus_tokens_est, tokens_per_step * args.max_steps))

    best_loss = trainer.state.best_metric
    meta = {
        "base_model": "orcarouter/Qwen4-35B-A3B-abliterated",
        "model_class": "Qwen4MoeForConditionalGeneration",
        "corpus": args.corpus,
        "replay_corpus": args.replay_corpus,
        "replay_fraction": args.replay_fraction,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "max_steps": args.max_steps,
        "actual_steps": trainer.state.global_step,
        "seq_len": seq_len,
        "packing": packing,
        "packing_strategy": "bfd",
        "param_path": param_path,  # roundtable Run A: full_ft freeze-mask (NO peft)
        "lora_r": args.lora_r if param_path == "lora" else None,
        "lora_alpha": 2 * args.lora_r if param_path == "lora" else None,
        "lora_targets": LORA_TARGETS,
        "expert_lora": bool(expert_patterns),
        "expected_trainable": expected_trainable,  # full_ft ~132M (dims) / lora ~82M
        "expected_linear_trainable": expected_linear,
        "lr": lr,  # full_ft 2e-5 (1e-5..3e-5) / lora 2e-4
        "warmup_ratio": 0.03,
        "run_b_plan": "ESFT-style top-K selective expert full-FT (arXiv:2407.01906), "
                      "router frozen, 2+ cards, gated on factual probe — separate path",
        "dtype": args.dtype,
        "fsdp": "fsdp2-manual" if (use_fsdp and multi) else ("off" if not use_fsdp else "single-rank"),
        "world_size": WORLD,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "tokens_per_step": tokens_per_step,
        "target_tokens_per_step": target_tokens,
        "eff_batch_global": eff_global,
        "ple_on_cpu": args.ple_on_cpu,
        "save_only_model": False,
        # --- CJ decisions (2026-12-13) ---
        "behavior_policy": "uncensored — no framing/refusal set (CJ; D6 default none)",
        "release_posture": "private-first; publish is CJ's per-run call",
        # --- D10 eval architecture ---
        "val_role": "early-stop signal ONLY — never cited as generalization",
        "holdout_shelves": args.holdout_shelves,
        "holdout_excluded_main": holdout_counts_main,
        "holdout_excluded_replay": holdout_counts_replay,
        "pre_cutoff_window_excluded_rows": pre_cutoff_excluded,
        "pre_cutoff_window": "2026-09-01..%s (90-day, NVD pub dates; row-level "
                             "conservative exclusion)" % CORPUS_CUTOFF,
        "corpus_cutoff": CORPUS_CUTOFF,
        "frozen_eval_sha256": frozen_sha,
        "decontam": decontam_stats,
        "decontam_quarantine_count": len(quarantine_items),
        "decontam_index_scope": "SELECTED training text (40k+replay), concatenated "
                                "normalized stream — NOT full file (~4.2B grams)",
        "paraphrase_preflight": "OFFLINE embedding NN (all-MiniLM-L6-v2 / bge-small), "
                                "IndexFlatIP top-1 cosine; >=0.9 drop / 0.85-0.9 "
                                "quarantine; truncation to model window stated here",
        "generalization_suite": "public OOD + ~500 novel-reasoning (holdout shelves) "
                                "+ ~200 time-holdout (post-cutoff NVD/CVE); frozen "
                                "before training, sha256 manifest committed",
        # Codex fix 7: holdout is tiny + narrow → not the primary claim.
        "holdout_caveat": "satellite+2600 holdout ≈ 0.27% of rows (no mixture bias) "
                          "but NARROW domain → public OOD + time-holdout are the "
                          "PRIMARY generalization claims; shelf probes SECONDARY",
        "immutability_caveat": "frozen+sha256 proves IMMUTABILITY, NOT teacher-"
                               "independence (teacher may have memorized public "
                               "benchmarks)",
        "memorization_probe": "factual-recall from TRAINED sources — reported as "
                              "MEMORIZATION, not generalization (separate suite)",
        # --- roundtable token budget + provenance ---
        "mean_sample_tokens": mean_sample_tokens,
        "corpus_tokens_est": corpus_tokens_est,
        "intended_exposure_tokens": tokens_per_step * args.max_steps,
        "teacher_independence": "synthesis teacher = Claude lineage (akclark-72), "
                                "DISTINCT from the Qwen4 base → teacher-independent",
        "cutoff_justification": "nvd_corpus.jsonl mtime 2026-11-19 02:59 (build date); "
                                "max CVE-2026-190124; text has NO per-CVE pub-date field "
                                "(grepped dates are incidental, e.g. 2038 epoch) → build "
                                "date is the authoritative knowledge cutoff",
        "roundtable_eval_additions": "TODO(suite): abliterated BASE baseline pre-train; "
                                     "RULER/NIAH 8/16/32k; tool-call EXECUTION eval "
                                     "(BFCL/tau-bench or own CVE/RE harness); Wilson CIs "
                                     "or 3 seeds on MCQ; decontam TEACHER SFT outputs; "
                                     "90-day PRE-cutoff window holdout (exclude "
                                     "2026-09-01..cutoff from training, test on it)",
        "roundtable_cadence": "TODO(codex): cosine T_max sized to expected stop (or WSD); "
                              "eval/100 on 512 val subset, full 2000 at save; per-checkpoint "
                              "domain+general PPL + ROUTER-LOAD logging; general-val "
                              "forgetting >2% wired to 512 general slice in early stop",
        "post_training_gates": "Stage 2: refusal-filter teacher outputs (protect "
                               "abliteration); execution-filter tool traces (succeeded "
                               "rollouts only); preserve think/no_think + native qwen4 "
                               "tool format; DPO skipped; GRPO/RLVR optional LATER gated "
                               "on eval, NEVER on frozen-eval items",
        "time_s": time.time() - t0,
        "best_checkpoint": best_ckpt,
        "best_eval_loss": best_loss,
        "early_stopped": trainer.state.global_step < args.max_steps,
        "seed": args.seed,
        "output_dir": args.output_dir,
        "final_dir": args.final_dir,
    }
    if RANK == 0:
        for d in (args.output_dir, args.final_dir):
            with open(os.path.join(d, "train_meta.json"), "w") as f:
                json.dump(meta, f, indent=1)
    rprint("QLORA DONE time=%.1fs steps=%d best=%s eval_loss=%s early_stopped=%s"
           % (time.time() - t0, trainer.state.global_step, best_ckpt,
              best_loss if best_loss is not None else "N/A",
              meta["early_stopped"]))


if __name__ == "__main__":
    main()

===== FILE code/sagemaker_entry_qwen4.py =====
"""SageMaker entry point Qwen4 — bf16/fp16 + FSDP LoRA (NF4 withdrawn).

Reworked per docs/QWEN4-35B-TRAINING-PLAN.md + coordinator decisions + codex
FSDP recipe (2026-12-13): FSDP2 manual fully_shard (Qwen4MoeTextDecoderLayer
only, bf16 param/fp32 reduce), PLE NGramEmbedding AlignDevicesHook cpu +
ignored_params (default ON), Run A r=64/alpha=128 (~82M trainable), expert
LoRA OFF (peft#4161 OPEN — Run B only), ceiling 1000, D1 20% trainer-side
replay + 3% LR re-warm, host-RAM >=76.3 GiB preflight.
Decision A: TOKENS/step held at 8192 (bf16 4-rank seq1024 b2 accum1 / 2-rank
seq2048 b2 accum1 / 1-rank seq2048 b2 accum2; V100/fp16 1024 no-packing).
Decision B: save_only_model=False (full optimizer/scheduler resume).
D10: --holdout-shelves (default satellite_corpus,digest2600) excluded from
training; --frozen-eval + sha256 verify + 13-gram decontam wired (synthesis
later). val 2k = early-stop signal ONLY. CJ: uncensored, private-first.
Codex consolidated audit: ignored_params are nn.Parameter OBJECTS (PLE wrapper
class Qwen4MoeTextNGramEmbedding); FSDP2 handoff env (NO_WRAP, SHARDED_STATE_DICT);
single-card device_map DICT puts PLE on cpu (literal 'cuda' OOMs at load);
decontam RE-MEASURED (drop rate>=0.5 OR run>=100; quarantine [0.1,0.5)/[50,100);
>=4-run rule withdrawn); paraphrase = OFFLINE embedding NN pre-flight; fused-head
GO/NO-GO gate (trl _fused_forward, no logits); MERGE GATE aborts until
MERGE_QWEN4_DONE marker (--merge-done-marker).

On ml.g6e.12xlarge (4x L40S) this entry launches TORCHRUN with one rank per
GPU; single-GPU hosts run the script directly. Defaults resolve INSIDE
qlora_train_qwen4.py from WORLD_SIZE/dtype — hp values below are overrides.

JOB-SIDE REQUIREMENTS (the launch call, NOT this script):
    * CheckpointConfig={"S3Uri": "s3://<bucket>/qwen4-checkpoints",
      "LocalPath": "/opt/ml/checkpoints"} — /opt/ml/model is RESERVED
      (v1/v2 lesson). Best checkpoint + adapter also copied into
      /opt/ml/model → model.tar.gz.
    * training channel must carry BOTH combined_qwen4_corpus.jsonl AND the
      original combined_corpus.jsonl (D1 replay 20% is mixed trainer-side;
      the telesto merge excludes combined* files). Set replay_corpus hp to
      its mounted filename, or replay_fraction=0 to disable explicitly.

HYPERPARAMETERS (override auto-defaults):
    setup_only / time_step     gates (time_step → steps→hours→$ at hourly_rate)
    hourly_rate=15.0           g6e.12xlarge ≈ $15/h ($197.60 ≈ 13 h)
    dtype=bf16|fp16            fp16 for V100 (pluto)
    ple_on_cpu=true            PLE 38 GiB on CPU (pluto/RunPod; FSDP scaffold
                               pending codex wrap-policy PLE exclusion)
    no_fsdp=true               single-card A100-80GB path (with ple_on_cpu)
    packing / no_packing       force D3 packing on/off (auto: bf16 on, fp16 off)
    seq_len / grad_accum / lora_r / max_steps   recipe overrides
    replay_corpus=<filename>   original combined_corpus.jsonl in training channel
    replay_fraction=0.2        D1 (0 disables)
    fsdp_layer_cls=<name>      override auto-detected wrap class (TODO codex)
    lora_target_parameters     'off' disables D2 experts; patterns override
                               (auto: ON world>1, OFF world==1)

OTHER PATHS (no SageMaker):
    pluto:  torchrun --nproc_per_node=3 qlora_train_qwen4.py --dtype fp16 \
            --ple-on-cpu --replay-corpus … --corpus … --model-path … --time-step
            (NOTE: experts-on memory math tight on 32 GB V100s — consider
            --lora-target-parameters off there; coordinator flag pending)
    RunPod: python qlora_train_qwen4.py --ple-on-cpu --no-fsdp --time-step
Nothing launches until CJ picks compute; AWS quotas still PENDING.
"""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))

def pip(*args):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-cache-dir", *args])

# flash-attn may compile from source if no matching wheel: cap nvcc parallelism
# so the build doesn't OOM the host alongside everything else.
os.environ.setdefault("MAX_JOBS", "4")

print("=== installing torch 2.8.0+cu128 (satisfies pin torch>=2.6,<3) ===", flush=True)
pip("torch==2.8.0+cu128", "torchvision==0.23.0+cu128", "torchaudio==2.8.0+cu128",
    "--index-url", "https://download.pytorch.org/whl/cu128")
print("=== installing qwen4 training freeze (codex-audited pins) ===", flush=True)
pip("-r", os.path.join(HERE, "requirements-qwen4.txt"))

hp = {}
hp_path = "/opt/ml/input/config/hyperparameters.json"
if os.path.exists(hp_path):
    hp = json.load(open(hp_path))
print("hyperparameters:", json.dumps(hp), flush=True)

corpus_file = hp.get("corpus_file", "combined_qwen4_corpus.jsonl")
corpus = os.path.join("/opt/ml/input/data/training", corpus_file)
model_path = hp.get("model_path", "/opt/ml/input/data/base_model")

# GPU count: SageMaker sets SM_NUM_GPUS; fall back to torch's device count.
nproc = int(hp.get("nproc_per_node", os.environ.get("SM_NUM_GPUS", "0")) or 0)
if nproc <= 0:
    nproc = int(subprocess.check_output(
        [sys.executable, "-c", "import torch;print(torch.cuda.device_count())"]).strip() or 1)
nproc = max(1, nproc)
print("=== ranks: %d ===" % nproc, flush=True)

script = os.path.join(HERE, "qlora_train_qwen4.py")
if nproc > 1:
    cmd = [sys.executable, "-m", "torch.distributed.run",
           "--nproc_per_node", str(nproc), "--master_port", "29500", script]
else:
    cmd = [sys.executable, script]

cmd += [
    "--corpus", corpus,
    "--model-path", model_path,
    "--output-dir", "/opt/ml/checkpoints",   # CheckpointConfig LocalPath (S3 sync)
    "--final-dir", "/opt/ml/model",          # tarred into model.tar.gz at job end
    "--max-samples", str(hp.get("max_samples", "40000")),
    "--val-samples", str(hp.get("val_samples", "2000")),
    "--max-steps", str(hp.get("max_steps", "1000")),
    "--lr", str(hp.get("lr", "2e-4")),
    "--eval-steps", str(hp.get("eval_steps", "50")),
    "--patience", str(hp.get("patience", "3")),
    "--save-steps", str(hp.get("save_steps", "50")),
    "--save-total-limit", str(hp.get("save_total_limit", "6")),
    "--seed", str(hp.get("seed", "42")),
    "--dtype", str(hp.get("dtype", "bf16")),
    "--hourly-rate", str(hp.get("hourly_rate", "15.0")),
    "--replay-fraction", str(hp.get("replay_fraction", "0.2")),
]
# auto-resolved in the trainer unless explicitly overridden:
if hp.get("seq_len"):
    cmd += ["--seq-len", str(hp["seq_len"])]
if hp.get("batch_size"):
    cmd += ["--batch-size", str(hp["batch_size"])]
if hp.get("grad_accum"):
    cmd += ["--grad-accum", str(hp["grad_accum"])]
if hp.get("lora_r"):
    cmd += ["--lora-r", str(hp["lora_r"])]
if hp.get("param_path"):
    cmd += ["--param-path", str(hp["param_path"])]
if hp.get("val_eval_samples"):
    cmd += ["--val-eval-samples", str(hp["val_eval_samples"])]
if str(hp.get("ple_on_cpu", "")).lower() == "false":
    cmd.append("--no-ple-on-cpu")
if hp.get("replay_corpus"):
    cmd += ["--replay-corpus",
            os.path.join("/opt/ml/input/data/training", str(hp["replay_corpus"]))]
# D10 eval architecture
if hp.get("holdout_shelves") is not None:
    cmd += ["--holdout-shelves", str(hp["holdout_shelves"])]
if hp.get("frozen_eval"):
    cmd += ["--frozen-eval",
            os.path.join("/opt/ml/input/data/training", str(hp["frozen_eval"]))]
if hp.get("frozen_eval_sha256"):
    cmd += ["--frozen-eval-sha256", str(hp["frozen_eval_sha256"])]
if hp.get("decontam_ngram"):
    cmd += ["--decontam-ngram", str(hp["decontam_ngram"])]
if hp.get("merge_done_marker"):
    cmd += ["--merge-done-marker", str(hp["merge_done_marker"])]
if hp.get("pre_cutoff_ids"):
    cmd += ["--pre-cutoff-ids",
            os.path.join("/opt/ml/input/data/training", str(hp["pre_cutoff_ids"]))]
if hp.get("audited_selection_hash"):
    cmd += ["--audited-selection-hash", str(hp["audited_selection_hash"])]
if hp.get("target_tokens_per_step"):
    cmd += ["--target-tokens-per-step", str(hp["target_tokens_per_step"])]
if str(hp.get("packing", "")).lower() == "true":
    cmd.append("--packing")
elif str(hp.get("packing", "")).lower() == "false":
    cmd.append("--no-packing")
if str(hp.get("ple_on_cpu", "false")).lower() == "true":
    cmd.append("--ple-on-cpu")
if str(hp.get("no_fsdp", "false")).lower() == "true":
    cmd.append("--no-fsdp")
if hp.get("fsdp_layer_cls"):
    cmd += ["--fsdp-layer-cls", str(hp["fsdp_layer_cls"])]
if hp.get("lora_target_parameters"):
    cmd += ["--lora-target-parameters", str(hp["lora_target_parameters"])]
if str(hp.get("setup_only", "false")).lower() == "true":
    cmd.append("--setup-only")
if str(hp.get("time_step", "false")).lower() == "true":
    cmd.append("--time-step")

print("=== running:", " ".join(cmd), flush=True)
subprocess.check_call(cmd)
print("=== entry point qwen4 complete ===", flush=True)

===== FILE scripts/v3-prep.sh =====
#!/bin/bash
set -x
echo "=== PULL WEIGHTS (telesto -> pluto LAN) $(date -Is)"
mkdir -p ~/models/v3-base
rsync -a --info=progress2 telesto:/NAS/models-telesto/safetensors/Qwen3.8-27B-Heretic-Abliterated-Uncensored/ ~/models/v3-base/ || exit 1
echo "=== VENV $(date -Is)"
uv venv ~/venv-v3 --python 3.12 || exit 1
uv pip install --python ~/venv-v3/bin/python torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128 || exit 1
uv pip install --python ~/venv-v3/bin/python transformers==5.27.1 peft==0.22.0 trl==1.20.0 accelerate==1.16.0 datasets==5.2.0 bitsandbytes==0.51.0 flash-linear-attention==0.6.0 fla-core==0.6.0 triton==3.4.0 numpy==2.1.2 einops==0.8.2 sentencepiece pandas==3.1.1 || exit 1
uv pip install --python ~/venv-v3/bin/python causal-conv1d || echo "causal-conv1d install failed (non-fatal, fla may fall back)"
echo "=== KERNEL SMOKE sm70 GPU2 $(date -Is)"
CUDA_VISIBLE_DEVICES=2 ~/venv-v3/bin/python - << "PY"
import torch, triton
print("torch", torch.__version__, "triton", triton.__version__, "cap", torch.cuda.get_device_capability(0))
try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    B,H,T,D = 1,2,64,64
    q=torch.randn(B,H,T,D,device="cuda",dtype=torch.float16,requires_grad=True)
    k=torch.randn_like(q,requires_grad=True); v=torch.randn_like(q,requires_grad=True)
    g=torch.randn(B,H,T,device="cuda",dtype=torch.float32).sigmoid().log().requires_grad_(True)
    beta=torch.rand(B,H,T,device="cuda",dtype=torch.float16).requires_grad_(True)
    o,_=chunk_gated_delta_rule(q,k,v,g,beta)
    o.sum().backward()
    print("FLA_GATED_DELTA_SM70_OK", o.shape, q.grad is not None)
except Exception as e:
    print("FLA_GATED_DELTA_SM70_FAIL", type(e).__name__, str(e)[:300])
PY
echo "=== PREP DONE $(date -Is)"

===== FILE scripts/v3_subset.py =====
import json, random, hashlib, os
SRC='/NAS/Dropbox/Training Corpora/Qwen4-35B-2026-12-13/combined_qwen4_corpus.jsonl'
REPLAY='/NAS/Dropbox/Training Corpora/Qwen3.8-27B-2026-11-12/combined_corpus.jsonl'
OUT=os.path.expanduser('~/corpus-work/v3-subset'); os.makedirs(OUT,exist_ok=True)
HOLD={'satellite','2600'}
rows=[]
for line in open(SRC):
    try: o=json.loads(line)
    except Exception: continue
    if o.get('source') in HOLD: continue
    rows.append(line)
random.seed(42); random.shuffle(rows)
val=rows[:2000]; train=rows[2000:42000]
rep=[line for line in open(REPLAY)]
random.seed(42); random.shuffle(rep); rep=rep[:8000]
for name,data in [('train',train),('val',val),('replay',rep)]:
    p=f'{OUT}/v3_{name}.jsonl'
    open(p,'w').writelines(data)
    print(name, len(data), hashlib.sha256(open(p,'rb').read()).hexdigest()[:16], flush=True)
print('SUBSET_DONE', flush=True)

===== FILE code/requirements-qwen4.txt =====
# Qwen4-35B-A3B training freeze — FINAL pins per dix-codex PyPI wheel/source
# audit (2026-12-13), docs/QWEN4-35B-TRAINING-PLAN.md "Code & pins".
#
# NF4/QLoRA WITHDRAWN for this arch: bnb never quantizes the fused 3D routed
# experts (32.2B) or the PLE ngram embedding (20.5B) — ~105 GB stays bf16
# (bitsandbytes#1849). Path is bf16/fp16 + FSDP on g6e.12xlarge (4x L40S).
# bnb is still pinned (codex) but NOT used for quantization here; the setup
# gate is the real compatibility test (bnb 0.51.0 CI does not cover transf 5.x).
#
# torch is installed separately by sagemaker_entry_qwen4.py from the cu128
# index (torch>=2.6,<3 satisfied by 2.8.0+cu128); listed here for completeness.
transformers==5.27.1   # floor 5.26.0 = first qwen4_moe release (PR #51678); 5.27.1 adds PLE-packed-conv/mtp/indexer/router/M-RoPE fixes
peft==0.22.0           # target_parameters supported (>=0.21.3, peft#4189); NEVER all-linear (peft#4247 breaks v5 fused-MoE forwards)
trl==1.20.0
bitsandbytes==0.51.0
accelerate==1.16.0
datasets==5.2.0
torch>=2.6,<3
# --- supporting libs ---
# D3 doc-boundary masking: packing requires flash-attn-2 varlen (position_ids
# reset isolates documents). bf16 paths only; V100/fp16 runs without packing.
# TODO(codex): pin a PREBUILT wheel matching torch 2.8+cu128 (GitHub releases)
# — a source build needs nvcc and ~30 min; entry caps MAX_JOBS=4 meanwhile.
flash-attn
# gated-delta kernels (v2 freeze pins; coverage at these versions confirmed
# at the setup gate, not assumed):
flash-linear-attention==0.6.0
fla-core==0.6.0
triton==3.4.0
# tokenizers / safetensors / huggingface_hub / hf-xet / fsspec / pyarrow are
# LEFT UNPINNED: transformers 5.27.1 + datasets 5.2.0 resolve their own ranges
# (the v2 freeze pins predate transformers 5.x and could conflict).
numpy==2.1.2
einops==0.8.2
sentencepiece
pandas==3.1.1
