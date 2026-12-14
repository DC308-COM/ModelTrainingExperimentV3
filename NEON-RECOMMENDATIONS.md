# NEON Recommendations — Post-Update Audit (`a7bed58`..`d4c6721`)

Audit date: 2026-12-14  
Audited commits: `a7bed58` (eval scoring harness + NVD enrichment) and `d4c6721` (closure + NEON fix batch WIP) vs. `423614a`  
Scope: `code/qlora_train_qwen4.py`, `code/sagemaker_entry_qwen4.py`, `docs/QWEN4-35B-TRAINING-PLAN.md`, `eval/{SCORING.md,scoring.py,enrich_cwe.py,manifest.json,time_holdout_*.jsonl}`, and pluto 27B scripts (`scripts/v3_subset.py`, `scripts/v3-prep.sh`).

---

## 1. Status of Previous Findings (What Landed Cleanly)

The `a7bed58` + `d4c6721` batch resolved several real blockers:
- **F1 (`sagemaker_entry_qwen4.py`):** Removed hardcoded `--max-steps`, `--lr`, `--eval-steps`, and `--save-steps` defaults; they are now forwarded only on explicit override, stopping `full_ft` LR (`2e-5`) from being clobbered to `2e-4`.
- **F4 (`qlora_train_qwen4.py`):** Default `--save-steps` aligned to `100` (`== eval_steps`) with an explicit `save_steps % eval_steps != 0` abort.
- **F8 (`qlora_train_qwen4.py`, `QWEN4-35B-TRAINING-PLAN.md`):** Replaced unclamped `cosine_with_min_lr` (`TMaxTrainer`) with `warmup_stable_decay` (`WSDTrainer`), eliminating post-`T_max` LR re-inflation.
- **F10 / F11 / F12 / F13 / F16 / F18 / NEW-4 / NEW-5:** `fused_head_gate` now aborts on all paths; `filter_pre_cutoff_ids` now covers replay; D1 `weighted_sample()` replaces prefix select; unimplemented 8–32k CPT claim dropped; `apply_full_ft_mask` checks bias-inclusive dims and asserts `FULL_FT_TRAINABLE_EXPECTED = 1_326_126_720`; `--resume` is now opt-in; `selection_hash()` + `--audited-selection-hash` added.
- **Eval spec & claim hierarchy (`eval/SCORING.md`, `eval/manifest.json`):** Clean separation between primary generalization (`novel_reasoning`, `time_holdout`, `gsm8k`, `math_clean428`) and memorization-confounded suites (`secqa_v2`, `mmlu_*`, `cybermetric_500`).

---

## 2. New & Remaining Blocking Bugs in `code/qlora_train_qwen4.py`

### 2.1 Multi-Rank LoRA Crashes Immediately Inside `fsdp2_wrap()` (F21 Regression)
- **Bug:** Moving `model = get_peft_model(model, lora)` *before* `fsdp2_wrap(model, ignored_params)` was the right direction, but `get_peft_model` wraps the model in `PeftModelForCausalLM`, prepending `base_model.model.` to every module name.
- `fsdp2_wrap()` still matches layers with `re.fullmatch(r"model\.language_model\.layers\.\d+", n)`. On a `PeftModel`, the actual path is `base_model.model.model.language_model.layers.N`, so it matches **zero layers** and immediately raises `RuntimeError("No language_model.layers.N modules found for FSDP wrap")`.
- **Fix:** Match `(?:base_model\.model\.)?model\.language_model\.layers\.\d+` (or unwrap via `model.get_base_model()` when collecting layers while still calling `fully_shard` on the outer `model`).

### 2.2 F15 Rank-0 Loading + F17 FP32 `full_ft` Will OOM Host RAM
- **Bug 1 (all ranks load full weights):** `Qwen4MoeForConditionalGeneration.from_pretrained(model_path, **load_kwargs)` executes unconditionally on **every rank** before `if RANK == 0: ... else: model = model.to(torch.device("meta"))`. On a 4-GPU node, all 4 ranks materialize the full model in CPU RAM simultaneously before ranks 1–3 discard it to `meta`.
- **Bug 2 (FP32 load of all 55B params):** Under `param_path == "full_ft"`, `compute_dtype = torch.float32` loads the entire 35B MoE + 20.5B PLE model in FP32 (~224 GiB per rank × 4 ranks ≈ ~900 GiB CPU RAM!), while `RAM_PREFLIGHT_GIB` is still `76.3`. Only the **1.326B trainable weights** need FP32 master precision—the ~54B frozen routed experts + PLE should stay BF16.
- **Fix:**
  1. On `use_fsdp and multi`, only load `from_pretrained` on `RANK == 0`; instantiate ranks `1..N-1` from config inside `with torch.device("meta"):` (e.g., `AutoConfig` + `from_config`) so non-main ranks use ~0 CPU RAM.
  2. For `full_ft`, load the base model in `torch.bfloat16` and upcast **only** the `requires_grad=True` modules (`self_attn`, `linear_attn`, `shared_expert` — 1.326B params, +2.65 GiB) to `torch.float32`, OR verify your FSDP2 `MixedPrecisionPolicy` behavior with mixed-dtype params before launch. Update `RAM_PREFLIGHT_GIB` accordingly.

### 2.3 `WSDTrainer.wsd_steps = 2500` Disables Cooldown for `full_ft` and Short Pilots
- **Bug:** `WSDTrainer` hardcodes `wsd_steps = 2500` with `num_decay_steps = 500`, so cooldown starts at step **2,000**.
- Because `eff_max_steps = min(args.max_steps, 1000)` for `full_ft` (and pilots are 100–600 steps), `full_ft` runs at flat peak LR (`2e-5`) until step 1,000 and **never decays**.
- **Fix:** Tie WSD horizon to `min(eff_max_steps, args.wsd_steps)` (defaulting `wsd_steps` to `eff_max_steps` when `eff_max_steps < 2500`) and compute `num_decay_steps = max(1, int(0.15 * wsd_steps))` (or expose `--wsd-steps` / `--wsd-decay-steps`).

### 2.4 `CadenceCallback` Logging, Resume State, and `RouterLoadHook` Bugs
- **F9 resume state silently not saved:** `CadenceCallback` defines `state_dict()` / `load_state_dict()`, but inherits only from `TrainerCallback`, **not** `transformers.trainer_callback.ExportableState`. HuggingFace `Trainer` only serializes callback state for `ExportableState` subclasses, so `best_general` and `last_general_ppl` will still reset to `None` on `--resume`.
- **Broken domain logging (`self._logged_step`):** In `on_evaluate()`, `if self._logged_step != state.global_step:` triggers on the **first** per-domain sub-eval only, logging that single domain's dict and skipping all subsequent domains' PPLs. Then the `GENERAL_KEY` branch logs `{"general_512_ppl": ...}` without the `eval_` prefix.
- **`RouterLoadHook` never resets:** `self.counts[name]` still accumulates from step 0 across the entire run, diluting late-training routing drift with early steps. Reset `self.counts.clear()` after reading `load_cv()` at each eval.

### 2.5 Dead CLI Wiring & Missing SageMaker Forwarding
- **Dead arguments in `qlora_train_qwen4.py`:** `--val-corpus`, `--gsm8k-val`, and `--frozen-suite-dir` are declared in `argparse` but **never referenced anywhere** in `main()`. Passing `--val-corpus` still re-carves `val_ds` out of `--corpus` and ignores the explicit val file.
- **Missing forwarding in `code/sagemaker_entry_qwen4.py`:** Does not forward `--general-val-corpus`, `--val-corpus`, `--gsm8k-val`, `--frozen-suite-dir`, `--shelf-weights`, or `--resume`. Any SageMaker job will therefore silently fall back to the security val subset for `val_general_512` instead of Wikipedia.

### 2.6 Remaining Unfixed Bugs from the Previous Audit (`qlora_train_qwen4.py`)
- **`fsdp2_wrap()` hardcodes BF16:** `MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)` ignores `--dtype fp16`.
- **CPU batch in `fused_head_gate()`:** `batch = next(iter(dl))` in `--setup-only` / `--time-step` is still not moved to CUDA (`trainer._prepare_inputs(batch)`) before `trainer.model(**inputs)`.
- **`TrainableOnlySave` does not delete unpruned weights:** It writes `trainable_only.safetensors` and `pytorch_model_fsdp.bin` *alongside* Trainer's full ~113 GB model checkpoint rather than removing the full shards.
- **Unprotected multi-rank cleanup & FSDP2 final save:** Post-training `shutil.rmtree`, `trainable_state_dict(trainer.model)` (which still returns only rank-local DTensor shards under FSDP2 without `get_model_state_dict(..., full_state_dict=True)`), `torch.save`, and `shutil.copytree` run on every rank without `RANK == 0` guards or `dist.barrier()`.
- **Validation set skewed by training weights:** `weighted_sample()` sorts indices (`idx.sort()`) and slices the tail 2,000 rows as `val_ds`. That means `val_ds` is drawn with D1 training weights instead of the unweighted corpus distribution (and depends on file ordering). Carve `val_ds` uniformly *before* weighted training sampling.
- **`assert_selection_hash()` is soft when omitted:** Make missing `--audited-selection-hash` a hard abort unless `--setup-only` or `--time-step` is set, and complete `audit_v2` against the real weighted + Wikipedia-replay mixture before launch.

---

## 3. Blocking Bugs in the New Evaluation Suite (`eval/`)

### 3.1 Frozen Manifest Integrity Broken (`SHA256 MISMATCH`)
`eval/enrich_cwe.py` modified `time_holdout_post.jsonl` and `time_holdout_pre.jsonl` in place without updating `eval/manifest.json`:
- `eval/time_holdout_post.jsonl`: actual `71d37b501976...` ≠ manifest `7d92cd35d3bc...`
- `eval/time_holdout_pre.jsonl`: actual `b39ccebc5e88...` ≠ manifest `e35eb58f97a4...`
- Also, `manifest.json` lists `public_ood/math_subset500` in `components`, not `public_ood/math_clean428` (which `SCORING.md` mandates for math claims).
- **Fix:** Finalize `time_holdout_*.jsonl` cleanup (below), then regenerate and commit the updated SHA256 hashes (and add `math_clean428`) in `eval/manifest.json`.

### 3.2 Corrupted & Missing `expected` Labels in `time_holdout_*.jsonl`
Direct inspection of the 400 enriched rows shows two severe ground-truth defects:
- **High all-null rate (unscoreable items):**
  - `time_holdout_post.jsonl` (200 rows): **31 items (15.5%)** have all 5 `expected` fields `null` (`product`: 73, `version`: 62, `vuln_class`: 40, `fix_version`: 5, `cwe`: 169).
  - `time_holdout_pre.jsonl` (200 rows): **79 items (39.5%)** have all 5 `expected` fields `null` (`product`: 90, `version`: 52, `vuln_class`: 3, `fix_version`: 0, `cwe`: 61). `enrich_cwe.py` silently swallowed NVD 403/429 rate-limit failures (`except Exception: time.sleep(8)` → `return None`) and left ~70% of `pre` without CWEs.
- **Multi-sentence regex garbage in `expected.product` and `expected.vuln_class`:**
  - `parse_cve_expected()` uses `\bin\s+([A-Za-z0-9_.\- ]+?)\s+([0-9][0-9A-Za-z_.\-]*)`, which matches across periods and sentence boundaries.
  - **15 items in `post` and 13 in `pre`** have >40-char sentence fragments as `product`, e.g.:
    `"product": "GStreamer gst-plugins-bad mxfdemux handling of MXF Index Table Segment data. Crafted index metadata can lead to an out-of-range lookup during a seek and terminate the media process. A Fedora"`, `"version": "43"`.
  - Under `score_time_holdout_recall()`'s exact string match (`_norm(pred) == _norm(e)`), these fields are **unmatchable (guaranteed 0% recall)**.
- **Fix:**
  1. Re-run `enrich_cwe.py` with an NVD API key (or exponential backoff + retry logging + resume-only-missing) and populate `product`/`version` primarily from NVD structured CPEs (`configurations[].nodes[].cpeMatch`), not cross-sentence regexes.
  2. Tighten `parse_cve_expected()` regexes to disallow periods/sentence breaks (`[^.\n]`) and cap `product` length, or manually/LLM-verify the 400 `expected` records once before re-freezing `manifest.json`.

### 3.3 Conceptual & Implementation Bugs in `eval/scoring.py`
1. **No inference/scoring runner or prompt spec for `time_holdout`:**
   - `time_holdout_*.jsonl` stores the full CVE description in `text`. If `text` is passed directly to the model, `product`, `version`, and `vuln_class` are **already in the prompt** (testing reading-comprehension extraction, not domain generalization), whereas **`cwe` is absent from `text`** (testing genuine unseen vulnerability classification).
   - **Recommendation:** Define an explicit, frozen prompt template in `eval/SCORING.md` and report **CWE classification accuracy** (unseen label prediction) separately from **structured field extraction** (`product`/`version`/`fix_version`). Add a standalone `eval/run_eval.py` script that runs base + adapter checkpoints over the frozen suite, logs per-item generations/verdicts, and computes Wilson 95% CIs.
2. **Broken MATH `\boxed{...}` parser:**
   - `score_exact_match(..., kind="math")` uses `re.findall(r"\\boxed\{([^}]*)\}", s)`. Any nested-brace expression like `\boxed{\frac{1}{2}}` or `\boxed{\sqrt{2}}` fails to match and falls back to the raw last line, causing false negatives on `math_clean428`.
   - **Fix:** Replace with a balanced-brace extractor (matching `{` / `}` depth from the last `\boxed{`) plus standard LaTeX normalization (e.g., strip `\left`/`\right`, whitespace, `\$`, trailing `.`).
3. **Invalid JSON & ground-truth leakage in `judge_prompt()`:**
   - `judge_prompt()` asks for single-quoted pseudo-JSON (`{'score':0|0.5|1,'rationale':'...'}`), which fails `json.loads()`.
   - For `time_holdout`, `judge_prompt()` includes `EXPECTED: {item.get('expected')}` in the extraction prompt—leaking ground truth to the extractor and biasing recall upward. Remove `EXPECTED` from the extraction prompt.
4. **`load_frozen_eval()` suite-name mismatch:**
   - `qlora_train_qwen4.py` checks `if suite in ("time_holdout", "time-holdout", "temporal"):`, which never matches the actual `"time_holdout_post"` / `"time_holdout_pre"` values in the JSONL files.

---

## 4. Pluto (3× V100) 27B Track — Still Unaddressed

Per the 2026-12-14 operator decision, the two-arm capacity test moves to Qwen4 on 4 cards, leaving pluto for a **single modern-LoRA smoke + baseline** on Qwen3.8-27B. The pluto prep files were untouched in this batch and still block that run:
- **Create a dedicated `code/lora_train_27b_v100.py`:** Do not overload `qlora_train_qwen4.py` (now deeply coupled to Qwen4 MoE, PLE, BF16 FSDP2, and `1_326_126_720` full-FT asserts). Use `Qwen3_5ForConditionalGeneration`, target `self_attn|linear_attn|mlp.(gate|up|down)_proj`, and start with **4-bit NF4 + FP16 compute + DDP across 3× V100** (~18–22 GiB/card, zero PCIe weight all-gathers).
- **Fix `scripts/v3_subset.py`:** Still loads ~60 GB of JSONL into Python RAM, lacks `MERGE_QWEN4_DONE` check, lacks pre-cutoff CVE filtering, does not deduplicate replay vs. val, and points `REPLAY` to the old cybersecurity corpus instead of Wikipedia.
- **Fix `scripts/v3-prep.sh`:** Still swallows `sm_70` kernel smoke failures (`except Exception` exits 0). Make it fail loudly and add a 1-step FP16 forward/backward overflow smoke on 27B.
- **Re-baseline Heretic 27B:** `v3-prep.sh` syncs `Qwen3.8-27B-Heretic-Abliterated-Uncensored`, not v2's `Huihui-Qwen3.8-27B-abliterated`; run the frozen eval suite on the untouched Heretic base before comparing any adapter.
- **Pilot modern LoRA knobs (paired `seed=42`, 50–100 steps):** Compare vanilla LoRA (`r=32–64`, `dropout=0.0`) against **NoRA** (`init_lora_weights="nora"`, `lora_alpha=r`, `peft==0.22.0`) + **LoRA+** (`create_loraplus_optimizer(loraplus_lr_ratio=4.0)`) + WSD cooldown, then average the top-3 cooldown checkpoints (SWA/model soup) before final export.

---

## 5. Staged Fixes (`./NEON-UPDATED-FILES/`)

All code, evaluation, and prep fixes recommended in §§2–4 are staged in `./NEON-UPDATED-FILES/` (preserving repository relative paths; syntax-checked via `py_compile` / `bash -n` and unit-tested for `scoring.py`) so you can diff and promote them cleanly:

| Staged File (`./NEON-UPDATED-FILES/...`) | Target Path | Key Fixes Included |
| :--- | :--- | :--- |
| `code/qlora_train_qwen4.py` | `code/qlora_train_qwen4.py` | Fixes `PeftModel` `base_model.model.` regex & `--dtype` in `fsdp2_wrap()`; restricts `from_pretrained` to `RANK == 0` with `meta` init on non-main ranks; upcasts only the 1.326B trainable weights to FP32 for `full_ft`; scales WSD horizon/decay to `eff_max_steps` (`--wsd-steps`, `--wsd-decay-steps`); adds `ExportableState` to `CadenceCallback`, fixes per-domain logging, resets `RouterLoadHook` each eval; wires `--val-corpus` and carves unweighted val before weighted sampling; moves `fused_head_gate` dry batch to CUDA; removes unpruned shards in `TrainableOnlySave`; adds `RANK == 0` + `dist.barrier()` + FSDP2 full-tensor gather for final saves; enforces hard `--audited-selection-hash` gate on real runs; fixes `time_holdout_post` suite matching. |
| `code/sagemaker_entry_qwen4.py` | `code/sagemaker_entry_qwen4.py` | Forwards `--general-val-corpus`, `--val-corpus`, `--gsm8k-val`, `--frozen-suite-dir`, `--shelf-weights`, `--wsd-steps`, `--wsd-decay-steps`, and `--resume` from `hyperparameters.json`. |
| `code/lora_train_27b_v100.py` | `code/lora_train_27b_v100.py` *(new)* | Dedicated Qwen3.8-27B (`Qwen3_5ForConditionalGeneration`) NF4 + FP16 DDP trainer for 3× V100: targets `self_attn\|linear_attn\|mlp`, supports paired `seed=42` vanilla vs. NoRA (`peft==0.22.0`) + LoRA+ (`loraplus_lr_ratio=4.0`) + WSD + `ExportableState` general-domain guard + top-K checkpoint SWA (model soup). |
| `eval/scoring.py` | `eval/scoring.py` | Balanced-brace `\boxed{...}` extractor for MATH (`\boxed{\frac{1}{2}}`, `\boxed{\sqrt{2}}`); tightened `parse_cve_expected()` (no cross-sentence matches); valid double-quoted JSON in `judge_prompt()` with `EXPECTED` leakage removed; frozen `time_holdout_model_prompt()`; separate `cwe_match` reporting + `wilson_ci()`. |
| `eval/enrich_cwe.py` | `eval/enrich_cwe.py` | Adds `NVD_API_KEY` support, exponential backoff + failure logging, `--only-missing` resume, scrubs malformed >40-char regex `product`/`vuln_class` values, and adds `--update-manifest` to sync `eval/manifest.json` SHA256s + `math_clean428`. |
| `eval/run_eval.py` | `eval/run_eval.py` *(new)* | Standalone frozen-suite runner against any OpenAI-compatible model + teacher-independent judge endpoint with manifest SHA256 verification, explicit GSM8K/MATH format instructions, per-item JSONL logging, separate CWE accuracy vs. field recall, and Wilson 95% CIs. |
| `scripts/v3_subset.py` | `scripts/v3_subset.py` | Constant-memory Algorithm R reservoir sampling, `MERGE_QWEN4_DONE` gate, holdout + pre-cutoff CVE filtering on main and replay, SHA256 deduplication against train/val, and general-domain replay + `v3_general_val_512.jsonl` output. |
| `scripts/v3-prep.sh` | `scripts/v3-prep.sh` | Fails non-zero on `sm_70` `fla` kernel smoke failure and adds a 1-step 27B NF4+FP16 NaN/Inf overflow smoke check. |
| `scripts/merge_qwen4.py` | `scripts/merge_qwen4.py` | Atomic `.tmp` → `os.replace()` corpus write + writes `MERGE_QWEN4_DONE` JSON sentinel with SHA256 & counts. |
| `scripts/merge_full_ft.py` | `scripts/merge_full_ft.py` *(new)* | Shard-streaming merger that patches `trainable_weights.pt` (Run A full-FT) back into base BF16 safetensors while keeping untouched expert/PLE shards byte-identical. |

### Independent Adversarial Review Pass & Local Verification (Applied to `./NEON-UPDATED-FILES/`)

A second-pass adversarial review of the staged files caught **6 critical FSDP2 multi-rank bugs** and **4 medium polish issues**, all of which have been applied to `./NEON-UPDATED-FILES/`:

- **Critical FSDP2 fixes (`code/qlora_train_qwen4.py`):**
  1. Split `apply_ac_wrappers(model)` out of `fsdp2_wrap()` so `checkpoint_wrapper` runs on all ranks *before* rank 0 captures `original_sd` (prevents `_checkpoint_wrapped_module.` key mismatch).
  2. Removed the `device.type != "meta"` guard in `apply_full_ft_mask()` so every rank upcasts the 1.326B trainable targets to `torch.float32` identically.
  3. Stripped `._checkpoint_wrapped_module.` before matching `LORA_TARGETS` in `TrainableOnlySave` and final `full_ft` saves, with a hard `RuntimeError` if zero tensors match.
  4. Broadcast non-persistent `meta` buffers (`meta_buf_sd`, e.g., RoPE `inv_freq`) from rank 0 after `fsdp2_load_full_state_dict()`.
  5. Split PLE `ignored_params` (`PLE_PARAM_SUFFIX`) into `ple_sd`, passed root `ignored_params` to `fully_shard(model, ...)`, broadcast `ple_sd` on CPU explicitly, and attached `apply_ple_cpu_hook()` once on all ranks post-load.
  6. Moved rank-0 `model` to `meta` after capturing `original_sd` / `ple_sd` / `meta_buf_sd` (before `fully_shard()`), freeing them with `del ...; gc.collect()` after broadcast.
- **Medium polish fixes:** Clamped WSD decay steps in `qlora_train_qwen4.py`; saved SWA weights in `fp32` + set `attn_implementation="sdpa"` in `code/lora_train_27b_v100.py`; added `<think>...</think>` stripping, `CWE-079` leading-zero normalization, and `\frac12` / `\,` / `1,000` / `\mathrm` / `\operatorname` normalization in `eval/scoring.py`; preferred application CPEs (`cpe:2.3:a:`) over OS CPEs (`cpe:2.3:o:`) on NVD `AND` nodes in `eval/enrich_cwe.py`.
- **Local verification passed:** `python3 -m py_compile` passed on all 9 `.py` files in `./NEON-UPDATED-FILES/`; `bash -n` passed on `scripts/v3-prep.sh`; unit tests passed on `eval/scoring.py` (**428/428** self-match on `eval/public_ood/math_clean428.jsonl`, **1319/1319** self-match on `eval/public_ood/gsm8k_test.jsonl`, `<think>` stripping, `CWE-079` -> `cwe-79`, LaTeX normalization) and `eval/enrich_cwe.py` (`extract_nvd` preferring `cpe:2.3:a:` over `cpe:2.3:o:`). Live multi-rank FSDP2 execution still requires `--setup-only` and `--time-step` on the target PyTorch 2.8 / Transformers 5.27.1 GPU node.

### Recommended Promotion & Verification Sequence

1. **Diff staged files against live repo:** `diff -ru code/ NEON-UPDATED-FILES/code/` (and same for `eval/` and `scripts/`), then promote accepted files into `code/`, `eval/`, and `scripts/`.
2. **Re-enrich & re-freeze `eval/`:** Run `NVD_API_KEY=... python3 eval/enrich_cwe.py --only-missing --update-manifest` so all 400 `time_holdout` records have clean NVD CWE/CPE targets and `eval/manifest.json` SHA256s match cleanly.
3. **Complete `audit_v2`:** Run decontam + paraphrase against the real weighted-main + Wikipedia-replay selection, commit `audit_v2.selection_hash` to `eval/manifest.json`, and pass `--audited-selection-hash` on launch.
4. **Run gates before committing GPU-hours:**
   - **Qwen4:** `--setup-only` and `--time-step` (verify `FSDP2` wrap on both `full_ft` and `lora`, Rank-0 host RAM peak, PLE on CPU, `fused_head_gate` GO, and `fla` CUDA hub kernel).
   - **Pluto 27B:** Run `scripts/v3-prep.sh`, baseline Heretic 27B with `eval/run_eval.py`, then run the 50–100 step paired `seed=42` pilot (vanilla LoRA vs. NoRA + LoRA+) with `code/lora_train_27b_v100.py`.

---

## 6. Reference Citations & Operator Notes (Preserved from 2026-12-14)

- AACL 2026 PEFT stability audit: *Auditing PEFT Claims: A Stability Probe Unifying Three LoRA-Variant Fragility Patterns* (Nov 2026) — https://aclanthology.org/2026.aacl-short.32.pdf
- NoRA: *Normalized Low-Rank Adaptation* (arXiv:2608.31036, Aug 2026) — https://arxiv.org/abs/2608.31036
- PEFT 0.22.0 release notes (NoRA #3908, Astra #3725, PaCA #3927) — https://github.com/huggingface/peft/releases
- LoRA-Pro: *Are Low-Rank Adapters Properly Optimized?* — https://openreview.net/forum?id=gTwRMU3lJ5

Operator rules & concessions (2026-12-14):
- Treat every LoRA modification as a hypothesis until a cheap paired pilot (`seed=42`, identical data, 50–100 steps) confirms it on our stack.
- Dense-27B full-FT unfreezes ~25B+ params (~200 GB fp32 AdamW), so the two-arm capacity comparison is physically impossible on 3× V100: pluto is scoped to a single modern-LoRA smoke + baselines, and the capacity comparison moves to Qwen4 on 4 cards.
- Frozen-suite never evaluated and missing selection-hash gate recorded as real misses to close before launch.
