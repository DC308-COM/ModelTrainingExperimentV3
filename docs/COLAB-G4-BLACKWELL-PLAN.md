# Colab G4 Blackwell LoRA Plan — Qwen4-35B vs. Huihui Flash-Next Expert LoRA (2026-12-21)

Decision record and resume plan for running `ModelTrainingExperimentV3` LoRA fine-tuning on **Google Colab G4** (`NVIDIA RTX PRO 6000 Blackwell Server Edition`) using a **Google AI Pro** subscription.

## Google AI Pro / Colab G4 Specs (verified 2026-12-21)

- **Plan tier:** Google AI Pro (includes 5 TB Google Drive storage and bundled Colab benefits in supported regions).
- **Included Colab compute:** **200 compute units/month**, expanded accelerator access, higher Gemini quotas.
  - No background execution after closing the browser tab (typical Ultra / Colab Pro+ feature) — keep the tab open and checkpoint directly to Google Drive.
- **G4 runtime hardware:**
  - **GPU:** NVIDIA RTX PRO 6000 Blackwell Server Edition (**96 GB GDDR7 VRAM**) — *not* a data-center B200 (B200s are GCP A4 VMs).
  - **CPU / RAM:** ~48 vCPUs, ~**176–177 GiB system RAM**.
  - **Local disk:** ~**235–242 GB**.
- **Burn rate:** ~8.7–10 CU/hr (~**20 hrs/month** on 200 CU). Exact rate varies by region/demand; verify live inside the Colab resource meter.

## Fleet Audit Snapshot (2026-12-21)

- **Windows workstation (`ModelTrainingExperimentV3`):** HEAD `e8f426a` (now includes `colab/qwen4_g4_blackwell_launch.ipynb`, commit `d5a6b99`).
- **`makemake` (`~/source/repos/ModelTrainingExperimentV3`):** Clean at `e8f426a`; no `~/corpus-work/` or `~/models/`.
- **`pluto` (`~/source/repos/ModelTrainingExperimentV3`):** Behind at **`6926c55`** (2026-12-14) with:
  - 4 modified files: `code/lora_train_27b_v100.py`, `code/qlora_train_qwen4.py`, `eval/eval_runtime.py`, `scripts/merge_lora_27b.py`.
  - 2 untracked files: `scripts/n10_base_rebaseline.py`, `scripts/qlora_train_qwen4.py`.
  - Diff/inspect before pulling or resetting.
  - Lingering DDP ranks from the Dec-15 `full-smoke` run are gone (GPUs 0/1/2 idle ~304–330 MiB, no training Python processes).
  - Audited `T2` selection files live at `~/corpus-work/audit_v2/{train_texts,val_texts}.jsonl` (114 MB + 5.4 MB) + `~/corpus-work/v3_replay_general.jsonl` (26 MB) = **~145 MB total** (`selection_hash`: `588604dccb3e8eaaad3bc3741eb9523ba9a3612e164c903321396fdc93442e1e`).
  - `strata-flashnext.service` serves **`Huihui-Qwen3.8-Flash-Next-abliterated` (`UD-Q4_K_XL` GGUF)** on `:8083` via `~/strata-v100-0143/strata-flashnext.json` (weights under `~/models/Qwen3.8-Flash-Next-GGUF/UD-Q4_K_XL`). GGUF is inference-only.
- **`telesto` (`/NAS/models-telesto/`):**
  - `Huihui-Qwen3.8-Flash-Next-abliterated` BF16 is **not** present (only an empty `Huihui-Qwen3.8-Flash-Next-abliterated-GGUF/UD-Q4_K_XL/` directory).
  - `orcarouter/Qwen3.8-Flash-Next-Uncensored` **is** present in BF16 (**336 GB**).

## Strata Serving Finding (`pluto:~/strata-v100-0143`)

- **No runtime LoRA support** in `strata-v100-0143` (no LoRA hits in `serve/`, `src/`, `strata/`, or `README*`).
- Pack layout (`packs/ud-q4_k_xl/`):
  - `dense.bin` (**1.4 GB**) holds dense weights (`attn_*`, `ssm_*`, `ffn_*_shexp`, `hc_*`, `token_embd`, `output`, router).
  - `native_experts.txt` points to **~77 GB of routed experts** inside `UD-Q4_K_XL` GGUF shards `00002`/`00003`.
  - `strata-flashnext.json` also passes `--native ...-00001-of-00004.gguf` (reads dense GDN/QSA/shared projections natively from GGUF too) and `--mtp mtp/rt`.
- **Consequence:**
  - **`attn_shared` LoRA** only touches dense layers (`self_attn`, `linear_attn`, `shared_expert`) — the 77 GB routed experts and PLE table are untouched, so a dense-only update/repack shortcut is possible.
  - **Expert LoRA** modifies the routed experts → **must merge into the full 360 GB BF16 base, re-quantize to `UD-Q4_K_XL`, and regenerate the pack via `tools/iq_pack.py`** on a large-disk host (not Colab G4's ~240 GB disk). Re-check `--mtp mtp/rt` speculative acceptance after swapping packs.

## Option Comparison on Colab G4 (Decision Pending)

### Option A — `Qwen4-35B-A3B` Run A (Recommended low-risk win first)

- **Notebook ready:** [`colab/qwen4_g4_blackwell_launch.ipynb`](../colab/qwen4_g4_blackwell_launch.ipynb) (11 cells, valid nbformat v4).
- **Base BF16:** **113.7 GB** (`orcarouter/Qwen4-35B-A3B-abliterated`) — fits local disk with ~115 GB free when clearing HF cache and using the ~145 MB `audit_v2` subset instead of the 30.6 GB raw corpus.
- **VRAM:** ~67.7 GiB non-PLE base (38.15 GiB PLE table stays on CPU) → **+16 GB more headroom** than the planned 1× A100-80GB (~73–74 GiB).
- **Host RAM:** `RAM_PREFLIGHT_GIB = 113.0` + 2 GiB decontam index = **115 GiB** vs. ~176 GiB available.
- **Time budget:** Plan estimates ~2.5–3.5 hrs total on 1× A100-80GB (comfortably inside 20 hrs/mo free).
- **Risk:** Low (~90% likely smooth end-to-end execution).

### Option B — `Huihui-Qwen3.8-Flash-Next-abliterated` Expert LoRA (Experiment, ~50/50)

Memory and disk math from [`code/qlora_train_flashnext.py`](../code/qlora_train_flashnext.py) (`Qwen4ExpForConditionalGeneration`, 512 experts/layer, 48 layers, 131 BF16 shards / **360 GB**):

| Target Set | Trainable | Base (NF4+BF16) | LoRA + Grads + `paged_adamw_8bit` | Est. VRAM / 96 GB | Adapter Save | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`attn_shared_experts8`** (experts r=8, attn/shared r=32) | ~1.9 B | ~66.3 GB | ~11–19 GB | **~78–85 GB+** (plus logits/activations) | ~3.8–7.6 GB | **Tight but feasible** (fallback `--expert-rank 4` ≈ ~0.95 B) |
| **`all32`** (experts r=32, attn/shared r=32) | ~7.5 B | ~66.3 GB | ~45–60 GB | ~111–126+ GB | ~15–30 GB | **OOM on 1× G4** |

- **Host RAM:** PLE n-gram table on CPU is **~102 GB BF16** out of ~176 GiB RAM (~74 GiB headroom). Keep loader workers low and avoid caching the full 25.7 GB corpus.
- **Required workarounds / risks:**
  1. **Local disk blocker:** Raw BF16 is **360 GB** > ~240 GB local disk. Must **stream-convert shard-by-shard** into NF4 (~66 GB) + CPU-PLE (~102 GB) = **~168 GB**, deleting each raw shard immediately and caching the converted result in the 5 TB Google Drive so conversion runs once.
  2. **Trainer tweaks:** `qlora_train_flashnext.py` hardcodes `max_mem = {i: "42GiB"}` and `cpu: "300GiB"` (for 4× L40S). On 1× G4, raise GPU budget (e.g., `0: "88GiB"`) and lower CPU cap (e.g., `cpu: "155GiB"`), add `--train-texts`/`--val-texts` to consume the ~145 MB `audit_v2` subset instead of the 25.7 GB raw corpus, and load the pre-quantized NF4 + CPU-PLE checkpoint.
  3. **Unvalidated stack & speed risk:** `qlora_train_flashnext.py` has not yet been gate-validated on real hardware (`BACKLOG.md`). 73,728 LoRA adapters inside `MaterializedExperts`'s Python routing loop on 1× GPU + stock `eval_steps=1`/`save_steps=1` (uploading ~4–7 GB/step to Drive) will likely be very slow. Run **`--setup-only` + `--timing-steps`** first and cap dry-test spend (~10–20 CU).
  4. **Post-training merge & requant host:** Merging the expert LoRA back into 360 GB BF16 cannot run on Colab G4's ~240 GB disk — run merge + `UD-Q4_K_XL` requant + `tools/iq_pack.py` on a large-disk host (e.g., `telesto`). Decide whether to pull `huihui` BF16 (360 GB) or switch base to `orcarouter/Qwen3.8-Flash-Next-Uncensored` (already on `telesto`, 336 GB).

## Immediate Next Steps

1. Decide **Option A** (`Qwen4-35B-A3B` Run A with existing notebook) vs. **Option B** (`Flash-Next` expert LoRA capped dry test).
2. If **Option B**:
   - Confirm base (`huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated` vs. `orcarouter/Qwen3.8-Flash-Next-Uncensored`) and `r=8` with `r=4` fallback.
   - Build `colab/flashnext_expert_lora_g4.ipynb` + minimal G4 wrapper/patch for `qlora_train_flashnext.py`.
3. Stage the ~145 MB `audit_v2` files (`train_texts.jsonl`, `val_texts.jsonl`, `v3_replay_general.jsonl`) into `MyDrive/qwen4-colab-g4/` so Colab runs never touch `pluto`.
4. Optional: inspect/diff `pluto`'s 4 modified + 2 untracked Dec-14 files against `e8f426a` before syncing `pluto`.
