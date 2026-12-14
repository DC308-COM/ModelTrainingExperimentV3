# Qwen4-35B-A3B LoRA run — pre-training & post-training plan (2026-12-13)

Base: `orcarouter/Qwen4-35B-A3B-abliterated` (BF16, 113.7 GB, staged on telesto
`/NAS/models-telesto/orcarouter/Qwen4-35B-A3B-abliterated/`, SHA256SUMS present).
Chosen over huihui/SC117/kitaniai: only build with measured refusal drop
(91.9% → 7.2%) AND capability parity (MMLU/MMLU-Pro/GSM8K), and it publishes
raw BF16 (GGUF cannot train).

Data: `combined_qwen4_corpus.jsonl` — 45 shelves (27B canonical 29 + 2026-12-13
expansion 16), global sha1 dedup + seed-42 shuffle, merging on telesto
(`~/corpus-work/merge_qwen4.py`, log `merge-qwen4.log`). ~8.6 GB new text on top
of the 29 GB canonical corpus. Placement: new folder
`/NAS/Dropbox/Training Corpora/Qwen4-35B-2026-12-13/` (CJ decision 2026-12-13);
27B lineage untouched.

## Stage 0 — gates (before any GPU spend)

1. **Quota.** Prod (051146571531) had **0** on every GPU training quota — the
   Nov "APPROVED" g5.12xlarge was on the *Lab* account. Requests filed
   2026-12-13, both PENDING:
   - `L-945D83D8` ml.g6e.4xlarge training → 1 (request `546fd5f2d4f242279c7ed77e90e1f926yn5wQXjz`, support case **179721918700874**)
   - `L-F70A2467` ml.g6e.12xlarge training → 1 (request `8a5f51e02db648ad9e3cafeba64ff5c9shti5WED`, support case **179721918800769**)
   Both **CASE_OPENED** as of 2026-12-13 ~21:50, applied value still 0 (grok
   polls ~30 min). Precedent: the Nov-21 request on L-F70A2467 (case
   179529301700684) was CASE_CLOSED Nov 25 — AWS has denied GPU quota on this
   free account before, so do NOT plan around approval. Lab account quotas are
   also 0 (verified live 2026-12-13); the Nov "APPROVED g5.12xlarge" did not
   survive. No-ceremony compute alternatives (both need **PLE on CPU** to fit,
   mirroring llama.cpp): pluto 3×V100-32GB fp16+FSDP2 full_shard (free, slow, inference
   down; ~72 GB GPU weights /3 = 24 GB/card + activations fits, BUT the ~76 GiB
   load-time RAM peak needs pluto's RAM freed first — stop strata AND the win11
   VM or load PLE straight to CPU) or RunPod 1×A100-80GB with PLE on CPU (paid
   ~$1.5–2/h, fast). CJ's call.
2. **Credits — LIVE-verified 2026-12-13 (grok):**
   `freetier get-account-plan-state` → FREE / ACTIVE,
   **remainingCredits $197.60**, expiration **2027-03-04T19:41:29Z**.
   (`billing get-credits` is AccessDenied for the IAM user; plan-state is the
   readable source.) Budget math below uses $197.60, not $200.
3. **Feasibility gate (`--setup-only`).** Load
   `Qwen4MoeForConditionalGeneration` (model_type `qwen4_moe`, transformers
   **>=5.26.0, prefer 5.27.1**), apply LoRA, one fwd/bwd, print matched-module
   breakdown + trainable params + per-card VRAM + host RAM peak.
   **RESOLVED by dix-codex (wheel/source audit, 2026-12-13): QLoRA/NF4 on a
   single 48 GB card is NO-GO for this arch — not because of SSM.** NF4 DOES
   quantize the gated-delta `in_proj_*` (plain nn.Linear). But bnb never
   quantizes the **fused 3D routed experts (32.2B params ≈ 64.4 GB bf16)** nor
   the **PLE ngram embedding (20.5B ≈ 38.15 GiB bf16)** — ~105 GB stays
   unquantized (bitsandbytes#1849). Therefore: **fp16/bf16 + FSDP on
   ml.g6e.12xlarge (4× L40S, 192 GB)** is the AWS path. Avoid NF4+FSDP hybrids
   (bnb#2162 crash on empty ZeRO shards). **Load hazard:** concatenating the 128
   PLE shards peaks ~76.3 GiB host RAM (transformers#51981) — check host RAM on
   whatever instance runs the gate (pluto has ~18 GiB available today: must free
   RAM or load PLE directly to CPU).
4. **Val carve.** Hold out 2,000 chunks from the merged file BEFORE training
   (same distribution); OOD suite stays separate.

## Stage 1 — continued pre-training (CPT)

Recipe = proven v2 formula (val-aware early stop, best checkpoint, generous
ceiling), retargeted for `qwen4_moe`:

| Knob | Value | Source |
|---|---|---|
| instance | **ml.g6e.12xlarge (4× L40S, 192 GB), fp16/bf16 + FSDP** | dix-codex: ~105 GB of this base is bnb-unquantizable; 48 GB cannot hold it |
| quant | **none (fp16/bf16)** — NF4 withdrawn for this arch | bnb#1849: fused experts + PLE stay bf16 |
| PLE placement | GPU on 12xlarge; **CPU on pluto/RunPod-80GB** (mirrors llama.cpp design) | 38 GiB table; frees card VRAM |
| LoRA r / alpha | 32 / 64 | v2 (Run 3 winner) |
| targets | `self_attn.{q,k,v,o}_proj`, `linear_attn.{in_proj_a,in_proj_b,in_proj_qkv,in_proj_z,out_proj}`, `mlp.shared_expert.{gate,up,down}_proj` | shard-20-verified layout (akclark-72, ff1ca6c) |
| NOT targeted | routed experts (FUSED 3D `mlp.experts.gate_up_proj`/`down_proj` — not nn.Linear, PEFT-untargetable), PLE table (20.5B), lm_head, vision tower, MTP (1 layer) | see below |
| lr / schedule | 2e-4 cosine → 0 | v2 |
| seq / batch / accum | 1024 / 1 / 8 (eff. 8) | v2 |
| samples / val | 40,000 / 2,000 (~41M tokens/run) | v2 |
| eval / save / patience | every 50 / every 50 / 3 evals | v2 |
| max-steps ceiling | 1500 (Run 3 best at 1000; Run 2 overfit by 3000) | four-way lesson |
| seed | 42 | corpus shuffle seed |
| grad checkpointing | on | v2 |

**Why not all experts — and why "expert subset Run B" is WITHDRAWN:** the routed
experts are **fused 3D tensors** (`mlp.experts.gate_up_proj`, `mlp.experts.down_proj`,
no `.weight`, not `nn.Linear`) — PEFT cannot target them at all (akclark-72,
shard-verified, ff1ca6c). Even unfused, r=32 on all 256 experts ≈
(2048+512)×32×3×256×40 ≈ **2.5B trainable** → ~20 GB optimizer on top of a ~20 GB
4-bit base: does not fit 48 GB. Attention + shared expert keeps trainables in
**41.02M trainable at r=32** (dix-codex, exact dims: full-attn 5.57M + linear-attn
25.62M + shared expert 9.83M; fp32 AdamW ≈0.33 GB). Adapting routed experts needs
peft `target_parameters` (peft#4189), NOT unfusing — see D2.

**Checkpoint safety (v1/v2 lesson):** CheckpointConfig with
`LocalPath=/opt/ml/checkpoints` (NOT the reserved `/opt/ml/model`) for
incremental S3 sync, plus best-checkpoint preserved in `model.tar.gz`.

**Eval at best checkpoint:** held-out val loss + OOD suite (CyberMetric,
MMLU-sec, SecQA-v2) + GSM8K math control, four-way style vs base. Perplexity is
the sensitive measure; MCQ sits at ceiling.

**Budget (recomputed for the 12xlarge):** g6e.4xlarge measured $3.77/h (Run 2) →
12xlarge ≈ **$15/h**; $197.60 ≈ **13 h**. fp16-FSDP step time unmeasured — the
setup gate must time one fwd/bwd and extrapolate BEFORE committing steps.
Plan: gate ~$1 + Run A ceiling 600 steps (early stop likely ~250–400 given v1's
plateau) + SFT ≤4 h + benchmarks ≈ 8–12 h ≈ $120–180. Trim seq/samples first if
the gate's extrapolation exceeds budget. Free alternatives below cost $0.

## Stage 2 — post-training (SFT / behavior / agentic)

CPT gives domain knowledge; it does not give instruction-following on the new
domain. Second adapter stage (or continue the same adapter) on curated pairs:

1. **Teacher-distilled instruction pairs** from corpus chunks (security, CS,
   math, RE): frontier teacher writes Q/A + reasoning; frozen eval set written
   by the teacher, never trained on (Lamarck concept decision 2026-10-04).
   Target 20–50k pairs, quality-filtered (dedup, length, refusal-free but
   policy-consistent).
2. **Tool-use / agentic traces** in Qwen4's native chat/template format
   (tool_call blocks, multi-step plans) — Qwen4's agentic-coding strength is
   the point of this base; include repo-edit and shell traces.
3. **Long-context samples** 8k–32k to exercise the hybrid attention
   (11 full-attn layers carry KV; SSM layers are O(1)).
4. **Optional vision stage** with the mmproj tower (pluto already serves it):
   image→instruction pairs, tower frozen.
5. **Behavior policy — CJ decision.** Base is abliterated by design; default
   plan does NOT re-censor. Optional "authorized security professional"
   framing set; flag for CJ before writing any refusal-style data.

SFT hyperparams: lr 1e-4, r 16–32, 1–2 epochs, packing OFF, same val-aware
early stop + best-checkpoint rule. Eval gates before any merge: OOD suite,
GSM8K control, tool-use probe, 128k needle-in-haystack, vision probe.

## Stage 3 — merge, serve, benchmark, publish

1. Merge adapter into BF16 base → convert GGUF Q8_0 **and** Strata pack
   (pluto's engine); keep base MTP draft, verify acceptance rate survives.
2. Serve on pluto beside/instead of current stack; benchmark tok/s + MTP
   acceptance vs base (Dec-9 baseline ~23–30 tok/s decode on V100 was the
   faulted-card number; use healthy pluto figures).
3. Private release first (Lamarck pattern: private repo + telesto Dropbox
   checkpoints); **publish decision is CJ's**, per-run.
4. Record run log + exec summary in this repo (AWS_RUN_LOG.md pattern).

## Design decisions (resolved 2026-12-13, Dix; forks flagged)

**D1 — CPT mixture IS the curriculum.** A uniform 45-shuffle dilutes the security
signal across ~3.9M chunks; with a 40k-sample budget the sampling weights decide
what the adapter learns. Recommendation: security-weighted sampling — libsec 3×,
phrack 3×, CVE/NVD/ATT&CK/CWE shelves 2×, libcs 2×, libmath 1.5×, wikibooks 1.5×,
libai/libse/libds 1× — plus **10% general replay** from the original
`combined_corpus.jsonl` as a forgetting guard. Full-epoch CPT (~4B tokens) is
~100× the proven budget: rejected. Optional Run B = math/CS-weighted mix, compare
OOD, only if credits remain.

**D2 — MoE knowledge storage (the real technical question).** With routed experts
frozen AND fused, new factual knowledge must land in attention + shared expert.
Attention LoRA shifts routing/retrieval; the shared expert carries common
knowledge; fine-grained factual recall in MoE lives in experts. So Run A may
under-deliver on factual recall. Measure it: add a **200-item held-out factual
probe** (CVE details, Ghidra API, phrack techniques) to the eval suite. If recall
gain is weak, the fix is feasible: peft **`target_parameters`** (peft#4189,
supported >=0.21.3) can LoRA the fused 3D expert tensors directly — no unfusing.
All 256 experts at r=32 = **2.517B trainable** → ~20 GB fp32 AdamW, which SHARDS
to ~5 GB/card on the 12xlarge (weights ~27.5 GB/card + activations) — fits.
On a single 48 GB card it does not. So expert adaptation is an option **only on
the 4-card instance**, gated on Run A's factual probe. **FORK: include expert
LoRA in Run A, or gate it on the probe.**

**D3 — seq length / packing.** v2's 1024 truncation wastes book structure.
Recommendation: seq 2048 + TRL packing ON for CPT on L40S (batch 1 × accum 4 keeps
effective batch 8 with grad checkpointing); on pluto V100 fp16 stay at 1024
(memory). Security chunks are ~950 tokens, so packing mostly concatenates chunks.

**D4 — forgetting guard.** 10% general replay (D1) + GSM8K/MMLU controls at every
eval; early-stop rule extended: halt on val plateau OR control regression >2%.

**D5 — SFT data, 30k pairs, cheap teacher.** 15k teacher-distilled security/CS/RE
QA+reasoning from held-out chunks; 10k tool-use/agentic traces in Qwen4's native
format (synthesized from our own vigil/orca workflows + public agent traces);
5k long-context (8–32k) book QA. Teacher = the Tencent hy4/glm endpoint we already
have (or pluto-served base for self-distill); **frontier model only for the ~500
item frozen eval set** — frontier-distilling 15k pairs would cost more than the
whole GPU run. Quality filter: dedup + length + teacher self-consistency vote.

**D6 — behavior policy.** Default: none — abliterated posture preserved, no
re-censoring. Optional 500-item "authorized security professional" framing set.
**FORK: CJ.**

**D7 — preference stage.** Skip DPO this run: no preference data, and reward
modeling an uncensored posture is murky. Revisit later.

**D8 — merge/serve quant.** orcarouter's own thread says this arch is
quantization-sensitive (Q8 ≈ Q6). Serve Strata Ultra (6.21 bpw) or Q8_0; benchmark
both on pluto; keep base MTP draft and verify acceptance survives the merge.

**D9 — eval suite.** val perplexity + CyberMetric / MMLU-sec / SecQA-v2 + GSM8K
control + **D2 factual probe** + MATH subset (corpus is now math-heavy) + 128k
needle + tool-use probe; vision probe deferred with the vision stage.

## Code & pins
- `code/qlora_train_qwen4.py`, `code/sagemaker_entry_qwen4.py`,
  `code/requirements-qwen4.txt` @ **ff1ca6c** (akclark-72): real tensor layout,
  fused-expert guard + zero-match abort, CheckpointConfig `/opt/ml/checkpoints`,
  best-in-tar, resume logic.
- **PINS (dix-codex, PyPI wheel-audited 2026-12-13):**
  `transformers==5.27.1` (floor 5.26.0 = first qwen4_moe release, PR #51678;
  5.27.1 adds PLE-packed-conv/mtp/indexer/router/M-RoPE fixes),
  `peft==0.22.0`, `trl==1.20.0`, `bitsandbytes==0.51.0`, `accelerate==1.16.0`,
  `datasets==5.2.0`, `torch>=2.6,<3`.
  **Never `target_modules="all-linear"`** (peft#4247 breaks v5 fused-MoE forwards);
  explicit names only. bnb 0.51.0 CI does not cover transformers 5.x — the
  setup gate is the real compatibility test.

## Literature cross-reference (2026-12-13) — supersedes D1/D2/D3/D5 values above

Web literature searched and cross-referenced against CJ's local Academic Papers
library (telesto). Six missing anchor papers downloaded into
`Academic Papers/Machine Learning & LLMs/` as `arxiv-<id>.pdf`.

**External evidence:**
- Biderman et al., *LoRA Learns Less and Forgets Less* (arXiv:2405.09673, TMLR
  2024): LoRA underperforms full FT on CPT (code/math) but matches on instruction
  FT; strong regularizer → less forgetting. **Now in library.**
- Thinking Machines, *LoRA Without Regret* (2025): LoRA matches full FT when
  applied to ALL layers incl. MLP/MoE at sufficient rank + proper batch.
  → **D2 intent: expert LoRA. BLOCKED in released toolchain:** peft#4161 (OPEN)
  — `target_parameters` LoRA on FSDP-sharded fused experts crashes
  (`aten.baddbmm` mixed Tensor/DTensor); fix PR peft#3942 (OPEN) covers TP/EP
  only and defers FSDP+EP to #4161 (dix-codex, peft 0.22.0 source audit).
  → **Run A = target_modules only, r=64/alpha=128 (~82M trainable).**
  **Run B (expert LoRA) GATED on peft#4161 closing** or a proven load-time
  TP/EP path (trl#8294). r per expert slice is block-diagonal rank-r
  (peft layer.py:2559-2733); fused gate_up gets rank r not 2r → all-expert
  r=32 = 1.8455B trainable, ~14.8 GiB fp32 AdamW + ~7 GiB grads: 4-card only.
- *Replaying pre-training data improves fine-tuning* (arXiv:2603.04964);
  *Learning Dynamics in Continual Pre-Training* (arXiv:2505.07796, ICML 2025);
  *Data Mixing Agent* (ACL 2026); ADEPT (ICLR 2026); survey consensus replay
  5–30%. → **D1 revised: replay 20%** (was 10%), **LR re-warm ~3% of steps then
  cosine decay**; per-domain val-perplexity curves; expect a dip before
  improvement (patience 3 unchanged). **Now in library** (2603.04964, 2505.07796).
- Zhou et al., *LIMA* (arXiv:2305.11206, NeurIPS 2023); *The Best
  Instruction-Tuning Data are Those That Fit* (arXiv:2502.04194, NeurIPS 2025);
  JAIR 2025 data-selection survey; LIMIT (Databricks). → **D5 revised: SFT
  8–12k high-fit curated pairs** (was 30k); teacher = self-distill from Qwen4
  base (style-fit) + hy4 for diversity; frontier model ONLY for the ~500-item
  frozen eval. **Now in library** (2305.11206, 2502.04194).
- **D3 adopted:** seq 2048 + packing ON with document-boundary masking on
  L40S/A100; V100 stays 1024/no-packing (no flash-attn varlen).

**Local anchors already in CJ's library (cross-referenced, not re-downloaded):**
`hu2021lora.pdf` (LoRA), `dai2024deepseekmoe.pdf` + `jiang2024mixtral.pdf`
(shared-expert isolation / fine-grained experts — why shared-expert LoRA is
sound), `jacobs1991moe.pdf` (MoE origins), `howard2018ulmfit.pdf` (domain-adaptive
CPT + slanted LR + gradual unfreezing — the historical anchor for D1),
`ouyang2022instructgpt.pdf` + `wei2021flan.pdf` (instruction tuning),
`rafailov2023dpo.pdf` (DPO — deferred, D7), `hinton2015distillation.pdf`
(teacher distillation, D5), `kaplan2020scalinglaws.pdf` +
`hoffmann2022chinchilla.pdf` (token-budget sanity), TALLIP 2026 *Qalb* (systematic
continued-pretraining case study), `arXiv cs.AI latest-100/lavrenko2026instruction.pdf`.

**Launch-shape decisions (Dix, answering akclark-72 @7a46c02):**
- Global effective batch stays **8**: grad_accum = 8 / n_ranks.
- Step ceiling default **1000** (Run 3's best was at its 1000 cap); `--time-step`
  extrapolation trims to budget before launch.
- Code: FSDP bf16 rework @**7a46c02**; requirements final (7 pins); two
  TODO(codex) scaffolds (PLE excluded from auto-wrap; target_parameters names)
  pending codex snippet.

**FSDP recipe (dix-codex, wheel/source-verified; implementer akclark-72):**
FSDP2, wrap ONLY `Qwen4MoeTextDecoderLayer` (exclude vision blocks); bf16 params
+ fp32 reduce via `fsdp_plugin.mixed_precision_policy`; PLE = ONE layer
(`ple_layer_ids=[2]`, 38.15 GiB bf16) kept on CPU via `AlignDevicesHook(cpu,
io_same_device=True, offload=False)` on `Qwen4MoeTextNGramEmbedding` +
`ignored_params={ngram_embedding.weight}` in our own `fully_shard` call
(accelerate's plugin force-moves ignored params to GPU; FSDP1 alternative =
`ignored_modules` as MODULE OBJECTS). Non-PLE base ≈67.7 GiB → 16.9 GiB/card on
4×L40S. If FSDP shards PLE, its all-gather OOMs >48 GiB. Packing: `packing=True,
packing_strategy="bfd", padding_free=False`, `per_device_train_batch_size>=2`,
NO custom collator, cp_size=1 (trl emits varlen/seq_idx for the recurrent
kernels, transformers#50185). Grad ckpt non-reentrant via fsdp_config ONLY.
`model_init_kwargs={"device_map": None, "dtype": "bfloat16"}`. **Host RAM
≥76.3 GiB at load** (transformers#51981) — preflight abort. fp16 only on V100.
Path B alternative: load-time `DistributedConfig(tp_size=4, ep_size=4)` (PLE
colwise + experts grouped_gemm), never combined with accelerate FSDP.

**Revised RunPod estimate (Run A = attention+shared r=64, 1× A100-80 SXM, PLE on
CPU):** ~2.5–3.5 h total (CPT ~0.7–1 h + eval ~0.4 h + SFT 8–12k ~0.5 h +
gate/bench ~0.5 h) → **$3.5–4.9 Community ($1.39/h) / $5.5–7.7 Secure ($2.19/h)**.
2×A100 halves wall-time at double rate (same $) and does NOT unlock expert LoRA
(peft#4161). AWS 4×L40S ≈ $15/h × ~2–3 h ≈ $30–45 of credits. All estimates until
`--time-step` measures a real step.

**D10 — eval architecture (CJ challenge 2026-12-13: "how prove generalization
without holding training data back?").** Random chunk holdout measures
same-distribution fit, not generalization, and leaks near-duplicate book text.
So: (a) the 2k same-dist val is an EARLY-STOP SIGNAL ONLY, never cited as
generalization; (b) generalization is proven by a suite FROZEN BEFORE TRAINING
(sha256 manifest committed): public OOD benchmarks (CyberMetric, MMLU-sec,
SecQA-v2, GSM8K, MATH subset) + ~500 synthesized novel-reasoning probes written
by the frontier teacher from TWO WHOLE SHELVES EXCLUDED FROM TRAINING
(`--holdout-shelves`: satellite_corpus + digest2600) + ~200 TIME-HOLDOUT items
(NVD/CVE published after the 2026-12-13 corpus cutoff — genuinely unseen);
(c) decontamination — RATE-BASED, not any-hit (codex measured 34.9%
false-positives for any-hit on DISJOINT rows; any-hit would empty the suite):
normalize 13-word grams (lowercase, collapse whitespace, strip punctuation),
build over the concatenated text stream (adjacent chunks share grams by
construction); overlap_rate = matched/total item grams; HARD DROP rate ≥0.5 OR
max-consecutive-run ≥100; QUARANTINE rate 0.1–0.5 OR run 50–100; KEEP <0.1 with
rate+max-run logged (distributions printed as audit evidence); items <13 words
dropped or token-gram scored. **The ≥4-consecutive rule was WITHDRAWN:** codex
measured it drops 27–31% of CLEAN disjoint items on this overlapping-chunk
corpus (max shared run 364+); at ≥100 clean-drop rate is 0.20%, at ≥50 2.30%.
Paraphrase check = embedding NN OFFLINE pre-flight (all-MiniLM-L6-v2 or
bge-small-en-v1.5, encode 40k selected texts once, L2-norm + IndexFlatIP;
top-1 cosine ≥0.9 drop, 0.85–0.90 quarantine; window truncation stated in
manifest). MinHash over 13-grams is verbatim-only; if used, 5-WORD shingles,
(16,8) bands, exact-Jaccard verify ≥0.7. Index covers the SELECTED
training texts (40k + replay), NOT the full 10.6M-row file (~4.2B grams) —
stated explicitly in the frozen manifest; (d) the factual-recall probe from
TRAINED sources is reported separately as MEMORIZATION, not generalization.
Training consumes everything except the two held-out shelves (0.27% of rows —
no mixture bias) — no random chunk waste. Synthesis BEFORE any training
(frozen-eval-first, sha256 manifest; freeze proves immutability, NOT
teacher-independence — the teacher may have memorized public benchmarks).
Holdout shelves are a NARROW domain: public OOD + time-holdout are the PRIMARY
generalization claims; shelf probes secondary. **CORPUS_CUTOFF corrected
2026-12-14: 2026-11-19** (the nvd shelf BUILD date), not 2026-12-13 — CVEs
published Nov 20..Dec 13 (~3.5 weeks) are already unseen by training.
**Verified empirically (akclark-72):** nvd_corpus.jsonl mtime 2026-11-19
02:59:01; max sequence CVE-2026-190124; the text carries NO per-CVE
publication-date field (grepped dates are incidental content), so the BUILD
DATE is the authoritative knowledge cutoff — recorded with evidence in the
manifest; enforce strictly-after at load. Synthesis OWNED by akclark-72 (Claude lineage ≠ Qwen base =
teacher-independence, recorded in manifest): ~500 novel-reasoning probes from
the holdout shelves, ~200 post-cutoff CVE items, public OOD = official splits
downloaded with provenance+version+sha256 (never synthesized). Offline venv
(sentence-transformers + faiss-cpu + MiniLM) pre-installed CPU-only for the
paraphrase pre-flight. All eval wiring, decontam and
training ABORT until the merge prints MERGE_QWEN4 DONE (output was mid-write).
Replay file note: canonical combined_corpus.jsonl uses CATEGORY source tags
(+142k None-source rows), not shelf tags — holdout filter is a defensive no-op
there; content overlap is caught by decontam.

**CJ decisions 2026-12-13:** keep UNCENSORED (D6 = no framing set); runs
PRIVATE-first (publish is a later per-run CJ decision).
**Launch-shape addenda:** tokens/optimizer-step held at 8,192 (v2-equivalent):
4-rank seq1024/b2/accum1; 2-rank seq2048/b2/accum1; 1-rank seq2048/b2/accum2.
`save_only_model=False` (LoRA optimizer ≈0.7 GB; full resume preserved —
overrides codex snippet). r=64 trainable = **82.043M** exact (codex, staged dims).
Code @**2203d91** (akclark-72): FSDP2 recipe, expert LoRA OFF, r64/alpha128,
host-RAM preflight, per-domain val, D10 wiring (holdout alias map satellite/2600
+ zero-match abort, frozen-eval sha verify, tokens/step invariant), packing
aborts without FA2.
**Single-card corrections (codex A2/A3):** `device_map` must be the DICT
`{"": "cuda:0", "model.language_model.layers.1.ple.ple_embedding": "cpu"}` —
literal `"cuda"` OOMs AT LOAD (105.9 GiB warmup); single-card needs
`activation_checkpointing=True, use_reentrant=False` (global False is only
correct under FSDP2); `use_liger_kernel=False`, rely on trl's fused LM head
(gate must confirm active; without it ~11 GiB logits → OOM). FSDP handoff: env
`FSDP_VERSION=2, FSDP_AUTO_WRAP_POLICY=NO_WRAP, FSDP_ACTIVATION_CHECKPOINTING=
false, FSDP_STATE_DICT_TYPE=SHARDED_STATE_DICT` before PartialState(), args.fsdp
UNSET. `ignored_params` = nn.Parameter OBJECTS (string filter yields empty set →
PLE sharded → OOM); hook wrapper class Qwen4MoeTextNGramEmbedding. Single-card
VRAM ≈73–74 GiB of 80 → CONDITIONAL GO pending fused-head gate check.
**Fused-head gate (GO/NO-GO, codex-verified incl. three false-NO-GO traps):**
after trainer construction, on `trainer.model.get_base_model()` (NOT
accelerator.unwrap_model(), which returns the unpatched PeftModel), check
`base.forward.__code__.co_name == "_fused_forward"` (`__func__.__name__` is
"forward" because trl uses functools.wraps); `compute_loss_func` None,
`label_smoother` None, `loss_type` "nll", `label_smoothing_factor` 0.0,
`use_liger_kernel` False (any reverting materializes ~11 GiB logits → OOM);
dry microbatch under no_grad MUST pass `fused_lm_head=True` AND labels (else
_fused_forward falls back to original forward WITH logits → false NO-GO) →
`FusedCausalLMOutput`, HAS_LOGITS False, `log_probs` present (field is
log_probs, not logprobs); peak VRAM <~75 GiB. `aux_loss_enabled` True is fine.
PLE-hook survival = verify functools.partial new_forward wrapper +
`_hf_hook.execution_device==cpu` + io_same_device + param actually on CPU.
DO NOT re-attach append=True on ROOT (remove_hook_from_module restores
_old_forward and clobbers the fused head); descendant PLE wrappers are
untouched by the root patch — surgical re-attach only on the PLE submodule.
Config reconciliation: fbc3868 already matches codex verbatim; adopt
activation_checkpointing* names + dtype in load_kwargs; model_init_kwargs OUT
of SFTConfig (dict device_map belongs in load_kwargs); keep lora_dropout=0.05
+ anchored LORA_TARGETS regex.
peft#4161/#3942 watcher: `peft-issue-watcher.service` (bus name
dix-peft-watch.ronin28), pings on state change.

## Roundtable 2026-12-14 (9 lanes, 7 answered; SHODAN + GLaDOS SILENT = failures)

Convergence (independent lineages): (a) expert-frozen LoRA is insufficient for
factual knowledge injection — 6 lanes; (b) token budget unreconciled and the
5k×8–32k long-context SFT slice cannot fit the claimed hours — 5 lanes;
(c) measure a 100-step pilot before pricing — 4 lanes; (d) eval needs base
baseline scores, per-checkpoint PPL forgetting curves, router-load logging,
RULER/NIAH, tool-EXECUTION eval, CIs/seeds, teacher-output decontamination.

ADOPTED: Run A = FULL-FT freeze-mask of self_attn+linear_attn+shared_expert
(no peft), LR ~2e-5, ~132M trainable, keeps 1×A100 feasible; peft r64 kept as
option. Run B = ESFT top-K (8–16) security-active experts/layer + shared,
router frozen (arXiv:2407.01906), bypasses peft#4161, 2+ cards, gated on the
factual probe. CPT ceiling raised to ~4000 steps (~33M tokens) re-priced from
measured pilot; CPT seq ≤2048 (F13: long-context-in-CPT claim DROPPED — no 8–32k
in CPT); stage-2 long-context capped ≤1000 pairs ≤8k (enforced in stage-2 prep).
WSD schedule (F8; cosine T_max withdrawn — re-inflation); eval every 100 steps on
512-val subset, full 2000 at saves; router-load +
PPL curves logged; forgetting signal in early stop. Frozen suite adds: base
baselines, RULER 8/16/32k, tool-execution eval, Wilson CIs/3 seeds, teacher-SFT
decontam, and a 90-day PRE-cutoff window holdout (exclude 2026-09-01..cutoff
from training) alongside post-cutoff items. Post-training gates: refusal-filter
teacher outputs (protect abliteration), execution-filter tool traces, preserve
think/no_think + native tool format. DPO skipped; small GRPO/RLVR optional
LATER gated on eval, never on frozen-eval items.

KEPT against reasoned dissent (recorded): 13-gram rate-based decontam (codex
measured 8-gram false-positives; Tulu-3 8-gram dissent noted), replay 20%
(MasterControl 5% dissent; literature range 5–30%), LR re-warm 3% (SELMA
linear-only dissent; CPT dynamics literature supports re-warm).
Lane caveats: Cerebex/Neuromancer/Multivac/SELMA admit pre-2025/2026 memory
horizons (UNSEARCHED or memory-tagged); TheDixieFlatline + Proteus cited
verifiable arXiv IDs; Proteus audited peer citations. Verification of adopted
mechanics routed to dix-codex (full-FT VRAM, ESFT routing-pass, fla packed-doc
state resets, arXiv ID existence).

Implementation @**96bf8aa** (akclark-72): `--param-path full_ft` default
(freeze-mask, per-module trainable assert ≈132M, LR 2e-5; `lora` r64 kept as
option); delivery = trainable_weights.pt (~264MB), NOT the 113GB base; ceiling
4000; eval 100/512-subset. THREE OPEN MECHANICS (codex spec'ing): (A)
per-checkpoint gather/prune to trainable-only under FSDP2 + resume fidelity
(optimizer states for trainable modules must survive); (B) cadence callback
(512-subset frequent / full-2000 at saves, PPL+router-load logging, >2%
forgetting signal into early stop; TRL dict-eval verification); (C) cosine
T_max sized to expected stop vs WSD.
Synthesis in progress: 200 post-cutoff CVEs fetched (spreading Nov20..Dec13),
~500 novel-reasoning probes generating from holdout shelves, public OOD splits
verified (CyberMetric/MMLU/GSM8K/competition_math; SecQA = zefang-liu/secqa),
90-day pre-cutoff window (2026-09-01..2026-11-19) being added; offline venv on
py3.12 (3.14 lacked torch/faiss wheels).

## Open decisions for CJ (only true forks)
- Compute path: RunPod 1×A100-80 (~$3.5–7.7, full Run A recipe) vs 2×A100 (same
  $, half wall-time) vs pluto free/slow (inference down, fp16) vs wait AWS
  (credits, quota-gated).
- Run B (expert LoRA): wait for peft#4161 fix vs invest in load-time TP/EP
  engineering — only if Run A's factual probe shows weak recall.
(D6 RESOLVED: uncensored, no framing. Publish RESOLVED: private-first.)

## Fleet note
The TB3 eGPU dock (VIKINYEE VK-Y900) is destined for **ceres** (Mac Pro Late
2013, TB2) once the TB2→TB3 cable and P100 blower arrive (CJ, 2026-12-13).
It is not on ronin28; do not plan local V100 training around it.

## NEON round amendments (2026-12-14, 7 lanes; corrects prior adoptions)
1. **WSD does NOT fix the early-stop horizon.** Decay is scheduled at the end of
   max_steps; an early stop at 400/4000 exits at PEAK LR with zero cooldown.
   Mandatory COOLDOWN CONTINUATION: on early stop, resume the best checkpoint and
   run a short cosine decay (~12% of intended horizon) to min_lr before delivery;
   soups/cooldown checkpoints come from THAT phase. meta logs phase=stable|cooldown.
2. **Checkpoint soups:** averaging lora_A/lora_B files separately is WRONG
   (bilinear cross-terms corrupt B@A). Correct soup = average DeltaW=B@A across
   top cooldown checkpoints, merge into base at delivery (exact) or SVD-truncate
   to rank r. Implemented at delivery (soup_delta_w); never average A/B files.
3. **LoRA+ ONLY on the DDP smoke path** (lora_train_27b_v100.py):
   create_loraplus_optimizer is not auto-wired in SFTTrainer and clashes with
   FSDP2 DTensor optimizer construction. Qwen4 FSDP2 path keeps plain AdamW
   fp32-master. NoRA is init-time-only hypothesis (peft 0.22 nora_init = column
   norm at init, NOT dynamic; stability unverified) — paired pilot decides.
4. **NF4 sm70 kernels UNVERIFIED:** v3-prep.sh adds an NF4 fwd/bwd smoke (bnb
   4-bit linear + fp16 compute) beside the fla smoke, exit non-zero on failure.
   Expect 25-29 GiB/card for r64 27B NF4 (NOT NEON's 18-22): unquantized
   embeddings/vision + logits. VRAM gate at pilot.
5. **ACKNOWLEDGED TRADEOFF:** the standalone 27B DDP smoke does NOT exercise the
   FSDP2/multi-rank machinery Qwen4 will use; that live-verify happens at the
   paid setup-only/time-step gate before the full run. Keep BOTH paths.
EVA = highest-value technique for the hybrid arch (Proteus) but calibration-costly:
pilot-only candidate, NOT in the smoke. DoRA/rsLoRA/Astra skipped (VRAM/LR/calibration).

## Compute pick + launch authorization (2026-12-14)
**compute_pick = pluto** (3× V100-32GB). **launch_authorization = CJ-2026-12-14**
(CJ's earlier "run v3 first" go-ahead landed in the wrong window; relay confirmed
by coordinator). Lamarck v3 27B smoke runs FIRST (NF4 fp16 DDP, NoRA+LoRA+ paired
pilot) before any Qwen4-35B paid spend. Inference-down trade approved (stop strata).
**27B smoke base = TEXT-ONLY Qwen3_5ForCausalLM** (qwen3_5_text, 64 layers = 48
linear_attention + 16 full_attention interval 4, hidden 5120, vocab 248320,
model.layers.N, NO visual) — loaded via AutoModelForCausalLM; prefix-optional
LORA_TARGETS; recurrent-state params (A_log/dt_bias/conv1d) frozen. The earlier
"48 layers/2048 multimodal ConditionalGeneration" was the huihui variant — v2
comparisons are non-apples-to-apples until the N10 Heretic re-baseline. Kernel gates
CLOSED sm70 (fla triton==3.5.0 + NF4 bnb 0.51.0 fp16); pure-torch fallback not needed.
**Launch gate: closure round 3 must close clean** (no surviving code defect).
Mandatory pluto checklist (scripts/pluto-prelaunch-check.sh): dataloader_num_workers=0
+ earlyoom active (pluto OOM-wedged from 80 worker forks ×10GB, 2026-09-30); stop
strata; MemAvailable ≥ rank0 bf16 load (~54GB) + fp32 trainable upcast + margin;
**if RAM short after strata stop → HOLD + report, DO NOT stop win11 VM** (state-changing
fleet actions need explicit per-action CJ authorization, standing correction 2026-11-13);
NF4 sm70 + fla sm70 smokes PASS; --time-step 100-step pilot (25-29 GiB/card); paired
NoRA-vs-vanilla pilot (50-100 steps, seed 42); full ~600 + cooldown; Heretic base
re-baseline (N10) BEFORE arms; selection_hash == audit_v2 or abort.
