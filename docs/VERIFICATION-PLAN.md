# Training plan for external verification — Qwen4-35B-A3B domain adapter + free 27B smoke ("Lamarck v3")

Date: 2026-12-14 (rev 2, corrected after source-level dim/VRAM audit). Operator: CryptoJones (Ronin48 LLC). Prepared by Dix (Claude Code) with a 9-lane cross-model roundtable (7 answered, 2 silent) and source audits by a Codex session. Self-contained: verify against public sources and arithmetic; flag anything wrong, missing, or unjustified. Distinguish PROVEN (measured/source-verified) from JUDGMENT (literature/panel opinion, unmeasured here).

## 1. Objective and posture

Train a small domain adapter (security / CS / math / reverse engineering) on an abliterated open-weight MoE model without degrading general capability. Operator decisions: **uncensored** (no re-censoring/refusal framing data), **private-first** release. Base: `orcarouter/Qwen4-35B-A3B-abliterated` (BF16, 113.7 GB, 33 shards) — the only variant publishing measured refusal reduction (91.9%→7.2%) with capability parity (MMLU/MMLU-Pro/GSM8K) AND raw BF16 (GGUF cannot train).

## 2. Base architecture facts (source-verified: transformers 5.27.1 + staged safetensors headers)

- `model_type=qwen4_moe`, `Qwen4MoeForConditionalGeneration`; first release shipping it **5.26.0** (transformers PR #51678); pin **5.27.1** (PLE packed-conv, MTP, indexer, router_logits, M-RoPE fixes).
- 40 language layers (30 gated-delta SSM + 10 full attention, interval 4) + 1 MTP layer. 256 routed experts top-8 + shared expert; hidden 2048, expert FFN 512.
- Routed experts are **fused 3-D nn.Parameter** (`mlp.experts.gate_up_proj` [256,1024,2048], `down_proj` [256,2048,512]), not nn.Linear → bnb never quantizes them; PEFT target_modules cannot match; PEFT target_parameters can but **peft#4161 OPEN crashes under FSDP-sharded experts**; fix PR #3942 OPEN covers TP/EP only.
- Frozen **PLE n-gram table**: one layer (index 1; `ple_layer_ids=[2]` is 1-indexed), nn.Embedding(~160M,128) = 20.48B params = **38.15 GiB bf16**; 128 file shards concatenated at load (**~76.3 GiB host-RAM peak**, transformers#51981); post-load ONE param `...layers.1.ple.ple_embedding.ngram_embedding.weight`; not bnb-quantizable.
- **QLoRA/NF4 impossible on any GPU for this base**: ~105 GB stays bf16 (bitsandbytes#1849). NF4 on gated-delta in_proj_* is legal but moot.
- Trainable counts (dim math, audited): LoRA r=64 on self_attn.{q,k,v,o}+linear_attn.{in_proj_qkv,in_proj_z,in_proj_b,in_proj_a,out_proj}+shared_expert.{gate,up,down} = **82.043M**. FULL-FT of same modules = **1.3261B** (per full-attn layer 18.874M ×10; per linear-attn layer 33.718M ×30; shared 3.146M ×40). ESFT selected-expert full-FT: K=8 → 1.0066B; K=16 → 2.0133B.

## 3. Compute paths and VRAM arithmetic (arithmetic; NOT measured until pilot)

- **1× A100-80**: PLE on CPU via dict device_map `{"": "cuda:0", "...layers.1.ple.ple_embedding": "cpu"}` (literal "cuda" OOMs AT LOAD, 105.9 GiB warmup). Weights 67.744 GiB. **LoRA r64**: +1.22 GiB params/grads/AdamW +0.75 fused-CE tile +1.3 ckpt activations +2–2.5 ctx ≈ **73–74 GiB → GO** pending fused-head gate. **Full-FT**: +2.47 grads +4.94 bf16 AdamW (9.88 fp32) ≈ **79.2–79.7 GiB → functional OOM / fails our <75 GiB gate**; 8-bit/factored optimizer ≈77 GiB → still fails gate. **Therefore single-card Run A = LoRA r64.** Full-FT/ESFT require sharding.
- **4× L40S-48 FSDP2**: wrap ONLY Qwen4MoeTextDecoderLayer; bf16 params/fp32 reduce; PLE excluded via ignored_params = **nn.Parameter objects** (strings → empty set → PLE sharded → OOM); weights 16.94 GiB/card; full-FT ≈20 GiB/card, ESFT K=8 ≈22.6 / K=16 ≈24.1 → comfortable GO. Env: FSDP_VERSION=2, AUTO_WRAP_POLICY=NO_WRAP, ACTIVATION_CHECKPOINTING=false, STATE_DICT_TYPE=SHARDED_STATE_DICT before PartialState(); args.fsdp unset; manual checkpoint_wrapper(NO_REENTRANT) before fully_shard.
- **2× A100-80 FSDP2**: ESFT K=8 ≈41 / K=16 ≈43.8 GiB/card GO; DDP K=8 ≈77.7 marginal, K=16 OOM.
- **3× V100-32 (pluto)**: fp16+GradScaler, NO bf16/FlashAttention/TF32 → NO packing, seq 1024; ~900 GB/s HBM2, PCIe no NVLink. Fits the **27B smoke base** (~54 GB bf16, ~18 GiB/card + sharded states); does NOT fit the 35B base. Kernel gates CLOSED on sm70: fla 0.6.0 gated-delta fwd/bwd OK with **triton==3.5.0** (3.4.0 lacks gluon.language.extra); NF4 bnb 0.51.0 fp16 compute fwd/bwd OK. 27B smoke base = **TEXT-ONLY Qwen3_5ForCausalLM** (qwen3_5_text, 64 layers = 48 linear_attention + 16 full_attention interval 4, hidden 5120, vocab 248320, model.layers.N, NO visual) — NOT the huihui multimodal ConditionalGeneration; v2 comparisons non-apples-to-apples until N10 Heretic re-baseline.
- AWS g6e.12xlarge quota 0 on both accounts; requests CASE_OPENED; a Nov request was denied. RunPod live: A100-80 SXM $1.39/h community / $2.19 secure.

## 4. Data (frozen, checksummed)

45 shelves → merge (global sha1 dedup + seed-42 shuffle): **10,626,494 rows / 30,587,645,800 bytes; sha256 74a5c45c058d53544d2adfc8c6151bbf585eb16e6e6ab5b3c62251ddd9230341**; 1,205,671 dups removed. Source holdout: satellite (23,555) + 2600 digest (5,589) = 29,144 rows = **0.2743%** (measured negligible mixture bias; NARROW domain → secondary probes only). Time holdout: NVD shelf built 2026-11-19 (mtime-verified; NO per-CVE pub-date field in text → build date is knowledge cutoff); test = CVEs published strictly after (Nov 20–Dec 13, 4 sub-windows) PLUS a 90-day pre-cutoff window (2026-09-01..11-19, ~44k IDs) excluded from training and tested. Replay 20% from original canonical corpus (literature 5–30%; 5% dissent recorded). CPT selection 40k samples + 2k same-dist val (val = early-stop signal ONLY). Tokens/optimizer-step invariant **8,192** (4-rank seq1024/b2/accum1; 2-rank seq2048/b2/accum1; 1-rank seq2048/b2/accum2; V100 seq1024/b1/accum8). v3 subset: 40k/2k/8k seed 42, holdout excluded, sha256 recorded.

## 5. Stage 1 — CPT

- **Run A single-card: LoRA r64/alpha128**, lr 2e-4 cosine, dropout 0.05, anchored target regex (never all-linear; peft#4247). **Run A multi-rank option: full-FT freeze-mask** (1.3261B), lr 1e-5..3e-5, grad clip 1.0, wd 0–0.01, first gate ceiling ≤1000 steps; freeze A_log/dt_bias/conv1d (recurrent-state params) or 0.1× lr; behaviour probe explicit (full-FT drifts uncensored behaviour more; Biderman 2405.09673 forgetting tradeoff).
- **Run B (gated on Run A factual probe): ESFT** (arXiv:2407.01906, ID verified): **p-threshold cumulative relevance**, not fixed top-K. Routing pass = no_grad hook on Qwen4MoeTextExperts (top_k_index [tokens,8]) or TopKRouter over 2k val/40k subset; per-layer bincount; select descending until cumulative ≥ p (start p=0.1–0.2; print selected count + token coverage; hard K=8 cap likely covers too few of 256 experts). Freeze via **grad-hook mask** on fused 3D params (mask[256,1,1]); requires_grad is per-TENSOR so per-expert freeze impossible otherwise; do NOT unfuse (breaks conversion_mapping/grouped kernels); under FSDP2 mask post-backward on local shard. ESFT is an ALTERNATIVE to full-FT, not an add-on. peft#4161 blocks LoRA-on-experts, NOT ESFT full-FT+grad-mask.
- Schedule: **cosine_with_min_lr, T_max=2000, min_lr_rate=0.1, warmup_ratio 0.03** via create_scheduler override (do NOT pass num_training_steps in lr_scheduler_kwargs). Ceiling 4000 for LoRA path, re-priced from measured 100-step pilot.
- Cadence/early stop: eval_steps==save_steps==50 on 512-val subset; full 2000 every 250 via CadenceCallback; dict eval_dataset supported (trl 1.20); callback order [Cadence, EarlyStopping]; patience 3; **>2% general-control regression hard-stops via control.should_training_stop** (EarlyStoppingCallback cannot single-regression stop).
- Packing: seq2048 + bfd + padding_free auto (linear_attention), NO custom collator, batch≥2; **aborts without FlashAttention-2** (V100 unpacked). Doc-boundary SSM state resets are handled UPSTREAM (cu_seqlens popped into chunk_gated_delta_rule; seq_idx into causal_conv1d + PLE shift) with a **hard ValueError guard if fla missing when packed** — gate must print the fla hub kernel selected on CUDA, not the pure-torch fallback. No extra seq_idx code needed.
- Checkpoints: per-checkpoint prune via get_model_state_dict(StateDictOptions(ignore_frozen_params=True)) rank0 CPU, FULL_STATE_DICT for pruned path; optimizer.bin already trainable-only; resume override Trainer._load_from_checkpoint with set_model_state_dict(strict=False) + reload frozen base from original path; best-in-tar; CheckpointConfig LocalPath=/opt/ml/checkpoints (not reserved /opt/ml/model). Full-FT trainable-only artifact ≈2.65 GB weights / ~8 GB with states (LoRA ≈264 MB).
- Logging: per-checkpoint domain+general PPL, router-load, tokens/s, per-rank VRAM, host RSS.

## 6. Stage 2 — SFT, no preference/RL this run

8–12k curated pairs (cut from 30k per LIMA 2305.11206 + "data that fit" 2502.04194 + JAIR 2025 survey): ~6–8k teacher-distilled security/CS/RE QA from held-out chunks; ~2–3k tool/agentic traces in base-native format preserving think/no_think; ≤1000 long-context ≤8k (original 5k×8–32k = 40–160M tokens was unbudgetable; long-context bulk moved to CPT with intra-doc masking). Teacher = self-distill from base + second family; frontier writes ONLY ~500-item frozen eval. Teacher outputs refusal-filtered (protect abliteration) + decontaminated; tool traces execution-filtered. lr 1e-4, 1–2 epochs, same early stop. DPO/GRPO skipped (no preference data; uncensored posture); small RLVR optional LATER gated on eval, never on frozen-eval items (4 lanes wanted sooner; dissent recorded). Delivery: merge → GGUF Q8_0 + Strata (arch quant-sensitive: Q8≈Q6 per orcarouter thread); keep base MTP draft, verify acceptance; benchmark tok/s before release.

## 7. Gates before any paid training

1. Fused-LM-head (1×A100): on trainer.model.get_base_model(), base.forward.__code__.co_name=="_fused_forward" (__func__.__name__ is "forward" via functools.wraps); compute_loss_func None, label_smoother None, loss_type "nll", label_smoothing 0.0, use_liger_kernel False (any reverts → ~11 GiB logits → OOM); dry microbatch WITH fused_lm_head=True AND labels → FusedCausalLMOutput, no .logits, .log_probs present; peak VRAM <~75 GiB; aux_loss_enabled True fine; PLE-hook survival (partial forward + _hf_hook.execution_device==cpu + io_same_device + param on CPU); never re-attach root hook.
2. Host-RAM ≥76.3 GiB preflight (PLE concat).
3. Kernel smoke per arch (sm70 pluto): fla chunk_gated_delta_rule fwd/bwd; gate prints hub-kernel selected.
4. Merge gate: sentinel + sha256 match before training/eval wiring.
5. 100-step throughput pilot → re-price before committing steps.

## 8. Evaluation (frozen + sha256 BEFORE training)

Primary: public OOD official splits (CyberMetric, MMLU-sec, SecQA-v2, GSM8K, MATH subset; provenance+version+sha256, never synthesized) + ~200 post-cutoff CVEs + 90-day pre-cutoff window. Secondary: ~500 synthesized novel-reasoning probes from the two excluded shelves (teacher lineage ≠ base; freeze proves immutability NOT teacher-independence — stated). Memorization separate: factual-recall probe from trained sources. Added: base baselines pre-train; PPL forgetting curves base→CPT→SFT; RULER/NIAH 8/16/32k; tool-call EXECUTION eval; Wilson CIs/3 seeds. **Decontam (measured here):** normalized 13-word grams over concatenated SELECTED training text; rate=matched/total; HARD DROP ≥0.5 OR run≥100; QUARANTINE 0.1–0.5 OR run 50–100; KEEP <0.1 logged; <13-word items dropped/token-grams. Measured: any-hit 34.9% false-positives on disjoint rows; run≥4 27–31% (both withdrawn); rate≥0.5 false-drops 0.20%, quarantine 8.9%. Plus OFFLINE embedding-NN paraphrase (MiniLM-L6-v2/bge-small, IndexFlatIP, cos≥0.9 drop / 0.85–0.90 quarantine) pre-training on CPU. MinHash 13-gram = verbatim-only (5-word shingles if used). Tulu-3 8-gram dissent recorded (measured jargon false-positives here).

## 9. Proven vs judgment ledger

PROVEN: corpus hash/counts/holdout fraction; arch facts + unquantizability (source audit); trainable counts (audited dim math, incl. the 1.3261B correction of an earlier 132M error); peft#4161 open; trl fused-head mechanics + 3 false-NO-GO traps; decontam rates; cutoff evidence; ESFT/Tulu3/"SFT Memorizes RL Generalizes"/Biderman arXiv IDs verified live; fla packed-doc guard upstream; Nov four-way benchmark (val-aware early stop + best checkpoint beat fixed-3000 on OOD).
JUDGMENT/unmeasured: LoRA-vs-full-FT-vs-ESFT factual injection on THIS base; replay 20%; re-warm 3%; p value; ALL hour/cost figures until pilot; narrow-shelf probe representativeness.
UNKNOWN until gates: fused-head on real load; PLE hook survival; sm70 kernels; actual tokens/s.

## 10. Free experiment settling the judgments (Lamarck v3)

pluto 3×V100 fp16 unpacked seq1024, base Heretic Qwen3.8-27B abliterated TEXT-ONLY Qwen3_5ForCausalLM (~54 GB bf16; NF4 ~14 GiB/card + activations, DDP not FSDP2): two arms, identical 40k/seed42/replay20% — (A) full-FT freeze-mask attn+linear_attn+shared, (B) LoRA r64 NoRA+LoRA+ — ceiling ~600 steps + cooldown. Measure tokens/s, val-PPL curves, general-control delta, factual probe, OOD subset, kernel support. Output: v3 adapter candidate (private-first) + measurement table replacing opinions with numbers before Qwen4 spend. $0; pluto inference down during arms (operator-approved).

## 11. Questions for the verifier

1. Any arithmetic/VRAM/schedule error? Any contradiction with late-2026 lab practice for MoE/hybrid CPT? Cite.
2. Single-card LoRA r64 Run A + gated ESFT/full-FT Run B on 4 cards: defensible, or is expert adaptation mandatory from step 1? Evidence.
3. Is skipping preference/RL defensible for a domain adapter on an instruct-tuned abliterated base? Minimum post-training you'd require?
4. Is the eval architecture sound (frozen pre-registered suite, source+time holdouts, rate-based decontam + embedding paraphrase, memorization separate)? Missing/over-claimed?
5. Is 8,192 tok/step + 4000 ceiling + 20% replay coherent for 40k samples? What would you change?
6. Any gate that would false-NO-GO or false-GO?
