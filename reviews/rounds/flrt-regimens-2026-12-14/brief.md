# Roundtable brief — current best pre-training & post-training regimens (2026-12-14)

YOU MUST SEARCH THE WEB if your harness has web/search tools. Find what is
ACTUALLY BEING USED TODAY (late 2026) for (a) continued / domain-adaptive
pre-training and (b) post-training (SFT, preference optimization, RL, agentic
tool-use training) of large open-weight models, especially MoE and hybrid
attention/SSM models. Cite concrete sources: lab technical reports, arXiv
papers, production pipeline write-ups (e.g. Tulu 3, OLMo 2/3, Qwen3/Qwen3-Next
reports, DeepSeek-V3/R1, Nemotron, SmolLM3, Llama 4, Gemma 3, Kimi K2, GLM
reports — verify which exist and what they actually say; do not invent).
If your harness has NO web tools, open your answer with "UNSEARCHED:" and
answer from knowledge, marking every claim's confidence and date.

## Our situation (critique this, falsifiably)

Base: Qwen4-35B-A3B (MoE, 256 fused routed experts top-8 + shared expert,
40 hybrid layers: 30 gated-delta SSM + 10 full attention, plus a frozen 20.5B
param per-layer n-gram embedding table ~38 GiB that cannot be quantized by
bitsandbytes; fused experts are 3-D nn.Parameter, not nn.Linear). Abliterated
variant, BF16 weights 113.7 GB. Goal: security/CS/math/RE domain adapter.

Compute: 1x A100-80GB (PLE table pinned to CPU RAM) or 4x L40S-48GB FSDP2.
QLoRA/NF4 is impossible for this base (~105 GB stays unquantized). Expert LoRA
via peft target_parameters is BLOCKED by open peft#4161 under FSDP.

Current plan (excerpted from docs/QWEN4-35B-TRAINING-PLAN.md, elisions marked):

CPT (stage 1): LoRA r=64 alpha=128 on self_attn.{q,k,v,o}_proj +
linear_attn.{in_proj_qkv,in_proj_z,in_proj_b,in_proj_a,out_proj} +
shared_expert.{gate,up,down}_proj ONLY (82.04M trainable); bf16 params / fp32
reduce; 40,000 training samples + 2,000 same-distribution val (early-stop signal
only); security-weighted shelf mixture + 20% general replay; LR 2e-4 cosine with
3% re-warm; tokens/optimizer-step held at 8,192; seq 2048 with bfd packing +
padding-free varlen (1024/unpacked on V100); eval+save every 50 steps, patience
3, ceiling 1000; seed 42; gradient checkpointing non-reentrant.
[...elided: FSDP wrap policy, PLE CPU hook mechanics, checkpoint S3 sync...]

Post-training (stage 2): 8-12k curated SFT pairs (15k->cut per LIMA/"data that
fit"): teacher-distilled security/CS/RE QA from held-out chunks (teacher =
self-distill from base + a second family for diversity; frontier model writes
only the ~500-item frozen eval), ~2-3k tool-use/agentic traces in the base's
native format, ~5k long-context 8-32k book QA; lr 1e-4, 1-2 epochs, same
val-aware early stop. NO DPO/RL this run (no preference data; uncensored
posture by operator decision). Merge adapter -> GGUF/Strata -> serve.

Eval (D10): suite FROZEN + sha256-manifested BEFORE training: public OOD
(CyberMetric, MMLU-sec, SecQA-v2, GSM8K, MATH subset) + ~500 synthesized
novel-reasoning probes from TWO WHOLE SHELVES EXCLUDED from training + ~200
time-holdout items (CVEs published after corpus cutoff 2026-12-13);
rate-based 13-gram decontamination (drop >=0.5 overlap or >=4 consecutive
matching grams; quarantine 0.1-0.5) + MinHash paraphrase check; factual-recall
probe from trained sources reported separately as memorization.

## Questions (answer each, falsifiably)

1. PRE-TRAINING: what regimen do current labs actually use for domain-adaptive
   CPT of MoE/hybrid models (data mixing ratios, replay, LR schedule/re-warm,
   sequence length/packing, token budgets, which parameters they adapt)?
   Where is our plan WRONG, MISSING, or WASTEFUL vs current practice? Name
   specific reports/papers with URLs.
2. Is attention+shared-expert-only LoRA (experts frozen) sufficient for factual
   domain knowledge injection in a MoE, per current evidence? If not, what do
   labs do instead that we could do on 1x80GB or 4x48GB (full-FT of small
   subsets, expert unfusing, DoRA, LoRA+router, continued pretrain of shared
   expert only, etc.)? Cite evidence, not vibes.
3. POST-TRAINING: what is the current standard pipeline order and recipe
   (SFT -> preference/DPO/GRPO/RLVR -> agentic RL?), data volumes, and what
   survives for a DOMAIN adapter on an already-instruct-tuned abliterated base
   with an uncensored posture? Is skipping preference/RL defensible today?
   What would you add or cut? Cite sources.
4. EVAL: is our frozen pre-registered suite + source/time holdout + rate-based
   decontamination consistent with current practice (e.g. Tulu 3 / OLMo eval
   suites, contamination controls)? What is missing (e.g. perplexity-vs-MCQ
   sensitivity, forgetting curves, agentic benchmarks, long-context needles)?
5. BUDGET SANITY: ~2.5-3.5 h on 1x A100-80 for CPT+SFT at 8,192 tokens/step —
   plausible for 40k samples + 10k SFT pairs on a 3B-active MoE? What step
   times/tokens-per-second do current reports show for comparable shapes?

Output format: numbered answers 1-5, each with SOURCES (URLs) and a final
"CHANGE LIST" of at most 5 concrete changes you would make to our plan, ranked.
Be specific and falsifiable; say UNSURE where you are unsure. Do not pad.
