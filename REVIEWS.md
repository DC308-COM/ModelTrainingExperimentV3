# Review ledger — v3 run

## Round 1: regimens roundtable (2026-12-13/14, 9 lanes, 7 answered)
Silent = failures: SHODAN (gpt-6-luna), GLaDOS (grok-4.6). Answered: Cerebex (glm-5.3-flash),
MasterControl (hy4), Neuromancer (deepseek-v4-flash), SELMA (nemotron-3-super),
TheDixieFlatline (gemini-4-hydrogen), Multivac (hermes-4-405b), Proteus (qwen3.8-flash).
Convergence adopted: expert-frozen LoRA insufficient for factual injection (6 lanes);
token budget unreconciled + 5k×8–32k SFT slice unbudgetable (5); measure 100-step pilot
before pricing (4); eval needs base baselines, PPL forgetting curves, router-load, RULER,
tool-execution eval, CIs/seeds, teacher-output decontam.
Dissents recorded, kept against: 8-gram decontam (Tulu-3) vs measured 13-gram rates;
5% replay vs 20%; linear-only warmup vs 3% re-warm; GRPO sooner vs optional-later.
Lane caveats: Cerebex/Neuromancer/Multivac/SELMA pre-2025/2026 memory horizons;
TheDixieFlatline/Proteus cited checkable IDs; Proteus audited peer citations.
Brief: reviews/brief-regimens.md. Transcripts: ~/.local/share/flatline-roundtable/transcripts/20261213-22*.json.

## Round 2: verified-closure round on trainer working tree (in flight 2026-12-14)
Tool-enabled lanes (read-only repo tools) sequential + Multivac tool-less.
Brief: reviews/brief-closure.md (verbatim code + plan). Findings to be classified
CORRECT / WRONG / JUDGMENT against code; fixes re-reviewed; commit after closure.
NOTE: repo seeded into V3 by explicit operator order mid-round; closure fixes land in V3.

## Source audits (dix-codex session, wheel/source-verified)
- transformers 5.26.0 first qwen4_moe; pins 5.27.1/peft 0.22.0/trl 1.20.0/bnb 0.51.0/
  accelerate 1.16.0/datasets 5.2.0; never all-linear (peft#4247).
- NF4 impossible for this base (fused experts 32.2B + PLE 20.5B unquantizable, bnb#1849);
  NF4 on gated-delta in_proj_* legal but moot. peft#4161 OPEN blocks expert LoRA under FSDP.
- FSDP2 recipe: wrap Qwen4MoeTextDecoderLayer only; bf16/fp32-reduce; PLE ignored_params =
  Parameter OBJECTS; env handoff FSDP_VERSION=2/NO_WRAP; non-reentrant AC.
- Single-card: dict device_map pins PLE to CPU (literal cuda OOMs at load); AC on;
  no liger; fused-head gate (3 false-NO-GO traps: co_name, get_base_model, dry batch
  needs fused_lm_head+labels); peak <75 GiB.
- CORRECTION: full-FT trainable = 1.3261B (not 132M); single-card full-FT ~79.2–79.7 GiB
  = functional OOM → single-card Run A = LoRA r64; full-FT/ESFT multi-rank.
- ESFT (2407.01906 verified): p-threshold cumulative relevance + grad-hook mask on fused
  3D params (no unfuse); alternative to full-FT, not add-on.
- fla packed-doc state resets handled upstream + hard ValueError guard if fla missing.
- Decontam measured: any-hit 34.9% / run>=4 27–31% false-positives on disjoint rows →
  withdrawn; rate>=0.5 drop (0.20% false), 0.1–0.5 quarantine (8.9%), run>=100 drop /
  50–100 quarantine; embedding-NN paraphrase offline.
- Cutoff: nvd shelf mtime 2026-11-19; no per-CVE pub-date field → build date authoritative.
- Checkpoint prune (ignore_frozen_params, FULL_STATE_DICT, strict=False resume override);
  cadence callback (dict eval supported; >2% hard stop via should_training_stop);
  cosine_with_min_lr T_max=2000 min_lr_rate=0.1 warmup 0.03.
- arXiv IDs verified live: 2407.01906, 2411.15124, 2501.17161, 2405.09673.

## Open items
- Closure round findings → classify → fix → re-round → commit.
- peft#4161/#3942 watcher (peft-issue-watcher.service, bus dix-peft-watch.ronin28).
- Frozen eval manifest + decontam/paraphrase audit numbers (akclark-72, synthesis in flight).
- sm70 kernel smoke result (pluto prep) decides pluto path viability.
- Operator compute pick pending.
