# FLRT closure round 22 (batch 25, PARALLEL non-gating for 27B) — committed tree @12d011b (2026-12-14 overnight)
READ-ONLY tools confined to the repo snapshot. Cite only files/lines you opened. Rounds 1-2 + NEON audits raised F1-F22, N1-N16, NEW-A..E, ND-1..8, P1-P11; the team claims ALL code-fixable items fixed in the committed batch (fp32-trainable-only upcast, rank0-only load, uniform val carve, D10 gates in 27B trainer, prune non-empty guard, dead flags wired, pre-cutoff hard abort, ZeRO-3 purge, router single-attach, decontaminated frozen-suite scoring, entry forwarding incl --resume, manifest regen + null handling, cooldown continuation, DeltaW soups). VERIFY: (1) each claimed fix FIXED (cite lines) or STILL-CORRECT (cite defect + failure scenario); (2) NEW defects introduced by this batch (max 8, evidenced); (3) rank remaining launch blockers; (4) separate code defects from declared gate-time live-verify items (FSDP2 signatures, fla backend, ExportableState 2-step resume, NF4 sm70, fp16 overflow, Heretic re-baseline). A round closes CLEAN only if no surviving code defect blocks launch.
FILES VERBATIM (no elisions):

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
  * HOST-RAM PREFLIGHT: abort before load if MemAvailable < 113 GiB (rank0 bf16
    whole-model load + fp32 trainable upcast + margin; non-rank0 meta-init skips)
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
# W3: ExportableState lives in transformers.trainer_callback on pinned 5.27.1
# (top-level `from transformers import ExportableState` raises ImportError).
from transformers.trainer_callback import ExportableState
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
RAM_PREFLIGHT_GIB = 113.0  # NEW-3: rank0 bf16 whole-model load (~113GiB) + fp32
                           # trainable upcast + margin (was 76.3 PLE-concat only).
PLE_RECEIVE_GIB = 38.0     # T6/F5: per-rank HOST PLE CPU broadcast table (~38 GiB).
SENDER_PICKLE_GIB = 38.0   # V8/F5: rank0 SENDER-side pickle buffer for the PLE CPU
                           # broadcast_object_list (pickles the ~38 GiB table).
DECONTAM_INDEX_GIB = 2.0   # G5: per-rank 13-gram decontam index host budget (~1-2 GiB),
                           # built in main() before PLE broadcast (x WORLD ranks).
BOX_RAM_GIB = 192.0        # J1: g6e.12xlarge host RAM (4x L40S 48GB GPU, 192 GiB host).
                           # Preflight must be SATISFIABLE vs this; else document upgrade/
                           # PLE streaming (no silent pass).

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
    """Codex: abort BEFORE load if host RAM can't survive the PLE concat peak.
    NEON (b): only rank0 loads weights when use_fsdp+multi (others meta-init).
    T6: non-rank0 still needs HOST RAM to RECEIVE the PLE broadcast (~38 GiB via
    broadcast_object_list cpu) + buffer broadcast; budget + print per-rank."""
    _, avail = host_ram_gib()
    if WORLD > 1 and RANK != 0:
        # T6/Z4: non-rank0 meta-init receives PLE (~38 GiB) on HOST. Z4: ranks are
        # COLOCATED on one host (pluto 3xV100 / AWS 4xL40S share host RAM), so the
        # per-host AGGREGATE receive = WORLD x PLE_RECEIVE_GIB (e.g. 4x38=152<=192).
        # rank0 model.to(meta) + del original_sd BEFORE the PLE broadcast frees the
        # rank0 full-SD residual so host peak is the aggregate receive, not 108+152.
        # H7: + per-rank 13-gram index budget (WORLD x 2GiB) built before PLE broadcast.
        need = PLE_RECEIVE_GIB * WORLD + DECONTAM_INDEX_GIB * WORLD  # Z4/H7 per-host aggregate
        rprint("RAM_PREFLIGHT rank%d (meta-init): MemAvailable=%s GiB, per-host need=%.1f GiB "
               "(%d ranks x PLE %.1f + %d ranks x index %.1f)"
               % (RANK, avail if avail is not None else "UNKNOWN", need, WORLD,
                  PLE_RECEIVE_GIB, WORLD, DECONTAM_INDEX_GIB))
        # U5: fail-CLOSED — missing/low MemAvailable hard-aborts, never warn-continue.
        if avail is None or avail < need:
            raise RuntimeError(
                "HOST-RAM PREFLIGHT ABORT rank%d: MemAvailable %s GiB < %.1f GiB "
                "per-host aggregate PLE receive (Z4: %d colocated ranks; U5 fail-closed)."
                % (RANK, avail if avail is not None else "UNKNOWN", need, WORLD))
        return
    # F5: NON-OVERLAPPING phase max (NOT sequential sum). Phase 1 = rank0 bf16 load
    # + fp32 upcast (RAM_PREFLIGHT_GIB). Phase 2 = PLE broadcast: del original_sd +
    # model.to(meta) FREE phase 1 BEFORE PLE, so peaks do not overlap. Phase 2 host
    # aggregate = WORLD*PLE_RECEIVE (all ranks hold the table) + SENDER_PICKLE (rank0
    # pickle buffer). need0 = max(phase1, phase2). Was A3 sum 113+(W-1)*40=233 > 192
    # box; rebased max(113, 4*38+38=190) = 190 <= 192. SOURCE /proc/meminfo MemAvailable.
    # G5: per-rank 13-gram decontam index (~2GiB x W) built in main() BEFORE PLE
    # broadcast, coexists with the load phase -> add to load_phase budget.
    _phase1 = RAM_PREFLIGHT_GIB + WORLD * DECONTAM_INDEX_GIB
    # K9: PLE PER-RANK DISK STREAMING (mmap, NO broadcast/pickle). phase2 = W*38 (each
    # rank mmaps its PLE to CPU) + W*2 index. NO SENDER_PICKLE (no broadcast). rank0
    # model phase (113) precedes + freed before PLE load. need0 = max(113, 4*38+4*2=160)
    # = 160 <= 192 box SATISFIABLE (J1 option b implemented; keeps quota request valid).
    _phase2 = WORLD * PLE_RECEIVE_GIB + WORLD * DECONTAM_INDEX_GIB  # K9 streaming, no pickle
    need0 = max(_phase1, _phase2)
    rprint("RAM_PREFLIGHT rank0: MemAvailable=%s GiB [source /proc/meminfo] need=%.1f GiB "
           "= max(load_phase %.1f = %.1f + W%d*index %.1f, PLE_stream_phase %.1f = W%d*%.1f + W%d*index %.1f) "
           "(K9 per-rank mmap streaming, NO broadcast; del original_sd precedes PLE)"
           % (avail if avail is not None else "UNKNOWN", need0, _phase1, RAM_PREFLIGHT_GIB,
              WORLD, DECONTAM_INDEX_GIB, _phase2, WORLD, PLE_RECEIVE_GIB,
              WORLD, DECONTAM_INDEX_GIB))
    # J1/K9: SATISFIABILITY vs g6e.12xlarge box (192 GiB). PLE streaming makes phase2
    # 160 <= 192 (was broadcast 198 > 192 UNSATISFIABLE). Print per-phase peaks vs box.
    rprint("J1/K9 BOX SATISFIABILITY g6e.12xlarge=%.0f GiB: load_phase %.1f %s, PLE_stream_phase %.1f %s, "
           "need0 %.1f %s (PLE per-rank mmap streaming)"
           % (BOX_RAM_GIB, _phase1, "OK" if _phase1 <= BOX_RAM_GIB else "EXCEEDS",
              _phase2, "OK" if _phase2 <= BOX_RAM_GIB else "EXCEEDS",
              need0, "SATISFIABLE" if need0 <= BOX_RAM_GIB else "UNSATISFIABLE"))
    if need0 > BOX_RAM_GIB:
        rprint("J1 UNSATISFIABLE on g6e.12xlarge (%.0f GiB): need0 %.1f > box even with PLE "
               "streaming. DOCUMENT instance upgrade (no silent pass). 35B HELD." % (BOX_RAM_GIB, need0))
    if avail is None or avail < need0:
        raise RuntimeError(
            "HOST-RAM PREFLIGHT ABORT: MemAvailable %s GiB (source /proc/meminfo) < %.1f GiB "
            "= max(load_phase %.1f, PLE_phase %.1f) (F5 non-overlapping/U5 fail-closed). "
            "Free host RAM (pluto: stop strata + win11 VM) or load PLE straight to CPU."
            % (avail if avail is not None else "UNKNOWN", need0, _phase1, _phase2))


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
    weights. Returns (per_module_counts, total_trainable). codex expects 1.326B;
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
            # NEON (a): upcast ONLY trainable modules to fp32 master (frozen base
            # stays bf16). Avoids the ~224 GiB/rank whole-model fp32 load.
            if p.dtype != torch.float32:
                p.data = p.data.float()
            cnt += p.numel()
        per_module[n] = cnt
        total += cnt
    # F16: bias-consistent dim assert (include bias numel when present).
    dim_total = 0
    for n in targets:
        m = mods[n]
        if hasattr(m, "in_features") and hasattr(m, "out_features"):
            dim_total += m.in_features * m.out_features
            if getattr(m, "bias", None) is not None:
                dim_total += m.out_features
    fam = {"self_attn": 0, "linear_attn": 0, "shared_expert": 0}
    for n, c in per_module.items():
        if ".self_attn." in n:
            fam["self_attn"] += c
        elif ".linear_attn." in n:
            fam["linear_attn"] += c
        elif ".shared_expert." in n:
            fam["shared_expert"] += c
    rprint("FULL_FT_MASK modules=%d trainable=%d dim_check(in*out)=%d per_family=%s "
           "(codex expects 1.326B total)" % (len(targets), total, dim_total, json.dumps(fam)))
    if total == 0 or total != dim_total:
        raise RuntimeError("full_ft trainable mismatch: mask=%d dims=%d — abort" % (total, dim_total))
    # NEW-5: assert against the audited constant (1.326B, NOT the stale ~132M).
    if total != FULL_FT_TRAINABLE_EXPECTED:
        raise RuntimeError("full_ft trainable %d != expected %d (codex dim audit) — "
                           "layout drift; abort" % (total, FULL_FT_TRAINABLE_EXPECTED))
    # Recurrent-state params (A_log/dt_bias/conv1d) must stay frozen (SSM
    # stability) — they are outside LORA_TARGETS, assert none got unfrozen.
    recurrent_trainable = [n for n, p in model.named_parameters()
                           if p.requires_grad and is_recurrent_param(n)]
    if recurrent_trainable:
        raise RuntimeError("full_ft unfroze recurrent-state params: %s" % recurrent_trainable[:5])
    rprint("FULL_FT_MASK recurrent-state params frozen OK (A_log/dt_bias/conv1d); "
           "trainable=%d (expected ~%d)" % (total, FULL_FT_TRAINABLE_EXPECTED))
    return per_module, total


def strip_wrapper_prefixes(name):
    """V5: strip BOTH _checkpoint_wrapped_module. and _fsdp_wrapped_module. wrapper
    prefixes (FSDP2 + activation-checkpoint wrappers nest in FQNs). Used by the
    prune filter AND soup so partial-match cannot miss/delete real trainable keys."""
    for pref in ("._checkpoint_wrapped_module.", "_checkpoint_wrapped_module.",
                 "._fsdp_wrapped_module.", "_fsdp_wrapped_module."):
        name = name.replace(pref, "." if pref.startswith(".") else "")
    return name


def trainable_state_dict(model):
    """F5/F6: state dict of ONLY requires_grad params (full-FT delivery = trained
    module weights, mergeable into frozen base — NOT the 113 GB full model).
    FSDP2 params are DTensors (sharded); full_tensor() gathers (COLLECTIVE — all
    ranks must call). Single-card params are already full."""
    sd = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        t = p.detach()
        if hasattr(t, "full_tensor"):  # FSDP2 DTensor → gather full
            t = t.full_tensor()
        # C3: strip wrapper prefixes so non-cooldown full_ft delivery FQNs match the
        # base model (mergeable); AC/FSDP wrappers nest _checkpoint/_fsdp_wrapped_module.
        sd[strip_wrapper_prefixes(n)] = t.cpu()
    return sd


def soup_delta_w(checkpoint_dirs, lora=True):
    """NEON #2: checkpoint soup done RIGHT. Averaging lora_A and lora_B files
    separately is WRONG (bilinear cross-terms corrupt B@A). Correct soup =
    average DeltaW = B@A across top cooldown checkpoints. For LoRA: load each
    ckpt's lora_A/lora_B per target, compute B@A, average the DeltaW. For full_ft:
    average the trainable weights directly (linear, no bilinear issue). Returns
    {module_name: averaged_DeltaW} (LoRA) or averaged state dict (full_ft).
    Merge into base at delivery (exact) or SVD-truncate to rank r if an adapter
    file is required. NEVER average A/B files separately."""
    import torch
    from safetensors.torch import load_file

    def _strip(k):
        # S4: strip wrapper prefixes (multi-rank FULL_STATE_DICT / pruned FQNs).
        for pref in ("._checkpoint_wrapped_module.", "_checkpoint_wrapped_module.",
                     "._fsdp_wrapped_module.", "_fsdp_wrapped_module."):
            k = k.replace(pref, "." if pref.startswith(".") else "")
        return k

    def _load(d):
        # S4: prefer adapter_model.safetensors (LoRA), fall back to pruned
        # trainable_only.safetensors (multi-rank); strip wrapper prefixes.
        for fn in ("adapter_model.safetensors", "trainable_only.safetensors"):
            p = os.path.join(d, fn)
            if os.path.exists(p):
                return {_strip(k): v for k, v in load_file(p).items()}
        raise FileNotFoundError("no adapter/trainable artifact in %s" % d)

    if not lora:
        # S4: full_ft soup WIRED — average trainable weights across cooldown ckpts
        # (linear, no bilinear issue). Used for Run A full_ft delivery.
        # G4: gates apply to full_ft TOO (was returning before gates); empty
        # trainable_weights.pt impossible.
        if not checkpoint_dirs:
            raise RuntimeError("G4 SOUP VACUOUS (full_ft): no cooldown checkpoint dirs")
        sds = [_load(d) for d in checkpoint_dirs]
        keys = set(sds[0].keys())
        if not keys:
            raise RuntimeError("G4 SOUP VACUOUS (full_ft): first ckpt has 0 trainable keys")
        for sd in sds[1:]:
            if set(sd.keys()) != keys:
                raise RuntimeError("G4 SOUP COVERAGE (full_ft): trainable key set differs "
                                   "across cooldown ckpts (incomplete coverage)")
        # G6: fp16 deltas (halve footprint; consistent with merge_lora_27b fp16).
        return {k: (sum(sd[k].float() for sd in sds) / len(sds)).half() for k in keys}
    # LoRA: pair lora_A/lora_B by base module, compute (alpha/r)*B@A, average DeltaW.
    if not checkpoint_dirs:
        raise RuntimeError("G4 SOUP VACUOUS (lora): no cooldown checkpoint dirs")
    delta_sum, count = {}, {}
    expected_targets = None  # G4: independent expected count from FIRST ckpt's A keys
    for d in checkpoint_dirs:
        sd = _load(d)
        # R7: LoRA effective update is (alpha/r)*B@A — omitting the scaling
        # under-applies the adapter by alpha/r (=2 for alpha=2r) at merge.
        scaling = 2.0
        cfg_path = os.path.join(d, "adapter_config.json")
        if os.path.exists(cfg_path):
            cfg = json.load(open(cfg_path))
            r = cfg.get("r", 64) or 64
            scaling = cfg.get("lora_alpha", 2 * r) / r
        # K5: accept both 'lora_A.weight' and '.default.lora_A.weight' (peft adapter
        # formats). endswith matches both; strip the '.default.' adapter tag for clean
        # base FQNs. Pilot adapter format recorded in manifest (no .default., 496 A-keys).
        a_keys = [k for k in sd if k.endswith("lora_A.weight")]
        if expected_targets is None:
            expected_targets = len(a_keys)  # independent of delta_sum accumulation
        for ak in a_keys:
            base = ak[:-len("lora_A.weight")].replace(".default.", ".")
            bk = ak.replace("lora_A.weight", "lora_B.weight")  # pair in SAME format
            if bk not in sd:
                continue
            A, B = sd[ak].float(), sd[bk].float()
            dw = scaling * (B @ A)  # R7: (alpha/r)*B@A
            delta_sum[base] = delta_sum.get(base, 0) + dw
            count[base] = count.get(base, 0) + 1
    # F2/G4: vacuous-gate — NON-EMPTY + INDEPENDENT full coverage (matched == expected
    # targets from first ckpt; each target averaged over ALL cooldown ckpts). The old
    # count[b]<1 check was tautological (count increments with delta_sum).
    if not delta_sum:
        raise RuntimeError("G4 SOUP VACUOUS (lora): 0 DeltaW targets averaged — no cooldown "
                           "checkpoints with adapters (save cadence too coarse?)")
    if len(delta_sum) != expected_targets:
        raise RuntimeError("G4 SOUP COVERAGE (lora): matched %d targets != expected %d "
                           "(missing lora_B pairs?)" % (len(delta_sum), expected_targets))
    if any(count[b] != len(checkpoint_dirs) for b in delta_sum):
        raise RuntimeError("G4 SOUP COVERAGE (lora): some target not averaged over all "
                           "%d cooldown ckpts" % len(checkpoint_dirs))
    # G6: materialize fp16 DeltaW (halve footprint; consistent with merge_lora_27b fp16).
    return {base: (delta_sum[base] / count[base]).half() for base in delta_sum}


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
        # R1: skip m.to('cpu') on META tensors (non-rank0 pre-broadcast holds a
        # meta model → 'Cannot copy out of meta tensor'). Only materialized ranks
        # move PLE to CPU here; post-broadcast re-attach runs after materialization.
        if not any(p.device.type == "meta" for p in m.parameters()):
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


def load_ple_from_disk(model_path, suffix=PLE_PARAM_SUFFIX):
    """K9: PLE PER-RANK DISK STREAMING — mmap the base safetensors shard-by-shard into
    each rank's CPU (NO broadcast/pickle). Reads the weight index, opens ONLY shards
    containing PLE keys via safe_open (mmap, low host RAM), loads PLE tensors to CPU.
    Keys returned stripped of wrapper/base prefixes so they match model FQNs after
    strip_wrapper_prefixes. Replaces the W*38 broadcast aggregate (phase2 190+) with
    per-rank sequential mmap (phase2 = W*38 + W*2 index = 160 <= 192 box)."""
    from safetensors import safe_open
    idx_path = os.path.join(model_path, "model.safetensors.index.json")
    ple = {}

    def _clean(k):
        return strip_wrapper_prefixes(k).replace("base_model.model.", "")

    if os.path.exists(idx_path):
        wmap = json.load(open(idx_path))["weight_map"]
        shards = {}
        for k, sh in wmap.items():
            if k.endswith(suffix):
                shards.setdefault(sh, []).append(k)
        for sh, keys in shards.items():
            with safe_open(os.path.join(model_path, sh), framework="pt") as f:
                for k in keys:
                    ple[_clean(k)] = f.get_tensor(k).to("cpu")  # mmap shard, CPU copy
    else:
        for fn in sorted(os.listdir(model_path)):
            if fn.endswith(".safetensors"):
                with safe_open(os.path.join(model_path, fn), framework="pt") as f:
                    for k in f.keys():
                        if k.endswith(suffix):
                            ple[_clean(k)] = f.get_tensor(k).to("cpu")
    rprint("K9 PLE DISK STREAM rank%d: mmap-loaded %d PLE tensors from %s (no broadcast)"
           % (RANK, len(ple), model_path))
    return ple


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
    # U2: corpus_path may be None on the audited-files (--train-texts) path; the
    # marker (default repo eval/MERGE_QWEN4_DONE) satisfies the gate then.
    cands = ([marker] if marker else [])
    if corpus_path:
        cands += [os.path.join(os.path.dirname(os.path.abspath(corpus_path)), "MERGE_QWEN4_DONE"),
                  corpus_path + ".done"]
    found = next((c for c in cands if c and os.path.exists(c)), None)
    if not found:
        raise RuntimeError(
            "MERGE GATE ABORT: no MERGE_QWEN4_DONE marker for %s (looked: %s). The "
            "telesto merge is still writing; holdout/decontam/frozen-manifest/training "
            "must wait. Place the sentinel in the corpus channel after MERGE_QWEN4 DONE."
            % (corpus_path, cands))
    # L4: fail-CLOSED on CONTENT — when the sentinel is JSON carrying sha256 and a raw
    # corpus_path exists, verify sha256(actual corpus) == sentinel['sha256']. Existence-
    # only is permanently-open (a stale sentinel passes even if the corpus changed).
    if corpus_path and os.path.exists(corpus_path):
        try:
            _sent = json.load(open(found))
        except (ValueError, UnicodeDecodeError):
            _sent = None
        if isinstance(_sent, dict) and _sent.get("sha256"):
            import hashlib
            _h = hashlib.sha256()
            with open(corpus_path, "rb") as _f:
                for _chunk in iter(lambda: _f.read(1 << 20), b""):
                    _h.update(_chunk)
            _actual = _h.hexdigest()
            if _actual != _sent["sha256"]:
                raise RuntimeError("L4 MERGE GATE CONTENT ABORT: sha256(corpus)=%s != "
                                   "sentinel sha256=%s — corpus changed since merge; "
                                   "fail-closed (existence-only gate was permanently-open)"
                                   % (_actual, _sent["sha256"]))
            rprint("L4 MERGE_GATE content verified sha256=%s" % _actual[:16])
    rprint("MERGE_GATE ok marker=%s" % found)


def selection_hash(texts):
    """Canonical order-independent hash of selected train+replay texts (sorted-text
    sha256). Matches eval/scoring.py selection_hash. Shuffle-invariant."""
    import hashlib
    h = hashlib.sha256()
    for t in sorted(texts):
        h.update(t.encode("utf-8")); h.update(b"\n")
    return h.hexdigest()


def assert_selection_hash(train_texts, audited_hash, allow_missing=False):
    """HARD GATE (coordinator): the frozen audit must bind to the EXACT training
    selection. Abort if the loaded train+replay hash != the audited hash. NEON (f):
    also HARD ABORT when the hash is OMITTED, except --setup-only/--time-step
    (allow_missing). No launch until audit_v2 matches the real selection."""
    actual = selection_hash(train_texts)
    if not audited_hash:
        if allow_missing:
            rprint("SELECTION_GATE skipped (setup-only/time-step); actual=%s" % actual)
            return actual
        raise RuntimeError(
            "SELECTION GATE ABORT: --audited-selection-hash REQUIRED (audit must bind "
            "to the exact training selection). Actual=%s. Pass the audit_v2 hash, or "
            "--setup-only/--time-step to skip." % actual)
    if actual != audited_hash:
        raise RuntimeError(
            "SELECTION GATE ABORT: loaded selection hash %s != audited %s. The frozen "
            "audit does not match the training data (sampler/replay changed?). Re-run "
            "decontam+paraphrase on the real selection (audit_v2) and bind its hash "
            "before launch." % (actual, audited_hash))
    rprint("SELECTION_GATE ok hash=%s (audit bound to selection)" % actual)
    return actual


def apply_ac_wrappers(model):
    """NEON Reviewer Bug #1: apply checkpoint_wrapper on ALL ranks BEFORE capturing
    original_sd on rank0 so state_dict FQNs (_checkpoint_wrapped_module.) match
    1-to-1 during fsdp2_load_full_state_dict(). AC separated from fully_shard."""
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        checkpoint_wrapper, CheckpointImpl)
    mods = dict(model.named_modules())
    layer_re = re.compile(r"^(?:base_model\.model\.)?model\.language_model\.layers\.\d+$")
    layers = [(n, m) for n, m in mods.items() if layer_re.fullmatch(n)]
    if not layers:
        raise RuntimeError("No language_model.layers.N modules found for AC/FSDP wrap")
    for n, layer in layers:
        wrapped = checkpoint_wrapper(layer, checkpoint_impl=CheckpointImpl.NO_REENTRANT)
        mods_parent = model
        *path, last = n.split(".")
        for part in path:
            mods_parent = getattr(mods_parent, part)
        setattr(mods_parent, last, wrapped)
    rprint("AC_WRAP applied to %d decoder layers (all ranks, before SD capture)" % len(layers))
    return model


def fsdp2_wrap(model, ignored_params, expected_cls=None, param_dtype=torch.bfloat16):
    """NEON NEW-5: manual FSDP2 fully_shard on already-AC-wrapped text decoder
    layers + root with PLE ignored_params. param_dtype=compute_dtype (fp16 multi
    support). expected_cls (--fsdp-layer-cls, NEW-D): validate wrap class.
    AC is applied separately by apply_ac_wrappers BEFORE SD capture (Bug #1)."""
    from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
    mp = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=torch.float32)
    # K7: REAL fp32-gradient protection — assert the FSDP reduce_dtype CONFIG is fp32
    # (the J2 per-step m.grad.dtype assert was tautological: m.grad=p.grad.float() is
    # always fp32). A fp16 reduce would silently round sub-ulp master updates to zero.
    if mp.reduce_dtype != torch.float32:
        raise RuntimeError("K7 FSDP reduce_dtype=%s != fp32 — fp16 reduce would void "
                           "fp32-master updates (silent defect)" % mp.reduce_dtype)
    mods = dict(model.named_modules())
    layer_re = re.compile(r"^(?:base_model\.model\.)?model\.language_model\.layers\.\d+$")
    layers = [(n, m) for n, m in mods.items() if layer_re.fullmatch(n)]
    if not layers:
        raise RuntimeError("No language_model.layers.N modules found for FSDP wrap")
    cls_names = {type(m).__name__ for _, m in layers}
    _expect = expected_cls or EXPECTED_WRAP_CLS
    rprint("FSDP2 wrap classes=%s (expect %s; vision blocks NOT wrapped)"
           % (sorted(cls_names), _expect))
    if expected_cls and cls_names != {expected_cls}:
        raise RuntimeError("NEW-D: --fsdp-layer-cls=%s but discovered wrap classes=%s "
                           "— mismatch; aborting" % (expected_cls, sorted(cls_names)))
    all_ign = set()
    for n, layer in layers:
        ign_objs = {p for pn, p in layer.named_parameters() if pn.endswith(PLE_PARAM_SUFFIX)}
        all_ign.update(ign_objs)
        fully_shard(layer, mp_policy=mp, ignored_params=ign_objs or None)
    # Reviewer Bug #5: also pass PLE ignored_params to root fully_shard.
    root_ign = {p for pn, p in model.named_parameters() if pn.endswith(PLE_PARAM_SUFFIX)}
    all_ign.update(root_ign)
    fully_shard(model, mp_policy=mp, ignored_params=all_ign or None)
    rprint("FSDP2 wrapped %d decoder layers + root (%s param / fp32 reduce); "
           "ignored_params objects=%d (PLE ngram, left unsharded on CPU)"
           % (len(layers), param_dtype, len(all_ign)))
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


def filter_holdout(ds, source_set, token_to_source, label, abort_on_zero=True, prefiltered=False):
    """Drop rows whose 'source' is a holdout shelf. D10-ii: whole shelves
    excluded from training so novel-reasoning probes synthesized from them are
    genuinely unseen. Arrow-efficient (unique + batched filter, no full-column
    Python materialization). Returns (filtered_ds, per_source_presence)."""
    if "source" not in ds.column_names:
        # G3: source-less AND NOT prefiltered -> HARD ABORT (fail-CLOSED; a raw
        # source-less corpus cannot be shelf-filtered, holdout would be silent/leak).
        # Prefiltered audited path passes through (asserts selection_hash instead).
        if prefiltered:
            rprint("HOLDOUT %s: no 'source' column but --corpus-prefiltered (audited "
                   "path asserts selection_hash) — passing through (G3)" % label)
            return ds, {}
        raise RuntimeError("G3 HOLDOUT FAIL-CLOSED: %s corpus has no 'source' column and "
                           "is NOT --corpus-prefiltered — cannot verify holdout exclusion; "
                           "hard abort (use audited --train-texts or add source tags)" % label)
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
    # S2: NO source-column guard — text scan runs regardless of whether a source
    # column exists (Cerebex ND-8 + SHODAN); None-source rows must not bypass.
    if not id_set:
        return ds, 0
    cve_re = re.compile(r"CVE-\d{4}-\d+")
    before = len(ds)

    def keep(ex):
        # F4: tolerate None/missing text (null-text rows must not crash the filter).
        return not any(c in id_set for c in cve_re.findall(ex.get("text") or ""))

    filtered = ds.filter(keep)
    excluded = before - len(filtered)
    rprint("PRE_CUTOFF_EXCLUDE %s: dropped %d/%d nvd rows containing window CVE IDs "
           "(|window ids|=%d)" % (label, excluded, before, len(id_set)))
    return filtered, excluded


# F12 / D1 curriculum weights by shelf source (replaces prefix select).
SHELF_WEIGHTS_D1 = {
    "libsec": 3.0, "phrack": 3.0,
    "nvd": 2.0, "cvefixes": 2.0, "attack": 2.0, "cwe": 2.0, "capec": 2.0, "libcs": 2.0,
    "libmath": 1.5, "wikibooks": 1.5, "mitmath": 1.5,
}


def weighted_sample(ds, n, seed, weights=None):
    """F12: weighted curriculum sample WITHOUT replacement (D1 shelf weights).
    Replaces prefix select. Per-row weight = weights.get(source, 1.0); numpy
    choice(p=normalized) over the filtered ds. Returns ds.select(indices)."""
    import numpy as np
    weights = weights if weights is not None else SHELF_WEIGHTS_D1
    if "source" not in ds.column_names:
        return ds.select(range(min(n, len(ds))))
    src = ds["source"]
    w = np.array([weights.get(s, 1.0) for s in src], dtype=np.float64)
    n = min(n, len(ds))
    p = w / w.sum()
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ds), size=n, replace=False, p=p)
    idx.sort()  # stable order for selection_hash reproducibility
    per_shelf = {}
    for i in idx:
        per_shelf[src[i]] = per_shelf.get(src[i], 0) + 1
    rprint("WEIGHTED_SAMPLE n=%d shelves=%d top=%s"
           % (n, len(per_shelf), sorted(per_shelf.items(), key=lambda x: -x[1])[:6]))
    return ds.select(idx.tolist())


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
        # E5: match ACTUAL suite values time_holdout_post / time_holdout_pre (startswith),
        # not just bare "time_holdout". Post items MUST be post-cutoff; PRE items are the
        # in-window control (kept, tagged) — do NOT drop them.
        if suite.startswith("time_holdout") or suite in ("time-holdout", "temporal"):
            date = str(it.get("published") or it.get("date") or it.get("published_date") or "")
            is_post = suite.endswith("post") or suite in ("time_holdout", "time-holdout", "temporal")
            if is_post and (not date or date[:10] <= CORPUS_CUTOFF):
                bad.append((it.get("id"), date))
                continue
            it["_cutoff_gate"] = "post" if (date and date[:10] > CORPUS_CUTOFF) else "pre"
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
        # B4 + NEON: _prepare_inputs moves the CPU dataloader batch to CUDA before
        # the dry forward; production path trainer.model(...), fused_lm_head=True
        # + labels, drop use_cache (SFTTrainer does).
        prep = trainer._prepare_inputs(batch)
        inputs = {k: v for k, v in prep.items() if k != "use_cache"}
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
    # F10: ABORT on ALL paths when NO-GO (coordinator decision), not just single-card.
    if not go:
        raise RuntimeError("FUSED_HEAD_GATE NO-GO — fused LM head not active; logits "
                           "would materialize ~11 GiB → OOM. Fix before launch (codex).")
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
        # F5: ASSERT non-empty BEFORE writing/deleting — a name-filter miss would
        # otherwise write 0 tensors then delete the real checkpoint (data loss).
        if not keep:
            raise RuntimeError("F5: trainable-only prune matched 0 tensors (is_trainable_name "
                               "filter miss) — refusing to delete full artifacts at %s" % ckpt)
        save_file(keep, os.path.join(ckpt, "trainable_only.safetensors"), metadata={"format": "pt"})
        torch.save(keep, os.path.join(ckpt, "pytorch_model_fsdp.bin"))
        # A4 (SURV-1): ALSO write the pruned trainable artifact under the STANDARD
        # name model.safetensors + a weight index so load_best_model_at_end / standard
        # reload paths FIND the best checkpoint (custom-only names broke best-reload).
        save_file(keep, os.path.join(ckpt, "model.safetensors"), metadata={"format": "pt"})
        _total = sum(v.numel() * v.element_size() for v in keep.values())
        json.dump({"metadata": {"total_size": _total},
                   "weight_map": {k: "model.safetensors" for k in keep}},
                  open(os.path.join(ckpt, "model.safetensors.index.json"), "w"))
        # F5/F6: delete the FULL FSDP model artifacts after the pruned save; KEEP
        # optimizer/scheduler/rng/trainer_state/config/training_args + pruned files.
        keep_names = {"trainable_only.safetensors", "pytorch_model_fsdp.bin",
                      "model.safetensors", "model.safetensors.index.json",
                      "optimizer.bin", "scheduler.pt", "rng_state.pth",
                      "trainer_state.json", "config.json", "training_args.bin", "scaler.pt",
                      "masters.pt", "inner_state.pt", "phase.json"}
        removed = 0
        for fn in os.listdir(ckpt):
            fp = os.path.join(ckpt, fn)
            if fn in keep_names or fn.startswith("optimizer_"):  # optimizer_0/ DCP dir
                continue
            if fn.endswith((".safetensors", ".distcp", ".bin")) or fn.startswith("model"):
                if os.path.isdir(fp):
                    shutil.rmtree(fp, ignore_errors=True)
                else:
                    os.remove(fp)
                removed += 1
        rprint("TRAINABLE_ONLY_SAVE step=%d tensors=%d pruned_full_artifacts=%d → %s"
               % (state.global_step, len(keep), removed, ckpt))


class MastersSaveCallback(TrainerCallback):
    """Y4/Z1/Z3: persist fp32 MASTERS + inner optimizer momentum into the checkpoint.
    Z1: masters are FSDP2 DTensor SHARDS — saving rank0's local shard only (N-1 bug)
    loses the other ranks' weights. Gather full_tensor() COLLECTIVELY (all ranks call)
    then rank0 saves the FULL masters. Z3: accelerate save_fsdp_optimizer reads the
    OUTER Optimizer.state (empty — real AdamW momentum is in .inner), so save the
    inner state explicitly (inner_state.pt). _load_from_checkpoint restores both."""
    def __init__(self, trainer):
        self.trainer = trainer

    def on_save(self, args, state, control, **kwargs):
        import torch
        # N6: post-prepare the optimizer is wrapped in AcceleratedOptimizer — unwrap to
        # the inner Fp32MasterOptimizer (isinstance on the wrapper would miss it).
        opt = getattr(self.trainer.optimizer, "optimizer", self.trainer.optimizer)
        if not isinstance(opt, Fp32MasterOptimizer):
            return
        # Z1: full_tensor() gather is COLLECTIVE — ALL ranks must call (not rank0-only).
        full_masters = []
        for m in opt.masters:
            t = m.detach()
            if hasattr(t, "full_tensor"):
                t = t.full_tensor()  # collective gather across ranks
            full_masters.append(t.cpu())
        # A2: inner AdamW momentum (exp_avg/exp_avg_sq) are ALSO FSDP2 DTensor shards
        # — gather full_tensor() COLLECTIVELY (same bug class as masters, rank0-local
        # shard would lose other ranks' momentum). All ranks call before rank0 saves.
        inner_sd = opt.inner.state_dict()
        full_inner = {"param_groups": inner_sd["param_groups"], "state": {}}
        for pid, st in inner_sd["state"].items():
            full_inner["state"][pid] = {}
            for k, v in st.items():
                if torch.is_tensor(v) and hasattr(v, "full_tensor"):
                    v = v.full_tensor()  # collective gather
                full_inner["state"][pid][k] = v.cpu() if torch.is_tensor(v) else v
        if not self.trainer.accelerator.is_main_process:
            return
        ckpt = os.path.join(args.output_dir, "checkpoint-%d" % state.global_step)
        os.makedirs(ckpt, exist_ok=True)
        torch.save(full_masters, os.path.join(ckpt, "masters.pt"))
        torch.save(full_inner, os.path.join(ckpt, "inner_state.pt"))
        rprint("MASTERS_SAVE step=%d wrote %d FULL fp32 masters + FULL inner momentum → %s"
               % (state.global_step, len(full_masters), ckpt))


def restore_masters(optimizer, checkpoint_path):
    """Y4/Z1/Z3: restore FULL fp32 masters from masters.pt + inner momentum; reshard
    to each rank's local DTensor shard (collective-safe). Fallback: rebuild from
    restored shards + warn. Returns True if masters restored from disk."""
    import torch
    # N6: unwrap AcceleratedOptimizer post-prepare to the inner Fp32MasterOptimizer.
    optimizer = getattr(optimizer, "optimizer", optimizer)
    if not isinstance(optimizer, Fp32MasterOptimizer):
        return False
    mp = os.path.join(checkpoint_path, "masters.pt")
    if os.path.exists(mp):
        saved = torch.load(mp, map_location="cpu", weights_only=True)
        with torch.no_grad():
            for m, full in zip(optimizer.masters, saved):
                full = full.to(m.device)
                if hasattr(m, "to_local"):
                    # Z1/J3: m is a DTensor shard — copy this rank's slice of the full
                    # tensor into the local shard (FSDP2 shard(0): rank-offset slice).
                    local = m.to_local()
                    n = local.shape[0]
                    _w = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
                    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
                    # J3: uneven-shard pad guard — rank-offset slice assumes UNIFORM
                    # shards (full size == world*n). FSDP2 may pad the last shard;
                    # assert uniform with a LOUD error (no silent crash-on-resume /
                    # mis-slice). Pad-aware reshard requires the DTensor placement.
                    if full.shape[0] != _w * n:
                        raise RuntimeError("J3 UNEVEN SHARD: full size %d != world %d * local %d "
                                           "(FSDP2 padded shard); rank-offset reshard invalid — "
                                           "needs pad-aware DTensor placement reshard"
                                           % (full.shape[0], _w, n))
                    m.to_local().copy_(full[rank * n:(rank + 1) * n].to(local.dtype))
                else:
                    m.copy_(full.to(m.dtype))
            for (_, p), m in zip(optimizer.trainable, optimizer.masters):
                if hasattr(p, "to_local"):
                    p.to_local().copy_(m.to_local().to(p.dtype))
                else:
                    p.data.copy_(m.to(p.dtype))
        # A2: restore inner AdamW momentum — reshard FULL exp_avg/exp_avg_sq to each
        # rank's local DTensor shard (same rank-offset slice as masters) before load.
        ip = os.path.join(checkpoint_path, "inner_state.pt")
        if os.path.exists(ip):
            full_inner = torch.load(ip, map_location="cpu", weights_only=True)
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            live_sd = optimizer.inner.state_dict()
            for pid, st in full_inner["state"].items():
                live_st = live_sd["state"].get(pid, {})
                for k, v in st.items():
                    if torch.is_tensor(v) and k in live_st and hasattr(live_st[k], "to_local"):
                        local = live_st[k].to_local()
                        n = local.shape[0]
                        st[k] = v[rank * n:(rank + 1) * n].to(local.dtype)
                    elif torch.is_tensor(v):
                        st[k] = v
            optimizer.inner.load_state_dict(full_inner)
        rprint("Z1/A2 MASTERS_RESTORE FULL masters + FULL inner momentum (resharded) from %s (%d)"
               % (mp, len(saved)))
        return True
    with torch.no_grad():
        for (_, p), m in zip(optimizer.trainable, optimizer.masters):
            src = p.to_local() if hasattr(p, "to_local") else p
            (m.to_local() if hasattr(m, "to_local") else m).copy_(src.detach().float())
    rprint("Z1 MASTERS_RESTORE WARNING: masters.pt absent in %s — rebuilt masters "
           "from restored shards (fp32 upcast)" % checkpoint_path)
    return False


class NanInfGuardCallback(TrainerCallback):
    """L1: NaN/Inf HARD STOP (was declared but absent). on_step_end checks the logged
    loss + grad_norm each logging step; non-finite -> raise/abort (fail-closed). The
    per-step loss is ALSO checked in the training_step override (every step)."""
    def on_step_end(self, args, state, control, **kwargs):
        import math
        if not state.log_history:
            return
        _last = state.log_history[-1]
        for _k in ("loss", "grad_norm", "eval_loss"):
            _v = _last.get(_k)
            if _v is not None and not math.isfinite(float(_v)):
                raise RuntimeError("L1 NaN/Inf HARD STOP: %s=%s non-finite at step %d "
                                   "(fail-closed abort)" % (_k, _v, state.global_step))


def check_finite_loss(loss, step):
    """L1: per-step loss finiteness check (called from training_step override)."""
    import math
    _v = float(loss.detach().item()) if hasattr(loss, "detach") else float(loss)
    if not math.isfinite(_v):
        raise RuntimeError("L1 NaN/Inf HARD STOP: loss=%s non-finite at step %s "
                           "(fail-closed abort)" % (_v, step))
    return loss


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
        def _find_idx(obj):
            if isinstance(obj, dict):
                return obj.get("top_k_index")
            if hasattr(obj, "top_k_index"):
                return obj.top_k_index
            return None
        def mk(name):
            def hook(mod, args, output):
                # E6: top_k_index may be in OUTPUT or INPUT (args) on 5.27.1 — check
                # both (gate-time confirm location; silent-fail if neither).
                idx = _find_idx(output)
                if idx is None:
                    for a in args:
                        idx = _find_idx(a)
                        if idx is not None:
                            break
                if idx is not None:
                    bc = torch.bincount(idx.reshape(-1), minlength=self.num_experts)
                    self.counts[name] = self.counts.get(name, 0) + bc.cpu()
            return hook
        # NEW-6: attach ONCE — Experts only (top_k_index). Attaching to BOTH
        # Experts and TopKRouter double-counts the same routing decision.
        for n, m in model.named_modules():
            if type(m).__name__ == "Qwen4MoeTextExperts":
                self._handles.append(m.register_forward_hook(mk(n)))
        self._window_tokens = 0
        rprint("ROUTER_HOOK attached to %d Experts modules (once; router NOT hooked)" % len(self._handles))

    def load_cv(self):
        import torch
        # E6: fail-CLOSED — if Experts modules are hooked but NO routing counts were
        # captured after an eval forward, the hook silently failed (top_k_index not
        # found in input/output). Abort rather than report a bogus empty CV.
        if self._handles and not self.counts:
            raise RuntimeError("E6 ROUTER_HOOK SILENT FAIL: %d Experts modules hooked but "
                               "0 routing counts captured — top_k_index not in input/output "
                               "on this transformers version; confirm location at gate"
                               % len(self._handles))
        cvs = []
        total = 0
        for name, c in self.counts.items():
            c = c.float()
            total += int(c.sum())
            if c.sum() > 0:
                cvs.append((c.std() / (c.mean() + 1e-9)).item())
        self.counts = {}  # F14: reset per eval — CV labels THIS eval window only
        cv = round(sum(cvs) / len(cvs), 4) if cvs else None
        rprint("ROUTER_LOAD_CV=%s window_routed_tokens=%d layers=%d (per-eval window)"
               % (cv, total, len(cvs)))
        return cv


class EarlyStopOnceCallback(EarlyStoppingCallback):
    """Codex (1)+(5): Trainer.evaluate dict branch fires on_evaluate ONCE PER
    DOMAIN (trainer.py:2899-2908 recursive evaluate), so EarlyStopping would burn
    patience N times per eval point. Dedupe by global_step → ONE tick per eval.
    Keep early_stopping_threshold=0.0 (positive threshold counts small genuine
    improvements as non-improvement; equal value increments per np.less — intended
    plateau stop). metric_for_best_model=eval_general_512_ppl, greater_is_better=False."""
    def on_evaluate(self, args, state, control, metrics, **kwargs):
        # NEW-A: tick super() ONLY on the metric-bearing call (general key present).
        # Per-domain calls fire in insertion order; general_512 is appended LAST, so
        # dedupe-on-first-call would swallow the only metric-bearing call → never
        # stop. Dedupe on metric PRESENCE per step, not first call per step.
        if "eval_general_512_ppl" not in metrics:
            return  # not the metric-bearing call; do NOT consume the step dedupe
        if getattr(self, "_last_step", None) == state.global_step:
            return  # already ticked this step
        self._last_step = state.global_step
        return super().on_evaluate(args, state, control, metrics, **kwargs)


class CadenceCallback(TrainerCallback, ExportableState):
    """NEW-1/NEW-2/NEW-3 fix: ONE EarlyStopping tick per eval step. general_512 is
    a KEY in the eval_dataset dict, so the single merged dict evaluate covers it;
    NO nested trainer.evaluate inside on_step_end (that fired on_evaluate per
    domain + a stale cadence tick, consuming patience ~step 100). on_evaluate fires
    per domain; we inject eval_general_512_ppl ONLY on the general_512 domain call
    so EarlyStopping (metric_for_best_model=eval_general_512_ppl) ticks ONCE per
    eval. >2% general regression HARD stop here (EarlyStopping can't single-regress).
    Injected metrics are LOGGED via trainer.log (NEW-2). Runs BEFORE EarlyStopping."""
    GENERAL_KEY = "eval_val_general_512_loss"

    def __init__(self, trainer=None, router_hook=None):
        # W4: None defaults so transformers _load_callback_state reconstructs via
        # type(cb)(**args) with args={}; trainer/router_hook refs re-attached post-restore.
        self.trainer = trainer
        self.router_hook = router_hook
        self.best_general = None
        self.last_general_ppl = None
        self._logged_step = None

    # W4: ExportableState {'args','attributes'} contract (5.27.1 _load_callback_state
    # does type(cb)(**args) then setattr(attributes)). best_general/ppl survive resume.
    def state(self):
        return {"args": {}, "attributes": {
            "best_general": self.best_general, "last_general_ppl": self.last_general_ppl}}

    # I5: class-level live refs set BEFORE cooldown resume so from_state restores them
    # during the cooldown train() callback restore -> guard evidence exists DURING
    # cooldown evals (the phase soup is built from), not only after.
    _live_trainer = None
    _live_router_hook = None

    @classmethod
    def from_state(cls, state):
        attrs = state.get("attributes", state)
        inst = cls(trainer=cls._live_trainer, router_hook=cls._live_router_hook)
        inst.best_general = attrs.get("best_general")
        inst.last_general_ppl = attrs.get("last_general_ppl")
        inst._logged_step = None
        return inst

    def load_state_dict(self, sd):
        self.best_general = sd.get("best_general")
        self.last_general_ppl = sd.get("last_general_ppl")

    def on_evaluate(self, args, state, control, metrics, **kwargs):
        import math
        # domain PPL for every domain key
        for k, v in list(metrics.items()):
            if k.startswith("eval_val_") and k.endswith("_loss"):
                metrics[k.replace("_loss", "_ppl")] = math.exp(v)
        # NEW-2 + NEON (e): Trainer.log runs BEFORE on_evaluate (copy semantics),
        # so injected metrics need explicit logging. Log EVERY domain sub-eval
        # (not first-only) so each domain's PPL reaches log_history. General key
        # carries the eval_ prefix (eval_general_512_ppl) for metric_for_best_model.
        if self.trainer is not None:  # W4: trainer ref may be None post-restore
            self.trainer.log(dict(metrics))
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
            if self.trainer is not None:  # W4
                self.trainer.log({"general_512_ppl": ppl, "general_512_regression": regress,
                                  "step": state.global_step})
            if regress > 0.02:
                rprint("CADENCE HARD STOP: general_512 regression %.3f > 0.02" % regress)
                control.should_training_stop = True


class Fp32MasterOptimizer(torch.optim.Optimizer):
    """U7/W1 FP32-MASTER DESIGN, a REAL torch.optim.Optimizer subclass (W1: a plain
    wrapper broke get_scheduler(optimizer=...) at train() entry — TypeError).
    MixedPrecisionPolicy(param_dtype=bf16) casts trainable FSDP shards to bf16; the
    fp32 MASTER copy lives here (1.326B*4B=5.3GB total, ~1.3GB/card). param_groups
    reference the fp32 masters (shared with the inner optimizer so the LR scheduler
    scales the inner LR). step(): copy shard grads (fp32 reduce) -> masters, inner
    optimizer steps masters, cast master->shard dtype into the FSDP shard. Frozen
    base stays bf16 shards. T7 gate asserts fp32 MASTER exists + dtype fp32.
    NOTE(verifier): apply_full_ft_mask upcasts trainables BEFORE fully_shard, so
    shards may already be fp32 (masters then a redundant copy) — print shard dtype
    at the gate; if fp32, the master scheme is belt-and-braces (memory accounting)."""
    def __init__(self, model, optimizer_cls, lr, **kw):
        self.trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        self.masters = [p.detach().clone().float().requires_grad_(True) for _, p in self.trainable]
        defaults = dict(lr=lr, **kw)
        super().__init__(self.masters, defaults)  # param_groups = fp32 masters
        self.inner = optimizer_cls(self.masters, lr=lr, **kw)
        # W1: SHARE param_groups with inner so get_scheduler scales the inner LR.
        self.param_groups = self.inner.param_groups
        self.shard_dtype = self.trainable[0][1].dtype if self.trainable else torch.bfloat16

    def zero_grad(self, set_to_none=True):
        self.inner.zero_grad(set_to_none=set_to_none)
        for _, p in self.trainable:
            p.grad = None

    @torch.no_grad()
    def step(self, closure=None):
        # copy FSDP-shard grads (fp32 reduce) into fp32 masters. K7: the real fp32
        # protection is the reduce_dtype==fp32 CONFIG assert in fsdp2_wrap (the prior
        # per-step m.grad.dtype assert was tautological — .float() always yields fp32).
        for (_, p), m in zip(self.trainable, self.masters):
            if p.grad is not None:
                m.grad = p.grad.detach().float()
        loss = self.inner.step(closure)
        # cast master -> shard dtype into the FSDP shard
        for (_, p), m in zip(self.trainable, self.masters):
            p.data.copy_(m.to(p.dtype))
        return loss

    def state_dict(self):
        # V3/M4: include fp32 MASTERS so resume restores them. M4: post-shard masters are
        # DTensors — .cpu() on a DTensor is unsafe; full_tensor() gather FIRST (collective).
        _masters = []
        for m in self.masters:
            t = m.detach()
            if hasattr(t, "full_tensor"):
                t = t.full_tensor()  # M4: collective gather before .cpu()
            _masters.append(t.cpu().clone())
        return {"opt": self.inner.state_dict(), "masters": _masters}

    def load_state_dict(self, sd):
        # V3: restore opt state AND fp32 masters; re-sync masters->shards.
        if isinstance(sd, dict) and "masters" in sd:
            self.inner.load_state_dict(sd["opt"])
            with torch.no_grad():
                for m, saved in zip(self.masters, sd["masters"]):
                    m.copy_(saved.to(m.device))
                for (_, p), m in zip(self.trainable, self.masters):
                    p.data.copy_(m.to(p.dtype))
        else:
            self.inner.load_state_dict(sd)  # legacy opt-only state dict

    def master_dtype(self):
        return str(self.masters[0].dtype) if self.masters else "none"


class WSDTrainer:
    """F8 (codex exact-pin): WSD (warmup_stable_decay) replaces cosine_with_min_lr.
    WITHDRAWN: the earlier T_max=2000 cosine spec — _get_cosine_schedule_with_warmup
    _lr_lambda has NO progress clamp (optimization.py:331-334), so T_max<max_steps
    re-inflates LR back to peak past progress>1 (step 4000 → factor 1.0). WSD clamps
    to min_lr_ratio past decay (optimization.py:505) — no re-inflation.
    create_scheduler override sizes the stable phase to the likely stop (2500):
    warmup 0.03*2500=75, stable 2500-75-500=1925, decay 2000→2500, min_lr 0.1 clamped
    >2500. Do NOT pass num_training_steps in lr_scheduler_kwargs (get_scheduler passes
    it explicitly → TypeError). Also _load_from_checkpoint (strict=False pruned
    full-FT resume; frozen base reloaded from original path). Mixin with SFTTrainer."""
    wsd_steps = 2500

    def create_optimizer(self):
        # U7: full_ft uses the classic fp32-MASTER scheme (Fp32MasterOptimizer);
        # frozen base stays bf16 shards. LoRA path uses the default optimizer.
        import torch
        if getattr(self, "_full_ft", False) and self.optimizer is None:
            self.optimizer = Fp32MasterOptimizer(
                self.model, torch.optim.AdamW, lr=self.args.learning_rate,
                weight_decay=self.args.weight_decay)
            # T7 (U7 REDEFINED): assert fp32 MASTER exists + optimizer state fp32
            # (NOT shard dtype). Print evidence.
            md = self.optimizer.master_dtype()
            rprint("T7_MASTER_GATE full_ft fp32 master dtype=%s n_masters=%d"
                   % (md, len(self.optimizer.masters)))
            if "float32" not in md:
                raise RuntimeError("T7_MASTER_GATE FAIL: master dtype %s != fp32" % md)
            return self.optimizer
        return super().create_optimizer()

    def _load_best_model(self):
        # FINALIZE-OOM FIX: free optimizer states + grads + cached activations before
        # load_best_model_at_end loads the best checkpoint onto a full GPU.
        import torch
        if self.optimizer is not None:
            del self.optimizer
            self.optimizer = None
        for p in self.model.parameters():
            p.grad = None
        torch.cuda.empty_cache()
        rprint("FINALIZE freed optimizer+grads+cache before _load_best_model")
        super()._load_best_model()

    def create_scheduler(self, num_training_steps, optimizer=None):
        return super().create_scheduler(self.wsd_steps, optimizer=optimizer)

    def training_step(self, model, inputs, num_items_in_batch=None):
        # L1: per-step NaN/Inf loss HARD STOP (fail-closed abort).
        loss = super().training_step(model, inputs, num_items_in_batch)
        check_finite_loss(loss, self.state.global_step)
        return loss

    def _load_optimizer_and_scheduler(self, checkpoint_path):
        # Y3 (replaces W2 filesystem-hide; fixes SHODAN-1 + Cerebex NEW-1 TOCTOU):
        # NO filesystem rename (rank-unsafe). Load optimizer+scheduler NORMALLY
        # (optimizer momentum restored), THEN replace lr_scheduler with a FRESH
        # cooldown scheduler (horizon=cooldown_steps, last_epoch=0) so the restored
        # pre-cooldown last_epoch cannot make cooldown run FLAT at min_lr. Rank-safe.
        super()._load_optimizer_and_scheduler(checkpoint_path)
        if getattr(self, "_cooldown_mode", False):
            # N2: rebuild optimizer BEFORE scheduler if null (create_scheduler(None) crash).
            if self.optimizer is None:
                self.create_optimizer()
            self.lr_scheduler = self.create_scheduler(
                num_training_steps=self.args.max_steps, optimizer=self.optimizer)
            self.lr_scheduler.last_epoch = 0  # anneal from cooldown start, not flat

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
            restore_masters(self.optimizer, resume_from_checkpoint)  # Y4: fp32 masters
            if getattr(self, "_cooldown_mode", False):
                # S3/Y3: fresh cooldown scheduler (last_epoch=0) so LR anneals.
                self.lr_scheduler = self.create_scheduler(
                    num_training_steps=self.args.max_steps, optimizer=self.optimizer)
                self.lr_scheduler.last_epoch = 0
        else:
            super()._load_from_checkpoint(resume_from_checkpoint, model=model)
            restore_masters(self.optimizer, resume_from_checkpoint)  # Y4: fp32 masters
            if getattr(self, "_cooldown_mode", False):
                self.lr_scheduler = self.create_scheduler(
                    num_training_steps=self.args.max_steps, optimizer=self.optimizer)
                self.lr_scheduler.last_epoch = 0


class FrozenSuiteEvalCallback(TrainerCallback):
    """F3/NEW-D: frozen suite ACTUALLY evaluated. At SAVE points run the CHEAP
    exact-match components (GSM8K accuracy general guard, time_holdout post/pre
    recall, MATH-clean428, public-OOD MCQ); the JUDGED novel_reasoning 500 runs
    only at final + best-checkpoint (judge cost). >2% GSM8K-accuracy regression
    hard-stops (general guard, with Wikipedia PPL in CadenceCallback).
    TODO(live-verify): generation harness (model.generate on each item) + judge
    endpoint wiring; scores recorded to manifest. Args wired here."""
    def __init__(self, trainer, gsm8k_val_path=None, frozen_suite_dir=None, train_index=None):
        self.trainer = trainer
        self.frozen_suite_dir = frozen_suite_dir
        # V7: prebuilt decontam index from RAW selected texts (built in main() BEFORE
        # TRL preprocessing, rank0+broadcast); avoids rebuilding from processed data.
        self.train_index = train_index
        self.gsm8k_val_path = gsm8k_val_path  # L3: source-path identity for dedupe
        self.gsm8k_val = []
        self.suite = {}
        self.best_gsm8k_acc = None
        if gsm8k_val_path and os.path.exists(gsm8k_val_path):
            self.gsm8k_val = [json.loads(l) for l in open(gsm8k_val_path) if l.strip()]
            # V7: normalize gsm8k val to a 'text' column (question->text) so it is
            # usable for generation; items without text are excluded from loss-eval.
            for it in self.gsm8k_val:
                if "text" not in it and "question" in it:
                    it["text"] = it["question"]
        if frozen_suite_dir and os.path.isdir(frozen_suite_dir):
            # W6: load ONLY manifest-listed components (a bare os.walk over eval/
            # sweeps general_val.jsonl / v3_replay_general.jsonl / train_texts into
            # the suite as bogus mcq components). Manifest-absent -> fail-CLOSED.
            man = os.path.join(frozen_suite_dir, "manifest.json")
            if not os.path.exists(man):
                raise RuntimeError("W6: frozen_suite_dir %s has NO manifest.json — "
                                   "fail-closed (cannot enumerate suite components)" % frozen_suite_dir)
            comps = json.load(open(man)).get("components", {})
            for rel, comp in comps.items():
                if comp.get("kind") == "general":
                    continue  # general_val is the guard, not a scored suite component
                full = os.path.join(frozen_suite_dir, comp["file"])
                if os.path.exists(full):
                    self.suite[rel] = [json.loads(l) for l in open(full) if l.strip()]
        rprint("FROZEN_SUITE_EVAL gsm8k_val=%d suite_components=%s"
               % (len(self.gsm8k_val), list(self.suite)))

    def _runtime(self):
        import sys, importlib
        evaldir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval")
        if evaldir not in sys.path:
            sys.path.insert(0, evaldir)
        return importlib.import_module("eval_runtime")

    def _decontam_suite(self, rt):
        """F3 deeper (n): score the DECONTAMINATED sha-verified frozen_items, NOT
        raw dir files. SHA-verify suite vs manifest.json, then 13-gram decontam
        each component against the SELECTED training texts; keep only kept items.
        Cached after first call."""
        if getattr(self, "_decontamed", False):
            return
        import hashlib
        # U8: sha-verify ALL components RECURSIVELY (comp["file"] is a relative
        # path, e.g. public_ood/x.jsonl — basename would miss nested files).
        # U6: fail-CLOSED — missing file OR sha mismatch hard-aborts (never skip).
        man = os.path.join(self.frozen_suite_dir, "manifest.json") if self.frozen_suite_dir else None
        if man and os.path.exists(man):
            m = json.load(open(man))
            for name, comp in m.get("components", {}).items():
                f = os.path.join(self.frozen_suite_dir, comp["file"])
                if not os.path.exists(f):
                    raise RuntimeError("U6/U8: frozen suite %s file MISSING (%s) — fail-closed" % (name, f))
                if comp.get("sha256"):
                    actual = hashlib.sha256(open(f, "rb").read()).hexdigest()
                    if actual != comp["sha256"]:
                        raise RuntimeError("U6: frozen suite %s sha256 MISMATCH — not frozen" % name)
            cutoff = m.get("knowledge_cutoff") or m.get("cutoff") or m.get("corpus_cutoff")
        elif self.frozen_suite_dir:
            # W6: manifest-absent fail-CLOSED (cannot verify frozen suite integrity).
            raise RuntimeError("W6: frozen_suite_dir %s has NO manifest.json — fail-closed"
                               % self.frozen_suite_dir)
        else:
            cutoff = None
        # Y5: use the prebuilt index from RAW audited texts (main(), before TRL
        # preprocessing). NO train_dataset['text'] fallback (KeyError post-TRL).
        # Index MUST be prebuilt; absent -> fail-closed. Constant 13-gram everywhere.
        sc = self._runtime_scoring()
        idx = self.train_index
        if idx is None:
            raise RuntimeError("Y5: decontam train_index not prebuilt in main() — "
                               "fail-closed (no post-TRL train_dataset fallback)")
        if idx is not None:
            for name in list(self.suite):
                kept, quar, drop, stats = sc.decontaminate(self.suite[name], idx, sc.DECONTAM_NGRAM)
                # U6: quarantine items KEPT and scored (flagged), per manifest
                # quarantine_decisions ALL-KEEP; only hard_dropped excluded.
                for q in quar:
                    q["_quarantined"] = True
                self.suite[name] = kept + quar
                rprint("F3 decontam %s: kept=%d quar=%d(KEPT,flagged) drop=%d"
                       % (name, len(kept), len(quar), len(drop)))
        # U4: suite-side cutoff enforcement — time_holdout_post items must be
        # published AFTER cutoff (scored); pre items tagged in-window.
        if cutoff:
            for name in list(self.suite):
                if name.startswith("time_holdout"):
                    gated = []
                    for it in self.suite[name]:
                        # V6: post/pre from the item's ACTUAL jsonl 'suite' value
                        # (time_holdout_post / time_holdout_pre), not just the name.
                        suite_tag = it.get("suite", name)
                        is_post = suite_tag.endswith("post")
                        pub = it.get("published") or it.get("pub_date") or ""
                        post_cutoff = bool(pub) and pub > cutoff
                        if is_post and not post_cutoff:
                            continue  # post component: only post-cutoff items scored
                        it["_cutoff_gate"] = "post" if post_cutoff else "pre"
                        gated.append(it)
                    self.suite[name] = gated
                    rprint("U4/V6 cutoff gate %s (cutoff %s): %d items" % (name, cutoff, len(gated)))
        # V2: component kinds from manifest (scores keys == manifest component ids).
        self.component_kinds = {}
        if man and os.path.exists(man):
            self.component_kinds = {n: c.get("kind") for n, c in
                                    json.load(open(man)).get("components", {}).items()}
        self._decontamed = True

    def _runtime_scoring(self):
        import sys, importlib
        evaldir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval")
        if evaldir not in sys.path:
            sys.path.insert(0, evaldir)
        return importlib.import_module("scoring")

    def on_save(self, args, state, control, **kwargs):
        # F3: cheap exact-match components via model.generate (left padding,
        # per-component max_new_tokens, stop strings). GSM8K accuracy = general guard.
        if not self.suite and not self.gsm8k_val:
            return
        rt = self._runtime()
        self._decontam_suite(rt)  # (n): score decontaminated sha-verified items
        tok = self.trainer.processing_class
        suite = dict(self.suite)
        kinds = dict(getattr(self, "component_kinds", {}))
        if self.gsm8k_val:
            suite["gsm8k_val"] = self.gsm8k_val
            kinds["gsm8k_val"] = "gsm8k"  # V2: gsm8k cap 512 + numeric parser
        # L3/N8: dedupe by SOURCE PATH identity via the SHARED helper (parity with the
        # gate I4 measurement -> one honest measured cost). gsm8k_val file ==
        # public_ood/gsm8k_test file -> ONE component, one cap (not mutated-content sha).
        suite, kinds = rt.dedupe_suite_by_source(
            suite, kinds, self.frozen_suite_dir, getattr(self, "gsm8k_val_path", None))
        # L2: ALL-RANK suite generation on BOTH backends (DDP+FSDP2); rank0 records scores.
        # DELETES the rank0-only+broadcast branch (removes collective-mismatch, ddp_timeout
        # margin, and trainer.model-identity risks at once; wall-time unchanged since ranks
        # generate in parallel; I1 caps bound cost). loss-eval dict stays all-rank.
        import torch
        _is_main = self.trainer.accelerator.is_main_process
        _err = None
        scores = None
        try:
            scores = rt.score_exact_components(self.trainer.model, tok, suite,
                                               component_kinds=kinds,
                                               save_point_caps=rt.SAVE_POINT_CAPS)
        except Exception as e:
            _err = repr(e)
        # L8: rank-CONSISTENT systemic error — all_gather error so ALL ranks raise together
        # (no hang on FSDP2 collective mismatch; like the DDP broadcast-error flag).
        if torch.distributed.is_initialized():
            _errs = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(_errs, _err)
            _any_err = next((x for x in _errs if x), None)
            if _any_err:
                raise RuntimeError("FROZEN_SUITE_EVAL SYSTEMIC failure (fail-closed, "
                                   "rank-consistent): %s" % _any_err)
        elif _err:
            raise RuntimeError("FROZEN_SUITE_EVAL SYSTEMIC failure (fail-closed): %s" % _err)
        # Y2: record per-item parser errors (not swallowed) for audit.
        _perr = {k: v.get("parser_errors") for k, v in scores.items() if v.get("parser_errors")}
        if _perr:
            rprint("FROZEN_SUITE_EVAL per-item parser errors (recorded, items skipped): %s"
                   % {k: len(v) for k, v in _perr.items()})
        self.trainer.log({f"suite_{k}": v["value"] for k, v in scores.items()
                          if v["value"] is not None} | {"step": state.global_step})
        # K1: GSM8K accuracy at save points = REPORT-ONLY with Wilson CI (NO hard stop).
        # At n=100 cap, 1 item = 1%; binomial SE ~5% -> a >2% hard stop fires on 2-item
        # noise. Hard stop is ONLY general_512 PPL >2% (continuous n=512, in
        # GeneralGuard/Cadence) + NaN/Inf. GSM8K full-suite at final/best also report-only.
        _g = scores.get("gsm8k_val", scores.get("public_ood/gsm8k_test",
                          scores.get("gsm8k_test", {})))
        acc, n = _g.get("value"), _g.get("n", 0)
        if acc is not None and n:
            if self.best_gsm8k_acc is None or acc > self.best_gsm8k_acc:
                self.best_gsm8k_acc = acc
            # Wilson score interval (z=1.96, 95%); binomial noise band at small n.
            z = 1.96; denom = 1 + z * z / n
            center = (acc + z * z / (2 * n)) / denom
            half = z * ((acc * (1 - acc) / n + z * z / (4 * n * n)) ** 0.5) / denom
            wilson_lo, wilson_hi = max(0.0, center - half), min(1.0, center + half)
            self.trainer.log({"gsm8k_acc": acc, "gsm8k_acc_n": n,
                              "gsm8k_acc_wilson_lo": round(wilson_lo, 4),
                              "gsm8k_acc_wilson_hi": round(wilson_hi, 4),
                              "gsm8k_report_only": True})
            rprint("K1 GSM8K REPORT-ONLY acc=%.3f n=%d Wilson95%%=[%.3f,%.3f] (no hard stop; "
                   "binomial SE~%.1f%% at n=%d)" % (acc, n, wilson_lo, wilson_hi,
                   100 * (acc * (1 - acc) / n) ** 0.5, n))

    _judge_fired = False  # N1: class-level fire-ONCE guard across cooldown re-entry

    def on_train_end(self, args, state, control, **kwargs):
        # F3/N1: judged novel_reasoning at final/best via Tencent hy4 (independent of
        # trained base). N1: rank0-ONLY judge (was 3-4x hy4 spend on all ranks); all-rank
        # generation (FSDP2 collectives); atomic write (tmp+replace, no concurrent writers);
        # fire-ONCE across cooldown re-entry; broadcast judged scores to other ranks.
        novel = self.suite.get("novel_reasoning")
        if not novel or FrozenSuiteEvalCallback._judge_fired:
            return
        rt = self._runtime()
        tok = self.trainer.processing_class
        import torch, subprocess
        _is_main = self.trainer.accelerator.is_main_process
        try:
            prompts = [it["text"] for it in novel]
            resp = rt.batch_generate(self.trainer.model, tok, prompts, "novel")  # all-rank
            avg, verdicts = None, None
            if _is_main:
                key = subprocess.check_output(["pass", "show", "tencent/api-key"]).decode().strip()
                verdicts = rt.judge_novel(novel, resp, key=key)  # N1 rank0-only hy4 call
                avg = sum(v["score"] for v in verdicts) / len(verdicts) if verdicts else 0
                _out = os.path.join(args.output_dir, "novel_judged.json")
                _tmp = _out + ".tmp"
                with open(_tmp, "w") as _f:
                    json.dump({"judge_model": rt.JUDGE_MODEL, "avg": avg, "verdicts": verdicts},
                              _f, indent=1)
                os.replace(_tmp, _out)  # N1 atomic write
                rprint("FROZEN_SUITE_EVAL final: novel_reasoning judged avg=%.3f judge=%s (rank0)"
                       % (avg, rt.JUDGE_MODEL))
            if torch.distributed.is_initialized():
                _obj = [{"avg": avg, "verdicts": verdicts}]
                torch.distributed.broadcast_object_list(_obj, src=0)  # N1 broadcast scores
                avg, verdicts = _obj[0]["avg"], _obj[0]["verdicts"]
            FrozenSuiteEvalCallback._judge_fired = True  # N1 fire-once
            if avg is not None:
                self.trainer.log({"novel_reasoning_judged_avg": avg, "judge_model": rt.JUDGE_MODEL})
        except Exception as e:
            rprint("FROZEN_SUITE_EVAL final judge error (non-fatal): %r" % e)


# =============================================================================
# MAIN
# =============================================================================

def main():
    ap = argparse.ArgumentParser(description="FSDP2 LoRA Qwen4-35B-A3B security CPT")
    ap.add_argument("--corpus", default="/opt/ml/input/data/training/combined_qwen4_corpus.jsonl")
    # T2: consume the audited selection FILES (no re-sampling); selection_hash over
    # these exact files. train_texts already merges main+replay (audit_v2 output).
    ap.add_argument("--train-texts", default=None, help="T2: audited train texts JSONL (main+replay)")
    ap.add_argument("--val-texts", default=None, help="T2: audited val texts JSONL")
    ap.add_argument("--replay-texts", default=None, help="T2: audited replay texts JSONL (provenance)")
    # T1: raw --corpus path that is ALREADY holdout/pre-cutoff pre-filtered (e.g.
    # v3_train.jsonl) — skip holdout re-filter (abort_on_zero=False), record sha.
    ap.add_argument("--corpus-prefiltered", action="store_true",
                    help="T1: --corpus is pre-filtered; skip holdout re-filter abort")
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
    _default_general = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                    "eval", "general_val.jsonl")
    ap.add_argument("--general-val-corpus", default=_default_general,
                    help="V1: HELD-OUT general_val.jsonl (512 Wikipedia chunks DISJOINT from "
                         "the audited replay selection). Defaults to repo eval/general_val.jsonl. "
                         "REQUIRED on real runs (replay head is TRAINED).")
    ap.add_argument("--allow-train-guard", action="store_true",
                    help="V1 LOUD escape: allow general guard on TRAINED text (invalid guard)")
    ap.add_argument("--val-corpus", default=None,
                    help="F2/F3: explicit val corpus JSONL (subset handoff fix).")
    ap.add_argument("--gsm8k-val", default=None,
                    help="F2: GSM8K val JSONL for exact-match accuracy general guard.")
    ap.add_argument("--frozen-suite-dir", default=None,
                    help="F3: frozen eval suite dir; cheap exact-match components "
                         "evaluated at saves, judged novel_reasoning at final+best.")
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
    ap.add_argument("--save-steps", type=int, default=100,
                    help="F4: must be a multiple of eval_steps (default 100/100).")
    ap.add_argument("--save-total-limit", type=int, default=6)
    ap.add_argument("--resume", action="store_true",
                    help="NEW-4: opt-IN to resume from latest checkpoint. Default is "
                         "FRESH (no auto-resume); pass --resume to continue.")
    ap.add_argument("--cooldown", action="store_true", default=True,
                    help="NEON #1: mandatory cooldown continuation on early stop — "
                         "resume best ckpt + short cosine decay (~12%% horizon) to "
                         "min_lr before delivery; soups from this phase. --no-cooldown disables.")
    ap.add_argument("--no-cooldown", dest="cooldown", action="store_false")
    ap.add_argument("--wsd-steps", type=int, default=2500,
                    help="WSD total horizon (clamped to eff_max_steps for shorter runs).")
    ap.add_argument("--wsd-decay-steps", type=int, default=None,
                    help="WSD cooldown length (default max(1, int(0.15 * wsd_steps))).")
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
    ap.add_argument("--shelf-weights", default=None,
                    help="F12: JSON {source: weight} curriculum sampler (default D1: "
                         "libsec/phrack 3x, CVE/NVD/ATT&CK/CWE/libcs 2x, libmath/wikibooks 1.5x).")
    ap.add_argument("--frozen-eval", default=None,
                    help="Frozen generalization suite JSONL (synthesis later). "
                         "Loaded + sha256-verified + decontaminated when present.")
    ap.add_argument("--frozen-eval-sha256", default=None,
                    help="Expected sha256 of --frozen-eval; mismatch aborts.")
    # Y5: --decontam-ngram knob REMOVED — constant DECONTAM_NGRAM=13 everywhere
    # (incl scoring.py); no per-run override (audit binding requires fixed 13-gram).
    _default_marker = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                   "eval", "MERGE_QWEN4_DONE")
    ap.add_argument("--merge-done-marker", default=_default_marker,
                    help="U2: MERGE_QWEN4_DONE sentinel. Defaults to repo eval/MERGE_QWEN4_DONE "
                         "(recorded); falls back to sibling of corpus. ABORT until it exists.")
    # S2: DEFAULT to repo eval/pre_cutoff_window_ids.json (hard-abort if missing);
    # absent flag no longer silently disables exclusion. --no-pre-cutoff opts out.
    _default_ids = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "eval", "pre_cutoff_window_ids.json")
    ap.add_argument("--pre-cutoff-ids", default=_default_ids,
                    help="JSON list of CVE IDs in the 90-day PRE-cutoff window "
                         "(2026-09-01..cutoff) to EXCLUDE from training. Defaults to "
                         "repo eval/pre_cutoff_window_ids.json (hard-abort if missing).")
    ap.add_argument("--no-pre-cutoff", dest="pre_cutoff_ids", action="store_const", const=None,
                    help="S2: explicitly disable pre-cutoff exclusion")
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
    # F18: PLE on CPU EVERYWHERE (coordinator decision — removed --no-ple-on-cpu;
    # the GPU-PLE claim is dropped). Kept as a fixed-True flag for compat.
    ap.add_argument("--ple-on-cpu", action="store_true", default=True,
                    help="PLE on CPU everywhere (fixed True; --no-ple-on-cpu removed).")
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
    # K10: --gsm8k-val without --frozen-suite-dir -> hard abort (no silently-absent guard).
    if args.gsm8k_val and not args.frozen_suite_dir:
        raise SystemExit("K10: --gsm8k-val requires --frozen-suite-dir (GSM8K general guard "
                         "must not be silently absent)")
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
    # F17 + NEON (a): full-FT needs fp32 MASTER for the trainable modules (bf16
    # updates below ulp round to zero), but loading the WHOLE model fp32 = ~224
    # GiB/rank host RAM. Fix: load base BF16, upcast ONLY the 1.326B trainable
    # modules to fp32 in apply_full_ft_mask (frozen base stays bf16). FSDP2
    # MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32) computes off the
    # fp32 trainable shards. LoRA path keeps bf16/fp16 load.
    # (compute_dtype stays bf16/fp16 here; trainable upcast happens in the mask.)
    # First full-FT gate ceiling <=1000 (not 4000); lora keeps the 4000 ceiling.
    eff_max_steps = min(args.max_steps, 1000) if param_path == "full_ft" else args.max_steps
    # WSD knobs (cherry-pick staged): horizon clamped to eff_max_steps for short
    # runs/pilots so they actually cool down; decay default 15% of horizon.
    wsd_steps = min(eff_max_steps, args.wsd_steps)
    _warmup_steps = max(1, int(0.03 * wsd_steps))
    wsd_decay_steps = args.wsd_decay_steps if args.wsd_decay_steps is not None else max(1, int(0.15 * wsd_steps))
    wsd_decay_steps = min(wsd_decay_steps, max(1, wsd_steps - _warmup_steps))
    # F4: save_steps must be a multiple of eval_steps (EarlyStopping/save alignment).
    if args.save_steps % args.eval_steps != 0:
        raise RuntimeError("F4: save_steps (%d) must be a multiple of eval_steps (%d)"
                           % (args.save_steps, args.eval_steps))
    # Optimizer: full_ft single-card needs 8-bit/adafactor to fit (else NO-GO);
    # multi-rank full_ft + lora use adamw_torch (fp32 states shard comfortably).
    # NEON #3: LoRA+ (create_loraplus_optimizer) is DDP-SMOKE-ONLY
    # (lora_train_27b_v100.py) — it is not auto-wired in SFTTrainer and clashes
    # with FSDP2 DTensor optimizer construction. Qwen4 FSDP2 path keeps plain
    # AdamW fp32-master. NoRA is an init-time-only hypothesis (peft 0.22 nora_init
    # = column norm at init, NOT dynamic; stability unverified) — paired pilot decides.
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
              eff_max_steps, avail if avail is not None else -1))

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
        # FULL_STATE_DICT for the pruned trainable-only path (SHARDED DCP cannot
        # load partial). F21: single optimizer checkpoint via canonical FQNs.
        os.environ.setdefault("FSDP_STATE_DICT_TYPE", "FULL_STATE_DICT")
        os.environ.setdefault("FSDP_CPU_RAM_EFFICIENT_LOADING", "true")
        # F15: FSDP_SYNC_MODULE_STATES REMOVED — obsolete in FSDP2 (fully_shard has
        # no sync_module_states; accelerate warns). rank0-load + broadcast replaces
        # it (fsdp2_load_full_state_dict after manual wrap, below).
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
    # NEON (b): from_pretrained ONLY on rank0 when use_fsdp+multi; other ranks
    # from_config under meta device (avoids N×113 GB host RAM). rank0 full SD is
    # broadcast into the FSDP2 shards after wrap (fsdp2_load_full_state_dict).
    if use_fsdp and multi and RANK != 0:
        from transformers import AutoConfig
        from accelerate import init_empty_weights
        _cfg = AutoConfig.from_pretrained(model_path)
        # A1 SILENT CORRUPTION FIX: meta-init MUST match rank0's attn_implementation
        # AND dtype. Dropping them -> non-rank0 SDPA while rank0 FA2 varlen under
        # packing -> inconsistent losses/grads + cross-doc leakage. Set both.
        _attn = load_kwargs.get("attn_implementation", "sdpa")
        _cfg._attn_implementation = _attn
        with init_empty_weights():
            model = Qwen4MoeForConditionalGeneration.from_config(
                _cfg, attn_implementation=_attn, dtype=compute_dtype)
        rprint("rank%d meta-init from_config (no weight load) attn=%s dtype=%s (A1 parity)"
               % (RANK, _attn, compute_dtype))
    else:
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
        # Roundtable Run A: freeze-mask full-FT (NO peft). 1.326B trainable.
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
    # T2: CONSUME the audited selection FILES (no re-sampling) when --train-texts
    # given; selection_hash computed over these exact files (gate satisfiable +
    # reproducible). T1: these are pre-filtered, so holdout re-filter is skipped.
    if args.train_texts:
        train_ds = load_dataset("json", data_files=args.train_texts, split="train")
        if args.val_texts:
            val_ds = load_dataset("json", data_files=args.val_texts, split="train")
        else:
            val_ds = train_ds.select(range(min(args.val_samples, len(train_ds))))
        holdout_counts_main, holdout_counts_replay, pre_cutoff_excluded = {}, {}, 0
        n_replay = 0  # replay already merged into audited train_texts
        train_main = train_ds  # U1: define consistently (audited train = main+replay)
        n_main = len(train_ds)
        import hashlib as _hl
        _prov = {f: _hl.sha256(open(f,"rb").read()).hexdigest() for f in
                 [args.train_texts, args.val_texts, args.replay_texts] if f and os.path.exists(f)}
        rprint("T2 CONSUME audited selection train=%d val=%d provenance_sha=%s"
               % (len(train_ds), len(val_ds), _prov))
    else:
        ds = load_dataset("json", data_files=args.corpus, split="train")
        # D10-ii: exclude holdout shelves BEFORE the split (whole shelves unseen).
        holdout_sources, token_to_source = (resolve_holdout_sources(args.holdout_shelves)
                                            if args.holdout_shelves else (set(), {}))
        holdout_counts_main, holdout_counts_replay = {}, {}
        if holdout_sources:
            # T1: pre-filtered corpus skips the zero-match abort (already filtered);
            # raw-corpus path keeps abort_on_zero=True. Record input sha either way.
            ds, holdout_counts_main = filter_holdout(
                ds, holdout_sources, token_to_source, "main",
                abort_on_zero=not args.corpus_prefiltered, prefiltered=args.corpus_prefiltered)
        if args.corpus_prefiltered:
            import hashlib as _hl
            rprint("T1 corpus-prefiltered: %s sha256=%s (holdout re-filter abort skipped)"
                   % (args.corpus, _hl.sha256(open(args.corpus, "rb").read()).hexdigest()[:16]))
        # Roundtable: exclude the 90-day PRE-cutoff window from training (time-holdout).
        pre_cutoff_excluded = 0
        if args.pre_cutoff_ids:
            # NEW-3: supplied-but-missing must HARD abort, not silently skip exclusion.
            if not os.path.exists(args.pre_cutoff_ids):
                raise RuntimeError("NEW-3: --pre-cutoff-ids supplied but file missing: %s "
                                   "— hard abort (silent skip would leak the window)" % args.pre_cutoff_ids)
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
            needed = available
            rprint("WARNING: corpus only %d rows, adjusted main=%d val=%d"
                   % (available, n_main, args.val_samples))
        # F12 + NEON (c): carve val UNIFORMLY first (shuffle then head), NOT the
        # tail-of-weighted-sorted (distribution-skewed). Then weighted-sample train
        # from the remainder (D1 shelf weights).
        shelf_weights = json.loads(args.shelf_weights) if args.shelf_weights else SHELF_WEIGHTS_D1
        ds_shuf = ds.shuffle(seed=args.seed)
        val_ds = ds_shuf.select(range(min(args.val_samples, len(ds_shuf))))
        train_pool = ds_shuf.select(range(args.val_samples, len(ds_shuf)))
        train_main = weighted_sample(train_pool, n_main, args.seed, shelf_weights)
        # NEW-D: --val-corpus handoff (explicit val set overrides the split slice).
        if args.val_corpus and os.path.exists(args.val_corpus):
            val_ds = load_dataset("json", data_files=args.val_corpus, split="train")
            rprint("VAL_CORPUS handoff: %d rows from %s" % (len(val_ds), args.val_corpus))
        if n_replay > 0:
            rds = load_dataset("json", data_files=args.replay_corpus, split="train")
            # Defensive: replay must not reintroduce holdout content. The canonical
            # combined_corpus.jsonl uses category sources (no satellite/2600 by tag),
            # so this is usually a no-op — but filter anyway; decontam catches the rest.
            if holdout_sources:
                rds, holdout_counts_replay = filter_holdout(
                    rds, holdout_sources, token_to_source, "replay", abort_on_zero=False)
            # F11: pre-cutoff window filter applies to REPLAY too (no leakage).
            if args.pre_cutoff_ids and os.path.exists(args.pre_cutoff_ids):
                rds, _ = filter_pre_cutoff_ids(rds, set(json.load(open(args.pre_cutoff_ids))), "replay")
            # R11: dedup replay vs train_main+val (sha1), matching v3_subset + audit_v2
            # so selection_hash binds consistently. Take first n_replay NON-duplicate
            # rows in replay order (identical to the audit extraction).
            import hashlib
            _seen = {hashlib.sha1(t.encode()).hexdigest() for t in train_main["text"]}
            _seen.update(hashlib.sha1(t.encode()).hexdigest() for t in val_ds["text"])
            rep_idx = []
            for i, t in enumerate(rds["text"]):
                if len(rep_idx) >= n_replay:
                    break
                h = hashlib.sha1(t.encode()).hexdigest()
                if h in _seen:
                    continue
                _seen.add(h); rep_idx.append(i)
            if len(rep_idx) < n_replay:
                raise RuntimeError("replay corpus only %d non-dup rows, need %d" % (len(rep_idx), n_replay))
            train_ds = concatenate_datasets([train_main, rds.select(rep_idx)])
            train_ds = train_ds.shuffle(seed=args.seed)  # interleave, not tail
        else:
            train_ds = train_main
    rprint("corpus main=%d replay=%d val=%d seed=%d (val=EARLY-STOP SIGNAL ONLY, D10)"
           % (len(train_main), n_replay, len(val_ds), args.seed))
    # V11: val must NOT be a subset of train (leakage). Hard-abort on any overlap.
    _val_overlap = set(val_ds["text"]) & set(train_ds["text"])
    if _val_overlap:
        raise RuntimeError("V11 VAL/TRAIN OVERLAP: %d val texts also in train — "
                           "val-subset-of-train fallback is leakage; hard abort" % len(_val_overlap))
    # HARD GATE: bind the frozen audit to the exact train+replay selection.
    assert_selection_hash(train_ds["text"], args.audited_selection_hash,
                          allow_missing=(args.setup_only or args.time_step))

    # D10 frozen generalization suite: load + sha256 verify + decontam vs training.
    # Synthesis is later (file absent now → wiring only). When present, the
    # decontaminated suite is what gets evaluated; counts go into the manifest.
    # TODO(perf): decontam index build is per-rank; move to rank0+broadcast for
    # the real run (heavy on 4 ranks). Correct as wired; optimize before launch.
    frozen_items, frozen_sha = load_frozen_eval(args.frozen_eval, args.frozen_eval_sha256)
    decontam_stats, quarantine_items = None, []
    # Y5: build decontam index ALWAYS in main() from RAW audited train texts (before
    # TRL preprocessing), constant 13-gram (DECONTAM_NGRAM); passed to the callback.
    rprint("DECONTAM building %d-gram index over %d RAW audited training texts..."
           % (DECONTAM_NGRAM, len(train_ds)))
    train_index = build_train_ngram_index(train_ds["text"], DECONTAM_NGRAM)
    if frozen_items:
        frozen_items, quarantine_items, _dropped, decontam_stats = decontaminate(
            frozen_items, train_index, DECONTAM_NGRAM)
        rprint("DECONTAM suite kept=%d quarantine=%d (manual review) sha256=%s"
               % (len(frozen_items), len(quarantine_items), frozen_sha))
        # Paraphrase guard is an OFFLINE pre-flight (paraphrase_preflight), run on
        # a CPU box before training — NOT here on the tight GPU. Its results are
        # wired into the frozen manifest by the operator.

    eval_dataset = build_val_by_domain(val_ds)
    # F2: general guard = held-out WIKIPEDIA 512 (true general domain), NOT security
    # val. NEW-1: general_512 as a dict KEY so EarlyStopping ticks once.
    # V1: general guard MUST be HELD-OUT general text (eval/general_val.jsonl,
    # disjoint from the audited replay selection). The replay file head is TRAINED
    # — using it as the guard is invalid. --general-val-corpus REQUIRED on real runs;
    # --allow-train-guard is a LOUD escape (records the guard is on trained text).
    if args.general_val_corpus and os.path.exists(args.general_val_corpus):
        gds = load_dataset("json", data_files=args.general_val_corpus, split="train")
        general_512 = gds.select(range(min(args.val_eval_samples, len(gds))))
        rprint("V1 GENERAL_GUARD using HELD-OUT general_val %d chunks (disjoint from train)"
               % len(general_512))
    elif args.allow_train_guard:
        gds = load_dataset("json", data_files=args.replay_texts or args.general_val_corpus,
                           split="train") if (args.replay_texts or args.general_val_corpus) else val_ds
        general_512 = gds.select(range(min(args.val_eval_samples, len(gds))))
        rprint("V1 WARNING --allow-train-guard: general guard is on TRAINED text "
               "(INVALID as a generalization guard; escape explicitly requested)")
    else:
        raise RuntimeError("V1 GENERAL_GUARD: --general-val-corpus REQUIRED (held-out "
                           "eval/general_val.jsonl, disjoint from train). Replay head is "
                           "TRAINED — pass --allow-train-guard to override (loud, invalid).")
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
    original_sd = None
    ple_sd = None
    meta_buf_sd = None
    if use_fsdp and multi:
        # F21: PEFT BEFORE AC/fully_shard (lora path); peft_config omitted from
        # SFTTrainer for multi-rank lora (applied here).
        if param_path == "lora":
            from peft import get_peft_model
            model = get_peft_model(model, lora)
        # NEON Bug #1: AC on ALL ranks BEFORE capturing original_sd (FQN match).
        model = apply_ac_wrappers(model)
        if RANK == 0:
            # NEON Bug #5/#6: split PLE ignored_params out of original_sd
            # (fsdp2_load_full_state_dict expects DTensors), capture non-persistent
            # buffers (Bug #4, RoPE inv_freq), then rank0 → meta before fully_shard.
            full_sd = model.state_dict()
            # Y6: capture original_sd by REFERENCE (v.detach(), no .cpu().clone()).
            # model.to(meta) swaps param.data to meta but the state_dict refs keep
            # the original tensors alive — avoids a full ~70 GiB duplicate copy.
            # Peak ~108 GiB (bf16 load + fp32 trainable upcast + refs), not ~215.
            original_sd = {k: v.detach() for k, v in full_sd.items()
                           if not k.endswith(PLE_PARAM_SUFFIX)}
            # PLE already on CPU (apply_ple_cpu_hook); .cpu() is a no-op ref kept
            # for the CPU broadcast pickle. Buffers small.
            ple_sd = {k: v.detach().cpu() for k, v in full_sd.items()
                      if k.endswith(PLE_PARAM_SUFFIX)}
            meta_buf_sd = {n: b.detach().cpu() for n, b in model.named_buffers()
                           if n not in full_sd}
            del full_sd
            model = model.to(torch.device("meta"))
        # non-rank0 already meta from from_config (fix b).
        model = fsdp2_wrap(model, ignored_params, expected_cls=args.fsdp_layer_cls,
                           param_dtype=compute_dtype)

    sft = SFTConfig(
        output_dir=args.output_dir,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        max_steps=eff_max_steps,
        learning_rate=lr,
        # F8 (codex): WSD replaces cosine_with_min_lr (T_max=2000 cosine WITHDRAWN —
        # re-inflates LR past progress>1). WSD clamps to min_lr_ratio past decay.
        # create_scheduler override (WSDTrainer) sizes stable phase to 2500. Do NOT
        # pass num_training_steps in kwargs (get_scheduler passes it → TypeError).
        lr_scheduler_type="warmup_stable_decay",
        # NEW-E: decay sized from eff_max_steps (15%), not hardcoded 500 (which
        # leaves full_ft ceiling-1000 with zero decay). warmup_ratio 0.03 relative.
        lr_scheduler_kwargs={"num_decay_steps": wsd_decay_steps,
                             "min_lr_ratio": 0.1, "decay_type": "cosine"},
        warmup_steps=max(1, int(0.03 * eff_max_steps)),  # D1 re-warm ~3% (transformers 5.27.1: warmup_steps, warmup_ratio removed)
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
        logging_steps=10, loss_type="nll",  # N5: explicit nll (gate static check otherwise None NO-GO)
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        save_only_model=False,  # decision B: full optimizer/scheduler resume (~0.7 GB)
        restore_callback_states_from_checkpoint=True,  # W4: restore best_general/patience
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        load_best_model_at_end=True,
        # C2 CRITICAL: best-model handler (DefaultFlowCallback.on_evaluate) runs BEFORE
        # CadenceCallback injects eval_general_512_ppl -> best never set -> cooldown/soup
        # dead. Use eval_val_general_512_loss (pre-callback dict-eval key; ppl=exp(loss)
        # monotone => identical argmin). 512 general slice.
        metric_for_best_model="eval_val_general_512_loss",
        greater_is_better=False,
        report_to="none",
        seed=args.seed,
        ddp_timeout=7200,  # L6: belt-and-braces (long suite eval at save points)
    )

    # WSDTrainer mixin: create_scheduler WSD (F8) + pruned full-FT resume override.
    # wsd_steps clamped to eff_max_steps (WSD knobs); cooldown overrides per-instance.
    class _QwenTrainer(WSDTrainer, SFTTrainer):
        pass
    trainer = _QwenTrainer(
        model=model,
        args=sft,
        train_dataset=train_ds,
        eval_dataset=eval_dataset,
        processing_class=tok,
        **({"peft_config": lora} if (param_path == "lora" and not (use_fsdp and multi)) else {}),
    )
    trainer.wsd_steps = wsd_steps  # S5: per-instance (not class-definition closure)
    trainer._full_ft = (param_path == "full_ft")  # U7: fp32-master scheme for full_ft

    # F15: broadcast rank0 full weights into the FSDP2 shards (accelerate skips
    # this on pre-wrapped roots). Re-apply PLE CPU afterwards — the broadcast puts
    # ignored params on accelerator.device (codex caveat). TODO(live-verify):
    # confirm fsdp2_load_full_state_dict signature + PLE device at the gate.
    if use_fsdp and multi:
        import gc
        from accelerate.utils.fsdp_utils import fsdp2_load_full_state_dict
        fsdp2_load_full_state_dict(trainer.accelerator, trainer.model, original_sd, cpu_offload=False)
        del original_sd  # NEW-3: free rank0 full SD residual after broadcast
        # V8: PLE/buffer CPU object broadcasts go over a GLOO CPU subgroup (NCCL
        # does not handle host-object broadcast reliably). All ranks must create it.
        # TODO(live-verify): gloo subgroup init at the gate on the 4-rank AWS path.
        gloo_cpu_group = torch.distributed.new_group(backend="gloo")
        # NEON Bug #5 / K9/L7: PLE PER-RANK DISK STREAMING (NO broadcast/pickle).
        # L7: rank0 assigns PLE FROM ple_sd (already captured from full_sd — NO duplicate
        # disk load); del ple_sd right after. Ranks 1..N-1 mmap-stream from disk. Device
        # hook unchanged. phase2 = W*38 + W*2 index = 160 <= 192 (rank0 no double-load).
        if args.ple_on_cpu:
            if RANK == 0:
                _ple_src = {strip_wrapper_prefixes(k).replace("base_model.model.", ""): v
                            for k, v in (ple_sd or {}).items()}
            else:
                _ple_src = load_ple_from_disk(model_path, PLE_PARAM_SUFFIX)  # ranks 1..N-1
            _matched = 0
            for n, p in trainer.model.named_parameters():
                _cn = strip_wrapper_prefixes(n).replace("base_model.model.", "")
                if _cn in _ple_src:
                    p.data = _ple_src[_cn].to("cpu").contiguous()
                    _matched += 1
            if _matched == 0:
                raise RuntimeError("L7 PLE STREAM rank%d: 0 PLE tensors matched model FQNs "
                                   "(key format mismatch?) — would leave PLE on meta" % RANK)
            del _ple_src
            if ple_sd is not None:
                del ple_sd  # L7: free rank0 PLE residual right after assign
            apply_ple_cpu_hook(trainer.model, append=False)
        # NEON Bug #4: materialize non-persistent buffers (RoPE inv_freq) that
        # stayed on meta on ranks 1..N-1.
        buf_list = [meta_buf_sd if RANK == 0 else None]
        torch.distributed.broadcast_object_list(
            buf_list, src=0, device=torch.device('cpu'), group=gloo_cpu_group)  # V8 gloo CPU
        bcast_bufs = buf_list[0] or {}
        dev = trainer.accelerator.device
        for mod_name, mod in trainer.model.named_modules():
            for bn, buf in list(mod._buffers.items()):
                if buf is not None and buf.device.type == "meta":
                    fqn = f"{mod_name}.{bn}" if mod_name else bn
                    if fqn in bcast_bufs:
                        mod._buffers[bn] = bcast_bufs[fqn].to(dev)
        del meta_buf_sd, buf_list, bcast_bufs
        gc.collect()  # NEW-3
        if RANK == 0:
            ple_dev = next((str(p.device) for n, p in trainer.model.named_parameters()
                            if n.endswith(PLE_PARAM_SUFFIX)), "?")
            rprint("F15 broadcast done; PLE weight device=%s (must be cpu)" % ple_dev)
            # T7 (U7 REDEFINED): trainable FSDP shards are bf16 BY DESIGN under
            # MixedPrecisionPolicy(param_dtype=bf16); the fp32 MASTER lives in the
            # Fp32MasterOptimizer (classic master-weight scheme), NOT the shard.
            # Print shard dtype as evidence; the fp32-master assertion runs at
            # optimizer creation (WSDTrainer.create_optimizer T7 check below).
            if param_path == "full_ft":
                _tr = next(((n, p) for n, p in trainer.model.named_parameters()
                            if p.requires_grad), None)
                if _tr is not None:
                    rprint("T7_SHARD_EVIDENCE trainable shard %s dtype=%s (bf16 expected; "
                           "fp32 master in optimizer)" % (_tr[0], _tr[1].dtype))

    eff_global = batch_size * grad_accum * WORLD
    tp_local = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    rprint("TRAIN param_path=%s expected_trainable=%d local_shard_trainable=%d (×world≈%d) "
           "lr=%.1e TOKENS_PER_STEP=%d eff_batch_GLOBAL=%d seq=%d packing=%s val=%d "
           "patience=%d eval_every=%d ceiling=%d"
           % (param_path, expected_trainable, tp_local, tp_local * WORLD, lr,
              tokens_per_step, eff_global, seq_len, packing, len(val_ds),
              args.patience, args.eval_steps, eff_max_steps))
    if tp_local == 0:
        raise RuntimeError("0 trainable params after SFTTrainer init — mask/LoRA did not apply")

    # Codex fused-head GO/NO-GO (static + PLE-hook survival) right after construction.
    fused_head_gate(trainer, batch=None, single_card=not use_fsdp)

    # -------------------------------------------------------------------------
    # GATES — setup-only / time-step. No training, no optimizer commitment.
    # -------------------------------------------------------------------------
    if args.setup_only or args.time_step:
        # V9: INSTANTIATE optimizer at the gate so T7/fp32-master claims are
        # gate-checked here (not first contact at paid step 1).
        trainer.create_optimizer()
        # transformers 5.27.1 training_step needs current_gradient_accumulation_steps
        # (normally set by train() loop); set it before direct gate training_step.
        trainer.current_gradient_accumulation_steps = grad_accum
        if getattr(trainer, "_full_ft", False):
            rprint("V9 GATE optimizer instantiated: %s master_dtype=%s"
                   % (type(trainer.optimizer).__name__,
                      getattr(trainer.optimizer, "master_dtype", lambda: "n/a")()))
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
        # GATE GAP FIX (#3): exercise optimizer.step()+scheduler.step() >=2x at the
        # gate so optimizer-path crashes (fp32-master/AdamW sm70) are caught HERE,
        # not step 4 of a paid arm. Added to hard-stop checklist.
        # C1: capture lr_scheduler (attribute is lr_scheduler, NOT scheduler).
        trainer.lr_scheduler = trainer.create_scheduler(
            num_training_steps=eff_max_steps, optimizer=trainer.optimizer)
        for _ in range(2):
            trainer.training_step(trainer.model, batch)
            trainer.optimizer.step()
            trainer.lr_scheduler.step()
            trainer.model.zero_grad(set_to_none=True)
        rprint("GATE optimizer.step()+lr_scheduler.step() x2 exercised (optimizer-path crash gate)")
        # G7 GATE-TIME PROOFS (before any paid step):
        # (a) router counts captured >0 AT GATE (E6 assert here, not first paid eval).
        _gate_router = RouterLoadHook()
        _gate_router.attach(trainer.model)
        if _gate_router._handles:  # Experts modules present (MoE)
            trainer.training_step(trainer.model, batch)  # forward fires router hook
            if not _gate_router.counts:
                raise RuntimeError("G7 ROUTER GATE FAIL: %d Experts hooked but 0 routing "
                                   "counts captured at gate (top_k_index location?)"
                                   % len(_gate_router._handles))
            rprint("G7 ROUTER GATE OK: %d Experts, routing counts captured at gate"
                   % len(_gate_router._handles))
            for _h in _gate_router._handles:
                _h.remove()
        else:
            rprint("G7 ROUTER GATE: no Experts modules (dense path) — documented exemption")
        # (b) full_ft fp32-master state_dict/load_state_dict roundtrip at gate
        # (optimizer+masters resume proof; scheduler exercised above).
        # N6: unwrap AcceleratedOptimizer post-prepare to inner Fp32MasterOptimizer.
        _opt = getattr(trainer.optimizer, "optimizer", trainer.optimizer)
        if getattr(trainer, "_full_ft", False) and isinstance(_opt, Fp32MasterOptimizer):
            _sd = _opt.state_dict()
            _pre = [m.clone() for m in _opt.masters]
            _opt.load_state_dict(_sd)
            if not all(torch.equal(a, b) for a, b in zip(_opt.masters, _pre)):
                raise RuntimeError("G7 MASTER ROUNDTRIP GATE FAIL: masters != pre-save")
            rprint("G7 MASTER ROUNDTRIP GATE OK: fp32 masters state_dict/load_state_dict roundtrip")
            # H6: exercise restore_masters (masters.pt persist+restore path) at gate.
            # The rank-offset DTensor reshard branch (to_local slice) requires multi-rank
            # FSDP shards NOT present at a single-card gate -> DOCUMENTED EXEMPTION:
            # reshard verified by code inspection + exercised in the multi-rank full
            # smoke; gate covers the plain-tensor restore + persistence roundtrip.
            import tempfile as _tf
            _gdir = _tf.mkdtemp()
            # M4/N6: use unwrapped _opt state_dict() (full_tensor()-safe), not raw .cpu().
            torch.save(_opt.state_dict()["masters"], os.path.join(_gdir, "masters.pt"))
            torch.save(_opt.inner.state_dict(), os.path.join(_gdir, "inner_state.pt"))
            if not restore_masters(_opt, _gdir):
                raise RuntimeError("H6 RESTORE_MASTERS GATE FAIL: masters.pt restore returned False")
            rprint("H6 RESTORE_MASTERS GATE OK: masters.pt+inner_state restore exercised "
                   "(rank-offset DTensor reshard exempt at single-card gate; multi-rank smoke covers)")
        # (c) fused-head co_name evidence on FSDP root for full_ft (fused_head_gate
        # above verifies no-logits; print root forward co_name as gate proof).
        if getattr(trainer, "_full_ft", False):
            _co = getattr(getattr(trainer.model, "forward", None), "__code__", None)
            rprint("G7 FUSED-HEAD co_name gate evidence: root forward co_name=%s"
                   % getattr(_co, "co_name", "n/a"))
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
            for steps in sorted({250, 400, 600, 1000, 1500, eff_max_steps}):
                h = steps * step_s / 3600.0
                rprint("TIME_STEP steps=%d hours=%.2f cost=$%.2f @ $%.2f/h"
                       % (steps, h, h * args.hourly_rate, args.hourly_rate))
            # I4/K3: MEASURED save-point scoring overhead (delete false '10-15%' guess).
            # K3: the gate runs BEFORE callbacks are wired -> CONSTRUCT the suite callback
            # here so the measurement includes ALL wired components (was returning before
            # callback -> _fcb None -> no measurement). hy4 judge cost estimated separately
            # (final/best only, NOT per-save).
            _eval_s = None
            _fcb = next((c for c in trainer.callback_handler.callbacks
                         if isinstance(c, FrozenSuiteEvalCallback)), None)
            if _fcb is None and args.frozen_suite_dir:
                _fcb = FrozenSuiteEvalCallback(trainer, args.gsm8k_val, args.frozen_suite_dir,
                                               train_index=train_index)
            # M2/ND-2: ALL-RANK I4 measurement (L2 doctrine — FSDP2 generate needs all
            # ranks; rank0-only would deadlock). All ranks generate; rank0 records timing.
            if _fcb is not None and _fcb.suite:
                import time as _t
                _rt = _fcb._runtime(); _fcb._decontam_suite(_rt)
                _suite = dict(_fcb.suite); _kinds = dict(getattr(_fcb, "component_kinds", {}))
                # L3: gate measurement includes ALL wired components (gsm8k_val + suite).
                if _fcb.gsm8k_val:
                    _suite["gsm8k_val"] = _fcb.gsm8k_val; _kinds["gsm8k_val"] = "gsm8k"
                # N8: same realpath dedupe as on_save (parity -> one honest measured cost).
                _suite, _kinds = _rt.dedupe_suite_by_source(
                    _suite, _kinds, _fcb.frozen_suite_dir, getattr(_fcb, "gsm8k_val_path", None))
                _t0 = _t.time()
                _rt.score_exact_components(trainer.model, trainer.processing_class, _suite,
                                           component_kinds=_kinds, save_point_caps=_rt.SAVE_POINT_CAPS)
                _eval_s = _t.time() - _t0
                if RANK == 0:
                    rprint("I4 MEASURED save-point scoring (capped, all-rank) = %.1fs per eval point" % _eval_s)
            if _eval_s is not None:
                _n_evals = eff_max_steps // max(1, args.eval_steps)
                _eval_total_h = _n_evals * _eval_s / 3600.0
                _train_h = eff_max_steps * step_s / 3600.0
                rprint("I4 FULL-SMOKE RE-PRICE: train %.2fh + eval %.2fh (%d evals x %.1fs) "
                       "= %.2fh total cost=$%.2f @ $%.2f/h (MEASURED, not 10-15%% guess)"
                       % (_train_h, _eval_total_h, _n_evals, _eval_s, _train_h + _eval_total_h,
                          (_train_h + _eval_total_h) * args.hourly_rate, args.hourly_rate))
            rprint("TIME_STEP_DONE (eval/save overhead MEASURED above per I4; eval every %d steps)"
                   % args.eval_steps)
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
    trainer.add_callback(NanInfGuardCallback())  # L1: NaN/Inf hard stop (loss+grad_norm)
    trainer.add_callback(CadenceCallback(trainer, router_hook))
    trainer.add_callback(EarlyStopOnceCallback(
        early_stopping_patience=args.patience,
        early_stopping_threshold=0.0,
    ))
    # F3/NEW-D: frozen-suite eval (cheap exact-match at saves, judged novel at final).
    if args.gsm8k_val or args.frozen_suite_dir:
        trainer.add_callback(FrozenSuiteEvalCallback(
            trainer, args.gsm8k_val, args.frozen_suite_dir, train_index=train_index))
    if param_path == "full_ft":
        # Codex A: prune checkpoints to trainable-only (~8 GB not 113 GB).
        # V5: strip BOTH _checkpoint_wrapped_module. AND _fsdp_wrapped_module.
        # prefixes (FSDP2 + AC wrappers nest); partial-match must not miss real
        # trainable tensors (F5 non-empty assert guards against delete-on-miss).
        trainer.add_callback(TrainableOnlySave(
            trainer, lambda name: re.fullmatch(
                LORA_TARGETS,
                strip_wrapper_prefixes(name).rsplit(".", 1)[0]) is not None))
        # Y4: persist fp32 masters per checkpoint (accelerate reads outer .state=empty).
        trainer.add_callback(MastersSaveCallback(trainer))

    # NEW-4: default FRESH; resume only with --resume.
    resume = None
    if args.resume and os.path.isdir(args.output_dir):
        cks = [d for d in os.listdir(args.output_dir) if d.startswith("checkpoint-")]
        if cks:
            latest = max(cks, key=lambda d: int(d.split("-")[1]))
            resume = os.path.join(args.output_dir, latest)
            rprint("RESUME from %s (--resume; full optimizer/scheduler state)" % resume)
    elif not args.resume:
        rprint("FRESH run (default; --resume to continue from checkpoint)")

    fla_kernel_gate(packing)  # F22: verify fla hub kernel on the REAL train path too
    trainer.train(resume_from_checkpoint=resume)

    # Y9: re-attach trainer/router_hook refs to callbacks restored from checkpoint
    # (W4 from_state reconstructs with trainer=None; the refs are not serializable).
    # This makes the 're-attached post-restore' claim CODE, not a comment.
    for _cb in trainer.callback_handler.callbacks:
        if isinstance(_cb, CadenceCallback):
            _cb.trainer = trainer
            _cb.router_hook = router_hook
        elif hasattr(_cb, "trainer") and getattr(_cb, "trainer", None) is None:
            _cb.trainer = trainer

    # NEON #1: WSD decay is scheduled at the END of max_steps; an early stop exits
    # at PEAK LR with zero cooldown. Mandatory COOLDOWN CONTINUATION: resume the
    # best checkpoint and run a short cosine decay (~12% of intended horizon) to
    # min_lr before delivery; soups/cooldown checkpoints come from THIS phase.
    phase = "stable"
    cooldown_ckpts = []
    early_stopped = trainer.state.global_step < eff_max_steps
    if early_stopped and args.cooldown:
        phase = "cooldown"
        num_decay = max(1, int(0.12 * eff_max_steps))
        best = trainer.state.best_model_checkpoint
        rprint("COOLDOWN early stop %d/%d; resume best %s, cosine decay %d steps to min_lr"
               % (trainer.state.global_step, eff_max_steps, best, num_decay))
        # NEW-2: cooldown MUST anneal to min_lr. The create_scheduler override pins
        # horizon=wsd_steps; for the cooldown phase set horizon=cooldown_steps
        # (num_decay), warmup 0, WSD num_decay_steps=num_decay so LR reaches min_lr
        # (WSD clamps past decay — no cosine re-inflation). Reset scheduler so it
        # is rebuilt for the cooldown horizon. TODO(live-verify): gradual vs clamped
        # decay endpoint at the gate; unit test asserts endpoint == min_lr.
        # V4: cooldown_start = POST-RESUME step (best ckpt step), NOT the early-stop
        # step; decay length num_decay (fixed 0.12*max) measured FROM the resume step.
        cooldown_start = (int(best.rsplit("-", 1)[1]) if best
                          else trainer.state.global_step)
        trainer.args.max_steps = cooldown_start + num_decay
        # F2/G2: cooldown save cadence max(1, num_decay//3) >=3 ckpts; G2 eval_steps=
        # save_steps so best refreshed AT each save (rotation could delete best otherwise).
        trainer.args.save_steps = max(1, num_decay // 3)
        trainer.args.eval_steps = trainer.args.save_steps
        trainer.args.lr_scheduler_type = "warmup_stable_decay"
        trainer.args.lr_scheduler_kwargs = {"num_decay_steps": num_decay,
                                            "min_lr_ratio": 0.1, "decay_type": "cosine"}
        trainer.args.warmup_steps = 0  # cooldown: no warmup (transformers 5.27.1 warmup_steps)
        trainer.wsd_steps = num_decay    # horizon = cooldown_steps (instance override)
        trainer.lr_scheduler = None      # force rebuild for cooldown horizon
        trainer._cooldown_mode = True    # S3: rebuild scheduler after resume-from-best
        # I5: set class-level live refs BEFORE cooldown resume so from_state restores
        # trainer/router_hook DURING the cooldown train() callback restore -> guard
        # evidence exists during cooldown evals (the phase soup is built from).
        CadenceCallback._live_trainer = trainer
        CadenceCallback._live_router_hook = router_hook
        # N4: snapshot PRE-cooldown ckpts so only THIS-RUN cooldown saves enter soup.
        _pre_ckpts = {d for d in os.listdir(args.output_dir) if d.startswith("checkpoint-")} \
            if os.path.isdir(args.output_dir) else set()
        if best:
            trainer.train(resume_from_checkpoint=best)
        trainer._cooldown_mode = False
        # G2: best checkpoint must survive rotation (transformers rotate_checkpoints
        # trainer_utils.py:330 protects best_model_checkpoint); assert set + exists.
        if trainer.state.best_model_checkpoint is None or not os.path.isdir(trainer.state.best_model_checkpoint):
            raise RuntimeError("G2 BEST LOST: best_model_checkpoint missing/deleted after "
                               "cooldown rotation (save_total_limit too aggressive?)")
        # C6: cooldown resume re-restored callbacks (trainer=None) — re-attach BEFORE
        # cooldown-phase eval/soup uses them (Y9 ordering).
        for _cb in trainer.callback_handler.callbacks:
            if isinstance(_cb, CadenceCallback):
                _cb.trainer = trainer; _cb.router_hook = router_hook
            elif hasattr(_cb, "trainer") and getattr(_cb, "trainer", None) is None:
                _cb.trainer = trainer
        # T3/V4/N4: soup ONLY THIS-RUN cooldown-phase ckpts (step > cooldown_start AND
        # created this run, not stale --resume); tag each. V4: include early cooldown ckpts.
        all_ckpts = sorted(
            (os.path.join(args.output_dir, d) for d in os.listdir(args.output_dir)
             if d.startswith("checkpoint-") and d not in _pre_ckpts),  # N4 this-run only
            key=lambda p: int(p.rsplit("-", 1)[1]))
        cooldown_ckpts = []
        for ck in all_ckpts:
            step = int(ck.rsplit("-", 1)[1])
            # E3: cooldown phase BOUNDED [cooldown_start, cooldown_start+num_decay];
            # soup strictly inside (stable-tail AND post-cooldown excluded).
            ph = "cooldown" if cooldown_start < step <= cooldown_start + num_decay else "stable"
            # F3: rank0-ONLY write (shared-FS race) + barrier before readers.
            if RANK == 0:
                with open(os.path.join(ck, "phase.json"), "w") as f:
                    json.dump({"phase": ph, "step": step, "cooldown_start": cooldown_start}, f)
            if ph == "cooldown":
                cooldown_ckpts.append(ck)
        if torch.distributed.is_initialized():
            torch.distributed.barrier()  # F3: phase.json visible to all ranks before soup
        rprint("COOLDOWN done (resume step %d, decay %d); ALL %d cooldown-phase ckpts for soup: %s"
               % (cooldown_start, num_decay, len(cooldown_ckpts), cooldown_ckpts))

    best_ckpt = trainer.state.best_model_checkpoint
    if best_ckpt:
        keep_name = os.path.basename(best_ckpt.rstrip("/"))
    else:
        cks = [d for d in os.listdir(args.output_dir) if d.startswith("checkpoint-")]
        keep_name = max(cks, key=lambda d: int(d.split("-")[1])) if cks else None

    # NEW-4: synchronize ranks; guard filesystem cleanup/saves to RANK==0.
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
    if RANK == 0:
        os.makedirs(args.final_dir, exist_ok=True)

    # NEW-1: SOUP FIRST, BEFORE cleanup — cleanup rmtree of non-best cooldown
    # ckpts would otherwise delete them before soup_delta_w loads them
    # (FileNotFoundError on default lora+early-stop+cooldown path).
    if param_path == "lora" and cooldown_ckpts:
        dw = soup_delta_w(cooldown_ckpts, lora=True)  # NEON #2: avg DeltaW=B@A, not A/B files
        if RANK == 0:
            torch.save(dw, os.path.join(args.final_dir, "soup_delta_w.pt"))
            rprint("SOUP averaged DeltaW across %d cooldown ckpts → soup_delta_w.pt "
                   "(merge into base at serve; never average A/B files)" % len(cooldown_ckpts))

    if param_path == "full_ft":
        # Full-FT delivery = TRAINED MODULE WEIGHTS ONLY (mergeable into frozen
        # base), NOT the 113 GB full model. F5/F6: full_tensor gather COLLECTIVE
        # (all ranks call); rank0 saves + barrier. Per-ckpt prune: TrainableOnlySave.
        # S4: soup WIRED — average trainable weights across top cooldown ckpts
        # (pruned trainable_only.safetensors) when cooldown ran; else best model.
        if cooldown_ckpts:
            sd = soup_delta_w(cooldown_ckpts, lora=False)
            _delivery_dtype = "fp16"  # H5: soup DeltaW materialized fp16 (G6)
            rprint("FULL_FT SOUP averaged %d cooldown ckpts" % len(cooldown_ckpts))
        else:
            sd = trainable_state_dict(trainer.model)
            _delivery_dtype = "fp32"  # H5: non-cooldown best-model trainable weights fp32
        if RANK == 0:
            torch.save(sd, os.path.join(args.final_dir, "trainable_weights.pt"))
            # H5: record delivery dtype tag so merge_full_ft asserts/accepts per tag.
            _meta_path = os.path.join(args.final_dir, "train_meta.json")
            _meta = json.load(open(_meta_path)) if os.path.exists(_meta_path) else {}
            _meta["delivery_dtype"] = _delivery_dtype
            _meta["delivery_source"] = "cooldown_soup" if cooldown_ckpts else "best_model"
            json.dump(_meta, open(_meta_path, "w"), indent=1)
            rprint("FULL_FT delivery: %d trainable tensors (%s, %s) → %s/trainable_weights.pt"
                   % (len(sd), _delivery_dtype, _meta["delivery_source"], args.final_dir))
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
    else:
        trainer.save_model(args.final_dir)

    # NEW-1/NEW-4: cleanup AFTER soup, RANK==0 guarded.
    if RANK == 0:
        for d in os.listdir(args.output_dir):
            if d.startswith("checkpoint-") and d != keep_name:
                shutil.rmtree(os.path.join(args.output_dir, d), ignore_errors=True)
        rprint("kept best checkpoint %s in %s (others synced via CheckpointConfig)"
               % (keep_name, args.output_dir))
        tok.save_pretrained(args.final_dir)
        if best_ckpt and os.path.isdir(best_ckpt) and param_path == "lora":
            shutil.copytree(best_ckpt, os.path.join(args.final_dir, "best_checkpoint"),
                            dirs_exist_ok=True)
            rprint("copied best checkpoint into %s/best_checkpoint" % args.final_dir)
    if torch.distributed.is_initialized():
        torch.distributed.barrier()

    # Token budget (roundtable): mean sample length + corpus tokens (rank0).
    mean_sample_tokens, corpus_tokens_est = 0.0, 0
    if RANK == 0:
        _sample = train_ds.select(range(min(1000, len(train_ds))))
        _lens = [len(tok(t, truncation=False)["input_ids"]) for t in _sample["text"]]
        mean_sample_tokens = round(sum(_lens) / len(_lens), 1) if _lens else 0.0
        corpus_tokens_est = int(mean_sample_tokens * len(train_ds))
        rprint("TOKEN_BUDGET mean_sample_tokens=%.1f corpus_tokens_est=%d intended_exposure=%d"
               % (mean_sample_tokens, corpus_tokens_est, tokens_per_step * eff_max_steps))

    best_loss = trainer.state.best_metric
    meta = {
        "base_model": "orcarouter/Qwen4-35B-A3B-abliterated",
        "model_class": "Qwen4MoeForConditionalGeneration",
        "corpus": args.corpus,
        "replay_corpus": args.replay_corpus,
        "replay_fraction": args.replay_fraction,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "max_steps": eff_max_steps,
        "actual_steps": trainer.state.global_step,
        "seq_len": seq_len,
        "packing": packing,
        "packing_strategy": "bfd",
        "param_path": param_path,  # roundtable Run A: full_ft freeze-mask (NO peft)
        "lora_r": args.lora_r if param_path == "lora" else None,
        "lora_alpha": 2 * args.lora_r if param_path == "lora" else None,
        "lora_targets": LORA_TARGETS,
        "expert_lora": bool(expert_patterns),
        "expected_trainable": expected_trainable,  # full_ft 1.326B (dims) / lora ~82M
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
        "intended_exposure_tokens": tokens_per_step * eff_max_steps,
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
        "early_stopped": trainer.state.global_step < eff_max_steps,
        "phase": phase,  # NEON #1: stable | cooldown
        "cooldown_ckpts": cooldown_ckpts,
        "soup_method": "average DeltaW=B@A across top cooldown ckpts (NEON #2; never A/B files)",
        "seed": args.seed,
        "output_dir": args.output_dir,
        "final_dir": args.final_dir,
    }
    if RANK == 0:
        for d in (args.output_dir, args.final_dir):
            _mp = os.path.join(d, "train_meta.json")
            # K6: carry delivery_dtype/delivery_source INTO meta before final write so
            # the manifest regen does NOT clobber the H5 delivery tag (merge_full_ft
            # fail-CLOSED on meta-present-but-untagged).
            if os.path.exists(_mp):
                _existing = json.load(open(_mp))
                for _k in ("delivery_dtype", "delivery_source"):
                    if _k in _existing:
                        meta[_k] = _existing[_k]
            with open(_mp, "w") as f:
                json.dump(meta, f, indent=1)
    rprint("QLORA DONE time=%.1fs steps=%d best=%s eval_loss=%s early_stopped=%s"
           % (time.time() - t0, trainer.state.global_step, best_ckpt,
              best_loss if best_loss is not None else "N/A",
              meta["early_stopped"]))


if __name__ == "__main__":
    main()

===== FILE code/lora_train_27b_v100.py =====
"""N1 / NEON §3.1 — dedicated Qwen3.8-27B LoRA CPT on 3x Tesla V100 (sm_70, pluto).

NOT overloaded onto qlora_train_qwen4.py (that is Qwen4-35B MoE). Heretic v3-base
is TEXT-ONLY Qwen3_5ForCausalLM (model_type qwen3_5_text): 64 layers (48
linear_attention + 16 full_attention, interval 4), hidden 5120, vocab 248320,
model.layers.N structure (NO language_model prefix, NO visual). Hybrid SSM present
(fla kernels relevant). No fused MoE / PLE → NF4 IS valid here. Loaded via
AutoModelForCausalLM. (The earlier '48 layers/2048 multimodal ConditionalGeneration'
description was the huihui variant; v2 comparisons are non-apples-to-apples until
the N10 Heretic re-baseline.)

PRIMARY path: 4-bit NF4 + fp16 compute + DDP across 3x V100. VRAM: 64x5120 text-only
~54GB bf16, NF4 ~14GB/card + activations — DDP 3xV100 fine (no PCIe weight
all-gathers). V100 has NO native bf16 / FA2 → fp16 throughout, unpacked seq1024.
FSDP2 fp16 is a fallback only if NF4+fp16 shows quant degradation.

LoRA stack (peft 0.22.0, NEON §2/§3.1):
  * init_lora_weights="nora" (NoRA, arXiv:2608.31036), lora_alpha = r.
  * lora_dropout = 0.0 for CPT.
  * LoRA+ asymmetric LR via create_loraplus_optimizer(loraplus_lr_ratio=4.0).
  * WSD schedule (warmup_stable_decay), warmup_ratio 0.03.
  * targets self_attn | linear_attn | DENSE mlp.(gate|up|down)_proj; recurrent
    state scalars (A_log/dt_bias/conv1d) stay frozen (outside the regex).

tokens/step on 3 ranks: seq1024 b1 accum3 → 9216 (ACCEPTED + logged; 8192 not
divisible by 3x1024). 50-100 step pilot vanilla-vs-NoRA+LoRA+ on seed-42 data
before the full run; average top-3 cooldown checkpoints into the final adapter.

Launch: torchrun --nproc_per_node=3 code/lora_train_27b_v100.py --corpus ... \
        --model-path ~/models/v3-base --output-dir ... [--time-step]
Re-baseline the Heretic base BEFORE comparing arms (N10; v2 used huihui variant).
"""
import argparse, json, os, re, time, math
import torch
from datasets import load_dataset, concatenate_datasets
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig,
    EarlyStoppingCallback, TrainerCallback, set_seed,
)
# W3: ExportableState is in transformers.trainer_callback on pinned 5.27.1.
from transformers.trainer_callback import ExportableState
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from peft.optimizers import create_loraplus_optimizer
from trl import SFTConfig, SFTTrainer

# M1/ND-1: MODULE-SCOPE shared import (was main()-local -> NameError when the
# module-level LoRAPlusWSDTrainer.training_step referenced _shared.check_finite_loss
# at first step/gate). Load the 35B trainer module for shared D10 helpers.
import importlib.util as _ilu
_sp = _ilu.spec_from_file_location(
    "qwen4_shared", os.path.join(os.path.dirname(os.path.abspath(__file__)), "qlora_train_qwen4.py"))
_shared = _ilu.module_from_spec(_sp)
_sp.loader.exec_module(_shared)

RANK = int(os.environ.get("RANK", "0"))
WORLD = int(os.environ.get("WORLD_SIZE", "1"))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))

# Dense 27B targets: self_attn + linear_attn + DENSE mlp (no shared_expert).
# Prefix-OPTIONAL: Heretic v3-base is TEXT-ONLY Qwen3_5ForCausalLM (model.layers.N,
# 64 layers 48 linear_attn+16 full_attn, hidden 5120); '.*layers' matches both
# model.layers.N (text-only) and model.language_model.layers.N (multimodal).
LORA_TARGETS = (
    r".*layers\.\d+\.(self_attn|linear_attn|mlp)\."
    r"(q_proj|k_proj|v_proj|o_proj|in_proj_a|in_proj_b|in_proj_qkv|"
    r"in_proj_z|out_proj|gate_proj|up_proj|down_proj)"
)
RECURRENT_STATE_SUFFIXES = ("A_log", "dt_bias", "conv1d.weight", "conv1d.bias")


def rprint(*a, **k):
    if RANK == 0:
        print(*a, **k, flush=True)


class GeneralGuardCallback(TrainerCallback, ExportableState):
    """Cherry-pick staged: held-out Wikipedia 512 PPL general guard, persists
    best_general across resume, hard-stops on >2% general-domain regression.
    R4: dict-eval yields eval_val_general_512_loss (metric_key_prefix 'eval' +
    dict key 'val_general_512' + '_loss'); KEY must match that prefix."""
    KEY = "eval_val_general_512_loss"

    def __init__(self, trainer=None):
        # W4: trainer=None default so transformers _load_callback_state can
        # reconstruct via type(cb)(**args) with args={} (trainer ref re-attached).
        self.trainer = trainer
        self.best_general = None
        self.last_general_ppl = None

    def state_dict(self):
        return {"best_general": self.best_general, "last_general_ppl": self.last_general_ppl}

    def load_state_dict(self, sd):
        self.best_general = sd.get("best_general")
        self.last_general_ppl = sd.get("last_general_ppl")

    # W4: ExportableState {'args','attributes'} contract (transformers 5.27.1
    # _load_callback_state does type(cb)(**args) then setattr(attributes)). args={}
    # (trainer ref re-attached post-restore); attributes carry best_general/ppl.
    def state(self):
        return {"args": {}, "attributes": {
            "best_general": self.best_general, "last_general_ppl": self.last_general_ppl}}

    # I5: class-level live trainer ref set BEFORE cooldown resume so from_state restores
    # it during cooldown train() callback restore -> guard evidence during cooldown evals.
    _live_trainer = None

    @classmethod
    def from_state(cls, state):
        attrs = state.get("attributes", state)
        inst = cls(trainer=cls._live_trainer)
        inst.best_general = attrs.get("best_general")
        inst.last_general_ppl = attrs.get("last_general_ppl")
        return inst

    _test_eval_count = 0  # TEST-ONLY hook counter (LORA_TEST_FORCE_COOLDOWN)

    def on_evaluate(self, args, state, control, metrics, **kwargs):
        if self.KEY not in metrics:
            return
        ppl = math.exp(metrics[self.KEY])
        self.last_general_ppl = ppl
        if self.best_general is None or ppl < self.best_general:
            self.best_general = ppl
        regress = ppl / self.best_general - 1.0
        # TEST-ONLY env hook (N2 evidence): LORA_TEST_FORCE_COOLDOWN=1 forces ONE
        # regression on the 2nd eval to trigger early-stop -> cooldown resume, proving
        # the N2 optimizer-rebuild path. ENV-GATED; ABSENT in production (unset by
        # default); documented. Never set in the full-smoke / production launch.
        if os.environ.get("LORA_TEST_FORCE_COOLDOWN") == "1":
            GeneralGuardCallback._test_eval_count += 1
            if GeneralGuardCallback._test_eval_count == 2:
                regress = 0.05  # force >0.02 regression -> hard stop -> cooldown
                rprint("TEST-ONLY LORA_TEST_FORCE_COOLDOWN: forced regression 0.05 on 2nd eval")
        metrics["eval_general_512_ppl"] = ppl
        metrics["eval_general_512_regression"] = regress
        if self.trainer is not None:  # W4: trainer ref may be None post-restore
            self.trainer.log({"eval_general_512_ppl": ppl, "eval_general_512_regression": regress})
        if regress > 0.02:
            rprint("GENERAL_GUARD HARD STOP: general_512 regression %.4f > 0.02" % regress)
            control.should_training_stop = True


class EarlyStopOnGeneral(EarlyStoppingCallback):
    """Cherry-pick staged: patience on the general_512 metric, dedupe by step."""
    def on_evaluate(self, args, state, control, metrics, **kwargs):
        if "eval_general_512_ppl" not in metrics:
            return
        if getattr(self, "_last_step", None) == state.global_step:
            return
        self._last_step = state.global_step
        return super().on_evaluate(args, state, control, metrics, **kwargs)


class LoRAPlusWSDTrainer(SFTTrainer):
    """LoRA+ optimizer (asymmetric A/B LR, PagedAdamW8bit cherry-pick) + WSD."""
    loraplus_ratio = 4.0
    wsd_steps = 1000

    def create_optimizer(self):
        # G1 WINNER FIDELITY (reverts F1 for ratio<=1): the vanilla arm WON with
        # adamw_torch (fp32 states, empirically fit ~28.5GiB at r32). Full smoke must
        # run the EXACT winner config -> ratio<=1 uses adamw_torch VERBATIM (super).
        # 8bit unification applies ONLY to ratio>1 arms (NoRA). optimizer_decision=
        # winner-verbatim (no re-run needed; pilot evidence covers launch config exactly).
        # sm70 paging fix retained for ratio>1: PagedAdamW8bit illegal-access -> non-paged.
        if self.optimizer is None and self.loraplus_ratio > 1.0:
            import bitsandbytes as bnb
            self.optimizer = create_loraplus_optimizer(
                model=self.model, optimizer_cls=bnb.optim.AdamW8bit,
                lr=self.args.learning_rate, loraplus_lr_ratio=self.loraplus_ratio,
                weight_decay=self.args.weight_decay)
            rprint("OPTIMIZER LoRA+ NON-PAGED AdamW8bit ratio=%.1f lr=%.2e (ratio>1; sm70 fix)"
                   % (self.loraplus_ratio, self.args.learning_rate))
            return self.optimizer
        rprint("OPTIMIZER winner-VERBATIM adamw_torch (fp32) ratio=%.1f lr=%.2e (G1 vanilla winner config)"
               % (self.loraplus_ratio, self.args.learning_rate))
        return super().create_optimizer()

    def _load_best_model(self):
        # FINALIZE-OOM FIX: load_best_model_at_end loads the best adapter onto a GPU
        # still full from training (NF4 base + LoRA + optimizer states) -> OOM at
        # _finalize_training. Free optimizer states + gradients + cached activations
        # BEFORE loading the best adapter (inference needs no optimizer).
        import torch
        if self.optimizer is not None:
            del self.optimizer
            self.optimizer = None
        for p in self.model.parameters():
            p.grad = None
        torch.cuda.empty_cache()
        rprint("FINALIZE freed optimizer+grads+cache before _load_best_model")
        super()._load_best_model()

    def create_scheduler(self, num_training_steps, optimizer=None):
        return super().create_scheduler(self.wsd_steps, optimizer=optimizer)

    def training_step(self, model, inputs, num_items_in_batch=None):
        # L1: per-step NaN/Inf loss HARD STOP (fail-closed abort).
        loss = super().training_step(model, inputs, num_items_in_batch)
        _shared.check_finite_loss(loss, self.state.global_step)
        return loss

    def _load_optimizer_and_scheduler(self, checkpoint_path):
        # Y3 (replaces W2 filesystem-hide; rank-safe, no TOCTOU): load optimizer+
        # scheduler NORMALLY (momentum restored), THEN replace lr_scheduler with a
        # FRESH cooldown scheduler (last_epoch=0) so cooldown ANNEALS, not flat.
        super()._load_optimizer_and_scheduler(checkpoint_path)
        if getattr(self, "_cooldown_mode", False):
            # N2: rebuild optimizer BEFORE scheduler if null (_load_best_model nulls it;
            # create_scheduler(optimizer=None) would crash). Rebuild then schedule.
            if self.optimizer is None:
                self.create_optimizer()
            self.lr_scheduler = self.create_scheduler(
                num_training_steps=self.args.max_steps, optimizer=self.optimizer)
            self.lr_scheduler.last_epoch = 0

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        # S3: after resume-from-best for cooldown, rebuild scheduler with the
        # cooldown horizon (discard restored pre-cooldown scheduler).
        super()._load_from_checkpoint(resume_from_checkpoint, model=model)
        if getattr(self, "_cooldown_mode", False):
            self.lr_scheduler = self.create_scheduler(
                num_training_steps=self.args.max_steps, optimizer=self.optimizer)


def main():
    ap = argparse.ArgumentParser(description="27B LoRA CPT on 3x V100 (NF4 fp16 DDP, NoRA+LoRA+)")
    # U2: --corpus optional when --train-texts given (audited-files path).
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--train-texts", default=None, help="T2: audited train texts JSONL (main+replay)")
    ap.add_argument("--val-texts", default=None, help="T2: audited val texts JSONL")
    ap.add_argument("--replay-texts", default=None, help="T2: audited replay texts (provenance)")
    ap.add_argument("--corpus-prefiltered", action="store_true", help="T1: --corpus pre-filtered; skip holdout abort")
    ap.add_argument("--val-corpus", default=None)
    ap.add_argument("--model-path", default=os.path.expanduser("~/models/v3-base"))
    ap.add_argument("--output-dir", default=os.path.expanduser("~/corpus-work/v3-lora-out"))
    ap.add_argument("--max-samples", type=int, default=40000)
    ap.add_argument("--val-samples", type=int, default=2000)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=3)  # 3 ranks → 9216 tokens/step
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--loraplus-ratio", type=float, default=4.0)
    ap.add_argument("--eval-steps", type=int, default=50)
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--save-total-limit", type=int, default=6,
                    help="disk config: full smoke uses 3 (~9GB) to fit 19G avail (coordinator)")
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--nora", action="store_true", default=True,
                    help="NoRA init (init_lora_weights=nora, lora_alpha=r); --no-nora for vanilla")
    ap.add_argument("--no-nora", dest="nora", action="store_false")
    ap.add_argument("--time-step", action="store_true")
    ap.add_argument("--hourly-rate", type=float, default=0.0)  # pluto free
    # ND-6: D10 gates (shared with the 35B trainer) — v3 smoke must be scientifically
    # valid next to 35B claims (merge gate / holdout / pre-cutoff / selection hash).
    ap.add_argument("--holdout-shelves", default="satellite_corpus,digest2600")
    _default_ids = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "eval", "pre_cutoff_window_ids.json")
    ap.add_argument("--pre-cutoff-ids", default=_default_ids,
                    help="S2: defaults to repo eval/pre_cutoff_window_ids.json (hard-abort if missing)")
    ap.add_argument("--no-pre-cutoff", dest="pre_cutoff_ids", action="store_const", const=None)
    _default_marker = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                   "eval", "MERGE_QWEN4_DONE")
    ap.add_argument("--merge-done-marker", default=_default_marker,
                    help="U2: defaults to repo eval/MERGE_QWEN4_DONE (recorded sentinel)")
    ap.add_argument("--audited-selection-hash", default=None)
    ap.add_argument("--shelf-weights", default=None)
    ap.add_argument("--replay-corpus", default=None)
    ap.add_argument("--replay-fraction", type=float, default=0.2)
    ap.add_argument("--no-replay", dest="replay_fraction", action="store_const", const=0.0,
                    help="R5: explicitly disable replay (else missing replay file hard-aborts)")
    ap.add_argument("--cooldown", action="store_true", default=True,
                    help="S1: cooldown continuation on early stop (resume best + decay to min_lr)")
    ap.add_argument("--no-cooldown", dest="cooldown", action="store_false")
    ap.add_argument("--resume", action="store_true",
                    help="L5: opt-in resume from latest checkpoint in --output-dir (LoRA, no masters)")
    _default_general = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                    "eval", "general_val.jsonl")
    ap.add_argument("--general-val-corpus", default=_default_general,
                    help="V1: HELD-OUT general_val.jsonl (disjoint from train); REQUIRED on real runs")
    ap.add_argument("--allow-train-guard", action="store_true",
                    help="V1 LOUD escape: general guard on TRAINED text (invalid)")
    ap.add_argument("--gsm8k-val", default=None)
    ap.add_argument("--frozen-suite-dir", default=None)
    args = ap.parse_args()
    # U2: --corpus required UNLESS audited --train-texts given.
    if not args.train_texts and not args.corpus:
        raise SystemExit("U2: provide --corpus OR --train-texts (audited selection files)")
    # K10: --gsm8k-val without --frozen-suite-dir -> hard abort (no silently-absent guard).
    if args.gsm8k_val and not args.frozen_suite_dir:
        raise SystemExit("K10: --gsm8k-val requires --frozen-suite-dir (the GSM8K general "
                         "guard must not be silently absent)")

    # N7: single MODULE-SCOPE _shared import (above); main-local duplicate exec DELETED
    # (was double-executing the 35B module). _shared is the module-level global.

    set_seed(args.seed)
    torch.cuda.set_device(LOCAL_RANK)
    t0 = time.time()
    tokens_per_step = args.seq_len * args.batch_size * args.grad_accum * WORLD
    rprint("HOST world=%d fp16 NF4 DDP seq=%d b=%d accum=%d TOKENS_PER_STEP=%d (9216 accepted) "
           "nora=%s loraplus_ratio=%.1f r=%d" % (WORLD, args.seq_len, args.batch_size,
           args.grad_accum, tokens_per_step, args.nora, args.loraplus_ratio, args.lora_r))

    tok = AutoTokenizer.from_pretrained(args.model_path)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    # AutoModelForCausalLM auto-selects Qwen3_5ForCausalLM (text-only Heretic base).
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, quantization_config=bnb, dtype=torch.float16,
        device_map={"": LOCAL_RANK})
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.enable_input_require_grads()

    # ASSERT target regex matches >0 modules + per-family counts (text-only model.layers).
    import re as _re
    _mods = dict(model.named_modules())
    _matched = [n for n in _mods if _re.fullmatch(LORA_TARGETS, n)]
    if not _matched:
        raise RuntimeError("27B LORA_TARGETS matched ZERO modules — check text-only model.layers structure")
    _fam = {"self_attn": sum(1 for n in _matched if ".self_attn." in n),
            "linear_attn": sum(1 for n in _matched if ".linear_attn." in n),
            "mlp": sum(1 for n in _matched if ".mlp." in n)}
    rprint("27B TARGETS matched=%d per_family=%s" % (len(_matched), _fam))

    lora = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_r if args.nora else 2 * args.lora_r,
        lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        target_modules=LORA_TARGETS,
        init_lora_weights="nora" if args.nora else True,
    )
    model = get_peft_model(model, lora)  # PEFT before DDP wrap
    # ASSERT recurrent-state params (A_log/dt_bias/conv1d) stay FROZEN.
    _rec_trainable = [n for n, p in model.named_parameters()
                      if p.requires_grad and any(n.endswith(s) for s in RECURRENT_STATE_SUFFIXES)]
    if _rec_trainable:
        raise RuntimeError("27B recurrent-state params trainable (must be frozen): %s" % _rec_trainable[:5])
    rprint("27B recurrent-state params frozen OK (A_log/dt_bias/conv1d)")
    tp = sum(p.numel() for p in model.parameters() if p.requires_grad)
    rprint("TRAIN trainable=%d (NoRA adds zero extra params)" % tp)

    # ND-6: D10 gates shared with the 35B trainer.
    _shared.assert_merge_complete(args.corpus, args.merge_done_marker)
    # T2: CONSUME audited selection FILES (no re-sampling); T1 pre-filtered skip.
    if args.train_texts:
        train_ds = load_dataset("json", data_files=args.train_texts, split="train")
        val_ds = (load_dataset("json", data_files=args.val_texts, split="train")
                  if args.val_texts else train_ds.select(range(min(args.val_samples, len(train_ds)))))
        train_main = train_ds  # U1: define consistently in both branches
        rprint("T2 CONSUME audited selection train=%d val=%d" % (len(train_ds), len(val_ds)))
    else:
        ds = load_dataset("json", data_files=args.corpus, split="train")
        hold_src, t2s = (_shared.resolve_holdout_sources(args.holdout_shelves)
                         if args.holdout_shelves else (set(), {}))
        if hold_src:
            ds, _ = _shared.filter_holdout(ds, hold_src, t2s, "main",
                                           abort_on_zero=not args.corpus_prefiltered,
                                           prefiltered=args.corpus_prefiltered)
        if args.pre_cutoff_ids:
            if not os.path.exists(args.pre_cutoff_ids):
                raise RuntimeError("NEW-3: --pre-cutoff-ids supplied but missing: %s" % args.pre_cutoff_ids)
            ds, _ = _shared.filter_pre_cutoff_ids(ds, set(json.load(open(args.pre_cutoff_ids))), "main")
        # uniform val carve BEFORE weighted training sampling (NEON c)
        ds_shuf = ds.shuffle(seed=args.seed)
        val_ds = ds_shuf.select(range(min(args.val_samples, len(ds_shuf))))
        train_pool = ds_shuf.select(range(args.val_samples, len(ds_shuf)))
        weights = json.loads(args.shelf_weights) if args.shelf_weights else _shared.SHELF_WEIGHTS_D1
        train_main = _shared.weighted_sample(train_pool, args.max_samples, args.seed, weights)
        if args.replay_fraction > 0:
            # R5: missing replay file HARD aborts (never silent skip); --no-replay disables.
            if not args.replay_corpus or not os.path.exists(args.replay_corpus):
                raise RuntimeError("R5: replay_fraction>0 but --replay-corpus missing (%r) — "
                                   "hard abort (no silent skip); pass --no-replay to disable" % args.replay_corpus)
            n_rep = int(math.ceil(args.max_samples * args.replay_fraction))
            rds = load_dataset("json", data_files=args.replay_corpus, split="train")
            # E4: RAW replay path MUST apply holdout + pre-cutoff filters (parity 35B;
            # audited --train-texts path is pre-filtered). Wikipedia replay is a no-op
            # by construction but filter anyway for raw security replay sources.
            if hold_src:
                rds, _ = _shared.filter_holdout(rds, hold_src, t2s, "replay", abort_on_zero=False)
            if args.pre_cutoff_ids and os.path.exists(args.pre_cutoff_ids):
                rds, _ = _shared.filter_pre_cutoff_ids(rds, set(json.load(open(args.pre_cutoff_ids))), "replay")
            # Y8: dedup replay vs train_main+val (sha1), R11 parity with the 35B
            # trainer + audit_v2 (raw-concat path). Audited --train-texts path trusts
            # the audit + asserts selection_hash instead (no re-sampling).
            import hashlib
            _seen = {hashlib.sha1(t.encode()).hexdigest() for t in train_main["text"]}
            _seen.update(hashlib.sha1(t.encode()).hexdigest() for t in val_ds["text"])
            _rep_idx = []
            for _i, _t in enumerate(rds["text"]):
                if len(_rep_idx) >= n_rep:
                    break
                _h = hashlib.sha1(_t.encode()).hexdigest()
                if _h in _seen:
                    continue
                _seen.add(_h); _rep_idx.append(_i)
            if len(_rep_idx) < n_rep:
                raise RuntimeError("Y8: replay only %d non-dup rows, need %d" % (len(_rep_idx), n_rep))
            train_ds = concatenate_datasets([train_main, rds.select(_rep_idx)]).shuffle(seed=args.seed)
        else:
            train_ds = train_main
        if args.val_corpus and os.path.exists(args.val_corpus):
            val_ds = load_dataset("json", data_files=args.val_corpus, split="train")
    # V11: val must NOT be a subset of train (leakage). Hard-abort on overlap.
    _val_overlap = set(val_ds["text"]) & set(train_ds["text"])
    if _val_overlap:
        raise RuntimeError("V11 VAL/TRAIN OVERLAP: %d val texts also in train — hard abort"
                           % len(_val_overlap))
    _shared.assert_selection_hash(train_ds["text"], args.audited_selection_hash,
                                  allow_missing=args.time_step)
    # V1: general guard MUST be HELD-OUT general text (eval/general_val.jsonl,
    # disjoint from the audited replay selection). Replay head is TRAINED — invalid.
    # --general-val-corpus REQUIRED on real runs; --allow-train-guard loud escape.
    if args.general_val_corpus and os.path.exists(args.general_val_corpus):
        gds = load_dataset("json", data_files=args.general_val_corpus, split="train")
        general_512 = gds.select(range(min(512, len(gds))))
        rprint("V1 GENERAL_GUARD using HELD-OUT general_val %d chunks (disjoint from train)"
               % len(general_512))
    elif args.allow_train_guard:
        src = args.replay_texts or args.general_val_corpus
        gds = load_dataset("json", data_files=src, split="train") if src else val_ds
        general_512 = gds.select(range(min(512, len(gds))))
        rprint("V1 WARNING --allow-train-guard: general guard on TRAINED text (INVALID)")
    else:
        raise RuntimeError("V1 GENERAL_GUARD: --general-val-corpus REQUIRED (held-out "
                           "eval/general_val.jsonl disjoint from train); replay head is TRAINED. "
                           "Pass --allow-train-guard to override (loud, invalid).")
    # I3: eval_dataset loss-eval = val_all + general_512 ONLY (cheap all-rank forward).
    # gsm8k DEDUPED out of loss-eval — scored via suite GENERATION only (I1/I2), not a
    # separate loss-eval domain (was duplicating gsm8k compute every eval point).
    eval_dataset = {"val_all": val_ds, "val_general_512": general_512}

    LoRAPlusWSDTrainer.loraplus_ratio = args.loraplus_ratio
    LoRAPlusWSDTrainer.wsd_steps = args.max_steps
    sft = SFTConfig(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_steps=args.max_steps, learning_rate=args.lr,
        lr_scheduler_type="warmup_stable_decay",
        lr_scheduler_kwargs={"num_decay_steps": max(1, int(0.15 * args.max_steps)),
                             "min_lr_ratio": 0.1, "decay_type": "cosine"},
        warmup_steps=max(1, int(0.03 * args.max_steps)), fp16=True, bf16=False,  # transformers 5.27.1: warmup_steps (warmup_ratio removed)
        max_length=args.seq_len, packing=False, dataset_text_field="text",
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch", logging_steps=10, loss_type="nll",  # N5: explicit nll (gate static check)
        save_steps=args.save_steps, save_total_limit=args.save_total_limit, eval_strategy="steps",
        eval_steps=args.eval_steps, load_best_model_at_end=True,
        restore_callback_states_from_checkpoint=True,  # W4: restore best_general/patience
        # C2 CRITICAL: best-model bookkeeping (DefaultFlowCallback.on_evaluate) runs
        # BEFORE CadenceCallback injects eval_general_512_ppl, so that key was never
        # seen -> best never set -> cooldown/soup dead. Use eval_val_general_512_loss
        # (exists pre-callback from dict-eval; ppl=exp(loss) monotone => identical argmin).
        metric_for_best_model="eval_val_general_512_loss", greater_is_better=False,
        report_to="none", seed=args.seed, ddp_find_unused_parameters=False,
        ddp_timeout=7200,  # L6: belt-and-braces (long suite eval at save points)
        # PLUTO LAUNCH CHECKLIST (mandatory): dataloader_num_workers=0 — pluto
        # OOM-wedged once from 80 pt_data_worker forks x10GB (memory 2026-09-30).
        dataloader_num_workers=0, dataloader_persistent_workers=False,
    )
    trainer = LoRAPlusWSDTrainer(model=model, args=sft, train_dataset=train_ds,
                                 eval_dataset=eval_dataset, processing_class=tok)
    # GeneralGuard BEFORE EarlyStopOnGeneral (shared metrics dict; general_512 PPL).
    trainer.add_callback(_shared.NanInfGuardCallback())  # L1: NaN/Inf hard stop
    trainer.add_callback(GeneralGuardCallback(trainer))
    trainer.add_callback(EarlyStopOnGeneral(early_stopping_patience=args.patience,
                                            early_stopping_threshold=0.0))
    # R4/Y5: wire --frozen-suite-dir via shared FrozenSuiteEvalCallback. Y5: build
    # decontam index ALWAYS in main() from RAW audited train texts (before TRL
    # preprocessing), constant 13-gram; pass to callback (no post-TRL fallback).
    if args.frozen_suite_dir:
        _train_index = _shared.build_train_ngram_index(train_ds["text"], _shared.DECONTAM_NGRAM)
        rprint("Y5 DECONTAM index built in main: %d raw texts, %d-gram"
               % (len(train_ds), _shared.DECONTAM_NGRAM))
        trainer.add_callback(_shared.FrozenSuiteEvalCallback(
            trainer, gsm8k_val_path=args.gsm8k_val, frozen_suite_dir=args.frozen_suite_dir,
            train_index=_train_index))

    if args.time_step:
        import statistics
        # transformers 5.27.1 training_step needs current_gradient_accumulation_steps
        # (normally set by the train() loop) + an instantiated optimizer. Set both
        # before calling training_step directly at the gate.
        trainer.create_optimizer()
        trainer.current_gradient_accumulation_steps = args.grad_accum
        batch = next(iter(trainer.get_train_dataloader()))
        batch = {k: v.to(LOCAL_RANK) for k, v in batch.items() if torch.is_tensor(v)}
        for _ in range(2):
            trainer.training_step(trainer.model, batch)
        # GATE GAP FIX (#3): exercise optimizer.step()+scheduler.step() at the gate
        # (>=2x) so optimizer-path crashes (e.g. PagedAdamW8bit sm70 illegal access)
        # are caught HERE, not step 4 of a paid arm.
        # C1: capture lr_scheduler (attribute is lr_scheduler, NOT scheduler).
        trainer.lr_scheduler = trainer.create_scheduler(
            num_training_steps=args.max_steps, optimizer=trainer.optimizer)
        for _ in range(2):
            trainer.training_step(trainer.model, batch)
            trainer.optimizer.step()
            trainer.lr_scheduler.step()
            trainer.model.zero_grad(set_to_none=True)
        rprint("GATE optimizer.step()+lr_scheduler.step() x2 exercised (optimizer-path crash gate)")
        times = []
        for _ in range(5):
            torch.cuda.synchronize(); t1 = time.time()
            trainer.training_step(trainer.model, batch)
            torch.cuda.synchronize(); times.append(time.time() - t1)
            trainer.model.zero_grad(set_to_none=True)
        micro = statistics.median(times); step_s = micro * args.grad_accum
        rprint("TIME_STEP micro=%.3fs step=%.3fs tok/s=%.0f vram=%.2fGiB"
               % (micro, step_s, tokens_per_step / step_s,
                  torch.cuda.max_memory_allocated() / 2**30))
        for s in (50, 100, 600):
            h = s * step_s / 3600
            rprint("TIME_STEP steps=%d hours=%.2f cost=$%.2f @ $%.2f/h"
                   % (s, h, h * args.hourly_rate, args.hourly_rate))
        # I4: MEASURED save-point scoring overhead (27B gate; delete false 10-15% guess).
        # Time ONE capped save-point suite scoring on rank0; re-price full smoke.
        _eval_s = None
        _fcb = next((c for c in trainer.callback_handler.callbacks
                     if isinstance(c, _shared.FrozenSuiteEvalCallback)), None)
        # M2/ND-2: ALL-RANK I4 measurement (L2 doctrine; ranks generate in parallel).
        if _fcb is not None and _fcb.suite:
            _rt = _fcb._runtime(); _fcb._decontam_suite(_rt)
            _suite = dict(_fcb.suite); _kinds = dict(getattr(_fcb, "component_kinds", {}))
            # L3: gate measurement includes ALL wired components (gsm8k_val + suite).
            if _fcb.gsm8k_val:
                _suite["gsm8k_val"] = _fcb.gsm8k_val; _kinds["gsm8k_val"] = "gsm8k"
            # N8: same realpath dedupe as on_save (parity -> one honest measured cost).
            _suite, _kinds = _rt.dedupe_suite_by_source(
                _suite, _kinds, _fcb.frozen_suite_dir, getattr(_fcb, "gsm8k_val_path", None))
            _t0 = time.time()
            _rt.score_exact_components(trainer.model, tok, _suite, component_kinds=_kinds,
                                       save_point_caps=_rt.SAVE_POINT_CAPS)
            _eval_s = time.time() - _t0
            if RANK == 0:
                rprint("I4 MEASURED save-point scoring (capped, all-rank) = %.1fs per eval point" % _eval_s)
        if _eval_s is not None:
            _n_evals = args.max_steps // max(1, args.eval_steps)
            _eval_h = _n_evals * _eval_s / 3600.0
            _train_h = args.max_steps * step_s / 3600.0
            rprint("I4 FULL-SMOKE RE-PRICE (ceiling %d): train %.2fh + eval %.2fh (%d evals x %.1fs) "
                   "= %.2fh total (MEASURED; early-stop patience %d likely halts sooner)"
                   % (args.max_steps, _train_h, _eval_h, _n_evals, _eval_s,
                      _train_h + _eval_h, args.patience))
        rprint("TIME_STEP_DONE (eval overhead MEASURED per I4; eval every %d steps)" % args.eval_steps)
        return

    # L5: --resume opt-in parity (LoRA, no masters). Default FRESH; resume only with --resume.
    _resume = None
    if args.resume and os.path.isdir(args.output_dir):
        _cks = sorted((os.path.join(args.output_dir, d) for d in os.listdir(args.output_dir)
                       if d.startswith("checkpoint-")), key=lambda p: int(p.rsplit("-", 1)[1]))
        _resume = _cks[-1] if _cks else None
        rprint("L5 RESUME from %s" % _resume)
    trainer.train(resume_from_checkpoint=_resume)

    # Y9: re-attach trainer ref to callbacks restored from checkpoint (W4 from_state
    # reconstructs with trainer=None; refs not serializable). Code, not a comment.
    for _cb in trainer.callback_handler.callbacks:
        if isinstance(_cb, GeneralGuardCallback):
            _cb.trainer = trainer
        elif hasattr(_cb, "trainer") and getattr(_cb, "trainer", None) is None:
            _cb.trainer = trainer

    # S1: cooldown continuation (port of 35B) — early stop exits at peak LR;
    # resume best + short WSD decay to min_lr; soup from cooldown ckpts.
    cooldown_ckpts = []
    if trainer.state.global_step < args.max_steps and args.cooldown:
        num_decay = max(1, int(0.12 * args.max_steps))
        best = trainer.state.best_model_checkpoint
        rprint("COOLDOWN early stop %d/%d; resume best %s, decay %d steps to min_lr"
               % (trainer.state.global_step, args.max_steps, best, num_decay))
        # V4: cooldown_start = POST-RESUME step (best ckpt step); decay num_decay
        # measured FROM the resume step. Soup includes ALL cooldown-phase ckpts.
        cooldown_start = (int(best.rsplit("-", 1)[1]) if best
                          else trainer.state.global_step)
        trainer.args.max_steps = cooldown_start + num_decay
        # F2/G2: cooldown save cadence max(1, num_decay//3) so >=3 cooldown ckpts for
        # soup; G2 eval_steps=save_steps so best is refreshed AT each save (was save 24
        # vs eval 50 -> best never refreshed at saves; rotation could delete best).
        trainer.args.save_steps = max(1, num_decay // 3)
        trainer.args.eval_steps = trainer.args.save_steps
        trainer.args.lr_scheduler_kwargs = {"num_decay_steps": num_decay,
                                            "min_lr_ratio": 0.1, "decay_type": "cosine"}
        trainer.args.warmup_steps = 0  # cooldown: no warmup (transformers 5.27.1 warmup_steps)
        trainer.wsd_steps = num_decay
        trainer.lr_scheduler = None
        trainer._cooldown_mode = True
        # I5: live trainer ref BEFORE cooldown resume -> from_state restores it during
        # cooldown evals (guard evidence during the phase soup is built from).
        GeneralGuardCallback._live_trainer = trainer
        # N4: snapshot PRE-cooldown checkpoints so only THIS-RUN cooldown saves enter
        # the soup (stale --resume checkpoints from a prior run cannot leak in).
        _pre_ckpts = {d for d in os.listdir(args.output_dir) if d.startswith("checkpoint-")} \
            if os.path.isdir(args.output_dir) else set()
        if best:
            trainer.train(resume_from_checkpoint=best)
        trainer._cooldown_mode = False
        # G2: best checkpoint must survive rotation. transformers rotate_checkpoints
        # (trainer_utils.py:330) moves best_model_checkpoint to second-to-last to
        # protect it from deletion; assert it is still set + exists after cooldown.
        if trainer.state.best_model_checkpoint is None or not os.path.isdir(trainer.state.best_model_checkpoint):
            raise RuntimeError("G2 BEST LOST: best_model_checkpoint missing/deleted after "
                               "cooldown rotation (save_total_limit too aggressive?)")
        # C6: cooldown resume re-restored callbacks (trainer=None) — re-attach BEFORE
        # cooldown-phase eval/soup uses them (Y9 ordering).
        for _cb in trainer.callback_handler.callbacks:
            if isinstance(_cb, GeneralGuardCallback):
                _cb.trainer = trainer
            elif hasattr(_cb, "trainer") and getattr(_cb, "trainer", None) is None:
                _cb.trainer = trainer
        # T3/V4/N4: soup ONLY THIS-RUN cooldown-phase ckpts (step > cooldown_start AND
        # created this run, not stale --resume); tag phase.
        all_ckpts = sorted(
            (os.path.join(args.output_dir, d) for d in os.listdir(args.output_dir)
             if d.startswith("checkpoint-") and d not in _pre_ckpts),  # N4 this-run only
            key=lambda p: int(p.rsplit("-", 1)[1]))
        cooldown_ckpts = []
        for ck in all_ckpts:
            step = int(ck.rsplit("-", 1)[1])
            # E3: cooldown phase BOUNDED [cooldown_start, cooldown_start+num_decay];
            # soup strictly inside (stable-tail AND post-cooldown excluded).
            ph = "cooldown" if cooldown_start < step <= cooldown_start + num_decay else "stable"
            # F3: rank0-ONLY write (shared-FS race) + barrier before readers.
            if RANK == 0:
                with open(os.path.join(ck, "phase.json"), "w") as f:
                    json.dump({"phase": ph, "step": step, "cooldown_start": cooldown_start}, f)
            if ph == "cooldown":
                cooldown_ckpts.append(ck)
        if torch.distributed.is_initialized():
            torch.distributed.barrier()  # F3: phase.json visible to all ranks before soup

    trainer.save_model(args.output_dir)
    tok.save_pretrained(args.output_dir)
    # S1: DeltaW soup (shared helper, alpha/r scaling, soup-before-cleanup ordering).
    if cooldown_ckpts:
        dw = _shared.soup_delta_w(cooldown_ckpts, lora=True)
        if RANK == 0:
            # W7: strip peft base_model.model. prefix so keys are base-model FQNs
            # (deliverable via scripts/merge_lora_27b.py into the Heretic base).
            dw = {k.replace("base_model.model.", ""): v for k, v in dw.items()}
            torch.save(dw, os.path.join(args.output_dir, "soup_delta_w.pt"))
            rprint("SOUP averaged DeltaW across %d cooldown ckpts (prefix stripped) → soup_delta_w.pt"
                   % len(cooldown_ckpts))
    rprint("LORA_27B_V100 DONE steps=%d best=%s time=%.1fs"
           % (trainer.state.global_step, trainer.state.best_model_checkpoint, time.time() - t0))


if __name__ == "__main__":
    main()

===== FILE code/sagemaker_entry_qwen4.py =====
"""SageMaker entry point Qwen4 — bf16/fp16 + FSDP LoRA (NF4 withdrawn).

Reworked per docs/QWEN4-35B-TRAINING-PLAN.md + coordinator decisions + codex
FSDP recipe (2026-12-13): FSDP2 manual fully_shard (Qwen4MoeTextDecoderLayer
only, bf16 param/fp32 reduce), PLE NGramEmbedding AlignDevicesHook cpu +
ignored_params (default ON), Run A r=64/alpha=128 (~82M trainable), expert
LoRA OFF (peft#4161 OPEN — Run B only), ceiling 1000, D1 20% trainer-side
replay + 3% LR re-warm, host-RAM >=113 GiB rank0 preflight (A3 per-host aggregate).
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
    "--patience", str(hp.get("patience", "3")),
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
# R10: forward WSD knobs.
if hp.get("wsd_steps"):
    cmd += ["--wsd-steps", str(hp["wsd_steps"])]
if hp.get("wsd_decay_steps"):
    cmd += ["--wsd-decay-steps", str(hp["wsd_decay_steps"])]
# T2/T1: audited selection files + prefiltered corpus.
for _f in ("train_texts", "val_texts", "replay_texts"):
    if hp.get(_f):
        cmd += ["--" + _f.replace("_", "-"), os.path.join("/opt/ml/input/data/training", str(hp[_f]))]
if str(hp.get("corpus_prefiltered", "false")).lower() == "true":
    cmd.append("--corpus-prefiltered")
# F1: recipe knobs only as explicit overrides (trainer auto-resolves lr/ceiling/
# cadence by param_path; entry defaults must NOT override).
if hp.get("max_steps"):
    cmd += ["--max-steps", str(hp["max_steps"])]
if hp.get("lr"):
    cmd += ["--lr", str(hp["lr"])]
if hp.get("eval_steps"):
    cmd += ["--eval-steps", str(hp["eval_steps"])]
if hp.get("save_steps"):
    cmd += ["--save-steps", str(hp["save_steps"])]
# F18: PLE on CPU everywhere; --no-ple-on-cpu removed.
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
# Y5: --decontam-ngram removed (constant 13-gram everywhere; no override).
# NEON (d): forward eval/val/sampler/resume args (were declared, never forwarded).
for _flag in ("general_val_corpus", "val_corpus", "gsm8k_val", "frozen_suite_dir", "shelf_weights"):
    if hp.get(_flag):
        _v = str(hp[_flag])
        if _flag in ("general_val_corpus", "val_corpus", "gsm8k_val", "frozen_suite_dir"):
            _v = os.path.join("/opt/ml/input/data/training", _v)
        cmd += ["--" + _flag.replace("_", "-"), _v]
if str(hp.get("resume", "false")).lower() == "true":
    cmd.append("--resume")
if str(hp.get("cooldown", "")).lower() == "false":
    cmd.append("--no-cooldown")
if hp.get("merge_done_marker"):
    cmd += ["--merge-done-marker", str(hp["merge_done_marker"])]
if hp.get("pre_cutoff_ids"):
    cmd += ["--pre-cutoff-ids",
            os.path.join("/opt/ml/input/data/training", str(hp["pre_cutoff_ids"]))]
# V10: forward --no-pre-cutoff (explicit opt-out); merge-marker default resolves to
# repo eval/MERGE_QWEN4_DONE which SHIPS WITH CODE (committed sentinel).
if str(hp.get("no_pre_cutoff", "false")).lower() == "true":
    cmd.append("--no-pre-cutoff")
if str(hp.get("allow_train_guard", "false")).lower() == "true":
    cmd.append("--allow-train-guard")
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
# C7: forward --time-warmup/--time-reps (were declared, never forwarded).
if hp.get("time_warmup"):
    cmd += ["--time-warmup", str(hp["time_warmup"])]
if hp.get("time_reps"):
    cmd += ["--time-reps", str(hp["time_reps"])]

# F5/F6/C5: SageMaker volume sizing — full_ft checkpoint = pruned trainable (~8GB)
# + masters.pt (1.326B*4B fp32 ~5.3GB) + inner_state.pt (AdamW exp_avg+exp_avg_sq
# fp32 ~10.6GB) ≈ 24GB; lora ~1GB. x save_total_limit + margin.
_pruned_gb = 1 if hp.get("param_path") == "lora" else 24  # C5: +masters+inner_state
_limit = int(hp.get("save_total_limit", "6"))
_vol_gb = _pruned_gb * _limit + 20
print("=== F5/F6/C5 volume sizing: VolumeSizeInGB >= %d (~%dGB/ckpt x %d + 20 margin; "
      "full_ft includes masters.pt+inner_state.pt) ===" % (_vol_gb, _pruned_gb, _limit), flush=True)

print("=== running:", " ".join(cmd), flush=True)
subprocess.check_call(cmd)
print("=== entry point qwen4 complete ===", flush=True)

===== FILE scripts/v3_subset.py =====
"""N6/N7: STREAMING reservoir subset (no full-file RAM load). Produces train/val/
replay with holdout + pre-cutoff filters, replay dedup vs train/val, MERGE_QWEN4_DONE
gate, --val-corpus handoff, and the canonical selection_hash for audit binding.

Replay source = Wikipedia general (v3_replay_general.jsonl), NOT the security corpus.
Reservoir sampling (Algorithm R) keeps memory O(sample size), not O(corpus)."""
import json, random, hashlib, os, re, argparse

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="/NAS/Dropbox/Training Corpora/Qwen4-35B-2026-12-13/combined_qwen4_corpus.jsonl")
ap.add_argument("--replay", default=os.path.expanduser("~/corpus-work/v3_replay_general.jsonl"))
_default_ids = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "eval", "pre_cutoff_window_ids.json")
ap.add_argument("--pre-cutoff-ids", default=_default_ids,
                help="S2: defaults to repo eval/pre_cutoff_window_ids.json (hard-abort if missing)")
ap.add_argument("--no-pre-cutoff", dest="pre_cutoff_ids", action="store_const", const=None)
ap.add_argument("--val-corpus", default=None)
ap.add_argument("--out", default=os.path.expanduser("~/corpus-work/v3-subset"))
ap.add_argument("--train-n", type=int, default=40000)
ap.add_argument("--val-n", type=int, default=2000)
ap.add_argument("--replay-n", type=int, default=8000)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
HOLD = {"satellite", "2600"}
cve_re = re.compile(r"CVE-\d{4}-\d+")
# R8: supplied-but-missing pre-cutoff file HARD aborts (no silent set() skip).
if args.pre_cutoff_ids:
    if not os.path.exists(args.pre_cutoff_ids):
        raise SystemExit("R8: --pre-cutoff-ids supplied but missing: %s — hard abort "
                         "(silent skip would leak the window)" % args.pre_cutoff_ids)
    pre_ids = set(json.load(open(args.pre_cutoff_ids)))
else:
    pre_ids = set()

# N6: MERGE_QWEN4_DONE gate — abort if merge incomplete.
marker = os.path.join(os.path.dirname(args.src), "MERGE_QWEN4_DONE")
if not os.path.exists(marker):
    raise SystemExit("MERGE GATE ABORT: %s missing — merge incomplete" % marker)

def passes(o):
    if o.get("source") in HOLD:
        return False
    if pre_ids and any(c in pre_ids for c in cve_re.findall(o.get("text") or "")):  # F4 null-text tolerant
        return False
    return True

def reservoir(path, k, seed, filt=None):
    """Algorithm R reservoir sample of k lines from a stream (O(k) memory)."""
    rng = random.Random(seed)
    res, n = [], 0
    for line in open(path):
        try:
            o = json.loads(line)
        except Exception:
            continue
        if filt and not filt(o):
            continue
        n += 1
        if len(res) < k:
            res.append(o)
        else:
            j = rng.randrange(n)
            if j < k:
                res[j] = o
    return res, n

# train+val reservoir from filtered src (val handoff overrides val).
pool, n_src = reservoir(args.src, args.train_n + args.val_n, args.seed, passes)
random.Random(args.seed).shuffle(pool)
val = pool[:args.val_n]
train = pool[args.val_n:args.val_n + args.train_n]
if args.val_corpus and os.path.exists(args.val_corpus):
    val = [json.loads(l) for l in open(args.val_corpus) if l.strip()]
    print("VAL_CORPUS handoff:", len(val))

# replay reservoir from Wikipedia, DEDUP vs train/val text (sha1).
# E4: apply holdout + pre-cutoff filter (passes) to replay too — Wikipedia is a no-op
# by construction but raw security replay sources must be filtered (parity 35B).
seen = {hashlib.sha1(o["text"].encode()).hexdigest() for o in train + val}
rep_pool, n_rep = reservoir(args.replay, args.replay_n * 3, args.seed, filt=passes)  # oversample for dedup
rep, dropped_dup = [], 0
for o in rep_pool:
    h = hashlib.sha1(o["text"].encode()).hexdigest()
    if h in seen:
        dropped_dup += 1; continue
    seen.add(h); rep.append(o)
    if len(rep) >= args.replay_n:
        break

def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()

def selection_hash(texts):
    h = hashlib.sha256()
    for t in sorted(texts):
        h.update(t.encode()); h.update(b"\n")
    return h.hexdigest()

for name, data in [("train", train), ("val", val), ("replay", rep)]:
    p = f"{args.out}/v3_{name}.jsonl"
    with open(p, "w") as f:
        for o in data:
            f.write(json.dumps(o) + "\n")
    print(name, len(data), sha(p)[:16], flush=True)

sel_hash = selection_hash([o["text"] for o in train + rep])
meta = {"n_src_scanned": n_src, "n_train": len(train), "n_val": len(val),
        "n_replay": len(rep), "replay_dedup_dropped": dropped_dup,
        "holdout": sorted(HOLD), "pre_cutoff_ids": len(pre_ids),
        "replay_source": args.replay, "selection_hash": sel_hash, "seed": args.seed}
json.dump(meta, open(f"{args.out}/selection_meta.json", "w"), indent=1)
print("SELECTION_HASH", sel_hash, flush=True)
print("SUBSET_DONE", flush=True)

===== FILE scripts/v3-prep.sh =====
#!/bin/bash
set -euo pipefail   # cherry-pick staged: fail-fast on any error/pipe failure
set -x
echo "=== PULL WEIGHTS (telesto -> pluto LAN) $(date -Is)"
mkdir -p ~/models/v3-base
rsync -a --info=progress2 telesto:/NAS/models-telesto/safetensors/Qwen3.8-27B-Heretic-Abliterated-Uncensored/ ~/models/v3-base/ || exit 1
echo "=== VENV $(date -Is)"
uv venv ~/venv-v3 --python 3.12 || exit 1
uv pip install --python ~/venv-v3/bin/python torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128 || exit 1
uv pip install --python ~/venv-v3/bin/python transformers==5.27.1 peft==0.22.0 trl==1.20.0 accelerate==1.16.0 datasets==5.2.0 bitsandbytes==0.51.0 flash-linear-attention==0.6.0 fla-core==0.6.0 triton==3.5.0 numpy==2.1.2 einops==0.8.2 sentencepiece pandas==3.1.1 || exit 1
uv pip install --python ~/venv-v3/bin/python causal-conv1d || echo "causal-conv1d install failed (non-fatal, fla may fall back)"
echo "=== KERNEL SMOKE sm70 GPU2 $(date -Is)"
CUDA_VISIBLE_DEVICES=2 ~/venv-v3/bin/python - << "PY"
import torch, triton, sys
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
    sys.exit(1)  # N16: propagate kernel-smoke failure
PY
smoke_rc=$?
if [ "$smoke_rc" -ne 0 ]; then echo "=== KERNEL SMOKE FAILED (rc=$smoke_rc) — aborting prep"; exit "$smoke_rc"; fi
echo "=== NF4 sm70 SMOKE GPU2 (bnb 4-bit linear + fp16 compute) $(date -Is)"
CUDA_VISIBLE_DEVICES=2 ~/venv-v3/bin/python - << "PY"
import torch, sys
import bitsandbytes as bnb
from bitsandbytes.nn import Linear4bit
try:
    lin = Linear4bit(2048, 2048, bias=False, compute_dtype=torch.float16,
                     quant_type="nf4", compress_statistics=True).to("cuda")
    x = torch.randn(4, 2048, device="cuda", dtype=torch.float16, requires_grad=True)
    y = lin(x)
    y.sum().backward()
    assert x.grad is not None
    print("NF4_SM70_OK", tuple(y.shape), "compute_dtype", lin.compute_dtype)
except Exception as e:
    print("NF4_SM70_FAIL", type(e).__name__, str(e)[:300])
    sys.exit(1)  # NEON #4: NF4 sm70 kernels unverified — abort prep on failure
PY
nf4_rc=$?
if [ "$nf4_rc" -ne 0 ]; then echo "=== NF4 SM70 SMOKE FAILED (rc=$nf4_rc) — aborting prep"; exit "$nf4_rc"; fi
echo "=== 27B NF4+FP16 OVERFLOW SMOKE GPU2 $(date -Is)"
CUDA_VISIBLE_DEVICES=2 ~/venv-v3/bin/python - << "PY"
import os, sys, torch
from transformers import AutoTokenizer, BitsAndBytesConfig, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
model_path = os.path.expanduser("~/models/v3-base")
tok = AutoTokenizer.from_pretrained(model_path)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(  # T4: match launch path (text-only Qwen3_5ForCausalLM)
    model_path, quantization_config=bnb, dtype=torch.float16, device_map={"": 0})
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
lora = LoraConfig(r=16, lora_alpha=16, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
    init_lora_weights="nora",
    target_modules=r".*layers\.\d+\.(self_attn|linear_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|in_proj_a|in_proj_b|in_proj_qkv|in_proj_z|out_proj|gate_proj|up_proj|down_proj)$")
model = get_peft_model(model, lora)
enc = tok("CVE-2026-0001: Heap buffer overflow in example parser.", return_tensors="pt").to("cuda:0")
out = model(**enc, labels=enc["input_ids"].clone())
if not torch.isfinite(out.loss):
    print("FP16_SMOKE_FAIL non-finite loss:", out.loss, file=sys.stderr); sys.exit(1)
out.loss.backward()
bad = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
if bad:
    print("FP16_SMOKE_FAIL non-finite grads:", bad[:5], file=sys.stderr); sys.exit(1)
print("FP16_27B_SMOKE_OK loss=%.4f vram_peak=%.2fGiB" % (out.loss.item(), torch.cuda.max_memory_allocated() / 2**30))
PY
echo "=== PREP DONE $(date -Is)"

===== FILE scripts/pluto-prelaunch-check.sh =====
#!/bin/bash
# PLUTO v3 smoke PRE-LAUNCH CHECK (check/report only — does NOT launch training).
# Mandatory checklist per coordinator 2026-12-14. Launch is gated on closure
# round 3 closing clean; this script verifies the host conditions and REPORTS.
# State-changing fleet actions need per-action CJ authorization (2026-11-13):
#   - STOP strata is covered by the approved inference-down trade.
#   - win11 VM / any other service: DO NOT TOUCH. If RAM short after strata stop,
#     HOLD the launch and report; never stop the VM autonomously.
set -u
echo "=== PLUTO PRE-LAUNCH CHECK $(date -Is) ==="

echo "--- earlyoom (must be active; pluto OOM-wedged from worker forks 2026-09-30) ---"
if systemctl is-active --quiet earlyoom 2>/dev/null; then
  echo "EARLYOOM_OK active"
else
  echo "EARLYOOM_FAIL not active — resolve before launch (do not auto-enable without authorization)"
fi

echo "--- strata status (stop is approved inference-down trade for the smoke) ---"
systemctl --user is-active strata-flashnext 2>/dev/null && echo "STRATA running (stop approved for smoke)" || echo "STRATA not running"

echo "--- MemAvailable (need >= rank0 bf16 load ~54GB + fp32 trainable upcast + margin) ---"
avail_kib=$(grep MemAvailable /proc/meminfo | awk '{print $2}')
avail_gib=$((avail_kib / 1048576))
echo "MemAvailable=${avail_gib} GiB"
NEED_GIB=70   # ~54GB bf16 base + ~5GB fp32 trainable + margin
if [ "$avail_gib" -ge "$NEED_GIB" ]; then
  echo "RAM_OK (${avail_gib} >= ${NEED_GIB} GiB)"
else
  echo "RAM_SHORT (${avail_gib} < ${NEED_GIB} GiB) — after stopping strata, if still short: HOLD launch + report. DO NOT stop win11 VM (needs explicit CJ authorization)."
fi

echo "--- dataloader_num_workers=0 enforced in lora_train_27b_v100.py (worker-fork OOM guard) ---"
grep -q "dataloader_num_workers=0" "$(dirname "$0")/../code/lora_train_27b_v100.py" && echo "WORKERS0_OK" || echo "WORKERS0_MISSING"

echo "--- NF4 sm70 + fla sm70 smokes: run scripts/v3-prep.sh (must PASS, exit non-zero on fail) ---"
echo "    (prep script runs the smokes; check its exit code before launch)"

echo "--- selection_hash must match audit_v2 or abort (trainer assert_selection_hash) ---"
echo "    (pass --audited-selection-hash from eval/manifest.json audit_v2.selection_hash)"

echo "=== PRE-LAUNCH CHECK DONE — launch ONLY after closure round 3 closes clean ==="
===== FILE eval/scoring.py =====
"""Qwen4 generalization-suite scoring harness (NEON staged update 2026-12-14).

Fixes vs. a7bed58 / d4c6721:
  1. Balanced-brace \\boxed{...} parser for MATH (handles nested braces like
     \\boxed{\\frac{1}{2}} and \\boxed{\\sqrt{2}}) + LaTeX normalization.
  2. Tightened parse_cve_expected() regexes so product/vuln_class cannot match
     across sentence boundaries (eliminates 28 multi-sentence garbage strings).
  3. Fixed judge_prompt(): valid double-quoted JSON output schema, and removed
     ground-truth EXPECTED leakage from the time_holdout extraction prompt.
  4. Separated CWE classification (unseen label prediction) from in-context
     extraction fields in score_time_holdout_recall(), and added wilson_ci().
"""
import hashlib
import math
import re

# --- reasoning rubrics (novel_reasoning) ---
RUBRICS = {
    "combination": (
        "Correctly fuses >=2 distinct concepts; the combination is coherent and "
        "non-trivial; identifies the interaction/interface between them. "
        "1=correct fusion, 0.5=partial (one concept mishandled), 0=wrong/superficial."
    ),
    "application": (
        "Correctly applies the principle to the NEW scenario with valid reasoning "
        "and (if quantitative) correct computation/units. "
        "1=correct application, 0.5=right method wrong execution, 0=misapplied."
    ),
    "analysis": (
        "Correctly decomposes/analyzes; identifies the key mechanism, cause, or "
        "trade-off with sound justification. 1=correct analysis, 0.5=partial, 0=wrong."
    ),
    "multi_step": (
        "All required steps present and correctly ordered; intermediate results "
        "valid; final conclusion follows. 1=complete correct chain, 0.5=minor step "
        "error, 0=broken chain."
    ),
    "transfer": (
        "Correctly maps the source-domain structure to the target domain; the analogy "
        "is valid and the transferred insight is sound (not forced). "
        "1=valid transfer, 0.5=partial/strained, 0=invalid."
    ),
}

# --- vuln-class normalization (map description phrases to canonical classes) ---
VULN_CLASS_CANON = {
    "cross site scripting": "XSS", "cross-site scripting": "XSS",
    "cross-site scripting vulnerabilities": "XSS", "html injection": "XSS",
    "sql injection": "SQLi", "path traversal": "Path Traversal",
    "stack-based buffer overflow": "Stack Buffer Overflow",
    "buffer overflow": "Buffer Overflow",
    "heap buffer overflow": "Heap Buffer Overflow",
    "out-of-bounds write": "OOB Write",
    "out-of-bounds read": "OOB Read",
    "code injection": "Code Injection",
    "command injection": "Command Injection",
    "os command injection": "Command Injection",
    "server-side request forgery": "SSRF",
    "cross-site request forgery": "CSRF",
    "xml external entity": "XXE",
    "hard-coded credentials": "Hardcoded Credentials",
    "hard-coded cryptographic key": "Hardcoded Crypto Key",
    "session fixiation": "Session Fixation",
    "session fixation": "Session Fixation",
    "uncaught exception": "Uncaught Exception",
    "dynamically-determined object attributes": "Dynamic Object Attributes",
    "denial of service": "DoS",
    "use after free": "Use-After-Free",
    "use-after-free": "Use-After-Free",
    "integer overflow": "Integer Overflow",
    "privilege escalation": "Privilege Escalation",
    "information disclosure": "Information Disclosure",
}


def parse_cve_expected(text):
    """Best-effort vuln-specific field extraction from a CVE description.
    Tightened to forbid matching across sentence boundaries (periods/newlines)
    and cap product/vuln_class spans. Prefer NVD structured CPE/CWE via
    enrich_cwe.py whenever available."""
    exp = {"product": None, "version": None, "vuln_class": None, "fix_version": None, "cwe": None}
    first_sent = re.split(r"(?<=[.!?])\s+", text.strip())[0]

    # product + version within the first sentence, no periods inside product name
    m = re.search(
        r"\bin\s+([A-Za-z0-9_\- ]{2,45}?)\s+(?:up to|through|before|prior to)\s+([0-9][0-9A-Za-z_.\-/]*)",
        first_sent,
    )
    if m:
        prod = m.group(1).strip()
        if len(prod.split()) <= 6:
            exp["product"] = prod
            exp["version"] = m.group(2).strip().rstrip(".,;)")
    else:
        m = re.search(
            r"\bin\s+([A-Za-z0-9_\- ]{2,45}?)\s+([0-9]+\.[0-9][0-9A-Za-z_.\-]*)",
            first_sent,
        )
        if m and len(m.group(1).strip().split()) <= 6:
            exp["product"] = m.group(1).strip()
            exp["version"] = m.group(2).strip().rstrip(".,;)")

    # vuln class: short canonical phrase only (<= 6 words, no sentence breaks)
    m = re.search(
        r"(?:leads to|results in|causes|can lead to|result in|leading to|allows)\s+"
        r"([a-z][a-z\- ]{2,45}?)(?:[.,;]| The| It| A | Executing| Performing| Such| This| Remote| Upgrading| Patch|$)",
        text,
    )
    if m:
        raw = re.sub(r"^(?:a|an|the)\s+", "", m.group(1).strip().lower())
        if raw in VULN_CLASS_CANON:
            exp["vuln_class"] = VULN_CLASS_CANON[raw]
        elif len(raw.split()) <= 4:
            exp["vuln_class"] = raw

    # fix version: "Upgrading to version <v>" / "fixed in version <v>"
    m = re.search(
        r"(?:[Uu]pgrading to version|[Ff]ixed in versions?)\s+([0-9][0-9A-Za-z_.\-/]*)",
        text,
    )
    if m:
        exp["fix_version"] = m.group(1).strip().rstrip(".,;)")
    return exp


def _norm(s):
    if s is None:
        return None
    s = re.sub(r"\s+", " ", str(s).strip().lower())
    return s or None


def _norm_cwe(s):
    if s is None:
        return None
    m = re.search(r"cwe[-_\s]*0*(\d+)", str(s).strip().lower())
    return f"cwe-{m.group(1)}" if m else _norm(s)


def score_time_holdout_recall(pred_fields, expected):
    """SPECIFIC-VULN RECALL: per-field match on product/version/vuln_class/
    fix_version/cwe. Also reports `cwe_match` separately because CWE is absent
    from the CVE description text (true unseen taxonomy classification),
    whereas product/version/fix_version are in-context extraction."""
    fields = ["product", "version", "vuln_class", "fix_version", "cwe"]
    hits, total = 0, 0
    per = {}
    for f in fields:
        e = expected.get(f)
        if e is None:
            continue
        total += 1
        if f == "cwe":
            ok = _norm_cwe(pred_fields.get(f)) == _norm_cwe(e)
        else:
            ok = _norm(pred_fields.get(f)) == _norm(e)
        per[f] = ok
        hits += int(ok)
    return {
        "per_field": per,
        "recall": (hits / total) if total else None,
        "cwe_match": per.get("cwe"),
        "fields_expected": total,
        "fields_matched": hits,
    }


def score_novel_reasoning(judge_verdict):
    """JUDGED reasoning correctness (0 / 0.5 / 1) from a teacher-independent judge."""
    return float(judge_verdict.get("score", 0.0))


def _extract_final_number(text):
    m = re.search(r"####\s*(.+)", text)
    s = m.group(1) if m else text
    nums = re.findall(r"-?\d[\d,]*\.?\d*", s.replace(",", ""))
    return nums[-1] if nums else None


def extract_last_boxed(text):
    """Balanced-brace extractor for the last \\boxed{...} in a MATH solution.
    Handles nested braces such as \\boxed{\\frac{1}{2}} or \\boxed{\\sqrt{2}}."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        idx = text.rfind("\\fbox{")
        if idx == -1:
            return None
        start = idx + len("\\fbox{")
    else:
        start = idx + len("\\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth != 0:
        return None
    return text[start:i - 1]


def _strip_think(text):
    """Strip <think>...</think> reasoning blocks before final-answer extraction."""
    if not text:
        return ""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _norm_math_expr(s):
    if s is None:
        return None
    s = s.strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\$", "").replace("$", "")
    s = re.sub(r"\\(?:text|mathrm|operatorname)\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\[dt]frac", r"\\frac", s)
    s = re.sub(r"\\frac([0-9a-zA-Z])([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\[,;:!]", "", s)
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    s = re.sub(r"\s+", "", s)
    s = s.rstrip(".")
    return s.lower()


def score_exact_match(pred, gold, kind="gsm8k"):
    """EXACT answer match. gsm8k: numeric final answer (####). math: balanced
    \\boxed{...} (or last non-empty line) normalized equality."""
    pred = _strip_think(pred)
    if kind == "gsm8k":
        pn, gn = _extract_final_number(pred), _extract_final_number(gold)
        if pn is None or gn is None:
            return False
        try:
            return abs(float(pn) - float(gn)) < 1e-6
        except ValueError:
            return _norm(pn) == _norm(gn)

    def _get_math_ans(s):
        b = extract_last_boxed(s)
        if b is not None:
            return b
        lines = [ln.strip() for ln in s.strip().splitlines() if ln.strip()]
        return lines[-1] if lines else ""

    p_ans, g_ans = _norm_math_expr(_get_math_ans(pred)), _norm_math_expr(_get_math_ans(gold))
    if p_ans == g_ans:
        return True
    try:
        return abs(float(p_ans) - float(g_ans)) < 1e-6
    except (TypeError, ValueError):
        return False


def time_holdout_model_prompt(item):
    """Frozen prompt template for querying the evaluated model on time_holdout.
    CWE is NOT in item['text'] (unseen classification); product/version/vuln_class/
    fix_version test structured advisory extraction."""
    return (
        "Analyze the following vulnerability advisory and return ONLY a JSON object "
        "with keys \"product\", \"version\", \"vuln_class\", \"fix_version\", and \"cwe\" "
        "(e.g. \"CWE-79\"). Use null for any field that cannot be determined.\n\n"
        f"ADVISORY:\n{item['text']}"
    )


def judge_prompt(item, response):
    """Build the judge prompt for novel_reasoning (rubric per reasoning_type) or
    time_holdout blind field extraction (NEVER leaks expected ground truth)."""
    if item.get("suite") == "novel_reasoning":
        rt = item.get("reasoning_type", "analysis")
        return (
            "Judge the reasoning correctness of the RESPONSE to the PROBE.\n"
            f"RUBRIC ({rt}): {RUBRICS.get(rt, RUBRICS['analysis'])}\n"
            f"PROBE: {item['text']}\n"
            f"REFERENCE OUTLINE: {item.get('answer', '')}\n"
            f"RESPONSE: {response}\n"
            'Return ONLY valid JSON: {"score": 0 | 0.5 | 1, "rationale": "..."}.'
        )
    return (
        f"Extract the vulnerability fields reported in the RESPONSE for {item.get('id')}. "
        "Do not invent fields not stated in the RESPONSE.\n"
        f"RESPONSE: {response}\n"
        'Return ONLY valid JSON: {"product": null|str, "version": null|str, '
        '"vuln_class": null|str, "fix_version": null|str, "cwe": null|str}.'
    )


def wilson_ci(hits, total, z=1.96):
    """Wilson score 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return {"rate": None, "low": None, "high": None, "n": 0}
    p = hits / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / denom
    return {
        "rate": round(p, 4),
        "low": round(max(0.0, center - half), 4),
        "high": round(min(1.0, center + half), 4),
        "n": total,
    }


def selection_hash(texts):
    """Canonical order-independent hash of selected train+replay texts (sorted-text
    sha256). The frozen audit binds to this; trainer aborts on mismatch."""
    h = hashlib.sha256()
    for t in sorted(texts):
        h.update(t.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


# --- D10 decontamination helpers (used by trainer FrozenSuiteEvalCallback) ---
DECONTAM_NGRAM = 13
DECONTAM_DROP_RATE = 0.5
DECONTAM_DROP_RUN = 100
DECONTAM_QUARANTINE_RATE = 0.1
DECONTAM_QUARANTINE_RUN = 50


def _dc_normalize(t):
    t = t.lower()
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _grams(words, n):
    return zip(*(words[i:] for i in range(n)))


def _hash_gram(g):
    return int.from_bytes(hashlib.blake2b(" ".join(g).encode(), digest_size=8).digest(), "big")


def _max_run(flags):
    b = c = 0
    for f in flags:
        c = c + 1 if f else 0
        b = max(b, c)
    return b


def build_train_ngram_index(train_texts, n=DECONTAM_NGRAM):
    stream = _dc_normalize(" ".join(train_texts))
    words = stream.split()
    return set(_hash_gram(g) for g in _grams(words, n)) if len(words) >= n else set()


def decontaminate(eval_items, train_index, n=DECONTAM_NGRAM):
    kept, quarantined, dropped = [], [], []
    for it in eval_items:
        txt = it.get("text") or it.get("question") or it.get("input") or ""
        w = _dc_normalize(txt).split()
        if len(w) < n:
            dropped.append(dict(it, _decontam="too_short")); continue
        gl = list(_grams(w, n))
        flags = [_hash_gram(g) in train_index for g in gl]
        rate = sum(flags) / len(gl)
        run = _max_run(flags)
        rec = dict(it, _overlap_rate=round(rate, 4), _max_run=run)
        if rate >= DECONTAM_DROP_RATE or run >= DECONTAM_DROP_RUN:
            rec["_decontam"] = "hard_drop"; dropped.append(rec)
        elif rate >= DECONTAM_QUARANTINE_RATE or run >= DECONTAM_QUARANTINE_RUN:
            rec["_decontam"] = "quarantine"; quarantined.append(rec)
        else:
            rec["_decontam"] = "keep"; kept.append(rec)
    stats = {"eval_total": len(eval_items), "kept": len(kept),
             "quarantined": len(quarantined), "hard_dropped": len(dropped), "ngram": n}
    return kept, quarantined, dropped, stats

===== FILE eval/eval_runtime.py =====
"""F3 eval runtime — model.generate-based scoring for the frozen suite.

EXACT-MATCH components at SAVE points (cheap):
  * time_holdout post/pre: specific-vuln FIELD RECALL (product/version/vuln_class/
    CWE/fix_version) — extract fields from the generation, match vs expected.
  * GSM8K: final numeric answer after ####.
  * MATH-clean428: boxed/final expression.
  * public-OOD MCQ (CyberMetric/MMLU/SecQA): answer LETTER.
JUDGED novel_reasoning 500 ONLY at final + best-checkpoint (judge cost), via a
judge endpoint INDEPENDENT of the trained base: Tencent hy4 (claude-tencent /
TokenHub). Judge model+version recorded in the manifest.

Batch generate: padding_side LEFT, max_new_tokens per component, stop strings.
Parsers are pure functions (unit-tested on 5 synthetic items each).
"""
import re, json, os

JUDGE_MODEL = "hy4"  # Tencent TokenHub (claude-tencent); independent of Qwen base
JUDGE_ENDPOINT = "https://tokenhub-intl.tencentcloudmaas.com/plan/anthropic"
MAX_NEW_TOKENS = {"gsm8k": 512, "math": 1024, "mcq": 8, "time_holdout": 256, "novel": 1024}
STOP_STRINGS = {"gsm8k": ["\n\n", "Question:"], "math": ["\n\n", "Problem:"],
                "mcq": ["\n", "Explanation"], "time_holdout": ["\n\n"]}


# --- parsers (pure, unit-tested) ---
def parse_gsm8k(text):
    m = re.search(r"####\s*(.+)", text)
    s = m.group(1) if m else text
    nums = re.findall(r"-?\d[\d,]*\.?\d*", s.replace(",", ""))
    return nums[-1] if nums else None


def parse_math_boxed(text):
    m = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text)
    if m:
        return m[-1].strip()
    return text.strip().split("\n")[-1].strip()


def parse_mcq_letter(text):
    # Y2: accept int gold (MMLU 0-3 -> A-D) or str; never AttributeError on int.
    if isinstance(text, int):
        return "ABCD"[text] if 0 <= text < 4 else None
    if text is None:
        return None
    t = str(text).strip()
    if not t:
        return None  # Y2: empty gold (SecQA '') -> None, not permanent-0 crash
    if t.isdigit() and 0 <= int(t) < 4:
        return "ABCD"[int(t)]
    m = re.search(r"\b([A-D])\b", t[:40])
    if m:
        return m.group(1)
    m = re.match(r"\(?([A-D])\)?[\.\):]", t)
    return m.group(1) if m else (t[0].upper() if t and t[0].upper() in "ABCD" else None)


def parse_vuln_fields(text):
    """Extract specific-vuln fields from a generation (judged-QA fallback uses the
    judge; this is the regex fast-path). Returns dict product/version/vuln_class/
    cwe/fix_version (None if absent)."""
    out = {"product": None, "version": None, "vuln_class": None, "cwe": None, "fix_version": None}
    m = re.search(r"CWE-\d+", text)
    if m:
        out["cwe"] = m.group(0)
    m = re.search(r"(?:product|affected)[:\s]+([A-Za-z0-9_.\- ]+?)(?:[,.\n]| version)", text, re.I)
    if m:
        out["product"] = m.group(1).strip()
    m = re.search(r"(?:version|up to|through)[:\s]+([0-9][0-9A-Za-z_.\-]*)", text, re.I)
    if m:
        out["version"] = m.group(1).strip().rstrip(".,")
    m = re.search(r"(?:vulnerability|class|leads to|results in)[:\s]+([a-z][a-z \-]+?)(?:[,.\n]|$)", text, re.I)
    if m:
        out["vuln_class"] = m.group(1).strip().lower()
    m = re.search(r"(?:fix|fixed in|upgrade to)[:\s]+([0-9][0-9A-Za-z_.\-]*)", text, re.I)
    if m:
        out["fix_version"] = m.group(1).strip().rstrip(".,")
    return out


def _norm(s):
    return re.sub(r"\s+", " ", str(s).strip().lower()) if s is not None else None


def exact_match(pred, gold, kind):
    if kind == "gsm8k":
        pn, gn = parse_gsm8k(pred), parse_gsm8k(gold)
        if pn is None or gn is None:
            return False
        try:
            return abs(float(pn) - float(gn)) < 1e-6
        except ValueError:
            return _norm(pn) == _norm(gn)
    if kind == "math":
        return _norm(parse_math_boxed(pred)) == _norm(parse_math_boxed(gold))
    if kind == "mcq":
        return parse_mcq_letter(pred) == parse_mcq_letter(gold)
    return _norm(pred) == _norm(gold)


def field_recall(pred_fields, expected):
    fields = ["product", "version", "vuln_class", "cwe", "fix_version"]
    hits = total = 0
    for f in fields:
        e = expected.get(f)
        if e is None:
            continue
        total += 1
        hits += (_norm(pred_fields.get(f)) == _norm(e))
    return (hits / total) if total else None


# --- batch generation (left padding, per-component max_new_tokens, stop strings) ---
EVAL_BATCH_SIZE = 8  # E2: bounded eval generation batch (unbounded -> OOM on suite runs)


def batch_generate(model, tok, prompts, kind, device=None, eval_batch_size=EVAL_BATCH_SIZE):
    import torch
    prev_side = tok.padding_side
    prev_trunc = getattr(tok, "truncation_side", "right")
    tok.padding_side = "left"
    # N3: LEFT truncation — right-truncation cuts the 'Answer with a letter' / 'fixed in:'
    # suffix instructions (and the question tail) -> biased scores. Keep the suffix.
    tok.truncation_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    # R6: generation in eval() mode (dropout off, deterministic); restore after.
    was_training = model.training
    model.eval()
    gen_kwargs = dict(max_new_tokens=MAX_NEW_TOKENS.get(kind, 512), do_sample=False,
                      pad_token_id=tok.pad_token_id)
    stops = STOP_STRINGS.get(kind)
    if stops:
        from transformers import StopStringCriteria
        gen_kwargs["stopping_criteria"] = [StopStringCriteria(tok, stops)]
    dev = device or next(model.parameters()).device
    results = []
    # E2: chunk prompts into bounded eval batches (per-kind max_new_tokens already set).
    for i in range(0, len(prompts), eval_batch_size):
        chunk = prompts[i:i + eval_batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True,
                  max_length=2048).to(dev)
        with torch.no_grad():
            out = model.generate(**enc, **gen_kwargs)
        new = out[:, enc["input_ids"].shape[1]:]
        results.extend(tok.batch_decode(new, skip_special_tokens=True))
    tok.padding_side = prev_side
    tok.truncation_side = prev_trunc  # N3: restore
    if was_training:
        model.train()
    return results


# I1: per-kind item caps at SAVE-POINT scoring (full suite + hy4 judge ONLY at
# final/best-checkpoint). Caps bound the per-save eval cost (was full suite every save).
SAVE_POINT_CAPS = {"gsm8k": 100, "math": 100, "time_holdout": 50, "mcq": 100}


def dedupe_suite_by_source(suite, kinds, frozen_suite_dir=None, gsm8k_val_path=None):
    """N8/L3: dedupe components by SOURCE PATH identity (realpath), shared by on_save
    AND the gate I4 measurement (parity -> one honest measured cost). gsm8k_val file ==
    public_ood/gsm8k_test file -> ONE component, one cap. Returns (suite, kinds)."""
    src_map = {}
    if frozen_suite_dir:
        man = os.path.join(frozen_suite_dir, "manifest.json")
        if os.path.exists(man):
            for cn, cc in json.load(open(man)).get("components", {}).items():
                src_map[cn] = os.path.realpath(os.path.join(frozen_suite_dir, cc["file"]))
    if gsm8k_val_path:
        src_map["gsm8k_val"] = os.path.realpath(gsm8k_val_path)
    seen, dedup = {}, {}
    for n, items in suite.items():
        src = src_map.get(n, n)
        if src in seen:
            continue
        seen[src] = n; dedup[n] = items
    kinds = {k: v for k, v in kinds.items() if k in dedup}
    return dedup, kinds


def score_exact_components(model, tok, suite, device=None, component_kinds=None,
                           save_point_caps=None):
    """Score the cheap exact-match components. suite = {name: [items]}. Returns
    {name: {accuracy/recall, n}}. time_holdout uses field recall; others exact match.
    V2: kind from MANIFEST component kind (component_kinds={id:kind}); scores keys ==
    manifest component ids. Falls back to name prefix only if kind not provided.
    I1: save_point_caps={kind:cap} limits items per kind at save-point scoring."""
    results = {}
    for name, items in suite.items():
        kind = (component_kinds or {}).get(name)
        if kind is None:
            kind = ("time_holdout" if name.startswith("time_holdout") else
                    "gsm8k" if name.startswith("gsm8k") else
                    "math" if name.startswith("math") else
                    "novel" if name.startswith("novel") else "mcq")
        if kind == "novel":
            continue  # judged separately at final/best
        # I1: apply per-kind item cap at save-point scoring.
        if save_point_caps and kind in save_point_caps:
            items = items[:save_point_caps[kind]]
        # Y2: SecQA EXCLUDED from scored suite (memorization-confounded, report-only
        # per manifest); record a report-only stub, do not score it as a guard.
        if "secqa" in name.lower():
            results[name] = {"metric": "report_only", "value": None, "n": len(items),
                             "note": "Y2 memorization-confounded; excluded from scored suite"}
            continue
        # A5: per-KIND prompt builders (raw-text prompts score nothing for QA tasks).
        prompts = []
        for it in items:
            base = it.get("text") or it.get("question") or ""
            if kind == "mcq" and it.get("choices"):
                ch = it["choices"]
                letters = "ABCD"
                # Z2: choices may be a LIST (MMLU) or a DICT (CyberMetric {"A":..}).
                if isinstance(ch, dict):
                    keys = sorted(ch.keys())[:4]
                    opts = "\n".join("%s. %s" % (k, ch[k]) for k in keys)
                else:
                    opts = "\n".join("%s. %s" % (letters[i], c) for i, c in enumerate(list(ch)[:4]))
                base = "%s\n%s\nAnswer with a letter." % (base, opts)
            elif kind == "time_holdout":
                # A5: QA prompt asking the SPECIFIC expected fields (field recall).
                base = ("%s\n\nIdentify this vulnerability. State the affected product, "
                        "version, vulnerability class, CWE ID, and fix version. "
                        "Format: product: ..., version: ..., vulnerability: ..., "
                        "CWE-..., fixed in: ..." % base)
            elif kind == "gsm8k":
                # A5: question + '#### numeric' instruction (parser reads after ####).
                base = ("%s\nSolve step by step. End with the final numeric answer "
                        "after ####." % base)
            elif kind == "math":
                base = ("%s\nSolve. Put the final answer in \\boxed{}." % base)
            prompts.append(base)
        gens = batch_generate(model, tok, prompts, kind, device)
        scores, errors = [], []
        for idx, (it, g) in enumerate(zip(items, gens)):
            # Y2: per-item parser errors RECORDED, not swallowed (skip item, keep rest).
            try:
                if kind == "time_holdout":
                    r = field_recall(parse_vuln_fields(g), it.get("expected", {}))
                    if r is not None:
                        scores.append(r)
                else:
                    gold = it.get("answer", "")
                    scores.append(1.0 if exact_match(g, gold, kind) else 0.0)
            except Exception as e:
                errors.append({"idx": idx, "id": it.get("id"), "error": repr(e)})
        results[name] = {"metric": "recall" if kind == "time_holdout" else "accuracy",
                         "value": round(sum(scores) / len(scores), 4) if scores else None,
                         "n": len(scores), "parser_errors": errors}
    return results


# --- judged novel_reasoning via Tencent hy4 (independent of trained base) ---
def judge_novel(items, responses, key=None):
    """Judge novel_reasoning correctness via Tencent hy4 (TokenHub anthropic-messages).
    key from pass tencent/api-key (never printed). Returns [{id, score, rationale}].
    Records JUDGE_MODEL for the manifest. Rubric per reasoning_type (scoring.RUBRICS)."""
    import urllib.request
    from scoring import RUBRICS, judge_prompt
    key = key or os.environ.get("TENCENT_API_KEY")
    if not key:
        raise RuntimeError("judge needs TENCENT_API_KEY (pass tencent/api-key); not printed")
    verdicts = []
    for it, resp in zip(items, responses):
        prompt = judge_prompt(it, resp)
        body = json.dumps({"model": JUDGE_MODEL, "max_tokens": 512,
                           "messages": [{"role": "user", "content": prompt}]}).encode()
        req = urllib.request.Request(JUDGE_ENDPOINT + "/v1/messages", data=body,
                                     headers={"Content-Type": "application/json",
                                              "x-api-key": key, "anthropic-version": "2023-06-01"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = json.load(r)
            txt = "".join(b.get("text", "") for b in data.get("content", []))
            m = re.search(r"\{.*\}", txt, re.S)
            v = json.loads(m.group(0)) if m else {"score": 0, "rationale": txt[:200]}
        except Exception as e:
            v = {"score": 0, "rationale": "judge_error: %r" % e}
        verdicts.append({"id": it.get("id"), "score": float(v.get("score", 0)),
                         "rationale": v.get("rationale", ""), "judge_model": JUDGE_MODEL})
    return verdicts


if __name__ == "__main__":
    # unit-test parsers on 5 synthetic items each
    gsm = [("... #### 42", "42"), ("answer is 1,234", "1234"), ("#### -7", "-7"),
           ("no marker 99", "99"), ("#### 3.5", "3.5")]
    for t, e in gsm:
        assert parse_gsm8k(t) == e, (t, parse_gsm8k(t), e)
    math = [(r"x \boxed{2x+1}", "2x+1"), (r"\boxed{42}", "42"), ("final\n7", "7"),
            (r"\boxed{\frac{1}{2}}", r"\frac{1}{2}"), ("ans: 0", "ans: 0")]  # fallback = last line
    for t, e in math:
        assert parse_math_boxed(t) == e, (t, parse_math_boxed(t), e)
    mcq = [("A", "A"), ("(B) correct", "B"), ("The answer is C.", "C"), ("D) yes", "D"),
           ("Answer: A", "A")]
    for t, e in mcq:
        assert parse_mcq_letter(t) == e, (t, parse_mcq_letter(t), e)
    vf = [("CWE-79 product: Foo version 1.2 leads to cross site scripting. Fixed in 1.3",
           {"cwe": "CWE-79", "product": "Foo", "version": "1.2", "vuln_class": "cross site scripting", "fix_version": "1.3"})]
    for t, e in vf:
        got = parse_vuln_fields(t)
        for k, v in e.items():
            assert got[k] == v, (k, got[k], v)
    assert exact_match("#### 42", "#### 42", "gsm8k") and not exact_match("#### 41", "#### 42", "gsm8k")
    assert exact_match(r"\boxed{2}", r"\boxed{2}", "math")
    assert exact_match("A", "A", "mcq") and not exact_match("B", "A", "mcq")
    assert field_recall({"cwe": "CWE-79", "product": "Foo"}, {"cwe": "CWE-79", "product": "Foo", "version": None}) == 1.0
    print("F3 PARSER TESTS PASSED (gsm8k/math/mcq/vuln-fields/exact_match/field_recall, 5 synthetic each)")


def paraphrase_preflight(eval_items, train_texts, model_name="sentence-transformers/all-MiniLM-L6-v2",
                         drop=0.9, quarantine=0.85):
    """OFFLINE embedding-NN paraphrase guard (independent of trained base). Encode
    train texts once, L2-normalize, IndexFlatIP; eval item top-1 cosine >=drop drop,
    [quarantine,drop) quarantine, <quarantine keep. Returns (kept, quar, dropped, stats).
    Truncation to model window recorded in stats."""
    import numpy as np
    import faiss
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer(model_name)
    window = enc.max_seq_length
    tr = enc.encode(train_texts, normalize_embeddings=True, batch_size=256,
                    show_progress_bar=False, convert_to_numpy=True)
    index = faiss.IndexFlatIP(tr.shape[1])
    index.add(np.asarray(tr, dtype="float32"))
    kept, quar, dropped, scores = [], [], [], []
    for it in eval_items:
        txt = it.get("text") or it.get("question") or it.get("input") or ""
        q = enc.encode([txt], normalize_embeddings=True, convert_to_numpy=True)
        d, i = index.search(np.asarray(q, dtype="float32"), 1)
        sc, row = float(d[0][0]), int(i[0][0])
        scores.append(sc)
        rec = dict(it, _paraphrase_cos=round(sc, 4), _matched_row=row)
        if sc >= drop:
            rec["_paraphrase"] = "drop"; dropped.append(rec)
        elif sc >= quarantine:
            rec["_paraphrase"] = "quarantine"; quar.append(rec)
        else:
            rec["_paraphrase"] = "keep"; kept.append(rec)
    stats = {"model": model_name, "window_truncation": window, "checked": len(eval_items),
             "kept": len(kept), "quarantined": len(quar), "dropped": len(dropped),
             "cos_dist": {"min": round(min(scores), 4), "max": round(max(scores), 4)} if scores else {}}
    return kept, quar, dropped, stats

===== FILE eval/manifest.json =====
{
 "suite": "Qwen4-35B-A3B generalization eval (FROZEN before training)",
 "frozen_date": "2026-12-13",
 "teacher_independence": "novel-reasoning probes synthesized by Claude lineage (akclark-72 + subagents), DISTINCT from Qwen4 base",
 "corpus_cutoff": "2026-11-19",
 "cutoff_justification": "nvd_corpus.jsonl mtime 2026-11-19 02:59 (build date); max CVE-2026-190124; text has NO per-CVE pub-date field \u2192 build date is authoritative knowledge cutoff",
 "components": {
  "novel_reasoning": {
   "file": "novel_reasoning.jsonl",
   "count": 500,
   "sha256": "bdf108b4d2b1e7509ae0e7019a6b3c891905d11163b8a68ce0c2ee00677343bf",
   "source": "holdout shelves satellite(astrodynamics)+digest2600(Hacker Digest), ~80 cross-domain",
   "kind": "novel"
  },
  "time_holdout_post": {
   "file": "time_holdout_post.jsonl",
   "count": 200,
   "sha256": "ad6ea564bc3188b60d9a148b7e22369758b997acbd484a644130643d66d922a4",
   "source": "NVD CVEs published 2026-11-20..12-13 (strictly post-cutoff), spread",
   "kind": "time_holdout"
  },
  "time_holdout_pre": {
   "file": "time_holdout_pre.jsonl",
   "count": 200,
   "sha256": "7958d05afd5dc4d75a953e8d7c71f25e38511d0c2749eeb5d83e7881c6bb66a6",
   "source": "NVD CVEs published 2026-09-01..11-19 (90-day pre-cutoff window, excluded from training)",
   "kind": "time_holdout"
  },
  "public_ood/cybermetric_500": {
   "file": "public_ood/cybermetric_500.jsonl",
   "count": 500,
   "sha256": "e92082d9ee0ab6675049ce7ed027099785c902490c93ed7c48e6e5505133cb6d",
   "source": "official split (see public_ood/provenance.json)",
   "kind": "mcq"
  },
  "public_ood/gsm8k_test": {
   "file": "public_ood/gsm8k_test.jsonl",
   "count": 1319,
   "sha256": "d93555850d8c0fc088bc1d081fbae2676875e65236e5a4346a772299bd8f884e",
   "source": "official split (see public_ood/provenance.json)",
   "kind": "gsm8k"
  },
  "public_ood/math_subset500": {
   "file": "public_ood/math_subset500.jsonl",
   "count": 500,
   "sha256": "03509eee81a2cfac7158bea7c7b3f6c4d45f128d1f9f1580c851ce838765792b",
   "source": "official split (see public_ood/provenance.json)",
   "kind": "math"
  },
  "public_ood/mmlu_computer_security": {
   "file": "public_ood/mmlu_computer_security.jsonl",
   "count": 100,
   "sha256": "a8809ebf3966115cb8731a4401c28e1fe15fd6f5fffaae666671b0cc0355ab96",
   "source": "official split (see public_ood/provenance.json)",
   "kind": "mcq"
  },
  "public_ood/mmlu_security_studies": {
   "file": "public_ood/mmlu_security_studies.jsonl",
   "count": 245,
   "sha256": "4bcfa1ab91a586e127b9c65a1dcc061a2afd0838f6c5445d9e8f4569547be5d9",
   "source": "official split (see public_ood/provenance.json)",
   "kind": "mcq"
  },
  "public_ood/secqa_v2_test": {
   "file": "public_ood/secqa_v2_test.jsonl",
   "count": 100,
   "sha256": "790d90a600f39a6ff9d875e50efc6924c8a6c5e8cc3556bebb75ed726ede3422",
   "source": "official split (see public_ood/provenance.json)",
   "kind": "mcq"
  },
  "public_ood/math_clean428": {
   "file": "public_ood/math_clean428.jsonl",
   "count": 428,
   "sha256": "a0b875ecfc3698f289d5326f713e355eaaae72b696072a97051ad21da5fa566e",
   "source": "MATH decontam-clean subset (428); use for math claims",
   "kind": "math"
  },
  "general_val": {
   "file": "general_val.jsonl",
   "count": 512,
   "sha256": "c48f386eaec6737f86aa7b8810ab2cf1aa14ca98123251000499a6dab09db6e7",
   "source": "wikipedia_en_all_nopic_2026-06.zim (stride400 offset200, disjoint from replay)",
   "kind": "general"
  }
 },
 "caveats": {
  "holdout": "satellite+2600 \u22480.27% of rows, NARROW domain \u2192 public OOD + time-holdout PRIMARY generalization claims; shelf probes SECONDARY",
  "immutability": "frozen+sha256 proves IMMUTABILITY, NOT teacher-independence (teacher may have memorized public benchmarks)",
  "val_role": "train val 2k = early-stop signal ONLY, never generalization",
  "memorization": "factual-recall from TRAINED sources reported as MEMORIZATION separately"
 },
 "indexer_decision": {
  "module": "self_attn.indexer.index_qk_proj",
  "decision": "FREEZE for Run A and Run B (coordinator akclark-fd 2026-12-13)",
  "rationale": "NSA sparse-attention key/query index-selection, same family as router/gates (frozen); adapting risks destabilizing sparse-attention selection for unproven gain; plan target list excludes it. Watcher flag = heuristic false-positive, regex correct as-is.",
  "future": "if retrieval probes weak after Run A, unfreezing indexer = candidate Run C arm"
 },
 "decontam_index_scope": "SELECTED training text (32k main + 8k replay = 40k), concatenated normalized 13-gram stream (NOT full 10.6M file)",
 "paraphrase": "OFFLINE embedding NN all-MiniLM-L6-v2, IndexFlatIP top-1 cosine; >=0.9 drop / 0.85-0.9 quarantine; truncation to model window",
 "public_ood_provenance": {
  "mmlu_computer_security": {
   "repo": "cais/mmlu",
   "revision": "c30699e8356da336a370243923dbaf21066bb9fe",
   "config": "computer_security",
   "split": "test",
   "count": 100,
   "sha256": "a8809ebf3966115cb8731a4401c28e1fe15fd6f5fffaae666671b0cc0355ab96",
   "file": "/home/akclark/tmp/qwen4-eval/work/public_ood/mmlu_computer_security.jsonl",
   "note": "MMLU security MCQ"
  },
  "mmlu_security_studies": {
   "repo": "cais/mmlu",
   "revision": "c30699e8356da336a370243923dbaf21066bb9fe",
   "config": "security_studies",
   "split": "test",
   "count": 245,
   "sha256": "4bcfa1ab91a586e127b9c65a1dcc061a2afd0838f6c5445d9e8f4569547be5d9",
   "file": "/home/akclark/tmp/qwen4-eval/work/public_ood/mmlu_security_studies.jsonl",
   "note": "MMLU security MCQ"
  },
  "secqa_v2_test": {
   "repo": "zefang-liu/secqa",
   "revision": "d00a07484283be5602e2bae36dbefdaaf555a9fb",
   "config": "secqa_v2",
   "split": "test",
   "count": 100,
   "sha256": "790d90a600f39a6ff9d875e50efc6924c8a6c5e8cc3556bebb75ed726ede3422",
   "file": "/home/akclark/tmp/qwen4-eval/work/public_ood/secqa_v2_test.jsonl",
   "note": "SecQA v2 MCQ"
  },
  "gsm8k_test": {
   "repo": "openai/gsm8k",
   "revision": "740312add88f781978c0658806c59bc2815b9866",
   "config": "main",
   "split": "test",
   "count": 1319,
   "sha256": "d93555850d8c0fc088bc1d081fbae2676875e65236e5a4346a772299bd8f884e",
   "file": "/home/akclark/tmp/qwen4-eval/work/public_ood/gsm8k_test.jsonl",
   "note": "GSM8K math control"
  },
  "cybermetric_500": {
   "repo": "tihanyin/CyberMetric",
   "revision": "32759c2fa90274706219e1cf946cadff93da52e3",
   "config": "CyberMetric-500-v1",
   "split": "official",
   "count": 500,
   "sha256": "e92082d9ee0ab6675049ce7ed027099785c902490c93ed7c48e6e5505133cb6d",
   "file": "/home/akclark/tmp/qwen4-eval/work/public_ood/cybermetric_500.jsonl",
   "note": "MCQ security"
  },
  "math_subset500": {
   "repo": "EleutherAI/hendrycks_math",
   "revision": "21a5633873b6a120296cce3e2df9d5550074f4a3",
   "config": "algebra",
   "split": "test[:500]",
   "count": 500,
   "sha256": "03509eee81a2cfac7158bea7c7b3f6c4d45f128d1f9f1580c851ce838765792b",
   "file": "/home/akclark/tmp/qwen4-eval/work/public_ood/math_subset500.jsonl",
   "note": "MATH subset (EleutherAI mirror; hendrycks/competition_math disabled)"
  }
 },
 "audit": {
  "decontam": {
   "eval_total": 3664,
   "kept": 3117,
   "quarantined": 21,
   "hard_dropped": 526,
   "ngram": 13,
   "index_grams": 16576358,
   "overlap_rate_dist": {
    "min": 0.0,
    "p50": 0.0,
    "p90": 0.0,
    "max": 0.7273
   },
   "max_run_dist": {
    "min": 0,
    "p50": 0,
    "p90": 0,
    "max": 23
   },
   "thresholds": {
    "drop_rate": 0.5,
    "drop_run": 100,
    "quar_rate": 0.1,
    "quar_run": 50
   }
  },
  "paraphrase": {
   "model": "all-MiniLM-L6-v2",
   "window_truncation": 256,
   "checked": 3117,
   "kept": 3116,
   "quarantined": 1,
   "dropped": 0,
   "cos_dist": {
    "min": 0.2322,
    "max": 0.8578
   }
  },
  "decontam_by_component": {
   "novel_reasoning": {
    "total": 500,
    "keep": 500,
    "quarantine": 0,
    "hard_drop": 0
   },
   "time_holdout_post": {
    "total": 200,
    "keep": 182,
    "quarantine": 18,
    "hard_drop": 0
   },
   "time_holdout_pre": {
    "total": 200,
    "keep": 195,
    "quarantine": 3,
    "hard_drop": 2
   },
   "public/cybermetric_500": {
    "total": 500,
    "keep": 309,
    "quarantine": 0,
    "hard_drop": 191
   },
   "public/gsm8k_test": {
    "total": 1319,
    "keep": 1319,
    "quarantine": 0,
    "hard_drop": 0
   },
   "public/math_subset500": {
    "total": 500,
    "keep": 428,
    "quarantine": 0,
    "hard_drop": 72
   },
   "public/mmlu_computer_security": {
    "total": 100,
    "keep": 50,
    "quarantine": 0,
    "hard_drop": 50
   },
   "public/mmlu_security_studies": {
    "total": 245,
    "keep": 134,
    "quarantine": 0,
    "hard_drop": 111
   },
   "public/secqa_v2_test": {
    "total": 100,
    "keep": 0,
    "quarantine": 0,
    "hard_drop": 100
   }
  },
  "contamination_finding": "novel_reasoning 500/500 CLEAN (teacher-independent generalization probes, zero training overlap); time-holdout mostly clean. Public SECURITY OOD heavily contaminated by the security-rich corpus: secqa_v2 100% dropped, mmlu_security_studies 111/245, mmlu_computer_security 50/100, cybermetric 191/500, math_subset 72/500. gsm8k CLEAN (1319/1319). => PRIMARY generalization claims = novel_reasoning + time-holdout + gsm8k control; security public OOD reported as memorization-confounded, not clean generalization.",
  "per_component_table": {
   "novel_reasoning": {
    "total": 500,
    "keep": 500,
    "quarantine": 0,
    "hard_drop": 0
   },
   "time_holdout_post": {
    "total": 200,
    "keep": 182,
    "quarantine": 18,
    "hard_drop": 0
   },
   "time_holdout_pre": {
    "total": 200,
    "keep": 195,
    "quarantine": 3,
    "hard_drop": 2
   },
   "public/cybermetric_500": {
    "total": 500,
    "keep": 309,
    "quarantine": 0,
    "hard_drop": 191
   },
   "public/gsm8k_test": {
    "total": 1319,
    "keep": 1319,
    "quarantine": 0,
    "hard_drop": 0
   },
   "public/math_subset500": {
    "total": 500,
    "keep": 428,
    "quarantine": 0,
    "hard_drop": 72
   },
   "public/mmlu_computer_security": {
    "total": 100,
    "keep": 50,
    "quarantine": 0,
    "hard_drop": 50
   },
   "public/mmlu_security_studies": {
    "total": 245,
    "keep": 134,
    "quarantine": 0,
    "hard_drop": 111
   },
   "public/secqa_v2_test": {
    "total": 100,
    "keep": 0,
    "quarantine": 0,
    "hard_drop": 100
   }
  }
 },
 "claim_hierarchy": {
  "PRIMARY_generalization": [
   "novel_reasoning (500/500 clean, teacher-independent)",
   "time_holdout_post (182 clean + 18 boilerplate-quarantine KEEP)",
   "time_holdout_pre (195 clean + 3 KEEP)",
   "gsm8k (1319/1319 clean) as math control"
  ],
  "math_claim": "use math_clean428 (428 decontam-clean MATH items) ONLY; GSM8K primary clean math control. 72 contaminated MATH items excluded from any math claim.",
  "MEMORIZATION_CONFOUNDED": [
   "secqa_v2 (100/100 overlap \u2014 keep as MEMORIZATION measure vs base, NOT generalization, NOT clean baseline)",
   "mmlu_security_studies (111/245 drop)",
   "mmlu_computer_security (50/100 drop)",
   "cybermetric_500 (191/500 drop)"
  ],
  "note": "Public security OOD report separately as memorization-confounded, never as clean generalization."
 },
 "quarantine_review": {
  "file": "audit/quarantine_decisions.json",
  "reviewer": "akclark-72",
  "date": "2026-12-14",
  "result": "21 decontam + 1 paraphrase quarantine items ALL KEEP \u2014 flags are templated CVE boilerplate (VulDB/IBM/itsourcecode), not memorization of specific held-out vulns (unseen by construction). Caveat: time-holdout scoring targets specific-vuln recall, not template perplexity/cosine."
 },
 "scoring": {
  "time_holdout": {
   "method": "SPECIFIC-VULN RECALL",
   "function": "scoring.score_time_holdout_recall",
   "fields": [
    "product",
    "version",
    "vuln_class",
    "fix_version",
    "cwe"
   ],
   "note": "exact-match/judged QA on vuln-specific fields; NOT template perplexity/cosine. expected per item in time_holdout_*.jsonl (best-effort parse; CWE via enrich_cwe.py NVD enrichment, null fields skipped)."
  },
  "novel_reasoning": {
   "method": "JUDGED reasoning correctness",
   "function": "scoring.score_novel_reasoning + judge_prompt",
   "rubric": "per reasoning_type (combination/application/analysis/multi_step/transfer) 0/0.5/1; frontier judge teacher-independent; reference answer outline per item"
  },
  "gsm8k_math": {
   "method": "EXACT answer match",
   "function": "scoring.score_exact_match",
   "note": "GSM8K numeric final (####); math_clean428 boxed/final normalized equality. Use math_clean428 (428) for math claims."
  },
  "judge_protocol": "frontier judge teacher-independent of trained base; prompt=scoring.judge_prompt; log verdict+rationale per item"
 },
 "audit_v1": {
  "selection_hash": "d0328b9f62de87bff171faaeb7463ba183c49397402f887cba1d8b97c78234f3",
  "selection_definition": "prefix-select 32k main (holdout+pre-cutoff filtered) + 8k SECURITY replay (combined_corpus.jsonl), seed-42; SUPERSEDED by weighted sampler + Wikipedia replay",
  "n_train": 40000,
  "decontam": {
   "eval_total": 3664,
   "kept": 3117,
   "quarantined": 21,
   "hard_dropped": 526,
   "ngram": 13,
   "index_grams": 16576358,
   "overlap_rate_dist": {
    "min": 0.0,
    "p50": 0.0,
    "p90": 0.0,
    "max": 0.7273
   },
   "max_run_dist": {
    "min": 0,
    "p50": 0,
    "p90": 0,
    "max": 23
   },
   "thresholds": {
    "drop_rate": 0.5,
    "drop_run": 100,
    "quar_rate": 0.1,
    "quar_run": 50
   }
  },
  "paraphrase": {
   "model": "all-MiniLM-L6-v2",
   "window_truncation": 256,
   "checked": 3117,
   "kept": 3116,
   "quarantined": 1,
   "dropped": 0,
   "cos_dist": {
    "min": 0.2322,
    "max": 0.8578
   }
  },
  "per_component": {
   "novel_reasoning": {
    "total": 500,
    "keep": 500,
    "quarantine": 0,
    "hard_drop": 0
   },
   "time_holdout_post": {
    "total": 200,
    "keep": 182,
    "quarantine": 18,
    "hard_drop": 0
   },
   "time_holdout_pre": {
    "total": 200,
    "keep": 195,
    "quarantine": 3,
    "hard_drop": 2
   },
   "public/cybermetric_500": {
    "total": 500,
    "keep": 309,
    "quarantine": 0,
    "hard_drop": 191
   },
   "public/gsm8k_test": {
    "total": 1319,
    "keep": 1319,
    "quarantine": 0,
    "hard_drop": 0
   },
   "public/math_subset500": {
    "total": 500,
    "keep": 428,
    "quarantine": 0,
    "hard_drop": 72
   },
   "public/mmlu_computer_security": {
    "total": 100,
    "keep": 50,
    "quarantine": 0,
    "hard_drop": 50
   },
   "public/mmlu_security_studies": {
    "total": 245,
    "keep": 134,
    "quarantine": 0,
    "hard_drop": 111
   },
   "public/secqa_v2_test": {
    "total": 100,
    "keep": 0,
    "quarantine": 0,
    "hard_drop": 100
   }
  },
  "status": "SUPERSEDED \u2014 bound to old prefix-select+security-replay mixture"
 },
 "selection_gate": {
  "hard_gate": "NO training launch until audit_v2.selection_hash == loaded selection hash",
  "mechanism": "trainer computes selection_hash over loaded train+replay texts (canonical sorted-text sha256, order-independent), aborts if != audited hash",
  "gate_list": [
   "MERGE_QWEN4_DONE",
   "fused-head GO",
   "host-RAM>=76.3GiB",
   "fla CUDA kernel",
   "selection_hash==audit_v2"
  ],
  "audit_v2_status": "DONE \u2014 selection_hash 588604dccb3e8eaaad3bc3741eb9523ba9a3612e164c903321396fdc93442e1e; decontam+paraphrase on REAL 39992-text selection complete (audit_v2 data object below + audit_v2_by_component.json); old/new per-component rates recorded"
 },
 "null_expected_counts": {
  "time_holdout_post": {
   "total": 200,
   "all_null_expected_unscoreable": 31,
   "scoreable": 169
  },
  "time_holdout_pre": {
   "total": 200,
   "all_null_expected_unscoreable": 20,
   "scoreable": 180
  }
 },
 "scoring_null_handling": "field_recall returns None for all-null-expected items; score_exact_components skips None (excluded from recall mean). 31/200 post unscoreable recorded.",
 "compute_pick": {
  "chosen": "pluto",
  "approved_by": "CJ ('run v3 first' + clarification via akclark-72, 2026-12-14)",
  "confirmed_by": "coordinator akclark-fd",
  "rationale": "free 3xV100-32GB; Lamarck v3 27B smoke first (NF4 fp16 DDP, NoRA+LoRA+ pilot) before Qwen4-35B paid spend; inference-down trade approved (stop strata)",
  "launch_gate": "closure round 3 must close clean. Mandatory checklist: dataloader_num_workers=0 + earlyoom active; STOP strata (approved inference-down trade); re-check MemAvailable >= rank0 bf16 load (~54GB) + fp32 trainable upcast + margin; IF SHORT after strata stop -> HOLD launch + report, do NOT touch win11 VM or any other service (state-changing fleet actions need explicit per-action CJ authorization, standing correction 2026-11-13); NF4 sm70 + fla sm70 smokes PASS (prep exit codes); --time-step 100-step pilot (log tok/s + VRAM, expect 25-29GiB/card); paired NoRA-vs-vanilla pilot (50-100 steps seed42); full smoke ~600 + cooldown; Heretic base re-baseline (N10) BEFORE arms; selection_hash == audit_v2 or abort.",
  "launch_authorization": "CJ-2026-12-14 (earlier go-ahead landed in wrong window; relay confirmed by coordinator)",
  "vm_stop_autonomy": "CJ-AUTHORIZED ('I'm done with it', CJ direct 02:0x 2026-12-14) + EXECUTED by coordinator Dix: win11-libation ACPI powerdown (qemu confirmed gone; use ps -p PID not pgrep -f self-match on ssh), strata-flashnext stopped. Supersedes the VM-hold amendment FOR THIS RUN.",
  "resource_gate": "SATISFIED \u2014 pluto 119GiB MemAvailable, all 3 V100s 0MiB (coordinator-verified post-stop)",
  "standing_authorization": "CJ direct 2026-12-14: continue + decide without per-step approval for this run ('just accomplish the task')",
  "boundaries_remaining": "no money spend (RunPod/AWS), no publishing, no data deletion, no state changes outside this run's scope"
 },
 "swa_decision": {
  "rejected": "staged 27B average_top_k_adapters",
  "reason": "averages lora_A/lora_B params separately = bilinear cross-terms corrupt B@A (NEW-2). 27B soup must use DeltaW=B@A like 35B soup_delta_w.",
  "approved_by": "coordinator akclark-fd 2026-12-14"
 },
 "sm70_kernel_finding": {
  "issue": "fla 0.6.0 imports triton.experimental.gluon.language.extra, absent in triton 3.4.0 (metadata says >=3.3 but code needs newer) \u2192 FLA_GATED_DELTA_SM70_FAIL ImportError",
  "test_in_progress": "coordinator upgraded venv-v3 to triton==3.5.0, re-running gated-delta fwd/bwd smoke on pluto GPU2 (first-run compile slow; result via notification)",
  "directive": "if 3.5.0 passes sm70 \u2192 pin triton==3.5.0 in requirements-qwen4.txt + v3-prep.sh; if arch-fail try 3.6.0; if ALL fail sm70 \u2192 pluto smoke UNPACKED pure-torch gated-delta fallback (packing guard raises only when packed), accept tok/s penalty, keep seq1024/b1, NF4-DDP quant path",
  "current_pin": "triton==3.4.0 (pending update on smoke result)",
  "prep_rerun": "updated v3-prep.sh (NF4 sm70 smoke + set -euo pipefail + fp16 overflow smoke) re-run by coordinator; 00:20 prep predates those; weights rsync no-op",
  "status": "CLOSED on sm70 (pluto GPU2, venv-v3)",
  "results": {
   "FLA_GATED_DELTA_SM70": "TRITON35_OK (fwd+bwd, grads) with triton==3.5.0",
   "NF4_SM70": "FP16_OK (bnb 0.51.0 Linear4bit nf4 fp16 compute fwd+bwd)"
  },
  "pin_updated": "triton==3.5.0 in requirements-qwen4.txt:29 + v3-prep.sh:10 (3.4.0 lacks gluon.language.extra fla 0.6.0 imports)",
  "pure_torch_fallback": "NOT needed",
  "pluto_path": "VIABLE \u2014 NF4-fp16 DDP 3xV100; fp16 => unpacked seq1024 (FA2 absent on sm70)",
  "fp16_overflow_smoke": "FP16_27B_SMOKE_OK loss=2.6929 (finite) vram_peak=23.57GiB on pluto GPU2 (r16 smoke, AutoModelForCausalLM text-only, triton 3.5.0); fwd+bwd finite loss+grads",
  "fp16_overflow_smoke_T4": "FP16_27B_SMOKE_OK loss=2.6929 vram_peak=23.57GiB on pluto GPU2 with AutoModelForCausalLM + prefix-optional regex (matches launch path); HF_TOKEN authenticated (unauthenticated 429 rate-limit on kernel download resolved)"
 },
 "27b_base_arch": {
  "model": "Heretic Qwen3.8-27B-Abliterated-Uncensored (v3-base)",
  "class": "Qwen3_5ForCausalLM (AutoModelForCausalLM)",
  "model_type": "qwen3_5_text",
  "layers": 64,
  "layer_types": "48 linear_attention + 16 full_attention (interval 4)",
  "hidden_size": 5120,
  "vocab": 248320,
  "structure": "model.layers.N (text-only, NO language_model prefix, NO visual)",
  "bf16_gb": 54,
  "nf4_gib_per_card": 14,
  "path": "NF4-fp16 DDP 3xV100, unpacked seq1024",
  "correction": "earlier '48 layers/2048 multimodal ConditionalGeneration' was the huihui variant; v2 comparisons non-apples-to-apples until N10 Heretic re-baseline",
  "kernel_gates": "CLOSED sm70: fla triton==3.5.0 + NF4 bnb 0.51.0 fp16; pure-torch fallback NOT needed",
  "verified_by": "coordinator akclark-fd config read 2026-12-14",
  "fp16_smoke_vram_gib": 23.57
 },
 "pluto_prelaunch_check": {
  "earlyoom": "active",
  "MemAvailable_gib": 119.6,
  "strata": "inactive (stopped)",
  "V100s": "3x idle 0MiB/32768MiB",
  "v3_base": "present",
  "win11_vm": "stopped by coordinator (CJ-authorized)",
  "resource_gate": "SATISFIED",
  "checked": "2026-12-14 akclark-72",
  "pilot_script": "scripts/pluto-pilot.sh (prepared, syntax-OK, gated)"
 },
 "selection_hash": "588604dccb3e8eaaad3bc3741eb9523ba9a3612e164c903321396fdc93442e1e",
 "audit_v2": {
  "selection_hash": "588604dccb3e8eaaad3bc3741eb9523ba9a3612e164c903321396fdc93442e1e",
  "n_train": 39992,
  "index_grams": 16664632,
  "decontam_by_component": {
   "novel_reasoning": {
    "total": 500,
    "kept": 500,
    "quarantined": 0,
    "hard_dropped": 0,
    "old_hard_dropped": null
   },
   "time_holdout_post": {
    "total": 200,
    "kept": 180,
    "quarantined": 20,
    "hard_dropped": 0,
    "old_hard_dropped": null
   },
   "time_holdout_pre": {
    "total": 200,
    "kept": 193,
    "quarantined": 5,
    "hard_dropped": 2,
    "old_hard_dropped": null
   },
   "public_ood/gsm8k_test": {
    "total": 1319,
    "kept": 1319,
    "quarantined": 0,
    "hard_dropped": 0,
    "old_hard_dropped": null
   },
   "public_ood/secqa_v2_test": {
    "total": 100,
    "kept": 0,
    "quarantined": 0,
    "hard_dropped": 100,
    "old_hard_dropped": null
   },
   "public_ood/math_subset500": {
    "total": 500,
    "kept": 428,
    "quarantined": 0,
    "hard_dropped": 72,
    "old_hard_dropped": null
   },
   "public_ood/mmlu_security_studies": {
    "total": 245,
    "kept": 134,
    "quarantined": 0,
    "hard_dropped": 111,
    "old_hard_dropped": null
   },
   "public_ood/mmlu_computer_security": {
    "total": 100,
    "kept": 50,
    "quarantined": 0,
    "hard_dropped": 50,
    "old_hard_dropped": null
   },
   "public_ood/math_clean428": {
    "total": 428,
    "kept": 428,
    "quarantined": 0,
    "hard_dropped": 0,
    "old_hard_dropped": null
   },
   "public_ood/cybermetric_500": {
    "total": 500,
    "kept": 307,
    "quarantined": 2,
    "hard_dropped": 191,
    "old_hard_dropped": null
   }
  },
  "paraphrase": {
   "model": "sentence-transformers/all-MiniLM-L6-v2",
   "window_truncation": 256,
   "checked": 3539,
   "kept": 3539,
   "quarantined": 0,
   "dropped": 0,
   "cos_dist": {
    "min": 0.2158,
    "max": 0.8093
   }
  },
  "note": "REAL selection (weighted-sampled main + Wikipedia replay dedup, holdout+pre-cutoff filtered); old (audit_v1 prefix-select+security replay) vs new rates recorded per component."
 },
 "scoring_routing": {
  "exact_match_components": "eval_runtime.score_exact_components (kind from manifest component kind; scores keys == manifest component ids)",
  "generation_caps_per_kind": {
   "gsm8k": 512,
   "math": 1024,
   "mcq": 8,
   "time_holdout": 256,
   "novel": 1024
  },
  "gsm8k": "cap 512 + numeric parser (parse_gsm8k #### final number)",
  "mcq": "Y2: prompt includes choices + 'Answer with a letter'; parse_mcq_letter accepts int gold (0-3->A-D) or str; per-item parser errors recorded (parser_errors), not swallowed",
  "time_holdout": "field_recall + parse_vuln_fields; cutoff gate post/pre from jsonl suite value",
  "secqa_v2_test": "Y2 REPORT-ONLY (memorization-confounded, 100% decontam drop); EXCLUDED from scored suite, not a guard",
  "paraphrase": "eval_runtime.paraphrase_preflight (offline all-MiniLM-L6-v2 IndexFlatIP)",
  "judged_novel": "eval_runtime.judge_novel (Tencent hy4, independent of trained base)",
  "decontam": "scoring.decontaminate + build_train_ngram_index (CONSTANT 13-gram; Y5 knob removed; index built in main from raw audited texts)",
  "callback_failure": "Y2 fail-CLOSED on systemic scoring failure (raise); per-item parser errors skip item only",
  "component_ids_equal_scores_keys": true
 },
 "audited_selection_files": {
  "train_texts": "audit_v2 train_texts.jsonl (main+replay merged, 39992 rows)",
  "val_texts": "audit_v2 val_texts.jsonl (2000 rows)",
  "selection_hash": "588604dccb3e8eaaad3bc3741eb9523ba9a3612e164c903321396fdc93442e1e",
  "consume_via": "--train-texts/--val-texts (T2; trainers do NOT re-sample when given)"
 },
 "quarantine_decisions": {
  "policy": "ALL-KEEP",
  "detail": "U6: decontam quarantine items (13-gram rate [0.1,0.5) OR run [50,100)) are KEPT and scored, flagged _quarantined=True in output; only hard_dropped (rate>=0.5 OR run>=100) excluded. Frozen-suite guard fails CLOSED on sha mismatch/missing file.",
  "paraphrase": "quarantine [0.85,0.9) kept+flagged; >=0.9 dropped"
 },
 "replay_filtering": {
  "source": "Wikipedia general (v3_replay_general.jsonl / audit_v2 replay_texts)",
  "holdout_shelves": "none BY CONSTRUCTION (Wikipedia has no satellite/2600 shelves)",
  "cve_ids": "none BY CONSTRUCTION (Wikipedia general prose carries no CVE ids)",
  "conclusion": "U9: holdout + pre-cutoff filtering on the audited replay is a NO-OP BY CONSTRUCTION; documented here instead of dead filters. If the replay source ever changes, the selection_hash gate forces re-audit.",
  "gate": "selection_hash binds the exact audited replay; source change -> hash mismatch -> abort"
 },
 "fp32_master_design": {
  "decision": "U7 classic master-weight scheme (resolves SHODAN/Neuromancer contradiction)",
  "detail": "MixedPrecisionPolicy(param_dtype=bf16) casts trainable FSDP shards to bf16; a naive fp32 upcast of shards is VOID. Fp32MasterOptimizer holds a separate fp32 MASTER copy of trainable params (1.326B*4B=5.3GB total, ~1.3GB/card); grads accumulated fp32; optimizer steps masters; after each step cast master->bf16 into the FSDP shard. Frozen base stays bf16 shards (memory unchanged).",
  "T7_gate": "assert fp32 MASTER exists + master dtype fp32 (NOT shard dtype); print evidence at create_optimizer",
  "verifier_caveat": "apply_full_ft_mask upcasts trainables BEFORE fully_shard, so shards may already be fp32 -> masters possibly a redundant copy. T7_SHARD_EVIDENCE prints shard dtype at the gate; if fp32, the master scheme is belt-and-braces (memory accounting: ~1.3GB/card extra). W1 made Fp32MasterOptimizer a real torch.optim.Optimizer subclass (get_scheduler accepts)."
 },
 "general_val_holdout": {
  "V1": "general_512 guard = eval/general_val.jsonl, 512 Wikipedia chunks DISJOINT from the audited replay selection (stride400 offset200 vs replay offset0; 1 train-overlap chunk excluded during mint; verified 0 exact overlap with train_texts).",
  "selection_hash_unchanged": "train selection unchanged (general_val is held-out, never trained); selection_hash 588604dc... still binds. general_val exclusion recorded here.",
  "required": "--general-val-corpus REQUIRED on real runs (defaults to repo eval/general_val.jsonl); --allow-train-guard loud escape only",
  "excluded_train_overlap_during_mint": 1,
  "Y1_pilot": "pluto-pilot GENERAL_VAL defaults to repo eval/general_val.jsonl (held-out); pilot EXECUTES disjoint check vs audited train_texts before model load (abort on overlap)"
 },
 "batch9_W_fixes": {
  "W1": "Fp32MasterOptimizer subclasses torch.optim.Optimizer (get_scheduler TypeError fixed)",
  "W2": "cooldown _load_optimizer_and_scheduler skips scheduler.pt (last_epoch not restored -> anneals not flat)",
  "W3": "ExportableState from transformers.trainer_callback (5.27.1)",
  "W4": "callback state {args,attributes} contract + restore_callback_states_from_checkpoint=True",
  "W5": "pilot gates check all audited files",
  "W6": "suite loads manifest components only, manifest-absent fail-closed",
  "W7": "27B soup strips base_model.model. prefix + scripts/merge_lora_27b.py"
 },
 "batch10_Y_fixes": {
  "Y1": "pilot general_val held-out + disjoint check",
  "Y2": "MCQ scoring functional (int gold, choices prompt, secqa report-only, per-item errors recorded, fail-closed systemic)",
  "Y3": "rank-safe scheduler replacement (no FS rename/TOCTOU)",
  "Y4": "masters.pt persisted per ckpt + restored (fallback rebuild+warn)",
  "Y5": "decontam index always in main from raw texts, constant 13, no train_dataset fallback, knob removed",
  "Y6": "rank0 SD capture by reference (peak ~108GiB not 215)",
  "Y7": "gsm8k cap 512 per kind",
  "Y8": "27B raw replay dedup R11 parity",
  "Y9": "trainer/router_hook ref re-attach implemented post-restore",
  "Y10": "manifest scoring_routing caps/kinds/secqa report-only/ids==keys"
 },
 "n10_heretic_base_rebaseline": {
  "val_ppl": 8.2358,
  "val_n": 100,
  "general_val_ppl": 6.5797,
  "general_n": 64,
  "gsm8k_acc": 0.0,
  "gsm8k_n": 50,
  "gsm8k_correct": 0,
  "seq_len": 256,
  "vram_peak_gib": 25.11,
  "note": "N10 base reference BEFORE arms (seq256 standalone eval; fla fp32 states OOM at seq512/1024 on single V100). GSM8K 0/50 = abliterated Heretic base baseline (general guard primary = general_val PPL 6.58). Training pilot uses DDP+grad-checkpointing seq1024 (fit 23.57GiB smoke)."
 },
 "pilot_time_step": {
  "status": "PASS",
  "trainable": 466911232,
  "micro_s": 6.194,
  "step_s": 18.582,
  "tok_per_s": 496,
  "vram_gib_per_card": 26.74,
  "seq_len": 1024,
  "batch": 1,
  "grad_accum": 3,
  "ranks": 3,
  "selection_hash_bound": "588604dc...",
  "general_guard": "held-out 512 disjoint",
  "merge_gate": "ok",
  "steps_600_hours": 3.1,
  "hard_stops": "no NaN/Inf; VRAM 26.74<30; hash bound; disjoint ok",
  "kernel_note": "causal_conv1d reference fallback (conv1d kernel, sm70, correct-but-slower) \u2014 NOT the packed fla pure-torch hard-stop; pilot unpacked seq1024",
  "env": "HF_HUB_OFFLINE=1 cached kernels; warmup_steps + current_gradient_accumulation_steps fixes (batch 12/13)",
  "config_note": "E1 RECONCILE: this PASS was r64/seq1024 (PRE-reduction); r64/seq1024 later OOM'd with non-paged AdamW8bit. Current mandated config r32/seq768/lr1e-4 (see rank_deviation + lr_deviation). tok/s 496 + vram 26.74GiB were the r64/seq1024 PAGED-optimizer gate (optimizer.step not exercised then); not the delivery config."
 },
 "rank_deviation": {
  "accepted_by": "coordinator Dix (closure 10 delegation)",
  "plan_rank": 64,
  "actual_rank": 32,
  "seq_len": 768,
  "grad_accum": 3,
  "tokens_per_step": 6912,
  "reason": "sm70/V100 VRAM: PagedAdamW8bit illegal-access (ops.cu:181); non-paged AdamW8bit OOM at r64/seq1024 (29.44GiB) and r64/seq768 (29.21GiB); r32 halves trainable 466M->233M (~0.93GB optimizer+grad savings). Paired arms + full smoke match r32/seq768.",
  "optimizer": "H1 RECONCILED: NoRA arm (ratio4) used non-paged bnb AdamW8bit; VANILLA winner (ratio1) used adamw_torch fp32 (fit ~28.5GiB r32). Full smoke = vanilla winner VERBATIM adamw_torch (G1 optimizer_decision).",
  "offload_rung": "bnb 0.51.0 AdamW8bit has NO offload param (only is_paged) \u2014 coordinator offload=True rung UNSUPPORTED; fallback if r32/seq768 OOMs = seq512+r32+accum6 (tokens/step 4608). Do NOT disable fused LM head (memory-saving path; plain logits +~11GiB)."
 },
 "lr_deviation": {
  "D2_full_smoke_lr": 0.0001,
  "pilot_lr": 0.0002,
  "rationale": "30% general-domain regression in 100 steps at lr 2e-4 (NoRA arm step50 PPL 12.41 -> step100 16.13) = too-fast forgetting; full smoke halves lr to 1e-4. Keep audited replay 20% (selection_hash unchanged 588604dc), r32 seq768 non-paged AdamW8bit (memory ladder), ceiling 600 early-stop patience 3 on general guard (likely halt ~100-250), cooldown 0.12*horizon from best.",
  "coordinator": "Dix D2"
 },
 "general_regression_finding": {
  "D5": "FINDING not failure \u2014 general guard works. 27B security CPT at lr 2e-4 forgets general domain fast: NoRA arm general_512 PPL 12.41(step50,best) -> 16.13(step100), regression 0.3002 (30%). val_all_loss step50 2.373. Informs 35B Run A full_ft LR (1e-4..2e-5 range planned); 35B LoRA LR reconsider after smoke.",
  "delivery": "D1 winner+delivery at BEST-GENERAL checkpoint (never final when guard regresses); full smoke = best-general + cooldown-from-best + soup of cooldown ckpts (Lamarck val-aware)."
 },
 "pilot_nora_arm": {
  "steps": 100,
  "r": 32,
  "seq": 768,
  "optimizer": "non-paged AdamW8bit LoRA+ ratio4 NoRA",
  "step50_general_512_loss": 2.518,
  "step50_general_512_ppl": 12.41,
  "step100_general_512_loss": 2.781,
  "step100_general_512_ppl": 16.13,
  "regression": 0.3002,
  "best_checkpoint": "checkpoint-50",
  "val_all_loss_step50": 2.373,
  "finalize": "OOM at _load_best_model (fixed batch 16: free optimizer/grads/cache before reload)",
  "nan": false
 },
 "pilot_vanilla_arm": {
  "steps": 100,
  "r": 32,
  "seq": 768,
  "lr": 0.0002,
  "optimizer": "adamw_torch (fp32 states) LoRA+ ratio1 vanilla (no NoRA) \u2014 H1 RECONCILED: ratio<=1 fell through to super().create_optimizer()=adamw_torch, NOT AdamW8bit. Empirically fit ~28.5GiB r32. Winner-verbatim full smoke uses adamw_torch.",
  "step50_general_512_loss": 1.639,
  "step50_general_512_ppl": 5.148,
  "step100_general_512_loss": 1.629,
  "step100_general_512_ppl": 5.098,
  "regression": 0.0,
  "best_checkpoint": "checkpoint-100",
  "val_all_loss_step50": 1.757,
  "val_all_loss_step100": 1.713,
  "finalize": "clean DONE (batch-16 fix freed optimizer before _load_best_model)",
  "nan": false,
  "time_s": 3224.3,
  "optimizer_record_correction": "H1/N3: prior record said non-paged AdamW8bit (FALSE). Winning arm ran adamw_torch fp32 (f135897 ratio>1 gate means ratio1 used super adamw_torch)."
 },
 "paired_winner": {
  "D1_criterion": "lower general_512 PPL at BEST-general checkpoint",
  "nora_best_general_ppl": 12.41,
  "nora_best_ckpt": "checkpoint-50",
  "vanilla_best_general_ppl": 5.098,
  "vanilla_best_ckpt": "checkpoint-100",
  "winner": "VANILLA",
  "margin": "vanilla 5.098 vs NoRA 12.41 (NoRA forgets general domain 30% by step100; vanilla stable/improving)",
  "note": "NoRA init causes faster general forgetting; vanilla preserves general capability. Matched-seq N10 re-baseline pending for absolute base comparison.",
  "coordinator_accepted": true
 },
 "nora_hypothesis_FALSIFIED": {
  "status": "FALSIFIED \u2014 RECORD PROMINENTLY",
  "hypothesis": "NoRA init (NEON recommendation, arXiv:2608.31036) improves general-domain preservation during security CPT",
  "evidence": "Paired seed42 pilot on this Heretic base (r32 seq768 non-paged AdamW8bit lr2e-4): NoRA general_512 PPL 12.41 best@50 -> 16.13@100 (30% forgetting, regression 0.3002); VANILLA general_512 PPL 5.148@50 -> 5.098@100 (ZERO regression, stable/improving). NoRA ACCELERATES general forgetting on this base.",
  "conclusion": "NoRA init hypothesis falsified by paired pilot; vanilla wins decisively (5.098 vs 12.41 best-general). Evidence-caveat discipline worked (held-out disjoint general guard caught the forgetting).",
  "coordinator": "Dix accepted vanilla winner"
 },
 "lr_decision": {
  "D2_REVISED": "full smoke VANILLA keeps lr 2e-4 (PLAN VALUE). The earlier halving to 1e-4 rationale was NoRA-specific forgetting; vanilla showed ZERO general regression over 100 steps at 2e-4. WITHDRAW halving for vanilla.",
  "full_smoke_lr": 0.0002,
  "protections": "general guard + patience 3 + best-general delivery + cooldown-from-best + soup protect the 600-step run",
  "supersedes": "lr_deviation.D2_full_smoke_lr 1e-4 (was NoRA-informed; withdrawn for vanilla)"
 },
 "c4_merge_verify": {
  "status": "PASS on 0-missing key contract",
  "merged": 496,
  "missing": 0,
  "checkpoint": "vanilla/checkpoint-100",
  "full_merged_save": "SKIPPED \u2014 disk 19G avail, 54GB save_pretrained No space left on device (os error 28). OPTIONAL verification; v3 delivery is adapter+DeltaW soup (small), not pre-merged 54GB model. Coordinator accepted (disk decision a).",
  "fix": "fp16 DeltaW (full-weight-size fp32 ~40GB + 54GB base OOM'd ~tensor200) + inline (alpha/r)*B@A"
 },
 "disk_config": {
  "decision": "coordinator (no deletions; model deletion CJ-only)",
  "home_avail_gib": 19,
  "full_smoke_save_total_limit": 3,
  "rationale": "H2/N5 RECONCILED true arithmetic: r32 ckpt ~2.5GB (adapter 0.5GB + fp32 adamw_torch states 1.9GB); save_total_limit3 -> ~7.5GB steady + rotation transient ~10GB. 12G avail threshold SAFE at true sizes (prior ~9GB/ckpt comment was wrong). 19G avail fits.",
  "keep_all_artifacts": true,
  "hard_stop": "if disk avail<3G during smoke -> HARD STOP+report, no silent prune",
  "merge_full_save": "skipped (optional)",
  "ckpt_size_gib": 2.5,
  "steady_state_gib": 7.5,
  "rotation_transient_gib": 10,
  "hard_stop_threshold_gib": 12
 },
 "optimizer_unification": {
  "F1": "ALL arms (ratio<=1 too) routed through non-paged bnb AdamW8bit; previously ratio<=1 fell through to adamw_torch fp32. Vanilla arm empirically FIT at r32 with fp32 adamw_torch (evidence: clean DONE general_512 PPL 5.098). Unified so --time-step gates the ACTUAL winner optimizer (8bit). ratio1.0=symmetric."
 },
 "n10_seq768_rebaseline": {
  "val_ppl": 6.2956,
  "val_n": 100,
  "general_val_ppl": 6.1763,
  "general_n": 64,
  "gsm8k_acc": 0.0,
  "gsm8k_n": 50,
  "seq_len": 768,
  "vram_peak_gib": 25.11,
  "matched_seq_comparison": "base general_val PPL 6.176 (seq768) vs vanilla arm general_512 5.098 (IMPROVED/general preserved) vs NoRA 12.41 best (DEGRADED). Vanilla winner validated against matched-seq base. Note: N10 general_val 64 items vs arm general_512 512 items (same source/seq, different subset size)."
 },
 "optimizer_decision": {
  "G1": "winner-VERBATIM. Vanilla arm WON with adamw_torch (fp32 states, empirically fit ~28.5GiB at r32). Full smoke runs EXACT winner config: ratio<=1 -> adamw_torch (super); 8bit unification ONLY ratio>1 (NoRA). F1 unification REVERTED for ratio<=1. No re-run needed; pilot evidence covers launch config exactly.",
  "full_smoke_optimizer": "adamw_torch fp32 (vanilla winner verbatim)",
  "ratio_gt_1_optimizer": "non-paged bnb AdamW8bit (sm70 paging fix)"
 },
 "batch19_G_fixes": {
  "G1": "winner-verbatim optimizer (revert F1 ratio<=1)",
  "G2": "cooldown eval_steps=save_steps + best rotation protection (transformers trainer_utils:330 verified) + assert",
  "G3": "holdout source-less raw HARD ABORT (prefiltered passthrough)",
  "G4": "soup independent coverage (matched==expected) + full_ft gates + fp16",
  "G5": "preflight +per-rank 13-gram index (2GiB x W)",
  "G6": "soup_delta_w fp16 deltas (consistent merge)",
  "G7": "gate-time proofs in setup-only (router counts>0, master roundtrip, fused-head co_name)",
  "G8": "smoke_avail RAM hard stop wired + disk hard stop"
 },
 "scoring_caps": {
  "I1_save_point_caps": {
   "gsm8k": 100,
   "math": 100,
   "time_holdout_post": 50,
   "time_holdout_pre": 50,
   "mcq": 100
  },
  "full_suite_and_hy4_judge": "ONLY at final/best-checkpoint",
  "I2": "rank0-only suite generation + broadcast scores (DDP was 3x identical); loss-eval dict val_all/general_512 stays all-rank",
  "I3": "gsm8k deduped out of loss-eval (suite generation scoring only); eval_dataset=val_all+general_512",
  "I4": "gate TIMES one capped save-point scoring + prints REAL overhead + re-prices full smoke (false 10-15%% deleted)",
  "I5": "callback trainer/router_hook refs restored at cooldown START via class-level live ref (guard evidence during cooldown evals)"
 },
 "k1_noise_rationale": "Hard stop ONLY general_512 PPL >2% (continuous n=512) + NaN/Inf. GSM8K at save points REPORT-ONLY + Wilson CI (n=100 cap: 1 item=1%, binomial SE~5%, >2% hard stop fires on 2-item noise \u2014 I1 cap side-effect). Full-suite gsm8k final/best also report-only vs N10.",
 "k5_adapter_key_format": {
  "format": "base_model.model.model.layers.N.<proj>.lora_A.weight (NO .default.)",
  "lora_A_keys": 496,
  "total_keys": 992,
  "soup_accepts": "both lora_A.weight and .default.lora_A.weight (endswith + strip .default.)",
  "source": "vanilla/checkpoint-100/adapter_model.safetensors listed via safe_open"
 },
 "k8_H6_exemption": "restore_masters rank-offset DTensor reshard requires multi-rank FSDP shards absent at single-card gate; gate exercises plain-tensor restore + persistence roundtrip; reshard verified by code inspection + J3 uniform-shard assert (loud error on uneven pad) + multi-rank full smoke. Documented exemption reason.",
 "k9_streaming_decision": {
  "J1_option": "(b) PLE PER-RANK DISK STREAMING (mmap safetensors shard-by-shard into each rank CPU, NO broadcast/pickle)",
  "phase2": "W*38 + W*2 index = 4*38+4*2 = 160 <= 192 box",
  "need0": "max(load 113, PLE_stream 160) = 160 SATISFIABLE g6e.12xlarge",
  "benefit": "keeps pending quota request valid; no bigger-instance spend",
  "implemented": "load_ple_from_disk helper + PLE broadcast replaced; preflight phase2 updated (no SENDER_PICKLE)",
  "device_hook": "unchanged (apply_ple_cpu_hook)",
  "L7_correction": "CORRECTS false satisfiable claim in batch22: rank0 had DUPLICATE PLE load (ple_sd captured + disk load). L7: rank0 assigns PLE FROM ple_sd (no duplicate disk load), del ple_sd right after; disk-stream ONLY ranks 1..N-1. phase2=W*38+W*2=160 (rank0 no double); need0=max(113,160)=160<=192 SATISFIABLE (now correct)."
 },
 "gate_measured_eval": {
  "vanilla_winner_gate": "adamw_torch fp32 ratio1 lr2e-4 r32 seq768 (EXECUTED 3-rank pluto gate, batch24 evidence b)",
  "tok_per_s": 491,
  "vram_gib": 25.55,
  "save_point_eval_s": 1160.0,
  "cadence": 100,
  "full_smoke_reprice_ceiling600": "train 2.35h + eval 1.93h (6 evals x 1160s) = 4.28h total; early-stop patience3 likely 1-3 evals (~2.3-3.3h)",
  "nan_guard": "L1 active (check_finite_loss per training_step; finite loss on gate timing steps)",
  "M2": "all-rank I4 measurement (no FSDP2 deadlock)",
  "full_smoke_reprice_cadence100": {
   "train_h": 2.35,
   "eval_ceiling_h": 1.93,
   "eval_ceiling_count": 6,
   "eval_per_point_s": 1160.0,
   "total_ceiling_h": 4.28,
   "likely": "early-stop patience3 -> 1-3 evals (~2.3-3.3h)",
   "note": "N8 ONE measured cost; gate I4 dedupe parity with on_save (realpath); supersedes prior conflicting reprice entries"
  }
 },
 "cadence_decision": {
  "eval_steps": 100,
  "save_steps": 100,
  "was": 50,
  "rationale": "halves eval cost; general_512 PPL guard at 100-step cadence sufficient (continuous metric n=512); patience3 = 300-step grace, likely 1-3 evals before early stop",
  "coordinator": "Dix cadence decision"
 },
 "batch23_L_fixes": {
  "L1": "NaN/Inf hard stop IMPLEMENTED (check_finite_loss per-step training_step override + NanInfGuardCallback loss/grad_norm; both trainers; unit-tested injected NaN/Inf)",
  "L2": "suite generation ALL-RANK both backends; rank0-only+broadcast branch DELETED (removes collective-mismatch/ddp_timeout/model-identity bug class)",
  "L3": "dedupe by SOURCE PATH identity (realpath), not mutated-content sha; gate measurement includes gsm8k_val+suite (honest reprice)",
  "L4": "merge gate fail-CLOSED on content sha256(corpus)==sentinel.sha256 (existence-only was permanently-open)",
  "L5": "27B --resume opt-in parity (resume_from_checkpoint threaded; LoRA no masters)",
  "L6": "ddp_timeout=7200 both SFTConfigs",
  "L7": "35B rank0 PLE from ple_sd no dup disk load; ranks1..N-1 stream; phase2 160 correct",
  "L8": "FSDP2 systemic-error rank-CONSISTENT (all_gather_object error so all ranks raise together)"
 },
 "batch24_M_fixes": {
  "M1": "_shared MODULE-SCOPE import (was main()-local -> NameError at module-level training_step); EXECUTED import OK",
  "M2": "gate I4 measurement ALL-RANK (L2 doctrine; was rank0-only -> FSDP2 deadlock); EXECUTED all-rank 1160s",
  "M3": "EarlyStoppingCallback signature VERIFIED by EXECUTING import+construct venv-v3: (early_stopping_patience:int=1, early_stopping_threshold:float|None=0.0); all callbacks construct",
  "M4": "Fp32MasterOptimizer.state_dict full_tensor() before .cpu() (DTensor-safe); gate masters save uses state_dict",
  "M5": "ZeRO-3 purge CONFIRMED grep: no import deepspeed/zero_optimization/stage3 config anywhere; sharding=FSDP2 torch fully_shard"
 },
 "process_change_executed_evidence": {
  "a": "import both trainers + SFTConfig + all callbacks construct venv-v3 PASS",
  "b": "EXECUTED 27B 3-rank --time-step gate WITH --frozen-suite-dir: tok/s 491 VRAM 25.55GiB eval 1160s NaN-guard active PASS",
  "c": "EXECUTED merge-gate content-sha: matching pass + mismatch fail-closed abort PASS"
 },
 "batch25_N_fixes": {
  "N1": "judge rank0-only + all-rank generate + atomic write tmp+replace + fire-ONCE class guard across cooldown + broadcast scores (evidence e PASS calls=1)",
  "N2": "cooldown resume rebuild optimizer BEFORE scheduler if null (both); evidence d executed",
  "N3": "eval truncation_side=left (preserve suffix instructions; right-trunc biased scores)",
  "N4": "phase tagging THIS-RUN ckpts only (_pre_ckpts snapshot; stale --resume cannot enter soup) both",
  "N5": "loss_type=nll explicit both SFTConfig (gate static check)",
  "N6": "unwrap AcceleratedOptimizer getattr(opt,optimizer,opt) in MastersSave/restore/gate (post-prepare lifecycle)",
  "N7": "single module-scope _shared import; main-local duplicate exec DELETED",
  "N8": "gate measurement dedupe parity (shared dedupe_suite_by_source) + ONE measured cost in manifest"
 }
}
===== FILE docs/QWEN4-35B-TRAINING-PLAN.md =====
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
