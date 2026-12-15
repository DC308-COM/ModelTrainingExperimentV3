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
