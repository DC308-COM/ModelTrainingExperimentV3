# FLRT verified-closure round — Qwen4/Lamarck-v3 trainer + plan (2026-12-14)
You have READ-ONLY tools confined to the repo. Cite only files and lines you opened.
Goal: VERIFIED CLOSURE, not votes. Every finding must end CORRECT (real defect, with file:line and a failure scenario), WRONG (refuted with evidence), or JUDGMENT (needs operator decision). Do not pad; a lone well-evidenced finding beats ten vibes.
Context: base Qwen4-35B-A3B (qwen4_moe: 40 hybrid layers 30 gated-delta SSM + 10 full-attn, 256 FUSED 3D routed experts + shared expert, frozen 20.5B PLE ngram table ~38GiB pinned to CPU; bf16; 1xA100-80 or 4xL40S FSDP2; fp16/no-packing on V100). Run A = full-FT freeze-mask of self_attn+linear_attn+shared_expert (~132M trainable, LR 2e-5); peft r64 option; Run B ESFT top-K experts gated on factual probe. CPT 40k samples + 20% general replay, ceiling 4000 steps @8192 tok/step, re-warm 3% + cosine; eval 100 steps/512 val subset, full 2000 at saves, patience 3, >2% general regression early-stop; frozen pre-registered eval (public OOD + 500 holdout-shelf probes + 200 post-2026-11-19 CVEs + 90-day pre-cutoff window), rate-based 13-gram decontam (drop>=0.5 or run>=100; quarantine 0.1-0.5 or run 50-100) + offline embedding paraphrase check; SFT 8-12k pairs incl <=1000 long-context <=8k; refusal-filter teacher outputs; execution-filter tool traces; DPO skipped.
ASKS: (1) find REAL correctness/VRAM/resume/checkpoint defects in the code as written (file:line + concrete failure scenario); (2) check code-vs-plan drift (does the code actually implement every plan claim? name mismatches); (3) judge the contested knobs with evidence (full-FT vs LoRA for factual injection; replay 20% vs 5%; re-warm vs linear; 13-gram rate decontam; ceiling 4000 vs exposure; long-context in CPT vs SFT); (4) state exactly what a free 27B Lamarck-v3 smoke on 3xV100 should MEASURE to settle the unsettled knobs (tok/s, PPL curves, factual probe, forgetting, kernel support), i.e. turn opinions into experiments.
FILES VERBATIM FOLLOW (no elisions).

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
    ap.add_argument("--param-path", choices=["full_ft", "lora"], default="full_ft",
                    help="Roundtable Run A: full_ft (freeze-mask, NO peft, LR 2e-5, "
                         "~132M trainable). lora = peft r64 path kept as option.")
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
    param_path = args.param_path
    lr = args.lr if args.lr is not None else (2e-5 if param_path == "full_ft" else 2e-4)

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
        max_steps=args.max_steps,
        learning_rate=lr,
        lr_scheduler_type="cosine",  # TODO(codex): T_max sized to expected stop or WSD
        warmup_ratio=0.03,  # D1 re-warm ~3% then cosine (KEPT against dissent)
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
        optim="adamw_torch",
        logging_steps=10,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        save_only_model=False,  # decision B: full optimizer/scheduler resume (~0.7 GB)
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        seed=args.seed,
    )

    trainer = SFTTrainer(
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
    trainer.add_callback(EarlyStoppingCallback(
        early_stopping_patience=args.patience,
        early_stopping_threshold=0.0,
    ))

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
   mirroring llama.cpp): pluto 3×V100-32GB fp16+ZeRO-3 (free, slow, inference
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
measured pilot; long-context moved into CPT with intra-doc masking; stage-2
long-context capped ≤1000 pairs ≤8k. Cosine T_max sized to expected stop (or
WSD); eval every 100 steps on 512-val subset, full 2000 at saves; router-load +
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
