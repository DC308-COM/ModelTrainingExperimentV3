"""
QLoRA Flash-Next — Security CPT on the abliterated Qwen3.8 Flash-Next MoE.
=========================================================================

Base: huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated (Qwen4ExpForConditionalGeneration,
131 shards, 360 GB BF16). Architecture (verified against transformers 5.22.2
modeling_qwen4_exp.py and the HF safetensors index):
  - 48 decoder layers: 36 linear_attn (GatedDeltaNet) + 12 self_attn (QSA),
    interval 4. hidden 2560, vocab 248320, untied lm_head.
  - EVERY layer is MoE: 512 experts, top-10, moe_intermediate 640, plus one
    shared expert (640) with a sigmoid scalar gate, plus a top-k router.
  - PLE layer at id 2: n-gram embedding table, 16 heads x ~20M vocab x 160 dim
    = ~51.2B params = ~102 GB BF16. nn.Embedding (not quantizable by bnb).
    Its forward does explicit device placement — designed for CPU offload;
    lookups are sparse (~5 MB transferred per forward), so PCIe cost is tiny.
  - MTP block (mtp.*) is ignored on load by the model class; the S3 staging
    job drops it from the converted checkpoint.
  - Vision tower: loaded, frozen, unused (text-only batches).

WHY THE EXPERTS NEED MATERIALIZATION (the key Flash-Next difference):
    The checkpoint stores experts as FUSED 3D nn.Parameter tensors
    (mlp.experts.gate_up_proj [512, 1280, 2560], mlp.experts.down_proj
    [512, 2560, 640]) — 120.8B params, 241.6 GB BF16, ~2/3 of the model.
    bitsandbytes only quantizes nn.Linear modules and peft only wraps
    nn.Linear modules, so the stock QLoRA path can neither quantize nor
    adapt them. transformers' ExpertsInterface registry only swaps forward
    kernels (eager/batched_mm/grouped_mm); all keep fused tensors.

    Fix (two parts):
    1. STAGING (processing job, download_base.py): split each fused tensor
       into per-expert nn.Linear-shaped keys
       (mlp.experts.{e}.gate_proj.weight [640, 2560], up_proj = rows 640:,
       down_proj.weight [2560, 640]) and rewrite the safetensors shards +
       index. Semantics identical: fused forward does
       gate, up = linear(x, gate_up[e]).chunk(2, -1); down(act(gate) * up).
       Provenance recorded in CONVERSION_MANIFEST.json (source repo/revision,
       per-shard sha256, dropped mtp tensors).
    2. HERE: monkeypatch Qwen4ExpTextExperts with MaterializedExperts — an
       nn.ModuleList subclass of 512 Qwen4ExpTextMLP modules whose forward
       replicates the fused routing loop exactly. Module keys then match the
       converted checkpoint, bnb quantizes every expert Linear to NF4
       (~60 GB across 4 GPUs), and peft can target experts when asked.

MEMORY PLAN (ml.g6e.12xlarge: 4x L40S 44.7 GiB = 178.8 GiB VRAM, 384 GiB RAM):
    GPU: experts NF4 ~60 GB + other Linears NF4 ~2 GB + embeddings/lm_head
         BF16 ~2.5 GB + vision ~0.8 GB + frozen router/hyper-connection
         params ~1 GB  =>  ~66 GB, spread by device_map="balanced_low_0"
         (GPU0 kept lighter for activations/optimizer).
    CPU: n-gram table ~102 GB BF16 + Arrow page cache + paged optimizer spill.
    Trainable (default target set attn_shared, r=32): ~65-70M => ~134 MB
    adapter. Expert variants via --target-set (rank_pattern gives experts
    their own rank: experts8 ~1.9B/3.8 GB, all32 ~7.5B/15 GB).

CJ EXPLICIT DELTAS (2026-11-21, relayed via ronin28 peer — do not deviate):
    1. NO iteration cap: max_steps=-1, num_train_epochs=1, cosine LR horizon
       over one full pass of the 9.26M-row corpus (~1.157M optimizer steps at
       eff batch 8). Early stopping is the terminator.
    2. EVALUATE EVERY STEP: eval_steps=1; per_device_eval_batch_size raised
       (forward-only) via --eval-batch-size to keep it cheap. If per-step
       full-val is prohibitively slow, REPORT MEASURED NUMBERS TO CJ BEFORE
       changing cadence — never reduce it unilaterally.
    3. PATIENCE 3 + BEST LORA SAVED: save_steps=1, save_total_limit=3,
       adapter-only checkpoints (save_only_model=True),
       load_best_model_at_end=True. HF Trainer rotation natively protects the
       best checkpoint. CheckpointConfig (job JSON) syncs /opt/ml/checkpoints
       to S3 continuously and RESTORES S3 checkpoints at job start — CJ can
       kill the run at any moment and the best LoRA survives in S3.
       (LocalPath=/opt/ml/checkpoints is the DOCUMENTED DEFAULT; the Run 3
       fault was /opt/ml/model, which is reserved. Verified against
       API_CheckpointConfig docs 2026-11-21.)

VALIDATED FORMULA (unchanged from 27B v2 unless a delta above applies):
    lora_r 32 (alpha 2r, dropout 0.05), lr 2e-4 cosine warmup 50,
    eff batch 8 (1 x 8), seq_len 1024, packing False, val_samples 2000,
    seed 42, paged_adamw_8bit, bf16, gradient checkpointing (non-reentrant).
    Val rows are FIXED at corpus rows [40000:42000] — the SAME held-out rows
    as the 27B v2 experiment (corpus is the same comprehensive merge, seed 42
    shuffle), so val losses are comparable across experiments. Train = all
    other rows. MoE target set / r budget are re-discovered on Flash-Next's
    own val curve — the 27B's ~940-step stop is NOT hardcoded anywhere.

ENVIRONMENT:
    SageMaker ml.g6e.12xlarge, DLC pytorch-training:2.4.0-gpu-py311-cu124,
    entry sagemaker_entry_flashnext.py installs the proven freeze
    (torch 2.8.0+cu128, transformers 5.22.2, trl 1.17.1, peft 0.21.2,
    accelerate 1.15.0, bitsandbytes 0.50.2, fla 0.6.0, triton 3.4.0, ...).
    Channels (File mode): training (corpus), base_model (CONVERTED weights),
    code. Trainer output_dir=/opt/ml/checkpoints (CheckpointConfig sync);
    final adapter + tokenizer + train_meta.json -> /opt/ml/model (model.tar.gz).
"""

import argparse
import json
import os
import shutil
import time

import torch
import torch.nn.functional as F
from torch import nn
from datasets import load_dataset, concatenate_datasets
from transformers import (
    AutoTokenizer,
    Qwen4ExpForConditionalGeneration,
    BitsAndBytesConfig,
    EarlyStoppingCallback,
    set_seed,
)
from transformers.models.qwen4_exp import modeling_qwen4_exp as fn_mod
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTConfig, SFTTrainer


# =============================================================================
# CONSTANTS
# =============================================================================

MODEL_PATH = os.environ.get("WSP_MODEL", "/opt/ml/input/data/base_model")

# Comprehensive corpus (29 shelves, sha1-deduped, seed-42 external shuffle).
# Verified on telesto 2026-11-21 against R48-Model-Training-Data SHA256SUMS.
CORPUS_SHA256 = "85800b791b03e0043b2eee66182b050b4b7f7094a262ca521d55b0849cc0d99f"
CORPUS_BYTES = 25719810817
CORPUS_LINES = 9259939

# Held-out val rows — identical to 27B v2 (first 40K train, next 2K val).
VAL_START = 40000
VAL_COUNT_DEFAULT = 2000

# LoRA TARGET SETS. Keys are full module paths under the peft-wrapped model:
#   model.language_model.layers.{i}.self_attn.{q,k,v,o}_proj      (12 layers)
#   model.language_model.layers.{i}.self_attn.indexer.index_qk_proj (QSA)
#   model.language_model.layers.{i}.linear_attn.{in_proj_a,in_proj_b,
#       in_proj_qkv,in_proj_z,out_proj}                            (36 layers)
#   model.language_model.layers.{i}.mlp.shared_expert.{gate,up,down}_proj (48)
#   model.language_model.layers.{i}.mlp.experts.{e}.{gate,up,down}_proj
#       (materialized; 48 x 512 x 3 = 73,728 Linears)
# Frozen by design: vision tower, lm_head, embed_tokens, n-gram table, PLE
# projections, routers (nn.Parameter), hyper-connections, shared_expert_gate,
# conv1d, norms. Text-only CPT; vocabulary distribution preserved.
_ATTN_SHARED = (
    r".*language_model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj|indexer\.index_qk_proj)|"
    r"linear_attn\.(in_proj_a|in_proj_b|in_proj_qkv|in_proj_z|out_proj)|"
    r"mlp\.shared_expert\.(gate_proj|up_proj|down_proj))"
)
_EXPERTS = r".*language_model\.layers\.\d+\.mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)"

# peft rank_pattern/alpha_pattern keys are suffix-anchored regexes:
# get_pattern_key() does re.match(r"(.*\.)?({key})$", module_key).
# "experts\.\d+\." matches mlp.experts.123.gate_proj but NOT
# mlp.shared_expert.gate_proj (no "experts." + digit substring).
_EXPERT_RANK_KEY = r"experts\.\d+\.(gate_proj|up_proj|down_proj)"

TARGET_SETS = {
    # ~65-70M trainable at r=32, ~134 MB adapter. Default: per-step
    # checkpointing is I/O-feasible; experts stay frozen (still quantized).
    "attn_shared": {"regex": _ATTN_SHARED, "expert_rank": None},
    # + experts at r=8: ~1.9B trainable, ~3.8 GB adapter. Per-step save
    # heavier; measure at the timing job before committing.
    "attn_shared_experts8": {"regex": _ATTN_SHARED + "|" + _EXPERTS, "expert_rank": 8},
    # + experts at r=32: ~7.5B trainable, ~15 GB adapter. Per-step
    # checkpointing likely I/O-infeasible — experiment only, CJ aware.
    "all32": {"regex": _ATTN_SHARED + "|" + _EXPERTS, "expert_rank": 32},
}


# =============================================================================
# EXPERT MATERIALIZATION
# =============================================================================

class MaterializedExperts(nn.ModuleList):
    """Drop-in replacement for Qwen4ExpTextExperts (fused 3D Parameters).

    nn.ModuleList subclass so children are named "0".."511" and module keys
    become mlp.experts.{e}.{gate,up,down}_proj — matching the CONVERTED
    checkpoint written by the staging job. Each child is the model's own
    Qwen4ExpTextMLP (gate/up/down nn.Linear, bias=False), so bnb NF4
    quantization and peft LoRA wrapping work through the standard path.

    forward() replicates the fused eager loop EXACTLY (same routing mask,
    same per-expert gather, same top-k weighting, same index_add_ accumulation
    and dtype cast). The only difference: F.linear(x, fused[e]) is replaced
    by the per-expert MLP module call, which computes the identical
    down(act(gate(x)) * up(x)).
    """

    def __init__(self, config):
        super().__init__([
            fn_mod.Qwen4ExpTextMLP(config, intermediate_size=config.moe_intermediate_size)
            for _ in range(config.num_experts)
        ])
        self.num_experts = config.num_experts

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            current_hidden_states = self[expert_idx](current_state)
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(
                0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
        return final_hidden_states


def patch_experts():
    """Swap the fused experts class BEFORE from_pretrained builds the model.

    Qwen4ExpTextSparseMoeBlock.__init__ resolves the module-global name at
    call time, so patching the modeling module's attribute is sufficient.
    """
    fn_mod.Qwen4ExpTextExperts = MaterializedExperts
    print("PATCHED Qwen4ExpTextExperts -> MaterializedExperts (nn.ModuleList of MLPs)",
          flush=True)


# =============================================================================
# VERIFICATION HELPERS
# =============================================================================

def sha256_file(path, buf=1 << 22):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(buf), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_corpus(path):
    size = os.path.getsize(path)
    print("VERIFY corpus bytes=%d (expect %d)" % (size, CORPUS_BYTES), flush=True)
    if size != CORPUS_BYTES:
        raise SystemExit("FATAL: corpus size mismatch — transfer incomplete?")
    t = time.time()
    digest = sha256_file(path)
    print("VERIFY corpus sha256=%s (%.1fs)" % (digest, time.time() - t), flush=True)
    if digest != CORPUS_SHA256:
        raise SystemExit("FATAL: corpus sha256 mismatch — do NOT train on this file")
    print("VERIFY corpus OK (matches manifest 85800b79...)", flush=True)


def verify_shards(model_path):
    """Verify converted base shards against CONVERSION_MANIFEST.json."""
    man_path = os.path.join(model_path, "CONVERSION_MANIFEST.json")
    if not os.path.exists(man_path):
        print("VERIFY shards SKIPPED (no CONVERSION_MANIFEST.json)", flush=True)
        return
    man = json.load(open(man_path))
    shards = man["shards"]
    print("VERIFY shards: %d files from %s@%s" %
          (len(shards), man["source_repo"], man["source_revision"]), flush=True)
    t = time.time()
    for name, info in shards.items():
        p = os.path.join(model_path, name)
        if os.path.getsize(p) != info["bytes"]:
            raise SystemExit("FATAL: shard size mismatch: %s" % name)
        if sha256_file(p) != info["sha256"]:
            raise SystemExit("FATAL: shard sha256 mismatch: %s" % name)
    print("VERIFY shards OK (%d files, %.1fs)" % (len(shards), time.time() - t), flush=True)


# =============================================================================
# MAIN
# =============================================================================

def main():
    ap = argparse.ArgumentParser(description="QLoRA Flash-Next security CPT")
    ap.add_argument("--corpus", default="/opt/ml/input/data/training/combined_full_corpus.jsonl")
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--output-dir", default="/opt/ml/checkpoints",
                    help="Trainer checkpoint dir. /opt/ml/checkpoints is the "
                         "DOCUMENTED CheckpointConfig default (S3 sync + restore).")
    ap.add_argument("--final-dir", default="/opt/ml/model",
                    help="Final best adapter + tokenizer + meta (model.tar.gz).")
    ap.add_argument("--max-samples", type=int, default=-1,
                    help="-1 = ALL corpus rows minus the fixed val rows (one full "
                         "epoch is the cosine horizon; early stop terminates).")
    ap.add_argument("--val-samples", type=int, default=VAL_COUNT_DEFAULT)
    ap.add_argument("--num-epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=-1,
                    help="CJ delta 1: -1 = no iteration cap; epochs drive duration.")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--eval-steps", type=int, default=1,
                    help="CJ delta 2: evaluate EVERY step. Do not raise without "
                         "CJ approval after seeing measured numbers.")
    ap.add_argument("--eval-batch-size", type=int, default=16,
                    help="Forward-only eval batch (CJ delta 2 lever).")
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--save-steps", type=int, default=1,
                    help="CJ delta 3: checkpoint every step (adapter-only).")
    ap.add_argument("--save-total-limit", type=int, default=3,
                    help="Small rotation; HF Trainer protects the BEST checkpoint "
                         "from rotation, locally and (via sync) in S3.")
    ap.add_argument("--target-set", choices=sorted(TARGET_SETS), default="attn_shared")
    ap.add_argument("--expert-rank", type=int, default=None,
                    help="Override expert LoRA rank for the chosen target set.")
    ap.add_argument("--dataset-num-proc", type=int, default=16,
                    help="TRL pre-tokenizes the full 9.26M-row dataset; parallelize.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--setup-only", action="store_true",
                    help="FEASIBILITY GATE: verify transfers, load, LoRA, one "
                         "fwd/bwd, eval-batch + save timing, VRAM report, exit.")
    ap.add_argument("--timing-steps", type=int, default=0,
                    help="With --setup-only: after the gate measurements, run N "
                         "REAL trainer steps (small train subset, FULL val, "
                         "eval/save every step) writing checkpoint-N into "
                         "--output-dir (= CheckpointConfig LocalPath). Proves "
                         "S3 sync DURING the run and enables a mid-loop kill "
                         "test (CJ hard gate 2026-11-21: the Run 2 /tmp failure "
                         "mode must be demonstrated dead before the full run). "
                         "0 = gate measurements only.")
    ap.add_argument("--verify-shards", default="true",
                    help="sha256-verify converted base shards against manifest.")
    args = ap.parse_args()
    model_path = args.model_path or MODEL_PATH

    set_seed(args.seed)
    t0 = time.time()

    # ---- Transfer integrity (CJ: verify sha256 after transfer) --------------
    verify_corpus(args.corpus)
    if str(args.verify_shards).lower() == "true":
        verify_shards(model_path)

    # ---- Tokenizer -----------------------------------------------------------
    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    # ---- 4-bit base (NF4 + double quant, bf16 compute) -----------------------
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    patch_experts()

    n_gpu = torch.cuda.device_count()
    max_mem = {i: "42GiB" for i in range(n_gpu)}
    max_mem["cpu"] = "300GiB"
    print("loading 4-bit base (materialized experts) on %d GPUs, balanced_low_0..." % n_gpu,
          flush=True)
    model = Qwen4ExpForConditionalGeneration.from_pretrained(
        model_path,
        quantization_config=bnb,
        torch_dtype=torch.bfloat16,
        device_map="balanced_low_0",
        max_memory=max_mem,
    )
    model.config.use_cache = False

    # Where did the big non-quantizable pieces land? (gate evidence)
    dm = getattr(model, "hf_device_map", {})
    placement = {}
    for k, v in dm.items():
        placement[str(v)] = placement.get(str(v), 0) + 1
    print("DEVICE MAP module counts per device: %s" % json.dumps(placement), flush=True)
    for name, p in model.named_parameters():
        if "ngram_embedding" in name:
            print("NGRAM %s device=%s dtype=%s numel=%d (%.1f GB)" %
                  (name, p.device, p.dtype, p.numel(), p.numel() * p.element_size() / 1e9),
                  flush=True)

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    print("base loaded %.1fs" % (time.time() - t0), flush=True)

    # ---- LoRA config (target set + per-group rank) ---------------------------
    ts = TARGET_SETS[args.target_set]
    expert_rank = args.expert_rank if args.expert_rank is not None else ts["expert_rank"]
    rank_pattern, alpha_pattern = {}, {}
    if expert_rank is not None:
        rank_pattern[_EXPERT_RANK_KEY] = expert_rank
        alpha_pattern[_EXPERT_RANK_KEY] = 2 * expert_rank
    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=2 * args.lora_r,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=ts["regex"],
        rank_pattern=rank_pattern,
        alpha_pattern=alpha_pattern,
    )
    print("LORA target_set=%s r=%d expert_rank=%s" %
          (args.target_set, args.lora_r, expert_rank), flush=True)

    # ---- Dataset: full corpus, FIXED val rows [40000:42000] ------------------
    ds = load_dataset("json", data_files=args.corpus, split="train")
    available = len(ds)
    print("corpus rows=%d (expect %d)" % (available, CORPUS_LINES), flush=True)

    if available >= VAL_START + args.val_samples:
        val_ds = ds.select(range(VAL_START, VAL_START + args.val_samples))
        rest = concatenate_datasets([
            ds.select(range(0, VAL_START)),
            ds.select(range(VAL_START + args.val_samples, available)),
        ])
        if args.max_samples > 0:
            rest = rest.select(range(min(args.max_samples, len(rest))))
        train_ds = rest
    else:
        # Smoke corpus fallback (proportional split, v2 semantics).
        args.val_samples = max(100, available // 20)
        n_train = available - args.val_samples
        if args.max_samples > 0:
            n_train = min(n_train, args.max_samples)
        train_ds = ds.select(range(n_train))
        val_ds = ds.select(range(n_train, n_train + args.val_samples))
        print("WARNING: small corpus, adjusted train=%d val=%d" %
              (len(train_ds), len(val_ds)), flush=True)
    print("corpus train=%d val=%d (val rows fixed at [%d:%d]) seed=%d" %
          (len(train_ds), len(val_ds), VAL_START, VAL_START + args.val_samples, args.seed),
          flush=True)

    # ---- FEASIBILITY GATE -----------------------------------------------------
    if args.setup_only:
        m = get_peft_model(model, lora)
        trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
        total = sum(p.numel() for p in m.parameters())
        print("SETUP trainable=%d total=%d pct=%.4f%%" %
              (trainable, total, 100 * trainable / total), flush=True)
        m.print_trainable_parameters()

        for i in range(n_gpu):
            print("SETUP GPU%d alloc=%.2f GiB reserved=%.2f GiB" %
                  (i, torch.cuda.memory_allocated(i) / 2**30,
                   torch.cuda.memory_reserved(i) / 2**30), flush=True)

        # One fwd+bwd on a real corpus sample (the critical MoE/SSM test).
        ex = train_ds[0]["text"]
        enc = tok(ex, truncation=True, max_length=args.seq_len, return_tensors="pt")
        dev = next(m.parameters()).device
        enc = {k: v.to(dev) for k, v in enc.items()}
        print("SETUP sample tokens=%d" % enc["input_ids"].shape[1], flush=True)
        m.train()
        t = time.time()
        out = m(**enc, labels=enc["input_ids"].clone())
        out.loss.backward()
        fwd_bwd_s = time.time() - t
        gsum = sum(p.grad.norm().item() for p in m.parameters() if p.grad is not None)
        print("SETUP smoke loss=%.3f grad_norm_sum=%.3f fwd_bwd=%.2fs" %
              (out.loss.item(), gsum, fwd_bwd_s), flush=True)

        # Eval-batch forward timing (CJ delta 2 cost preview).
        m.eval()
        vtexts = val_ds.select(range(min(args.eval_batch_size, len(val_ds))))["text"]
        venc = tok(vtexts, truncation=True, max_length=args.seq_len,
                   padding=True, return_tensors="pt")
        venc = {k: v.to(dev) for k, v in venc.items()}
        with torch.no_grad():
            t = time.time()
            vout = m(**venc, labels=venc["input_ids"].clone())
            eval_batch_s = time.time() - t
        n_eval_batches = (len(val_ds) + args.eval_batch_size - 1) // args.eval_batch_size
        print("SETUP eval_batch=%d loss=%.3f time=%.2fs -> full-val estimate %.1fs/step (%d batches)"
              % (args.eval_batch_size, vout.loss.item(), eval_batch_s,
                 eval_batch_s * n_eval_batches, n_eval_batches), flush=True)

        # Adapter save timing (CJ delta 3 cost preview).
        t = time.time()
        m.save_pretrained("/tmp/gate-adapter")
        save_s = time.time() - t
        save_bytes = sum(os.path.getsize(os.path.join("/tmp/gate-adapter", f))
                         for f in os.listdir("/tmp/gate-adapter"))
        print("SETUP adapter save=%.2fs bytes=%d (%.1f MB)" %
              (save_s, save_bytes, save_bytes / 1e6), flush=True)

        for i in range(n_gpu):
            print("SETUP GPU%d peak_alloc=%.2f GiB peak_reserved=%.2f GiB" %
                  (i, torch.cuda.max_memory_allocated(i) / 2**30,
                   torch.cuda.max_memory_reserved(i) / 2**30), flush=True)
        print("SETUP_OK time=%.1fs" % (time.time() - t0), flush=True)
        if args.timing_steps <= 0:
            return
        # CJ HARD GATE (2026-11-21): continue into a REAL short training loop.
        # checkpoint-N lands in --output-dir (= CheckpointConfig LocalPath
        # /opt/ml/checkpoints) and SageMaker syncs it to S3 DURING the run;
        # the job is then killed mid-loop from outside to prove the kill path
        # (best checkpoint already in S3; graceful export never runs).
        # Reuse the gate's PeftModel wrapper — SFTTrainer below must then get
        # peft_config=None (PeftModel + peft_config raises ValueError in TRL).
        m.zero_grad(set_to_none=True)
        model = m
        torch.cuda.empty_cache()
        n_rows = min(args.timing_steps * args.batch_size * args.grad_accum,
                     len(train_ds))
        train_ds = train_ds.select(range(n_rows))
        args.max_steps = args.timing_steps
        print("TIMING_START steps=%d train_rows=%d val=%d output_dir=%s" %
              (args.timing_steps, n_rows, len(val_ds), args.output_dir), flush=True)

    # ---- TRAINING CONFIG (CJ deltas applied) ---------------------------------
    sft = SFTConfig(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,   # delta 2 lever
        gradient_accumulation_steps=args.grad_accum,

        num_train_epochs=args.num_epochs,                  # delta 1: one full pass
        max_steps=args.max_steps,                          # delta 1: -1, no cap

        learning_rate=args.lr,
        lr_scheduler_type="cosine",                        # horizon = full epoch
        warmup_steps=50,

        bf16=True,
        max_length=args.seq_len,
        packing=False,
        dataset_text_field="text",
        dataset_num_proc=args.dataset_num_proc,
        dataloader_num_workers=2,

        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",

        logging_steps=1,                                   # per-step telemetry
        logging_first_step=True,

        save_strategy="steps",
        save_steps=args.save_steps,                        # delta 3: every step
        save_total_limit=args.save_total_limit,            # delta 3: small rotation
        save_only_model=True,                              # delta 3: adapter-only
        # NOTE: save_only_model drops optimizer/scheduler/RNG state, so a
        # killed-and-resumed run restarts from the latest adapter weights with
        # a fresh optimizer. CJ's priority is kill-safe BEST-ADAPTER preservation,
        # not bit-exact resume; checkpoints restore from S3 automatically.

        eval_strategy="steps",
        eval_steps=args.eval_steps,                        # delta 2: every step

        load_best_model_at_end=True,                       # delta 3: best survives
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        report_to="none",
        seed=args.seed,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tok,
        # setup_only+timing: model is ALREADY the gate's PeftModel (reused);
        # TRL raises if a PeftModel is passed together with a peft_config.
        peft_config=None if args.setup_only else lora,
    )
    trainer.add_callback(EarlyStoppingCallback(
        early_stopping_patience=args.patience,             # delta 3: patience 3
        early_stopping_threshold=0.0,
    ))

    tp = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    planned = trainer.state.max_steps
    print("TRAIN trainable=%d planned_steps=%s eff_batch=%d seq=%d val=%d "
          "patience=%d eval_every=%d eval_batch=%d save_every=%d target_set=%s" %
          (tp, planned, args.batch_size * args.grad_accum, args.seq_len,
           len(val_ds), args.patience, args.eval_steps, args.eval_batch_size,
           args.save_steps, args.target_set), flush=True)
    if tp == 0:
        raise SystemExit("FATAL: LoRA regex matched nothing — aborting")

    # ---- RESUME (S3 checkpoints are restored to output_dir at job start) -----
    resume = None
    if os.path.isdir(args.output_dir):
        cks = [d for d in os.listdir(args.output_dir) if d.startswith("checkpoint-")]
        if cks:
            latest = max(cks, key=lambda d: int(d.split("-")[1]))
            resume = os.path.join(args.output_dir, latest)
            print("RESUME from %s" % resume, flush=True)

    trainer.train(resume_from_checkpoint=resume)

    # ---- CLEANUP: keep best (rotation already protects it during the run) ----
    best_ckpt = trainer.state.best_model_checkpoint
    if best_ckpt:
        keep_name = os.path.basename(best_ckpt.rstrip("/"))
    else:
        cks = [d for d in os.listdir(args.output_dir) if d.startswith("checkpoint-")]
        keep_name = max(cks, key=lambda d: int(d.split("-")[1])) if cks else None
    for d in os.listdir(args.output_dir):
        if d.startswith("checkpoint-") and d != keep_name:
            shutil.rmtree(os.path.join(args.output_dir, d), ignore_errors=True)
    print("kept best checkpoint %s (CheckpointConfig mirrors deletions to S3; "
          "best survives both)" % keep_name, flush=True)

    # ---- FINAL BEST ADAPTER -> /opt/ml/model (model.tar.gz) ------------------
    os.makedirs(args.final_dir, exist_ok=True)
    trainer.save_model(args.final_dir)
    tok.save_pretrained(args.final_dir)

    meta = {
        "base_model": "huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated",
        "model_path": model_path,
        "corpus": args.corpus,
        "corpus_sha256": CORPUS_SHA256,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "val_rows": [VAL_START, VAL_START + args.val_samples],
        "num_epochs": args.num_epochs,
        "max_steps_arg": args.max_steps,
        "planned_steps": planned,
        "actual_steps": trainer.state.global_step,
        "seq_len": args.seq_len,
        "eff_batch": args.batch_size * args.grad_accum,
        "lora_r": args.lora_r,
        "target_set": args.target_set,
        "expert_rank": expert_rank,
        "lr": args.lr,
        "eval_steps": args.eval_steps,
        "eval_batch_size": args.eval_batch_size,
        "save_steps": args.save_steps,
        "save_total_limit": args.save_total_limit,
        "patience": args.patience,
        "trainable": tp,
        "time_s": time.time() - t0,
        "s_per_step": (time.time() - t0) / max(1, trainer.state.global_step),
        "best_checkpoint": best_ckpt,
        "best_eval_loss": trainer.state.best_metric,
        # delta-1 fix: compare against the Trainer's PLANNED step count,
        # not the -1 argument (v2's global_step < args.max_steps broke at -1).
        "early_stopped": trainer.state.global_step < planned,
        "seed": args.seed,
        "log_history": trainer.state.log_history,
    }
    with open(os.path.join(args.final_dir, "train_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("QLORA DONE time=%.1fs steps=%d best=%s eval_loss=%s early_stopped=%s" %
          (time.time() - t0, trainer.state.global_step, best_ckpt,
           trainer.state.best_metric if trainer.state.best_metric is not None else "N/A",
           meta["early_stopped"]), flush=True)


if __name__ == "__main__":
    main()
