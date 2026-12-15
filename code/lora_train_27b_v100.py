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
