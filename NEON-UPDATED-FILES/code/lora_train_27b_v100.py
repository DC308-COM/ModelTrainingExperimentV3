"""
Dedicated Qwen3.8-27B LoRA Trainer for 3x Tesla V100 (32 GiB, sm_70) — NEON staged.
===================================================================================

Purpose:
  Scoped to pluto's single modern-LoRA smoke + baseline track on Qwen3.8-27B
  (Qwen3_5ForConditionalGeneration). Do NOT overload qlora_train_qwen4.py
  (which is coupled to Qwen4 MoE + PLE + BF16 FSDP2).

Key design choices for 3x V100 (PCIe, no NVLink, no native BF16/FA2):
  - 4-bit NF4 + FP16 compute + DDP (device_map={"": LOCAL_RANK}): ~18-22 GiB/card,
    zero PCIe weight all-gathers (avoids FSDP2/ZeRO-3 bandwidth bottleneck).
  - Targets self_attn + linear_attn + dense mlp.(gate|up|down)_proj while keeping
    recurrent state scalars (A_log, dt_bias, conv1d) frozen.
  - Supports paired seed=42 pilot comparing vanilla LoRA vs NoRA (peft==0.22.0)
    + LoRA+ (create_loraplus_optimizer) + WSD schedule + top-K checkpoint SWA.
  - Explicit --val-corpus and --general-val-corpus (Wikipedia 512) with
    ExportableState >2% general forgetting hard-stop.

Launch on pluto (3x V100):
  torchrun --nproc_per_node=3 code/lora_train_27b_v100.py \
      --model-path ~/models/v3-base \
      --corpus ~/corpus-work/v3-subset/v3_train.jsonl \
      --replay-corpus ~/corpus-work/v3-subset/v3_replay.jsonl \
      --val-corpus ~/corpus-work/v3-subset/v3_val.jsonl \
      --general-val-corpus ~/corpus-work/v3-subset/v3_general_val_512.jsonl \
      --output-dir ~/runs/27b-nora-pilot --max-steps 100 --init-lora-weights nora \
      --loraplus-lr-ratio 4.0
"""
import argparse
import json
import math
import os
import re
import shutil
import time

import torch
from datasets import concatenate_datasets, load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoTokenizer,
    BitsAndBytesConfig,
    EarlyStoppingCallback,
    Qwen3_5ForConditionalGeneration,
    TrainerCallback,
    set_seed,
)
from transformers.trainer_callback import ExportableState
from trl import SFTConfig, SFTTrainer

LORA_TARGETS_27B = (
    r"^model\.language_model\.layers\.\d+\."
    r"(?:self_attn\.(?:q|k|v|o)_proj"
    r"|linear_attn\.(?:in_proj_a|in_proj_b|in_proj_qkv|in_proj_z|out_proj)"
    r"|mlp\.(?:gate|up|down)_proj)$"
)
RECURRENT_SUFFIXES = ("A_log", "dt_bias", "conv1d.weight", "conv1d.bias")

RANK = int(os.environ.get("RANK", "0"))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))
WORLD = int(os.environ.get("WORLD_SIZE", "1"))


def rprint(*a, **kw):
    if RANK == 0:
        print(*a, **kw, flush=True)


class GeneralGuardCallback(TrainerCallback, ExportableState):
    """Tracks held-out Wikipedia 512 PPL, persists best_general across resume,
    and hard-stops on >2% general-domain regression."""
    KEY = "eval_general_512_loss"

    def __init__(self, trainer):
        self.trainer = trainer
        self.best_general = None
        self.last_general_ppl = None

    def state_dict(self):
        return {"best_general": self.best_general, "last_general_ppl": self.last_general_ppl}

    def load_state_dict(self, sd):
        self.best_general = sd.get("best_general")
        self.last_general_ppl = sd.get("last_general_ppl")

    def on_evaluate(self, args, state, control, metrics, **kwargs):
        if self.KEY not in metrics:
            return
        ppl = math.exp(metrics[self.KEY])
        self.last_general_ppl = ppl
        if self.best_general is None or ppl < self.best_general:
            self.best_general = ppl
        regress = ppl / self.best_general - 1.0
        metrics["eval_general_512_ppl"] = ppl
        metrics["eval_general_512_regression"] = regress
        self.trainer.log({"eval_general_512_ppl": ppl, "eval_general_512_regression": regress})
        if regress > 0.02:
            rprint("GENERAL_GUARD HARD STOP: general_512 regression %.4f > 0.02" % regress)
            control.should_training_stop = True


class EarlyStopOnGeneral(EarlyStoppingCallback):
    def on_evaluate(self, args, state, control, metrics, **kwargs):
        if "eval_general_512_ppl" not in metrics:
            return
        if getattr(self, "_last_step", None) == state.global_step:
            return
        self._last_step = state.global_step
        return super().on_evaluate(args, state, control, metrics, **kwargs)


class LoRAPlusSFTTrainer(SFTTrainer):
    def __init__(self, *args, loraplus_lr_ratio=1.0, **kwargs):
        self.loraplus_lr_ratio = loraplus_lr_ratio
        super().__init__(*args, **kwargs)

    def create_optimizer(self):
        if self.optimizer is None and self.loraplus_lr_ratio > 1.0:
            import bitsandbytes as bnb
            from peft.optimizers import create_loraplus_optimizer
            self.optimizer = create_loraplus_optimizer(
                model=self.model,
                optimizer_cls=bnb.optim.PagedAdamW8bit,
                lr=self.args.learning_rate,
                loraplus_lr_ratio=self.loraplus_lr_ratio,
                weight_decay=self.args.weight_decay,
            )
            rprint("OPTIMIZER LoRA+ PagedAdamW8bit ratio=%.1f lr=%.2e"
                   % (self.loraplus_lr_ratio, self.args.learning_rate))
            return self.optimizer
        return super().create_optimizer()


def average_top_k_adapters(output_dir, log_history, final_dir, k=3):
    """Model Soup / SWA: average adapter_model.safetensors across the top-K
    checkpoints by eval_general_512_ppl (or eval_val_loss)."""
    from safetensors.torch import load_file, save_file
    scored = []
    for entry in log_history:
        step = entry.get("step")
        metric = entry.get("eval_general_512_ppl") or entry.get("eval_val_loss")
        if step is not None and metric is not None:
            ckpt = os.path.join(output_dir, f"checkpoint-{int(step)}")
            sf = os.path.join(ckpt, "adapter_model.safetensors")
            if os.path.exists(sf):
                scored.append((metric, ckpt, sf))
    scored.sort(key=lambda x: x[0])
    chosen = scored[:k]
    if len(chosen) < 2:
        rprint("SWA skipped (<2 scored checkpoints available on disk)")
        return None
    avg = None
    for _, _, sf in chosen:
        sd = load_file(sf)
        if avg is None:
            avg = {n: t.float() for n, t in sd.items()}
        else:
            for n in avg:
                avg[n] += sd[n].float()
    # Reviewer fix: keep averaged adapter weights in fp32 (fp16 truncates small lora_B updates)
    for n in avg:
        avg[n] = (avg[n] / len(chosen)).to(torch.float32)
    swa_dir = os.path.join(final_dir, "swa_top%d" % len(chosen))
    os.makedirs(swa_dir, exist_ok=True)
    shutil.copy(os.path.join(chosen[0][1], "adapter_config.json"),
                os.path.join(swa_dir, "adapter_config.json"))
    save_file(avg, os.path.join(swa_dir, "adapter_model.safetensors"))
    rprint("SWA_SAVED averaged %d checkpoints (%s) -> %s"
           % (len(chosen), [os.path.basename(c[1]) for c in chosen], swa_dir))
    return swa_dir


def main():
    ap = argparse.ArgumentParser(description="Qwen3.8-27B NF4+FP16 DDP LoRA on 3x V100")
    ap.add_argument("--model-path", default=os.path.expanduser("~/models/v3-base"))
    ap.add_argument("--corpus", required=True, help="Main training JSONL (pre-filtered)")
    ap.add_argument("--replay-corpus", default=None, help="General-domain replay JSONL")
    ap.add_argument("--val-corpus", required=True, help="Held-out security val JSONL")
    ap.add_argument("--general-val-corpus", required=True, help="Held-out Wikipedia 512 JSONL")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--final-dir", default=None)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=None,
                    help="Auto: round(8192 / (seq_len * batch_size * WORLD)) = 3 on 3xV100 -> 9216 tok/step")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.0,
                    help="0.0 default for single-epoch CPT; use 0.05 for multi-epoch SFT.")
    ap.add_argument("--init-lora-weights", choices=["default", "nora"], default="nora",
                    help="'default' (vanilla Kaiming) or 'nora' (PEFT 0.22.0, sets alpha=r).")
    ap.add_argument("--loraplus-lr-ratio", type=float, default=4.0,
                    help="LoRA+ B/A LR ratio (1.0 disables LoRA+, 4.0 recommended for CPT).")
    ap.add_argument("--eval-steps", type=int, default=50)
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--swa-top-k", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--setup-only", action="store_true")
    args = ap.parse_args()

    if args.save_steps % args.eval_steps != 0:
        raise RuntimeError("save_steps (%d) must be a multiple of eval_steps (%d)"
                           % (args.save_steps, args.eval_steps))
    final_dir = args.final_dir or os.path.join(args.output_dir, "final")
    grad_accum = args.grad_accum or max(1, round(8192 / (args.seq_len * args.batch_size * WORLD)))
    toks_per_step = args.seq_len * args.batch_size * grad_accum * WORLD
    lora_alpha = args.lora_r if args.init_lora_weights == "nora" else 2 * args.lora_r
    wsd_decay = max(1, int(0.15 * args.max_steps))

    set_seed(args.seed)
    t0 = time.time()
    rprint("27B_V100 world=%d init=%s r=%d alpha=%d dropout=%.2f loraplus=%.1f "
           "seq=%d batch=%d accum=%d TOKENS_PER_STEP=%d max_steps=%d"
           % (WORLD, args.init_lora_weights, args.lora_r, lora_alpha, args.lora_dropout,
              args.loraplus_lr_ratio, args.seq_len, args.batch_size, grad_accum,
              toks_per_step, args.max_steps))

    tok = AutoTokenizer.from_pretrained(args.model_path)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model_path,
        quantization_config=bnb,
        dtype=torch.float16,
        attn_implementation="sdpa",
        device_map={"": LOCAL_RANK},
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        init_lora_weights=(True if args.init_lora_weights == "default" else args.init_lora_weights),
        target_modules=LORA_TARGETS_27B,
    )
    model = get_peft_model(model, lora_cfg)
    bad_rec = [n for n, p in model.named_parameters()
               if p.requires_grad and any(n.endswith(s) for s in RECURRENT_SUFFIXES)]
    if bad_rec:
        raise RuntimeError("Recurrent params unexpectedly trainable: %s" % bad_rec[:5])
    tp = sum(p.numel() for p in model.parameters() if p.requires_grad)
    rprint("27B_V100 trainable=%d (init=%s)" % (tp, args.init_lora_weights))
    if tp == 0:
        raise RuntimeError("0 trainable params — LORA_TARGETS_27B matched nothing")

    train_ds = load_dataset("json", data_files=args.corpus, split="train")
    if args.replay_corpus and os.path.exists(args.replay_corpus):
        rep_ds = load_dataset("json", data_files=args.replay_corpus, split="train")
        train_ds = concatenate_datasets([train_ds, rep_ds]).shuffle(seed=args.seed)
    val_ds = load_dataset("json", data_files=args.val_corpus, split="train")
    gen_ds = load_dataset("json", data_files=args.general_val_corpus, split="train")
    eval_ds = {"val": val_ds, "general_512": gen_ds}

    if args.setup_only:
        enc = tok(train_ds[0]["text"], truncation=True, max_length=args.seq_len,
                  return_tensors="pt").to(f"cuda:{LOCAL_RANK}")
        model.train()
        out = model(**enc, labels=enc["input_ids"].clone())
        if not torch.isfinite(out.loss):
            raise RuntimeError("FP16 overflow: non-finite loss %s" % out.loss)
        out.loss.backward()
        rprint("SETUP_OK loss=%.4f vram_peak=%.2fGiB time=%.1fs"
               % (out.loss.item(), torch.cuda.max_memory_allocated() / 2**30, time.time() - t0))
        return

    sft = SFTConfig(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=grad_accum,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="warmup_stable_decay",
        lr_scheduler_kwargs={"num_decay_steps": wsd_decay, "min_lr_ratio": 0.1, "decay_type": "cosine"},
        warmup_ratio=0.03,
        max_grad_norm=1.0,
        weight_decay=0.01,
        fp16=True,
        bf16=False,
        max_length=args.seq_len,
        packing=False,
        dataset_text_field="text",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False,
        optim="paged_adamw_8bit",
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        save_total_limit=6,
        load_best_model_at_end=True,
        metric_for_best_model="eval_general_512_ppl",
        greater_is_better=False,
        report_to="none",
        seed=args.seed,
    )

    trainer = LoRAPlusSFTTrainer(
        model=model,
        args=sft,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tok,
        loraplus_lr_ratio=args.loraplus_lr_ratio,
    )
    trainer.add_callback(GeneralGuardCallback(trainer))
    trainer.add_callback(EarlyStopOnGeneral(early_stopping_patience=args.patience, early_stopping_threshold=0.0))

    resume = None
    if args.resume and os.path.isdir(args.output_dir):
        cks = [d for d in os.listdir(args.output_dir) if d.startswith("checkpoint-")]
        if cks:
            resume = os.path.join(args.output_dir, max(cks, key=lambda d: int(d.split("-")[1])))
            rprint("RESUME from %s" % resume)

    trainer.train(resume_from_checkpoint=resume)

    if torch.distributed.is_initialized():
        torch.distributed.barrier()
    if RANK == 0:
        os.makedirs(final_dir, exist_ok=True)
        trainer.save_model(final_dir)
        tok.save_pretrained(final_dir)
        swa_dir = average_top_k_adapters(args.output_dir, trainer.state.log_history, final_dir, k=args.swa_top_k)
        meta = {
            "base_model": args.model_path,
            "init_lora_weights": args.init_lora_weights,
            "lora_r": args.lora_r,
            "lora_alpha": lora_alpha,
            "lora_dropout": args.lora_dropout,
            "loraplus_lr_ratio": args.loraplus_lr_ratio,
            "tokens_per_step": toks_per_step,
            "actual_steps": trainer.state.global_step,
            "best_checkpoint": trainer.state.best_model_checkpoint,
            "best_metric": trainer.state.best_metric,
            "swa_dir": swa_dir,
            "time_s": round(time.time() - t0, 1),
            "seed": args.seed,
        }
        with open(os.path.join(final_dir, "train_meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
        rprint("27B_V100_DONE steps=%d best=%s swa=%s time=%.1fs"
               % (trainer.state.global_step, trainer.state.best_model_checkpoint, swa_dir, time.time() - t0))


if __name__ == "__main__":
    main()
