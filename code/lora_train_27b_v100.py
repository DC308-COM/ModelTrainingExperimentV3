"""N1 / NEON §3.1 — dedicated Qwen3.8-27B LoRA CPT on 3x Tesla V100 (sm_70, pluto).

NOT overloaded onto qlora_train_qwen4.py (that is Qwen4-35B MoE). 27B is DENSE
Qwen3_5ForConditionalGeneration (36 DeltaNet + 12 full-attn), no fused MoE / PLE,
so NF4 IS valid here (NF4 was withdrawn only for Qwen4's unquantizable experts/PLE).

PRIMARY path: 4-bit NF4 + fp16 compute + DDP across 3x V100 (~18-22 GiB/card, no
PCIe weight all-gathers). V100 has NO native bf16 / FA2 → fp16 throughout. FSDP2
fp16 is a fallback only if NF4+fp16 shows quant degradation.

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
from datasets import load_dataset
from transformers import (
    AutoTokenizer, Qwen3_5ForConditionalGeneration, BitsAndBytesConfig,
    EarlyStoppingCallback, set_seed,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from peft.optimizers import create_loraplus_optimizer
from trl import SFTConfig, SFTTrainer

RANK = int(os.environ.get("RANK", "0"))
WORLD = int(os.environ.get("WORLD_SIZE", "1"))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))

# Dense 27B targets: self_attn + linear_attn + DENSE mlp (no shared_expert).
LORA_TARGETS = (
    r".*language_model\.layers\.\d+\.(self_attn|linear_attn|mlp)\."
    r"(q_proj|k_proj|v_proj|o_proj|in_proj_a|in_proj_b|in_proj_qkv|"
    r"in_proj_z|out_proj|gate_proj|up_proj|down_proj)"
)


def rprint(*a, **k):
    if RANK == 0:
        print(*a, **k, flush=True)


class LoRAPlusWSDTrainer(SFTTrainer):
    """LoRA+ optimizer (asymmetric A/B LR) + WSD sized to eff_max_steps."""
    loraplus_ratio = 4.0
    wsd_steps = 1000

    def create_optimizer(self):
        if self.optimizer is None:
            self.optimizer = create_loraplus_optimizer(
                model=self.model, optimizer_cls=torch.optim.AdamW,
                lr=self.args.learning_rate, loraplus_lr_ratio=self.loraplus_ratio,
                weight_decay=self.args.weight_decay)
        return self.optimizer

    def create_scheduler(self, num_training_steps, optimizer=None):
        return super().create_scheduler(self.wsd_steps, optimizer=optimizer)


def main():
    ap = argparse.ArgumentParser(description="27B LoRA CPT on 3x V100 (NF4 fp16 DDP, NoRA+LoRA+)")
    ap.add_argument("--corpus", required=True)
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
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--nora", action="store_true", default=True,
                    help="NoRA init (init_lora_weights=nora, lora_alpha=r); --no-nora for vanilla")
    ap.add_argument("--no-nora", dest="nora", action="store_false")
    ap.add_argument("--time-step", action="store_true")
    ap.add_argument("--hourly-rate", type=float, default=0.0)  # pluto free
    args = ap.parse_args()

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
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model_path, quantization_config=bnb, torch_dtype=torch.float16,
        device_map={"": LOCAL_RANK})
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.enable_input_require_grads()

    lora = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_r if args.nora else 2 * args.lora_r,
        lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        target_modules=LORA_TARGETS,
        init_lora_weights="nora" if args.nora else True,
    )
    model = get_peft_model(model, lora)  # PEFT before DDP wrap
    tp = sum(p.numel() for p in model.parameters() if p.requires_grad)
    rprint("TRAIN trainable=%d (NoRA adds zero extra params)" % tp)

    ds = load_dataset("json", data_files=args.corpus, split="train")
    if args.val_corpus and os.path.exists(args.val_corpus):
        val_ds = load_dataset("json", data_files=args.val_corpus, split="train")
        train_ds = ds.select(range(min(args.max_samples, len(ds))))
    else:
        need = args.max_samples + args.val_samples
        ds = ds.select(range(min(need, len(ds))))
        train_ds = ds.select(range(min(args.max_samples, len(ds))))
        val_ds = ds.select(range(args.max_samples, min(need, len(ds))))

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
        warmup_ratio=0.03, fp16=True, bf16=False,
        max_length=args.seq_len, packing=False, dataset_text_field="text",
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch", logging_steps=10,
        save_steps=args.save_steps, save_total_limit=6, eval_strategy="steps",
        eval_steps=args.eval_steps, load_best_model_at_end=True,
        metric_for_best_model="eval_loss", greater_is_better=False,
        report_to="none", seed=args.seed, ddp_find_unused_parameters=False,
    )
    trainer = LoRAPlusWSDTrainer(model=model, args=sft, train_dataset=train_ds,
                                 eval_dataset=val_ds, processing_class=tok)
    trainer.add_callback(EarlyStoppingCallback(early_stopping_patience=args.patience,
                                               early_stopping_threshold=0.0))

    if args.time_step:
        import statistics
        batch = next(iter(trainer.get_train_dataloader()))
        batch = {k: v.to(LOCAL_RANK) for k, v in batch.items() if torch.is_tensor(v)}
        for _ in range(2):
            trainer.training_step(trainer.model, batch)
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
            rprint("TIME_STEP steps=%d hours=%.2f" % (s, s * step_s / 3600))
        return

    trainer.train()
    trainer.save_model(args.output_dir)
    tok.save_pretrained(args.output_dir)
    rprint("LORA_27B_V100 DONE steps=%d best=%s time=%.1fs"
           % (trainer.state.global_step, trainer.state.best_model_checkpoint, time.time() - t0))


if __name__ == "__main__":
    main()
