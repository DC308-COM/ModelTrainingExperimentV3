"""
QLoRA v2 — Security-domain continued pretraining with validation + early stopping.
================================================================================

WHAT THIS DOES:
    Takes a frozen 27B base model (Qwen3.8-27B, abliterated), quantizes it to 4-bit
    to fit in GPU memory, bolts small trainable LoRA matrices onto every attention
    and MLP projection, and trains those matrices on a cybersecurity corpus. The
    base weights NEVER change. Only the LoRA adapter (~466 MB at r=32) is learned.

    After training, the adapter is a small file you load ON TOP of the base model.
    It makes the model better at security tasks without degrading general ability.

WHY QLoRA (not full fine-tune):
    Full fine-tune of 27B in BF16 needs ~54 GB just for weights + ~108 GB for
    optimizer states (AdamW keeps 2 copies per param). That's 160+ GB — doesn't
    fit on any single GPU. QLoRA quantizes the base to 4-bit (~14 GB), freezes it,
    and only trains the LoRA matrices (~233M params at r=32). Optimizer states
    only exist for the trainable params. Total VRAM: ~40 GB. Fits one L40S 48 GB.

WHY v2 (what went wrong in v1):
    v1 had NO validation set, NO early stopping, and save_total_limit=2 with no
    S3 checkpoint sync. Result: ran 3000 steps when loss plateaued at step 250
    (wasted $55), and all intermediate checkpoints were permanently lost. We
    couldn't tell if step 250 or step 3000 was the best adapter.

    v2 fixes this: held-out val set, eval every 50 steps, early stop after 3
    evals without improvement, keeps the best checkpoint, syncs to S3.
    Same recipe that worked for the Chatterbox voice LoRAs (Patrick, Feynman).

ARCHITECTURE NOTE:
    The base is a HYBRID model: 36 SSM/DeltaNet layers + 12 full-attention layers
    (48 total). transformers class: Qwen3_5ForConditionalGeneration. The LoRA
    targets BOTH attention types (self_attn for full-attention, linear_attn for
    SSM) plus all MLP projections. This is why the regex is complex.

ENVIRONMENT:
    Runs on AWS SageMaker ml.g6e.4xlarge (1x L40S 48 GB, 128 GiB RAM).
    Entry point: sagemaker_entry_v2.py installs the freeze, then calls this script.
    Input channels (File mode): training (corpus), base_model (weights), code (this).
    Output: /opt/ml/model → tarred into model.tar.gz at job end. NO CheckpointConfig
    (LocalPath=/opt/ml/model is a reserved SageMaker path → CreateTrainingJob rejects
    it); the best checkpoint is preserved in the tar instead of synced incrementally.

SEED:
    42. Same seed used to shuffle the corpus (random.seed(42) in the external sort).
    Reproducible: same data order, same weight init, same dropout masks.
"""

import argparse
import json
import os
import shutil
import time

import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    Qwen3_5ForConditionalGeneration,  # Hybrid SSM/DeltaNet + full-attention
    BitsAndBytesConfig,               # 4-bit quantization config
    EarlyStoppingCallback,            # Halts training when val loss plateaus
    set_seed,                         # Fixes all RNG seeds for reproducibility
)
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTConfig, SFTTrainer  # HuggingFace TRL's supervised fine-tuning trainer


# =============================================================================
# CONFIGURATION CONSTANTS
# =============================================================================

# Fallback model path (overridden by --model-path or WSP_MODEL env var).
# On SageMaker, the base_model channel mounts at /opt/ml/input/data/base_model.
MODEL_PATH = os.environ.get("WSP_MODEL", "/root/models/Qwen3.8-27B")

# LoRA TARGET MODULES — which weight matrices get trainable adapters.
#
# The regex matches ALL projection layers in the language model:
#   - self_attn.{q,k,v,o}_proj  → full-attention layers (12 of 48)
#   - linear_attn.{in_proj_a,in_proj_b,in_proj_qkv,in_proj_z,out_proj}
#                                → SSM/DeltaNet layers (36 of 48)
#   - mlp.{gate,up,down}_proj   → feed-forward in every layer
#
# WHY ALL OF THEM: the security domain shift is broad (29 shelves). Training
# only attention would miss the MLP knowledge storage. Training only MLP would
# miss the attention routing. Both need to adapt.
#
# WHY NOT vision tower or lm_head: we're doing text-only continued pretraining.
# The vision tower is irrelevant, and lm_head (token prediction) should stay
# frozen to preserve the base vocabulary distribution.
#
# VERIFIED: Run 1 setup gate confirmed 116.7M trainable params at r=16.
# At r=32, expect ~233M (doubles with rank).
LORA_TARGETS = (
    r".*language_model\.layers\.\d+\.(self_attn|linear_attn|mlp)\."
    r"(q_proj|k_proj|v_proj|o_proj|in_proj_a|in_proj_b|in_proj_qkv|"
    r"in_proj_z|out_proj|gate_proj|up_proj|down_proj)"
)


# =============================================================================
# MAIN
# =============================================================================

def main():
    # -------------------------------------------------------------------------
    # ARGUMENT PARSING
    # All args are passed by sagemaker_entry_v2.py, mapped from SageMaker
    # hyperparameters (underscore keys → hyphen CLI flags).
    # -------------------------------------------------------------------------
    ap = argparse.ArgumentParser(description="QLoRA v2 security training")
    ap.add_argument("--corpus", default="/workspace/wsp/security_corpus.jsonl",
                    help="Path to training corpus JSONL (field: 'text')")
    ap.add_argument("--output-dir", default="/workspace/wsp/qlora_security",
                    help="Where checkpoints + final adapter are saved")
    ap.add_argument("--max-samples", type=int, default=40000,
                    help="Training samples to use (subset of corpus per epoch)")
    ap.add_argument("--val-samples", type=int, default=2000,
                    help="Held-out validation samples (NOT trained on)")
    ap.add_argument("--max-steps", type=int, default=1000,
                    help="CEILING on training steps. Early stopping will likely "
                         "halt well before this (v1 showed convergence at ~250).")
    ap.add_argument("--seq-len", type=int, default=1024,
                    help="Max tokens per sample. Longer texts are truncated.")
    ap.add_argument("--batch-size", type=int, default=1,
                    help="Per-device batch size. 1 because 48GB VRAM is tight.")
    ap.add_argument("--grad-accum", type=int, default=8,
                    help="Gradient accumulation steps. Effective batch = 1*8 = 8. "
                         "Simulates batch=8 without the VRAM cost.")
    ap.add_argument("--lr", type=float, default=2e-4,
                    help="Peak learning rate. Cosine decay to ~0 over max_steps.")
    ap.add_argument("--lora-r", type=int, default=32,
                    help="LoRA rank. r=32 → 233M trainable params, ~466MB adapter. "
                         "Higher rank = more expressive but bigger file.")
    ap.add_argument("--eval-steps", type=int, default=50,
                    help="Run validation every N steps. 50 matches the convergence "
                         "horizon (v1 plateaued by step 250 = 5 evals).")
    ap.add_argument("--patience", type=int, default=3,
                    help="Early stop after N consecutive evals without val improvement. "
                         "3 evals × 50 steps = 150 steps of grace. If val hasn't "
                         "improved in 150 steps, we're done.")
    ap.add_argument("--save-steps", type=int, default=50,
                    help="Save a checkpoint every N steps (matches eval cadence).")
    ap.add_argument("--save-total-limit", type=int, default=6,
                    help="Keep at most 6 checkpoints on disk during training (older "
                         "ones rotated out). No CheckpointConfig (reserved LocalPath); "
                         "at job end the BEST checkpoint is preserved in model.tar.gz "
                         "and the other intermediate dirs are cleaned up.")
    ap.add_argument("--seed", type=int, default=42,
                    help="RNG seed. 42 = same as corpus shuffle. Reproducible.")
    ap.add_argument("--model-path", default=None,
                    help="Base model directory (overrides WSP_MODEL env)")
    ap.add_argument("--setup-only", action="store_true",
                    help="FEASIBILITY GATE: load model, apply LoRA, run one "
                         "fwd/bwd pass, print stats, exit. No training. ~$0.50.")
    args = ap.parse_args()
    model_path = args.model_path or MODEL_PATH

    # -------------------------------------------------------------------------
    # REPRODUCIBILITY
    # Fixes Python, NumPy, PyTorch (CPU+CUDA), and transformers RNG seeds.
    # Without this, dropout masks and data ordering differ between runs.
    # -------------------------------------------------------------------------
    set_seed(args.seed)

    t0 = time.time()

    # -------------------------------------------------------------------------
    # TOKENIZER
    # Loads the base model's tokenizer. Sets pad_token = eos_token if missing
    # (Qwen models often don't define a pad token; needed for batching).
    # -------------------------------------------------------------------------
    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    # -------------------------------------------------------------------------
    # 4-BIT QUANTIZATION (the "Q" in QLoRA)
    #
    # NF4 (NormalFloat4): a 4-bit data type optimized for normally-distributed
    # weights (which neural net weights approximately are). Better than INT4
    # for preserving model quality at extreme compression.
    #
    # Double quantization: quantizes the quantization constants themselves,
    # saving ~0.4 bits/param extra. Marginal quality cost, meaningful VRAM save.
    #
    # Compute dtype BF16: math happens in bfloat16 (not 4-bit). The 4-bit weights
    # are dequantized on-the-fly during forward/backward. Only storage is 4-bit.
    #
    # RESULT: 27B params × 4 bits ≈ 14 GB instead of 54 GB (BF16). Fits L40S.
    # -------------------------------------------------------------------------
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    print("loading 4-bit base...", flush=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_path,
        quantization_config=bnb,
        torch_dtype=torch.bfloat16,   # Non-quantized layers (embeddings, norms) in BF16
        device_map="cuda",            # Put everything on GPU (single-GPU setup)
    )

    # -------------------------------------------------------------------------
    # PREPARE FOR k-BIT TRAINING
    #
    # 1. Freezes ALL base parameters (requires_grad=False). Only LoRA will train.
    # 2. Enables gradient checkpointing: trades compute for memory by recomputing
    #    activations during backward instead of storing them. ~30% slower but
    #    saves ~40% activation VRAM. Essential for fitting training in 48 GB.
    # 3. Casts layer norms to FP32 for numerical stability during training.
    # -------------------------------------------------------------------------
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    print("base loaded %.1fs" % (time.time() - t0), flush=True)

    # -------------------------------------------------------------------------
    # LoRA CONFIGURATION
    #
    # r=32: rank of the decomposition. Each targeted weight matrix W (e.g. 2560×2560)
    #   gets two small matrices: A (2560×32) and B (32×2560). The update is A×B.
    #   Only A and B are trained. W stays frozen.
    #
    # alpha=64 (2×r): scaling factor. The actual update is (alpha/r) × A×B = 2×A×B.
    #   Convention: alpha=2r gives an effective learning rate multiplier of 2.
    #   This is standard practice (matches the Chatterbox recipe).
    #
    # dropout=0.05: randomly zeros 5% of LoRA activations during training.
    #   Regularization to prevent overfitting. Mild — we have tons of data.
    #
    # bias="none": don't train bias terms. Saves params, negligible quality impact.
    #
    # task_type="CAUSAL_LM": tells PEFT this is autoregressive language modeling.
    #   Affects how the model is wrapped (causal mask, label shifting).
    # -------------------------------------------------------------------------
    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=2 * args.lora_r,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGETS,
    )

    # -------------------------------------------------------------------------
    # DATASET LOADING + TRAIN/VAL SPLIT
    #
    # The corpus is a single JSONL file: 9.26M lines, each {"text": "..."}.
    # Already deduped and globally shuffled (seed=42) on telesto.
    #
    # We take the FIRST 40,000 samples for training and the NEXT 2,000 for val.
    # Because the corpus is pre-shuffled, this is effectively a random split.
    # The val samples are NEVER seen during training — they measure generalization.
    #
    # WHY 40K not all 9.26M: at batch=8, seq=1024, one epoch of 40K = 5000 steps.
    # We'll early-stop around 300-500 steps (< 10% of one epoch). Using more
    # samples wouldn't change anything — we never see them all anyway.
    #
    # MEMORY NOTE: load_dataset materializes the full 9.26M-row index in RAM
    # (~2-3 GB for the Arrow table). The actual text is memory-mapped from disk.
    # 128 GiB RAM handles this easily. On a smaller box, use streaming=True.
    #
    # GUARD: if the corpus is smaller than requested (e.g. smoke test with 10K
    # rows), we adjust proportionally instead of crashing with IndexError.
    # -------------------------------------------------------------------------
    ds = load_dataset("json", data_files=args.corpus, split="train")
    total_needed = args.max_samples + args.val_samples
    available = len(ds)

    if available < total_needed:
        # Corpus too small — use 95% train, 5% val (minimum 100 val samples)
        args.val_samples = max(100, available // 20)
        args.max_samples = available - args.val_samples
        print("WARNING: corpus only %d rows, adjusted train=%d val=%d"
              % (available, args.max_samples, args.val_samples), flush=True)
    else:
        # Normal case: take first 42K rows (40K train + 2K val)
        ds = ds.select(range(total_needed))

    train_ds = ds.select(range(args.max_samples))
    val_ds = ds.select(range(args.max_samples, args.max_samples + args.val_samples))
    print("corpus train=%d val=%d seed=%d" % (len(train_ds), len(val_ds), args.seed), flush=True)

    # -------------------------------------------------------------------------
    # SETUP-ONLY MODE (feasibility gate)
    #
    # Loads the model, applies LoRA, runs ONE forward+backward pass on a single
    # sample, prints stats, and exits. Purpose: verify the hybrid SSM backward
    # pass works, VRAM fits, and trainable param count is correct BEFORE
    # committing GPU-hours to a full run. Costs ~$0.50 (14 min on L40S).
    #
    # If this passes, the full run will work. If it OOMs or crashes here,
    # we fix the config before spending $60.
    # -------------------------------------------------------------------------
    if args.setup_only:
        from peft import get_peft_model
        m = get_peft_model(model, lora)
        trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
        total = sum(p.numel() for p in m.parameters())
        print("SETUP trainable=%d total=%d pct=%.4f%%"
              % (trainable, total, 100 * trainable / total), flush=True)

        # Tokenize one sample and run fwd+bwd
        ex = train_ds[0]["text"]
        enc = tok(ex, truncation=True, max_length=args.seq_len, return_tensors="pt")
        dev = next(m.parameters()).device
        enc = {k: v.to(dev) for k, v in enc.items()}
        print("SETUP sample tokens=%d" % enc["input_ids"].shape[1], flush=True)

        m.train()
        out = m(**enc, labels=enc["input_ids"].clone())
        out.loss.backward()  # THE critical test: does the SSM backward work?
        gsum = sum(p.grad.norm().item() for p in m.parameters() if p.grad is not None)
        print("SETUP smoke loss=%.3f grad_norm_sum=%.3f" % (out.loss.item(), gsum), flush=True)
        print("SETUP_OK time=%.1fs" % (time.time() - t0), flush=True)
        return

    # -------------------------------------------------------------------------
    # TRAINING CONFIGURATION (SFTConfig)
    #
    # This is the HuggingFace Trainer's config, extended by TRL for supervised
    # fine-tuning. Every parameter explained:
    # -------------------------------------------------------------------------
    sft = SFTConfig(
        output_dir=args.output_dir,

        # BATCHING: batch=1 per device, accumulate 8 steps → effective batch=8.
        # Each step processes 8 × 1024 = 8192 tokens. VRAM-friendly.
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,

        # DURATION: ceiling, not target. Early stopping will halt earlier.
        max_steps=args.max_steps,

        # LEARNING RATE: 2e-4 peak, cosine decay to ~0 over max_steps.
        # Warmup 50 steps (ramp from 0 to 2e-4) prevents early instability.
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=50,

        # PRECISION: BF16 training (matches the quantized compute dtype).
        bf16=True,

        # SEQUENCE: max 1024 tokens per sample. Longer texts truncated.
        # packing=False: one sample per sequence (no concatenation).
        # Simpler, avoids cross-sample attention contamination.
        max_length=args.seq_len,
        packing=False,
        dataset_text_field="text",  # JSONL field containing the training text

        # MEMORY: gradient checkpointing (recompute activations in backward).
        # Already enabled in prepare_model_for_kbit_training, reinforced here.
        gradient_checkpointing=True,

        # OPTIMIZER: paged_adamw_8bit — AdamW with 8-bit optimizer states.
        # "Paged" means optimizer states can spill to CPU RAM if GPU is full.
        # Saves ~50% optimizer VRAM vs standard AdamW. Quality impact: negligible.
        optim="paged_adamw_8bit",

        # LOGGING: print train loss every 10 steps (visible in CloudWatch).
        logging_steps=10,

        # CHECKPOINTING: save every 50 steps, keep last 6.
        # CheckpointConfig syncs to S3 incrementally (before local deletion).
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,

        # VALIDATION: evaluate on held-out val set every 50 steps.
        # This is the signal that drives early stopping.
        eval_strategy="steps",
        eval_steps=args.eval_steps,

        # BEST MODEL SELECTION: at the end of training (or early stop),
        # automatically load the checkpoint with the LOWEST val loss.
        # This is the adapter we ship — not necessarily the last one.
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,  # Lower loss = better

        # MISC: no wandb/tensorboard reporting (SageMaker CloudWatch is enough).
        report_to="none",
        seed=args.seed,
    )

    # -------------------------------------------------------------------------
    # TRAINER INITIALIZATION
    #
    # SFTTrainer handles: tokenization, LoRA application (via peft_config),
    # training loop, evaluation, checkpointing, and early stopping callbacks.
    #
    # processing_class=tok: TRL ≥0.12 uses this (replaces older 'tokenizer' arg).
    # peft_config=lora: SFTTrainer applies LoRA internally (no manual get_peft_model).
    # eval_dataset=val_ds: the held-out set for validation evals.
    # -------------------------------------------------------------------------
    trainer = SFTTrainer(
        model=model,
        args=sft,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tok,
        peft_config=lora,
    )

    # -------------------------------------------------------------------------
    # EARLY STOPPING CALLBACK
    #
    # Monitors eval_loss after each validation. If it doesn't improve by at
    # least `threshold` for `patience` consecutive evals, training halts.
    #
    # threshold=0.0: ANY improvement counts (even 0.0001). We don't want to
    # stop prematurely because improvements are "too small" — at this data
    # scale, small improvements are still real learning.
    #
    # patience=3: after 3 evals (150 steps) without improvement, we're done.
    # Combined with eval_steps=50: first eval at step 50, then 100, 150, 200...
    # If loss plateaus at step 250 (like v1), we halt at step 400 (250 + 150).
    #
    # INTERACTION WITH load_best_model_at_end: when early stopping fires,
    # the trainer loads the BEST checkpoint (lowest val loss), not the last.
    # So even if we overshoot by 150 steps, the shipped adapter is the winner.
    # -------------------------------------------------------------------------
    trainer.add_callback(EarlyStoppingCallback(
        early_stopping_patience=args.patience,
        early_stopping_threshold=0.0,
    ))

    # -------------------------------------------------------------------------
    # LOG TRAINABLE PARAMS (sanity check)
    # At r=32: expect ~233M trainable (1.55% of 15B total).
    # If this shows 0 or a tiny number, the LoRA regex didn't match. Abort.
    # -------------------------------------------------------------------------
    tp = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    print("TRAIN trainable=%d steps=%d eff_batch=%d seq=%d val=%d patience=%d eval_every=%d"
          % (tp, args.max_steps, args.batch_size * args.grad_accum,
             args.seq_len, len(val_ds), args.patience, args.eval_steps), flush=True)

    # -------------------------------------------------------------------------
    # RESUME LOGIC
    #
    # If output_dir already has checkpoint-N dirs (e.g. job restarted by
    # SageMaker after a spot interruption), resume from the latest one.
    # The checkpoint contains: adapter weights, optimizer state, LR scheduler
    # state, RNG seeds, and trainer_state.json (step count, best metric).
    # Training continues exactly where it left off.
    #
    # On a fresh run, output_dir is empty → resume=None → train from scratch.
    # -------------------------------------------------------------------------
    resume = None
    if os.path.isdir(args.output_dir):
        cks = [d for d in os.listdir(args.output_dir) if d.startswith("checkpoint-")]
        if cks:
            latest = max(cks, key=lambda d: int(d.split("-")[1]))
            resume = os.path.join(args.output_dir, latest)
            print("RESUME from %s" % resume, flush=True)

    # -------------------------------------------------------------------------
    # TRAIN!
    #
    # This is the main loop. SFTTrainer handles:
    #   - Tokenizing batches from train_ds
    #   - Forward pass (4-bit base + LoRA)
    #   - Loss computation (cross-entropy on next-token prediction)
    #   - Backward pass (gradients flow through LoRA only, base is frozen)
    #   - Optimizer step (paged AdamW 8-bit on LoRA params)
    #   - LR scheduler step (cosine decay)
    #   - Logging (every 10 steps)
    #   - Evaluation (every 50 steps on val_ds)
    #   - Checkpointing (every 50 steps, keep 6)
    #   - Early stopping check (after each eval)
    #   - Best model tracking (lowest eval_loss)
    #
    # When early stopping fires OR max_steps is reached:
    #   - load_best_model_at_end restores the winning checkpoint
    #   - trainer.state.best_model_checkpoint = path to winner
    #   - trainer.state.best_metric = winning eval_loss value
    # -------------------------------------------------------------------------
    trainer.train(resume_from_checkpoint=resume)

    # -------------------------------------------------------------------------
    # CHECKPOINT CLEANUP  (v2 fix 2026-11-20: CheckpointConfig DROPPED)
    #
    # CheckpointConfig.LocalPath=/opt/ml/model is a RESERVED SageMaker path
    # (/opt/ml, /tmp, /usr/local/nvidia are reserved), so CreateTrainingJob
    # REJECTS it ("LocalPath ... is a reserved path"). Run 3 therefore runs
    # WITHOUT CheckpointConfig: checkpoints are NOT synced to S3 incrementally.
    #
    # The old cleanup deleted ALL checkpoint dirs assuming S3 already had them.
    # With no CheckpointConfig that would PERMANENTLY LOSE the checkpoints.
    # Instead: PRESERVE the best checkpoint (the Dropbox preservation gate needs
    # it) and delete the other intermediate dirs to keep output.tar.gz small.
    # The best adapter is already loaded (load_best_model_at_end=True) and is
    # saved clean below. train_meta.json records best_checkpoint for delivery.
    # -------------------------------------------------------------------------
    best_ckpt = trainer.state.best_model_checkpoint
    if best_ckpt:
        keep_name = os.path.basename(best_ckpt.rstrip("/"))
    else:
        cks = [d for d in os.listdir(args.output_dir) if d.startswith("checkpoint-")]
        keep_name = max(cks, key=lambda d: int(d.split("-")[1])) if cks else None
    for d in os.listdir(args.output_dir):
        if d.startswith("checkpoint-") and d != keep_name:
            shutil.rmtree(os.path.join(args.output_dir, d), ignore_errors=True)
    print("kept best checkpoint %s; cleaned other checkpoint dirs (no CheckpointConfig)"
          % keep_name, flush=True)

    # -------------------------------------------------------------------------
    # SAVE FINAL ADAPTER
    #
    # trainer.save_model saves ONLY the LoRA adapter weights (not the base).
    # At this point, the best model is loaded (load_best_model_at_end=True).
    # Output: adapter_model.safetensors + adapter_config.json (~466 MB at r=32).
    #
    # tok.save_pretrained saves the tokenizer alongside (needed for inference).
    # -------------------------------------------------------------------------
    trainer.save_model(args.output_dir)
    tok.save_pretrained(args.output_dir)

    # -------------------------------------------------------------------------
    # TRAINING METADATA
    #
    # Written to train_meta.json in the output dir. Records everything needed
    # to understand what happened: config, actual steps, best checkpoint,
    # whether early stopping fired, and wall-clock time.
    #
    # This is what the post-training pipeline reads to know which checkpoint
    # to pull from S3 for the Dropbox preservation gate.
    # -------------------------------------------------------------------------
    best_step = trainer.state.best_model_checkpoint
    best_loss = trainer.state.best_metric
    meta = {
        "corpus": args.corpus,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "max_steps": args.max_steps,
        "actual_steps": trainer.state.global_step,
        "seq_len": args.seq_len,
        "lora_r": args.lora_r,
        "lr": args.lr,
        "trainable": tp,
        "time_s": time.time() - t0,
        "best_checkpoint": best_step,
        "best_eval_loss": best_loss,
        "early_stopped": trainer.state.global_step < args.max_steps,
        "seed": args.seed,
    }
    json.dump(meta, open(os.path.join(args.output_dir, "train_meta.json"), "w"), indent=1)
    print("QLORA DONE time=%.1fs steps=%d best=%s eval_loss=%s early_stopped=%s"
          % (time.time() - t0, trainer.state.global_step, best_step,
             best_loss if best_loss is not None else "N/A",
             meta["early_stopped"]), flush=True)


if __name__ == "__main__":
    main()