"""SageMaker entry point Qwen4 — bf16/fp16 + FSDP LoRA / selective full-FT.

NEON staged update (2026-12-14):
  - Forwards all newly added trainer flags (--general-val-corpus, --val-corpus,
    --gsm8k-val, --frozen-suite-dir, --shelf-weights, --wsd-steps,
    --wsd-decay-steps, --resume) so SageMaker runs do not silently fall back
    to security val as the general-domain guard.
  - Keeps F1 recipe override discipline (max_steps/lr/eval_steps/save_steps
    passed only when explicitly specified in hyperparameters.json).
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

TRAIN_DIR = "/opt/ml/input/data/training"
corpus_file = hp.get("corpus_file", "combined_qwen4_corpus.jsonl")
corpus = os.path.join(TRAIN_DIR, corpus_file)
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

def _train_path(val):
    s = str(val)
    return s if os.path.isabs(s) else os.path.join(TRAIN_DIR, s)

# Auto-resolved in the trainer unless explicitly overridden:
for hp_key, flag in [
    ("seq_len", "--seq-len"),
    ("batch_size", "--batch-size"),
    ("grad_accum", "--grad-accum"),
    ("lora_r", "--lora-r"),
    ("param_path", "--param-path"),
    ("val_eval_samples", "--val-eval-samples"),
    # F1: recipe knobs only as explicit overrides (trainer auto-resolves lr/ceiling/cadence)
    ("max_steps", "--max-steps"),
    ("lr", "--lr"),
    ("eval_steps", "--eval-steps"),
    ("save_steps", "--save-steps"),
    ("wsd_steps", "--wsd-steps"),
    ("wsd_decay_steps", "--wsd-decay-steps"),
    ("shelf_weights", "--shelf-weights"),
    ("frozen_eval_sha256", "--frozen-eval-sha256"),
    ("decontam_ngram", "--decontam-ngram"),
    ("merge_done_marker", "--merge-done-marker"),
    ("audited_selection_hash", "--audited-selection-hash"),
    ("target_tokens_per_step", "--target-tokens-per-step"),
    ("fsdp_layer_cls", "--fsdp-layer-cls"),
    ("lora_target_parameters", "--lora-target-parameters"),
]:
    if hp.get(hp_key):
        cmd += [flag, str(hp[hp_key])]

# File/directory paths mounted in the training channel:
for hp_key, flag in [
    ("replay_corpus", "--replay-corpus"),
    ("val_corpus", "--val-corpus"),
    ("general_val_corpus", "--general-val-corpus"),
    ("gsm8k_val", "--gsm8k-val"),
    ("frozen_eval", "--frozen-eval"),
    ("frozen_suite_dir", "--frozen-suite-dir"),
    ("pre_cutoff_ids", "--pre-cutoff-ids"),
]:
    if hp.get(hp_key):
        cmd += [flag, _train_path(hp[hp_key])]

if hp.get("holdout_shelves") is not None:
    cmd += ["--holdout-shelves", str(hp["holdout_shelves"])]
if str(hp.get("packing", "")).lower() == "true":
    cmd.append("--packing")
elif str(hp.get("packing", "")).lower() == "false":
    cmd.append("--no-packing")
# F18: PLE on CPU everywhere; --no-ple-on-cpu removed.
if str(hp.get("ple_on_cpu", "true")).lower() == "true":
    cmd.append("--ple-on-cpu")
if str(hp.get("no_fsdp", "false")).lower() == "true":
    cmd.append("--no-fsdp")
if str(hp.get("resume", "false")).lower() == "true":
    cmd.append("--resume")
if str(hp.get("setup_only", "false")).lower() == "true":
    cmd.append("--setup-only")
if str(hp.get("time_step", "false")).lower() == "true":
    cmd.append("--time-step")

print("=== running:", " ".join(cmd), flush=True)
subprocess.check_call(cmd)
print("=== entry point qwen4 complete ===", flush=True)
