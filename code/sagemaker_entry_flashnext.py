"""SageMaker entry point — Flash-Next QLoRA (CJ deltas 2026-11-21).

Installs the proven freeze, maps SageMaker hyperparameters (underscore keys)
to qlora_train_flashnext.py CLI flags. Defaults implement the three deltas:
  max_steps=-1 / num_epochs=1, eval_steps=1 (+eval_batch_size lever),
  save_steps=1 / save_total_limit=3 / adapter-only / best survives rotation.
Trainer checkpoints go to /opt/ml/checkpoints (CheckpointConfig S3 sync);
the final best adapter goes to /opt/ml/model (model.tar.gz).
"""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))

def pip(*args):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-cache-dir", *args])

print("=== installing torch 2.8.0+cu128 ===", flush=True)
pip("torch==2.8.0+cu128", "torchvision==0.23.0+cu128", "torchaudio==2.8.0+cu128",
    "--index-url", "https://download.pytorch.org/whl/cu128")
print("=== installing training freeze ===", flush=True)
pip("-r", os.path.join(HERE, "requirements-training.txt"))

hp = {}
hp_path = "/opt/ml/input/config/hyperparameters.json"
if os.path.exists(hp_path):
    hp = json.load(open(hp_path))
print("hyperparameters:", json.dumps(hp), flush=True)

corpus_file = hp.get("corpus_file", "combined_full_corpus.jsonl")
corpus = os.path.join("/opt/ml/input/data/training", corpus_file)
model_path = hp.get("model_path", "/opt/ml/input/data/base_model")

cmd = [
    sys.executable, os.path.join(HERE, "qlora_train_flashnext.py"),
    "--corpus", corpus,
    "--model-path", model_path,
    "--output-dir", hp.get("output_dir", "/opt/ml/checkpoints"),
    "--final-dir", hp.get("final_dir", "/opt/ml/model"),
    "--max-samples", str(hp.get("max_samples", "-1")),
    "--val-samples", str(hp.get("val_samples", "2000")),
    "--num-epochs", str(hp.get("num_epochs", "1")),
    "--max-steps", str(hp.get("max_steps", "-1")),
    "--seq-len", str(hp.get("seq_len", "1024")),
    "--batch-size", str(hp.get("batch_size", "1")),
    "--grad-accum", str(hp.get("grad_accum", "8")),
    "--lr", str(hp.get("lr", "2e-4")),
    "--lora-r", str(hp.get("lora_r", "32")),
    "--eval-steps", str(hp.get("eval_steps", "1")),
    "--eval-batch-size", str(hp.get("eval_batch_size", "16")),
    "--patience", str(hp.get("patience", "3")),
    "--save-steps", str(hp.get("save_steps", "1")),
    "--save-total-limit", str(hp.get("save_total_limit", "3")),
    "--target-set", hp.get("target_set", "attn_shared"),
    "--dataset-num-proc", str(hp.get("dataset_num_proc", "16")),
    "--seed", str(hp.get("seed", "42")),
    "--verify-shards", hp.get("verify_shards", "true"),
]
if hp.get("expert_rank"):
    cmd += ["--expert-rank", str(hp["expert_rank"])]
if str(hp.get("setup_only", "false")).lower() == "true":
    cmd.append("--setup-only")
if hp.get("timing_steps"):
    cmd += ["--timing-steps", str(hp["timing_steps"])]

print("=== running:", " ".join(cmd), flush=True)
subprocess.check_call(cmd)
print("=== entry point flashnext complete ===", flush=True)
