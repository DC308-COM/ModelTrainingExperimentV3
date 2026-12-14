"""SageMaker entry point v2 — calls qlora_train_v2.py with val + early stopping."""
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
    sys.executable, os.path.join(HERE, "qlora_train_v2.py"),
    "--corpus", corpus,
    "--model-path", model_path,
    "--output-dir", "/opt/ml/model",
    "--max-samples", str(hp.get("max_samples", "40000")),
    "--val-samples", str(hp.get("val_samples", "2000")),
    "--max-steps", str(hp.get("max_steps", "3000")),
    "--seq-len", str(hp.get("seq_len", "1024")),
    "--batch-size", str(hp.get("batch_size", "1")),
    "--grad-accum", str(hp.get("grad_accum", "8")),
    "--lr", str(hp.get("lr", "2e-4")),
    "--lora-r", str(hp.get("lora_r", "32")),
    "--eval-steps", str(hp.get("eval_steps", "100")),
    "--patience", str(hp.get("patience", "5")),
    "--save-steps", str(hp.get("save_steps", "100")),
    "--save-total-limit", str(hp.get("save_total_limit", "6")),
    "--seed", str(hp.get("seed", "42")),
]
if str(hp.get("setup_only", "false")).lower() == "true":
    cmd.append("--setup-only")

print("=== running:", " ".join(cmd), flush=True)
subprocess.check_call(cmd)
print("=== entry point v2 complete ===", flush=True)