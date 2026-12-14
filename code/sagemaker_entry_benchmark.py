"""SageMaker entry point — gate-3 four-way benchmark.

Installs the proven freeze, extracts Run 2 / Run 3 adapters from their
model.tar.gz channels, downloads the HF r=16 adapter, then runs benchmark_v2.py
(4-bit NF4, identical harness across base / hf_r16 / run2_r32 / run3_r32).
"""
import json, os, subprocess, sys, tarfile

# Force standard HTTP downloads (avoid xet/hf-transfer protocol quirks in the DLC).
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
# Reduce CUDA fragmentation (L40S 48GB is tight for 27B + large-vocab logits).
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = "/opt/ml/input/data"
ADAPT = "/tmp/adapters"


def pip(*args):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-cache-dir", *args])


print("=== installing torch 2.8.0+cu128 ===", flush=True)
pip("torch==2.8.0+cu128", "torchvision==0.23.0+cu128", "torchaudio==2.8.0+cu128",
    "--index-url", "https://download.pytorch.org/whl/cu128")
print("=== installing freeze ===", flush=True)
pip("-r", os.path.join(HERE, "requirements-training.txt"))
# Fix httpx2 decoder incompat (brotli/zstd process() kwargs) that broke HF downloads
# in job 'a' (TypeError: process() takes no keyword arguments). Upgrade the
# compression libs so datasets.load_dataset works; HF file downloads below use
# stdlib urllib with Accept-Encoding: identity to bypass httpx2 entirely.
print("=== upgrading compression libs (httpx2 decoder fix) ===", flush=True)
pip("--upgrade", "brotli", "zstandard")


def extract_adapter(tar_path, out_dir, prefix):
    """Extract adapter_model.safetensors + adapter_config.json under `prefix`
    (root '' for Run 2; 'checkpoint-1000/' for Run 3 best) into out_dir (flat)."""
    os.makedirs(out_dir, exist_ok=True)
    wanted = {prefix + "adapter_model.safetensors": "adapter_model.safetensors",
              prefix + "adapter_config.json": "adapter_config.json"}
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            if member.name in wanted:
                f = tf.extractfile(member)
                with open(os.path.join(out_dir, wanted[member.name]), "wb") as w:
                    w.write(f.read())
                print("extracted %s -> %s" % (member.name, out_dir), flush=True)
    if not os.path.exists(os.path.join(out_dir, "adapter_model.safetensors")):
        raise RuntimeError("adapter_model.safetensors not found in %s under %r" % (tar_path, prefix))


print("=== extracting Run 2 adapter (root) ===", flush=True)
extract_adapter(os.path.join(DATA, "run2_output", "model.tar.gz"),
                os.path.join(ADAPT, "run2_r32"), "")
print("=== extracting Run 3 BEST adapter (checkpoint-1000) ===", flush=True)
extract_adapter(os.path.join(DATA, "run3_output", "model.tar.gz"),
                os.path.join(ADAPT, "run3_r32"), "checkpoint-1000/")

print("=== downloading HF r=16 adapter (urllib, identity encoding) ===", flush=True)
import urllib.request
hf_dir = os.path.join(ADAPT, "hf_r16")
os.makedirs(hf_dir, exist_ok=True)
HF_BASE = "https://huggingface.co/Ronin48LLC/Lamarck-Qwen3.8-27B-abliterated/resolve/main/"
for fn in ("adapter_config.json", "adapter_model.safetensors"):
    req = urllib.request.Request(HF_BASE + fn,
                                 headers={"User-Agent": "Mozilla/5.0", "Accept-Encoding": "identity"})
    with urllib.request.urlopen(req, timeout=300) as r, open(os.path.join(hf_dir, fn), "wb") as w:
        w.write(r.read())
    print("downloaded", fn, os.path.getsize(os.path.join(hf_dir, fn)), "bytes", flush=True)
print("HF r16 at", hf_dir, flush=True)

adapters = {"hf_r16": os.path.join(ADAPT, "hf_r16"),
            "run2_r32": os.path.join(ADAPT, "run2_r32"),
            "run3_r32": os.path.join(ADAPT, "run3_r32")}

hp = {}
hp_path = "/opt/ml/input/config/hyperparameters.json"
if os.path.exists(hp_path):
    hp = json.load(open(hp_path))
base_model = hp.get("model_path", os.path.join(DATA, "base_model"))
corpus = os.path.join(DATA, "training", hp.get("corpus_file", "combined_full_corpus.jsonl"))

cmd = [sys.executable, os.path.join(HERE, "benchmark_v2.py"),
       "--base-model", base_model,
       "--adapters", json.dumps(adapters),
       "--corpus", corpus,
       "--out", "/opt/ml/model/benchmark_results.json"]
print("=== running:", " ".join(cmd), flush=True)
subprocess.check_call(cmd)
print("=== benchmark entry complete ===", flush=True)