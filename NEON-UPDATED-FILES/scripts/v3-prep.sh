#!/bin/bash
# Pluto (3x V100 sm_70) prep script — NEON staged update (2026-12-14)
# Fixes vs. previous scripts/v3-prep.sh:
#   - Fails loudly (non-zero exit) if the sm_70 fla kernel smoke test fails.
#   - Adds a 1-step FP16 forward/backward NaN/Inf overflow smoke check on 27B.
set -euo pipefail
set -x

echo "=== PULL WEIGHTS (telesto -> pluto LAN) $(date -Is)"
mkdir -p ~/models/v3-base
rsync -a --info=progress2 telesto:/NAS/models-telesto/safetensors/Qwen3.8-27B-Heretic-Abliterated-Uncensored/ ~/models/v3-base/

echo "=== VENV $(date -Is)"
uv venv ~/venv-v3 --python 3.12
uv pip install --python ~/venv-v3/bin/python torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python ~/venv-v3/bin/python \
  transformers==5.27.1 peft==0.22.0 trl==1.20.0 accelerate==1.16.0 datasets==5.2.0 \
  bitsandbytes==0.51.0 flash-linear-attention==0.6.0 fla-core==0.6.0 triton==3.4.0 \
  numpy==2.1.2 einops==0.8.2 sentencepiece pandas==3.1.1
uv pip install --python ~/venv-v3/bin/python causal-conv1d || echo "causal-conv1d install failed (non-fatal, fla may fall back)"

echo "=== KERNEL SMOKE sm70 GPU2 $(date -Is)"
CUDA_VISIBLE_DEVICES=2 ~/venv-v3/bin/python - << "PY"
import sys, torch, triton
print("torch", torch.__version__, "triton", triton.__version__, "cap", torch.cuda.get_device_capability(0))
try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    B, H, T, D = 1, 2, 64, 64
    q = torch.randn(B, H, T, D, device="cuda", dtype=torch.float16, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn_like(q, requires_grad=True)
    g = torch.randn(B, H, T, device="cuda", dtype=torch.float32).sigmoid().log().requires_grad_(True)
    beta = torch.rand(B, H, T, device="cuda", dtype=torch.float16).requires_grad_(True)
    o, _ = chunk_gated_delta_rule(q, k, v, g, beta)
    if not torch.isfinite(o).all():
        raise RuntimeError("Non-finite output from chunk_gated_delta_rule in FP16")
    o.sum().backward()
    if q.grad is None or not torch.isfinite(q.grad).all():
        raise RuntimeError("Missing or non-finite gradient from chunk_gated_delta_rule in FP16")
    print("FLA_GATED_DELTA_SM70_OK", o.shape, q.grad is not None)
except Exception as e:
    print("FLA_GATED_DELTA_SM70_FAIL", type(e).__name__, str(e)[:400], file=sys.stderr)
    sys.exit(1)
PY

echo "=== 27B NF4+FP16 OVERFLOW SMOKE GPU2 $(date -Is)"
CUDA_VISIBLE_DEVICES=2 ~/venv-v3/bin/python - << "PY"
import os, sys, torch
from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

model_path = os.path.expanduser("~/models/v3-base")
tok = AutoTokenizer.from_pretrained(model_path)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
bnb = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
)
model = Qwen3_5ForConditionalGeneration.from_pretrained(
    model_path, quantization_config=bnb, dtype=torch.float16, device_map={"": 0},
)
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
lora = LoraConfig(
    r=16, lora_alpha=16, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
    init_lora_weights="nora",
    target_modules=r".*language_model\.layers\.\d+\.(self_attn|linear_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|in_proj_a|in_proj_b|in_proj_qkv|in_proj_z|out_proj|gate_proj|up_proj|down_proj)$",
)
model = get_peft_model(model, lora)
enc = tok("CVE-2026-0001: Heap buffer overflow in example parser.", return_tensors="pt").to("cuda:0")
out = model(**enc, labels=enc["input_ids"].clone())
if not torch.isfinite(out.loss):
    print("FP16_SMOKE_FAIL non-finite loss:", out.loss, file=sys.stderr)
    sys.exit(1)
out.loss.backward()
bad_grads = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
if bad_grads:
    print("FP16_SMOKE_FAIL non-finite grads:", bad_grads[:5], file=sys.stderr)
    sys.exit(1)
print("FP16_27B_SMOKE_OK loss=%.4f vram_peak=%.2fGiB" % (out.loss.item(), torch.cuda.max_memory_allocated() / 2**30))
PY

echo "=== PREP DONE $(date -Is)"
