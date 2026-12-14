#!/bin/bash
set -x
echo "=== PULL WEIGHTS (telesto -> pluto LAN) $(date -Is)"
mkdir -p ~/models/v3-base
rsync -a --info=progress2 telesto:/NAS/models-telesto/safetensors/Qwen3.8-27B-Heretic-Abliterated-Uncensored/ ~/models/v3-base/ || exit 1
echo "=== VENV $(date -Is)"
uv venv ~/venv-v3 --python 3.12 || exit 1
uv pip install --python ~/venv-v3/bin/python torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128 || exit 1
uv pip install --python ~/venv-v3/bin/python transformers==5.27.1 peft==0.22.0 trl==1.20.0 accelerate==1.16.0 datasets==5.2.0 bitsandbytes==0.51.0 flash-linear-attention==0.6.0 fla-core==0.6.0 triton==3.4.0 numpy==2.1.2 einops==0.8.2 sentencepiece pandas==3.1.1 || exit 1
uv pip install --python ~/venv-v3/bin/python causal-conv1d || echo "causal-conv1d install failed (non-fatal, fla may fall back)"
echo "=== KERNEL SMOKE sm70 GPU2 $(date -Is)"
CUDA_VISIBLE_DEVICES=2 ~/venv-v3/bin/python - << "PY"
import torch, triton, sys
print("torch", torch.__version__, "triton", triton.__version__, "cap", torch.cuda.get_device_capability(0))
try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    B,H,T,D = 1,2,64,64
    q=torch.randn(B,H,T,D,device="cuda",dtype=torch.float16,requires_grad=True)
    k=torch.randn_like(q,requires_grad=True); v=torch.randn_like(q,requires_grad=True)
    g=torch.randn(B,H,T,device="cuda",dtype=torch.float32).sigmoid().log().requires_grad_(True)
    beta=torch.rand(B,H,T,device="cuda",dtype=torch.float16).requires_grad_(True)
    o,_=chunk_gated_delta_rule(q,k,v,g,beta)
    o.sum().backward()
    print("FLA_GATED_DELTA_SM70_OK", o.shape, q.grad is not None)
except Exception as e:
    print("FLA_GATED_DELTA_SM70_FAIL", type(e).__name__, str(e)[:300])
    sys.exit(1)  # N16: propagate kernel-smoke failure
PY
smoke_rc=$?
if [ "$smoke_rc" -ne 0 ]; then echo "=== KERNEL SMOKE FAILED (rc=$smoke_rc) — aborting prep"; exit "$smoke_rc"; fi
echo "=== NF4 sm70 SMOKE GPU2 (bnb 4-bit linear + fp16 compute) $(date -Is)"
CUDA_VISIBLE_DEVICES=2 ~/venv-v3/bin/python - << "PY"
import torch, sys
import bitsandbytes as bnb
from bitsandbytes.nn import Linear4bit
try:
    lin = Linear4bit(2048, 2048, bias=False, compute_dtype=torch.float16,
                     quant_type="nf4", compress_statistics=True).to("cuda")
    x = torch.randn(4, 2048, device="cuda", dtype=torch.float16, requires_grad=True)
    y = lin(x)
    y.sum().backward()
    assert x.grad is not None
    print("NF4_SM70_OK", tuple(y.shape), "compute_dtype", lin.compute_dtype)
except Exception as e:
    print("NF4_SM70_FAIL", type(e).__name__, str(e)[:300])
    sys.exit(1)  # NEON #4: NF4 sm70 kernels unverified — abort prep on failure
PY
nf4_rc=$?
if [ "$nf4_rc" -ne 0 ]; then echo "=== NF4 SM70 SMOKE FAILED (rc=$nf4_rc) — aborting prep"; exit "$nf4_rc"; fi
echo "=== PREP DONE $(date -Is)"
