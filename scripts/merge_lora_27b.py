"""W7: 27B Heretic LoRA delivery merge. Adds the averaged DeltaW soup
(soup_delta_w.pt, keys = base-model FQNs, peft base_model.model. prefix already
stripped at write) into the frozen Heretic base weights, saves a merged model.

DeltaW = (alpha/r)*B@A averaged across cooldown checkpoints (NEON #2 — NEVER
average lora_A/lora_B separately). The soup is the effective weight update; merging
is exact (W_base + DeltaW). For a rank-r adapter file instead, SVD-truncate DeltaW.

Usage:
  python merge_lora_27b.py --base ~/models/v3-base \
      --soup ~/corpus-work/v3-lora-out/soup_delta_w.pt --out ~/models/v3-merged
"""
import argparse, os, json, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True, help="Heretic base model path (text-only Qwen3_5)")
ap.add_argument("--soup", required=True,
                help="soup_delta_w.pt (base-FQN keys) OR a checkpoint dir with adapter_model.safetensors "
                     "(C4: DeltaW computed via soup_delta_w; one-command verification)")
ap.add_argument("--out", required=True, help="merged model output dir")
ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
args = ap.parse_args()

dtype = getattr(torch, args.dtype)
print("loading base %s (%s)..." % (args.base, args.dtype), flush=True)
model = AutoModelForCausalLM.from_pretrained(args.base, dtype=dtype, device_map="cpu")
tok = AutoTokenizer.from_pretrained(args.base)
# C4: --soup may be a .pt file OR a checkpoint dir (adapter) — compute DeltaW.
# Inline DeltaW (alpha/r)*B@A from the adapter (NO heavy trainer-module import, which
# pulls fla/triton CUDA side-effects and segfaults on a CPU-only merge host).
if os.path.isdir(args.soup):
    from safetensors.torch import load_file
    sd = load_file(os.path.join(args.soup, "adapter_model.safetensors"))
    cfg = json.load(open(os.path.join(args.soup, "adapter_config.json")))
    r = cfg.get("r", 32) or 32
    scaling = cfg.get("lora_alpha", 2 * r) / r
    dw = {}
    for ak in [k for k in sd if k.endswith("lora_A.weight")]:
        base = ak[:-len("lora_A.weight")]
        bk = base + "lora_B.weight"
        if bk not in sd:
            continue
        A, B = sd[ak].float(), sd[bk].float()
        # C4 memory fix: DeltaW is FULL-weight-size; store fp16 (merge target dtype)
        # to halve footprint (fp32 dw ~40GB + 54GB base OOM'd ~tensor 200). Free A/B.
        dw[base.replace("base_model.model.", "")] = (scaling * (B @ A)).half()
        del A, B
    del sd
    print("C4 computed DeltaW from adapter checkpoint %s (r=%d scaling=%.2f, fp16)"
          % (args.soup, r, scaling), flush=True)
else:
    dw = torch.load(args.soup, map_location="cpu", weights_only=True)
print("soup DeltaW tensors: %d" % len(dw), flush=True)

print("building params dict...", flush=True)
params = dict(model.named_parameters())
print("params=%d, starting merge loop (dw=%d)" % (len(params), len(dw)), flush=True)
merged, missing = 0, []
with torch.no_grad():
    for name, delta in dw.items():
        # soup keys end with the module path (e.g. ...q_proj.); weight key adds .weight
        wk = name + "weight" if not name.endswith(".weight") else name
        if wk not in params:
            missing.append(wk); continue
        p = params[wk]
        if merged % 25 == 0:
            print("  merging #%d %s shape=%s dtype=%s" % (merged, wk, tuple(p.shape), p.dtype), flush=True)
        p.data.add_(delta.to(p.dtype).to(p.device))
        merged += 1
print("merge loop done: merged=%d missing=%d" % (merged, len(missing)), flush=True)
if missing:
    raise RuntimeError("W7 merge: %d soup keys not found in base (first 5: %s) — "
                       "key contract mismatch" % (len(missing), missing[:5]))
# F2: vacuous-gate fix — merged must be >0 (empty merge = no targets matched).
if merged == 0:
    raise RuntimeError("F2 MERGE VACUOUS: 0 tensors merged (dw empty or all keys missing)")
print("MERGE_LORA_27B merged %d tensors (0 missing)" % merged, flush=True)
os.makedirs(args.out, exist_ok=True)
model.save_pretrained(args.out, safe_serialization=True)
tok.save_pretrained(args.out)
print("MERGE_LORA_27B_DONE out=%s" % args.out, flush=True)
