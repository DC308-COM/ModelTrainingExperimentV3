"""N10: Heretic base RE-BASELINE before any training arms (coordinator stage 1).
Loads the text-only Heretic base (NF4 fp16, single V100), records:
  * val PPL on audited val_texts (subset for speed),
  * general_val PPL on the HELD-OUT general_val.jsonl (disjoint guard baseline),
  * GSM8K accuracy on a subset (general-control baseline).
Writes JSON baseline to --out. This is the reference the trained arms compare against.
Run: CUDA_VISIBLE_DEVICES=0 python n10_base_rebaseline.py --base ~/models/v3-base ...
"""
import argparse, json, os, math, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ap = argparse.ArgumentParser()
ap.add_argument("--base", default=os.path.expanduser("~/models/v3-base"))
ap.add_argument("--val-texts", default=os.path.expanduser("~/corpus-work/audit_v2/val_texts.jsonl"))
ap.add_argument("--general-val", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval", "general_val.jsonl"))
ap.add_argument("--gsm8k", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval", "public_ood", "gsm8k_test.jsonl"))
ap.add_argument("--val-n", type=int, default=200)
ap.add_argument("--general-n", type=int, default=128)
ap.add_argument("--gsm8k-n", type=int, default=100)
ap.add_argument("--seq-len", type=int, default=256)  # N10 eval seq256: fla kernel fp32 states fit V100 alongside NF4 base
ap.add_argument("--out", default=os.path.expanduser("~/corpus-work/v3-lora-out/n10_baseline.json"))
args = ap.parse_args()

t0 = time.time()
tok = AutoTokenizer.from_pretrained(args.base)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(args.base, quantization_config=bnb,
                                             dtype=torch.float16, device_map={"": 0})
model.config.use_cache = False  # N10 PPL forward: no KV cache (saves V100 VRAM)
model.eval()
print("N10 base loaded %.1fs" % (time.time() - t0), flush=True)


def ppl(texts, n):
    losses = []
    for t in texts[:n]:
        enc = tok(t, return_tensors="pt", truncation=True, max_length=args.seq_len).to("cuda:0")
        if enc["input_ids"].shape[1] < 2:
            continue
        with torch.no_grad():
            out = model(**enc, labels=enc["input_ids"])
        losses.append(float(out.loss))
    return math.exp(sum(losses) / len(losses)) if losses else None


val_texts = [json.loads(l)["text"] for l in open(args.val_texts) if l.strip()]
gen_texts = [json.loads(l)["text"] for l in open(args.general_val) if l.strip()]
val_ppl = ppl(val_texts, args.val_n)
gen_ppl = ppl(gen_texts, args.general_n)
print("N10 val_ppl=%.4f (n=%d) general_val_ppl=%.4f (n=%d)"
      % (val_ppl, min(args.val_n, len(val_texts)), gen_ppl, min(args.general_n, len(gen_texts))), flush=True)

# GSM8K accuracy subset (general control)
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval"))
import eval_runtime as rt
gsm = [json.loads(l) for l in open(args.gsm8k) if l.strip()][:args.gsm8k_n]
prompts = [(it.get("question") or it.get("text") or "") for it in gsm]
gens = rt.batch_generate(model, tok, prompts, "gsm8k", "cuda:0")
correct = sum(1 for it, g in zip(gsm, gens) if rt.exact_match(g, it.get("answer", ""), "gsm8k"))
gsm_acc = correct / len(gsm) if gsm else None
print("N10 gsm8k_acc=%.4f (%d/%d)" % (gsm_acc, correct, len(gsm)), flush=True)

baseline = {"stage": "N10_heretic_base_rebaseline", "base": args.base,
            "val_ppl": val_ppl, "val_n": min(args.val_n, len(val_texts)),
            "general_val_ppl": gen_ppl, "general_n": min(args.general_n, len(gen_texts)),
            "gsm8k_acc": gsm_acc, "gsm8k_n": len(gsm), "gsm8k_correct": correct,
            "seq_len": args.seq_len, "elapsed_s": round(time.time() - t0, 1),
            "vram_peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
os.makedirs(os.path.dirname(args.out), exist_ok=True)
json.dump(baseline, open(args.out, "w"), indent=1)
print("N10_BASELINE_DONE out=%s vram=%.2fGiB" % (args.out, baseline["vram_peak_gib"]), flush=True)
