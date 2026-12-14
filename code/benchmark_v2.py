"""Four-way gate-3 benchmark for the Qwen3.8-27B abliterated r=32 experiment.

Configs (all measured IDENTICALLY on the same 4-bit NF4 abliterated base):
  base        : abliterated base, no adapter
  hf_r16      : old r=16 adapter (HF Ronin48LLC/Lamarck-Qwen3.8-27B-abliterated)
  run2_r32    : Run 2 r=32, 3000-step adapter
  run3_r32    : Run 3 r=32 val-aware BEST checkpoint (checkpoint-1000)

Precision: 4-bit NF4 (BitsAndBytesConfig) — bf16 27B (~54 GB) does not fit the
L40S 48 GB; NF4 matches the QLoRA training precision. Relative four-way deltas
are the deliverable (absolute numbers may differ from prior bf16/A100 results).

Metrics (replicate prior harness in common.py / perplexity_ood.py):
  - MMLU hardsec accuracy (computer_security + college_computer_science, 200 Q seed 1234)
  - SecQA v2 accuracy (100 Q)
  - OOD perplexity: CyberMetric(200 seed42) / mmlu_sec(200) / secqa_v2(100) / gsm8k control(100)
  - held-out in-distribution security perplexity (corpus slice far beyond training) + gsm8k control
  - GSM8K holdout accuracy (general-capability forgetting check)

Prints AGGREGATE numbers only. No corpus / benchmark text bodies are surfaced.
"""
import argparse, json, math, os, random, time
import torch
from transformers import (AutoTokenizer, Qwen3_5ForConditionalGeneration,
                          BitsAndBytesConfig)
from peft import PeftModel
import common


def load_base(path):
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        path, quantization_config=bnb, device_map="cuda")
    model.eval()
    return model, tok


def ppl(model, tok, texts, seq_len=1024, batch_size=2):
    # batch 2: Qwen3.8's ~152k vocab makes logits+float32 cross_entropy huge;
    # batch 8 OOM'd the L40S 48GB (job b). Small batch keeps the loss alloc ~2GB.
    tok.padding_side = "right"   # clean causal-LM perplexity
    dev = next(model.parameters()).device
    total_nll, total_tokens = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i:i + batch_size], truncation=True, max_length=seq_len,
                      padding=True, return_tensors="pt")
            enc = {k: v.to(dev) for k, v in enc.items()}
            labels = enc["input_ids"].clone()
            labels[enc["attention_mask"] == 0] = -100
            out = model(**enc, labels=labels)
            ntok = int((labels != -100).sum().item())
            total_nll += out.loss.item() * ntok
            total_tokens += ntok
    return math.exp(total_nll / max(1, total_tokens))


def cybermetric_texts(n):
    import urllib.request
    url = ("https://huggingface.co/datasets/tihanyin/CyberMetric/resolve/main/"
           "CyberMetric-2000-v1.json")
    path = "/tmp/CyberMetric-2000-v1.json"
    if not os.path.exists(path):
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0",
                                                   "Accept-Encoding": "identity"})
        with urllib.request.urlopen(req, timeout=300) as r, open(path, "wb") as w:
            w.write(r.read())
    with open(path) as f:
        items = json.load(f)["questions"]
    random.Random(42).shuffle(items)
    out = []
    for it in items[:n]:
        ans = it.get("answers", {}) or {}
        sol = str(it.get("solution", "")).strip()
        correct = ans.get(sol.upper(), sol) if sol else ""
        out.append((str(it["question"]) + " " + str(correct)).strip())
    return out


def mmlu_sec_texts(n):
    return [(p["question"] + " " + p[p["answer"]]).strip()
            for p in common.load_hard_security()[:n]]


def secqa_texts(n):
    out = []
    for p in common.load_secqa("v2")[:n]:
        letter = common.secqa_gold_letter(p)
        correct = p[letter] if letter else ""
        expl = p.get("explanation", "") or ""
        out.append((p["question"] + " " + correct + ". " + expl).strip())
    return out


def heldout_security_texts(corpus, start, n):
    out = []
    with open(corpus) as f:
        for idx, line in enumerate(f):
            if idx < start:
                continue
            if len(out) >= n:
                break
            out.append(json.loads(line)["text"])
    return out


def eval_config(model, tok, ppl_sets, hard, v2, gsm):
    res = {}
    for name, texts in ppl_sets.items():
        res[name + "_ppl"] = ppl(model, tok, texts)
        print("    %s_ppl=%.4f" % (name, res[name + "_ppl"]), flush=True)
    tok.padding_side = "left"
    acc_h, _ = common.run_secqa_eval(model, tok, hard, max_new_tokens=32, batch_size=8)
    res["hardsec_acc"] = acc_h
    print("    hardsec_acc=%.4f" % acc_h, flush=True)
    acc_v, _ = common.run_secqa_eval(model, tok, v2, max_new_tokens=32, batch_size=8)
    res["secqa_v2_acc"] = acc_v
    print("    secqa_v2_acc=%.4f" % acc_v, flush=True)
    acc_g, _ = common.run_eval(model, tok, gsm, max_new_tokens=1024, batch_size=4)
    res["gsm8k_acc"] = acc_g
    print("    gsm8k_acc=%.4f" % acc_g, flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--adapters", required=True, help="JSON name->path (hf_r16/run2_r32/run3_r32)")
    ap.add_argument("--corpus", default=None, help="held-out in-distribution security corpus jsonl")
    ap.add_argument("--heldout-start", type=int, default=60000)
    ap.add_argument("--heldout-n", type=int, default=100)
    ap.add_argument("--out", default="/opt/ml/model/benchmark_results.json")
    args = ap.parse_args()
    t0 = time.time()
    adapters = json.loads(args.adapters)

    hard = common.load_hard_security()[:200]
    v2 = common.load_secqa("v2")
    gsm = common.load_gsm8k()[150:300]
    ppl_sets = {
        "ood_cybermetric": cybermetric_texts(200),
        "ood_mmlu_sec": mmlu_sec_texts(200),
        "ood_secqa_v2": secqa_texts(100),
        "ood_control": [g["question"] for g in common.load_gsm8k()[400:500]],
    }
    if args.corpus and os.path.exists(args.corpus):
        ppl_sets["heldout_security"] = heldout_security_texts(
            args.corpus, args.heldout_start, args.heldout_n)
        ppl_sets["heldout_control"] = [g["question"] for g in common.load_gsm8k()[500:600]]
    print("BENCHMARK loaded hard=%d v2=%d gsm=%d ppl_sets=%s"
          % (len(hard), len(v2), len(gsm), {k: len(v) for k, v in ppl_sets.items()}), flush=True)

    results = {"base_model": args.base_model, "precision": "4bit_nf4_bf16_compute",
               "configs": {}}

    # base (no adapter)
    print("=== CONFIG base ===", flush=True)
    model, tok = load_base(args.base_model)
    results["configs"]["base"] = eval_config(model, tok, ppl_sets, hard, v2, gsm)
    del model; torch.cuda.empty_cache()

    # each adapter on a freshly loaded identical base
    for name, path in adapters.items():
        print("=== CONFIG %s (adapter=%s) ===" % (name, path), flush=True)
        model, tok = load_base(args.base_model)
        model = PeftModel.from_pretrained(model, path)
        model.eval()
        results["configs"][name] = eval_config(model, tok, ppl_sets, hard, v2, gsm)
        del model; torch.cuda.empty_cache()

    results["time_s"] = time.time() - t0
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)
    print("BENCHMARK_RESULTS " + json.dumps(results["configs"]), flush=True)
    print("BENCHMARK DONE time=%.1fs out=%s" % (results["time_s"], args.out), flush=True)


if __name__ == "__main__":
    main()