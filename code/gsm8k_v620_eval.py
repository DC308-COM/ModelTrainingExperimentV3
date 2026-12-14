#!/usr/bin/env python3
"""GSM8K holdout accuracy for the v2 (Run 3) adapter served on the ronin28 V620.

Fills the one missing cell of the gate-3 four-way benchmark (run3 gsm8k_acc):
SageMaker job 'c' hit its 4h MaxRuntime cap during this secondary check.

Replicates code/common.py + benchmark_v2.py protocol exactly:
  - openai/gsm8k main test split, items [150:300] (n=150)
  - same user prompt text, chat-template wrapped
  - greedy decoding (do_sample=False equivalent: temperature=0)
  - max_new_tokens=1024
  - same answer extraction: last '####' number, fallback last number, norm()

STACK CAVEAT (recorded in output): the four-way benchmark ran 4-bit NF4
huihui-ai abliterated base + PEFT adapter on L40S/CUDA via transformers.
This run uses the Q4_K_M Heretic-abliterated GGUF base + f16 GGUF LoRA on
the V620 (Vulkan) via llama.cpp. Same adapter weights, different base
variant/quant/inference stack -> treat as a close approximation, not a
strictly apples-to-apples cell.

Run:  uv run --with datasets --with requests python code/gsm8k_v620_eval.py
"""
import argparse
import json
import os
import re
import time
from datetime import datetime, timezone

import requests
from datasets import load_dataset

INSTRUCTION = ("Solve this grade-school math problem. Reason step by step, then give "
               "the final numeric answer on the last line after ####.\n\nProblem: ")


def norm(s):
    s = s.strip().replace(",", "").replace("$", "").replace(" ", "")
    if s.endswith(".0"):
        s = s[:-2]
    return s


def gold_number(ans):
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", ans)
    return norm(m.group(1)) if m else None


def extract_answer(text):
    ms = re.findall(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    if ms:
        return norm(ms[-1])
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return norm(nums[-1]) if nums else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://127.0.0.1:8081")
    ap.add_argument("--model", default="lamarck-v2")
    ap.add_argument("--start", type=int, default=150)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__),
                                                  "..", "results", "gsm8k_v620_run3.json"))
    args = ap.parse_args()

    ds = load_dataset("openai/gsm8k", "main", split="test")
    problems = [{"question": ex["question"], "answer": ex["answer"]}
                for ex in ds][args.start:args.start + args.n]
    print("loaded gsm8k test[%d:%d] n=%d" % (args.start, args.start + args.n,
                                             len(problems)), flush=True)

    items_path = args.out.replace(".json", "_items.jsonl")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    items_f = open(items_path, "w")
    correct = 0
    total_completion_tokens = 0
    t0 = time.time()
    for i, p in enumerate(problems):
        body = {
            "model": args.model,
            "messages": [{"role": "user", "content": INSTRUCTION + p["question"]}],
            "max_tokens": args.max_tokens,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        text, usage = None, {}
        for attempt in range(2):
            try:
                r = requests.post(args.endpoint + "/v1/chat/completions",
                                  json=body, timeout=600)
                r.raise_for_status()
                d = r.json()
                text = d["choices"][0]["message"]["content"] or ""
                usage = d.get("usage", {})
                break
            except Exception as e:
                print("  item %d attempt %d failed: %s" % (i, attempt, e), flush=True)
                time.sleep(5)
        if text is None:
            text = ""
        gold = gold_number(p["answer"])
        pred = extract_answer(text)
        ok = (pred is not None and gold is not None and pred == gold)
        correct += int(ok)
        ct = usage.get("completion_tokens", 0)
        total_completion_tokens += ct
        rec = {"idx": args.start + i, "gold": gold, "pred": pred, "correct": ok,
               "completion_tokens": ct, "output": text}
        items_f.write(json.dumps(rec) + "\n")
        items_f.flush()
        if (i + 1) % 10 == 0 or i == 0:
            el = time.time() - t0
            tps = total_completion_tokens / el if el > 0 else 0
            print("  %d/%d acc=%.4f (%.1f tok/s, %.0fs elapsed)"
                  % (i + 1, len(problems), correct / (i + 1), tps, el), flush=True)
    items_f.close()

    el = time.time() - t0
    result = {
        "experiment": "GSM8K holdout — run3/v2 adapter on ronin28 V620 (fills gate-3 missing cell)",
        "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "endpoint": args.endpoint,
        "model_alias": args.model,
        "stack": {
            "server": "llama.cpp build-vulkan-new (V620 Vulkan, Thunderbolt)",
            "base": "Qwen3.8-27B-Heretic-Abliterated-Q4_K_M.gguf",
            "lora": "lamarck-qwen3.8-27b-abliterated-v2.gguf (f16, r=32 alpha=64, scale 1.0)",
            "precision": "Q4_K_M base + f16 LoRA",
        },
        "comparability_caveat": ("Four-way benchmark used 4-bit NF4 huihui-ai abliterated base "
                                 "+ PEFT adapter on L40S/CUDA (transformers). This run: Q4_K_M "
                                 "Heretic GGUF base + GGUF LoRA on V620/Vulkan (llama.cpp). "
                                 "Same adapter weights; different base variant/quant/stack."),
        "protocol": {
            "dataset": "openai/gsm8k main test",
            "slice": [args.start, args.start + args.n],
            "n": len(problems),
            "decoding": "greedy (temperature=0)",
            "max_new_tokens": args.max_tokens,
            "prompt": INSTRUCTION + "<question>",
            "extraction": "last #### number, fallback last number (common.py norm)",
        },
        "correct": correct,
        "gsm8k_acc": round(correct / len(problems), 4) if problems else None,
        "elapsed_s": round(el, 1),
        "completion_tokens": total_completion_tokens,
        "items_file": os.path.basename(items_path),
    }
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    print("DONE acc=%.4f (%d/%d) in %.0fs -> %s"
          % (result["gsm8k_acc"], correct, len(problems), el, args.out), flush=True)


if __name__ == "__main__":
    main()