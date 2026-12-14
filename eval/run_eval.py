"""Standalone frozen-suite evaluation runner (NEON staged 2026-12-14).

Evaluates any OpenAI-compatible model endpoint (vLLM / llama.cpp / local server)
against the frozen generalization suite in eval/manifest.json:
  - Verifies SHA256 hashes against manifest.json before running (aborts on drift).
  - Runs PRIMARY generalization suites: novel_reasoning, time_holdout_post,
    time_holdout_pre, public_ood/gsm8k_test, public_ood/math_clean428.
  - Reports CWE classification accuracy separately from in-context field extraction
    on time_holdout, and computes Wilson 95% CIs across all binary metrics.
  - Logs per-item generations, judge verdicts, and rationales to JSONL.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.request

# Import sibling scoring helpers
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import scoring  # noqa: E402


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def chat_complete(base_url, api_key, model, prompt, max_tokens=1024, temperature=0.0):
    url = base_url.rstrip("/") + "/chat/completions"
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=payload, headers=headers)
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.load(r)
    return data["choices"][0]["message"]["content"]


def parse_json_object(text):
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


def verify_manifest(eval_dir, suites, strict=True):
    mp = os.path.join(eval_dir, "manifest.json")
    manifest = json.load(open(mp))
    comps = manifest.get("components", {})
    for s in suites:
        info = comps.get(s)
        if not info:
            if strict:
                raise RuntimeError(f"Suite {s!r} missing from manifest.json components")
            continue
        p = info.get("path") or info.get("file") or f"{s}.jsonl"
        fp = os.path.join(eval_dir, p) if not os.path.exists(p) else p
        actual = sha256_file(fp)
        expected = info.get("sha256")
        if expected and actual != expected:
            msg = f"SHA256 MISMATCH for {s}: actual={actual[:12]} manifest={expected[:12]}"
            if strict:
                raise RuntimeError(msg)
            print("WARN:", msg, flush=True)
    return manifest


def main():
    ap = argparse.ArgumentParser(description="Run frozen Qwen4/27B generalization eval suite")
    ap.add_argument("--eval-dir", default="eval")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model-url", required=True, help="OpenAI-compatible base URL (e.g. http://localhost:8000/v1)")
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--model-api-key", default=os.environ.get("MODEL_API_KEY", ""))
    ap.add_argument("--judge-url", default=None, help="Teacher-independent frontier judge base URL")
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--judge-api-key", default=os.environ.get("JUDGE_API_KEY", ""))
    ap.add_argument("--suites", default="time_holdout_post,time_holdout_pre,public_ood/gsm8k_test,public_ood/math_clean428,novel_reasoning")
    ap.add_argument("--limit", type=int, default=0, help="Optional per-suite item cap for smoke tests")
    ap.add_argument("--no-strict-sha", action="store_true", help="Warn instead of abort on manifest SHA mismatch")
    args = ap.parse_args()

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    verify_manifest(args.eval_dir, suites, strict=not args.no_strict_sha)
    os.makedirs(args.out_dir, exist_ok=True)

    summary = {"model": args.model_name, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "suites": {}}

    for s in suites:
        fp = os.path.join(args.eval_dir, f"{s}.jsonl")
        rows = [json.loads(l) for l in open(fp) if l.strip()]
        if args.limit > 0:
            rows = rows[:args.limit]
        out_jsonl = os.path.join(args.out_dir, s.replace("/", "_") + ".jsonl")

        if s in ("time_holdout_post", "time_holdout_pre"):
            recalls, cwe_hits, cwe_tot = [], 0, 0
            with open(out_jsonl, "w") as out_f:
                for it in rows:
                    prompt = scoring.time_holdout_model_prompt(it)
                    resp = chat_complete(args.model_url, args.model_api_key, args.model_name, prompt, max_tokens=256)
                    pred = parse_json_object(resp)
                    if not pred and args.judge_url and args.judge_model:
                        jresp = chat_complete(args.judge_url, args.judge_api_key, args.judge_model,
                                              scoring.judge_prompt(it, resp), max_tokens=256)
                        pred = parse_json_object(jresp)
                    res = scoring.score_time_holdout_recall(pred, it.get("expected", {}))
                    if res["recall"] is not None:
                        recalls.append(res["recall"])
                    if res["cwe_match"] is not None:
                        cwe_tot += 1
                        cwe_hits += int(res["cwe_match"])
                    out_f.write(json.dumps({"id": it["id"], "response": resp, "pred": pred, "score": res}) + "\n")
            summary["suites"][s] = {
                "n_items": len(rows),
                "n_scoreable": len(recalls),
                "mean_field_recall": round(sum(recalls) / len(recalls), 4) if recalls else None,
                "cwe_classification": scoring.wilson_ci(cwe_hits, cwe_tot),
            }

        elif s in ("public_ood/gsm8k_test", "public_ood/math_clean428"):
            kind = "gsm8k" if "gsm8k" in s else "math"
            fmt_hint = (
                "\n\nSolve step by step and end your response with `#### <number>`."
                if kind == "gsm8k"
                else "\n\nSolve step by step and put your final answer inside `\\boxed{...}`."
            )
            hits = 0
            with open(out_jsonl, "w") as out_f:
                for it in rows:
                    resp = chat_complete(args.model_url, args.model_api_key, args.model_name,
                                         it["text"] + fmt_hint, max_tokens=1024)
                    ok = scoring.score_exact_match(resp, it.get("answer", ""), kind=kind)
                    hits += int(ok)
                    out_f.write(json.dumps({"id": it.get("id"), "ok": ok, "response": resp}) + "\n")
            summary["suites"][s] = scoring.wilson_ci(hits, len(rows))

        elif s == "novel_reasoning":
            if not (args.judge_url and args.judge_model):
                print("SKIP novel_reasoning: requires --judge-url and --judge-model", flush=True)
                continue
            scores = []
            with open(out_jsonl, "w") as out_f:
                for it in rows:
                    resp = chat_complete(args.model_url, args.model_api_key, args.model_name, it["text"], max_tokens=1024)
                    jresp = chat_complete(args.judge_url, args.judge_api_key, args.judge_model,
                                          scoring.judge_prompt(it, resp), max_tokens=512)
                    verdict = parse_json_object(jresp)
                    sc = scoring.score_novel_reasoning(verdict)
                    scores.append(sc)
                    out_f.write(json.dumps({"id": it["id"], "reasoning_type": it.get("reasoning_type"),
                                            "response": resp, "verdict": verdict, "score": sc}) + "\n")
            summary["suites"][s] = {
                "n": len(scores),
                "mean_score": round(sum(scores) / len(scores), 4) if scores else None,
            }
        print(f"DONE {s}: {json.dumps(summary['suites'].get(s))}", flush=True)

    sp = os.path.join(args.out_dir, "summary.json")
    with open(sp, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"EVAL_DONE summary -> {sp}", flush=True)


if __name__ == "__main__":
    main()
