"""Streaming reservoir subset builder for V3 / pluto 27B runs (NEON staged update).

Fixes vs. previous scripts/v3_subset.py:
  1. Constant-memory streaming reservoir sampling (never loads 60 GB of JSONL into RAM).
  2. Enforces MERGE_QWEN4_DONE sentinel gate before reading the merged corpus.
  3. Filters holdout shelves (satellite, 2600) AND 90-day pre-cutoff CVE IDs
     from BOTH main and replay corpora.
  4. Deduplicates replay against val and train via SHA256 text hashes (zero leakage).
  5. Accepts --replay-corpus (defaulting to a true general-domain corpus, e.g.
     Wikipedia, instead of the old security combined_corpus.jsonl) and writes an
     explicit general-domain val slice if requested.
"""
import argparse
import hashlib
import json
import os
import random
import re

HOLD = {"satellite", "2600"}
CVE_RE = re.compile(r"CVE-\d{4}-\d+")


def _text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).digest()


def _check_merge_done(src_path, marker=None):
    cands = ([marker] if marker else []) + [
        os.path.join(os.path.dirname(os.path.abspath(src_path)), "MERGE_QWEN4_DONE"),
        src_path + ".done",
    ]
    found = next((c for c in cands if c and os.path.exists(c)), None)
    if not found:
        raise RuntimeError(f"MERGE GATE ABORT: no MERGE_QWEN4_DONE marker found (checked {cands})")
    print(f"MERGE_GATE ok: {found}", flush=True)


def _reservoir_sample_jsonl(path, k, rng, hold_sources, pre_cutoff_ids, exclude_hashes=None):
    """Single-pass Algorithm R reservoir sample over a JSONL file."""
    reservoir = []
    seen = 0
    excluded_hold = excluded_cve = excluded_dup = 0
    exclude_hashes = exclude_hashes or set()

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            src = obj.get("source")
            if src in hold_sources:
                excluded_hold += 1
                continue
            text = obj.get("text", "")
            if pre_cutoff_ids and src == "nvd":
                if any(c in pre_cutoff_ids for c in CVE_RE.findall(text)):
                    excluded_cve += 1
                    continue
            h = _text_hash(text)
            if h in exclude_hashes:
                excluded_dup += 1
                continue

            seen += 1
            if len(reservoir) < k:
                reservoir.append((line, h))
            else:
                j = rng.randrange(seen)
                if j < k:
                    reservoir[j] = (line, h)

    print(f"STREAM {os.path.basename(path)}: kept={len(reservoir)}/{seen} eligible "
          f"(drop hold={excluded_hold} pre_cve={excluded_cve} dup={excluded_dup})", flush=True)
    return reservoir


def main():
    ap = argparse.ArgumentParser(description="Streaming reservoir subset builder for V3")
    ap.add_argument("--src", default="/NAS/Dropbox/Training Corpora/Qwen4-35B-2026-12-13/combined_qwen4_corpus.jsonl")
    ap.add_argument("--replay-corpus", required=True,
                    help="General-domain replay JSONL (e.g. Wikipedia chunks, NOT security combined_corpus.jsonl).")
    ap.add_argument("--out-dir", default=os.path.expanduser("~/corpus-work/v3-subset"))
    ap.add_argument("--pre-cutoff-ids", default="eval/pre_cutoff_window_ids.json")
    ap.add_argument("--merge-done-marker", default=None)
    ap.add_argument("--n-train", type=int, default=32000)
    ap.add_argument("--n-val", type=int, default=2000)
    ap.add_argument("--n-replay", type=int, default=8000)
    ap.add_argument("--n-general-val", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    _check_merge_done(args.src, args.merge_done_marker)
    os.makedirs(args.out_dir, exist_ok=True)

    pre_ids = set()
    if args.pre_cutoff_ids and os.path.exists(args.pre_cutoff_ids):
        pre_ids = set(json.load(open(args.pre_cutoff_ids)))
        print(f"Loaded {len(pre_ids)} pre-cutoff CVE IDs from {args.pre_cutoff_ids}", flush=True)

    rng = random.Random(args.seed)
    main_need = args.n_train + args.n_val
    main_res = _reservoir_sample_jsonl(args.src, main_need, rng, HOLD, pre_ids)
    rng.shuffle(main_res)

    val_items = main_res[:args.n_val]
    train_items = main_res[args.n_val:args.n_val + args.n_train]
    used_hashes = {h for _, h in val_items} | {h for _, h in train_items}

    rep_need = args.n_replay + args.n_general_val
    rep_res = _reservoir_sample_jsonl(
        args.replay_corpus, rep_need, rng, HOLD, pre_ids, exclude_hashes=used_hashes
    )
    rng.shuffle(rep_res)
    gen_val_items = rep_res[:args.n_general_val]
    replay_items = rep_res[args.n_general_val:args.n_general_val + args.n_replay]

    outputs = [
        ("train", [ln for ln, _ in train_items]),
        ("val", [ln for ln, _ in val_items]),
        ("replay", [ln for ln, _ in replay_items]),
        ("general_val_512", [ln for ln, _ in gen_val_items]),
    ]
    for name, lines in outputs:
        p = os.path.join(args.out_dir, f"v3_{name}.jsonl")
        with open(p, "w", encoding="utf-8") as f:
            f.writelines(lines)
        digest = hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
        print(f"WROTE {name}: {len(lines)} rows sha256={digest} -> {p}", flush=True)
    print("SUBSET_DONE", flush=True)


if __name__ == "__main__":
    main()
