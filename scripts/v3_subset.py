"""N6/N7: STREAMING reservoir subset (no full-file RAM load). Produces train/val/
replay with holdout + pre-cutoff filters, replay dedup vs train/val, MERGE_QWEN4_DONE
gate, --val-corpus handoff, and the canonical selection_hash for audit binding.

Replay source = Wikipedia general (v3_replay_general.jsonl), NOT the security corpus.
Reservoir sampling (Algorithm R) keeps memory O(sample size), not O(corpus)."""
import json, random, hashlib, os, re, argparse

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="/NAS/Dropbox/Training Corpora/Qwen4-35B-2026-12-13/combined_qwen4_corpus.jsonl")
ap.add_argument("--replay", default=os.path.expanduser("~/corpus-work/v3_replay_general.jsonl"))
_default_ids = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "eval", "pre_cutoff_window_ids.json")
ap.add_argument("--pre-cutoff-ids", default=_default_ids,
                help="S2: defaults to repo eval/pre_cutoff_window_ids.json (hard-abort if missing)")
ap.add_argument("--no-pre-cutoff", dest="pre_cutoff_ids", action="store_const", const=None)
ap.add_argument("--val-corpus", default=None)
ap.add_argument("--out", default=os.path.expanduser("~/corpus-work/v3-subset"))
ap.add_argument("--train-n", type=int, default=40000)
ap.add_argument("--val-n", type=int, default=2000)
ap.add_argument("--replay-n", type=int, default=8000)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
HOLD = {"satellite", "2600"}
cve_re = re.compile(r"CVE-\d{4}-\d+")
# R8: supplied-but-missing pre-cutoff file HARD aborts (no silent set() skip).
if args.pre_cutoff_ids:
    if not os.path.exists(args.pre_cutoff_ids):
        raise SystemExit("R8: --pre-cutoff-ids supplied but missing: %s — hard abort "
                         "(silent skip would leak the window)" % args.pre_cutoff_ids)
    pre_ids = set(json.load(open(args.pre_cutoff_ids)))
else:
    pre_ids = set()

# N6: MERGE_QWEN4_DONE gate — abort if merge incomplete.
marker = os.path.join(os.path.dirname(args.src), "MERGE_QWEN4_DONE")
if not os.path.exists(marker):
    raise SystemExit("MERGE GATE ABORT: %s missing — merge incomplete" % marker)

def passes(o):
    if o.get("source") in HOLD:
        return False
    if pre_ids and any(c in pre_ids for c in cve_re.findall(o.get("text") or "")):  # F4 null-text tolerant
        return False
    return True

def reservoir(path, k, seed, filt=None):
    """Algorithm R reservoir sample of k lines from a stream (O(k) memory)."""
    rng = random.Random(seed)
    res, n = [], 0
    for line in open(path):
        try:
            o = json.loads(line)
        except Exception:
            continue
        if filt and not filt(o):
            continue
        n += 1
        if len(res) < k:
            res.append(o)
        else:
            j = rng.randrange(n)
            if j < k:
                res[j] = o
    return res, n

# train+val reservoir from filtered src (val handoff overrides val).
pool, n_src = reservoir(args.src, args.train_n + args.val_n, args.seed, passes)
random.Random(args.seed).shuffle(pool)
val = pool[:args.val_n]
train = pool[args.val_n:args.val_n + args.train_n]
if args.val_corpus and os.path.exists(args.val_corpus):
    val = [json.loads(l) for l in open(args.val_corpus) if l.strip()]
    print("VAL_CORPUS handoff:", len(val))

# replay reservoir from Wikipedia, DEDUP vs train/val text (sha1).
# E4: apply holdout + pre-cutoff filter (passes) to replay too — Wikipedia is a no-op
# by construction but raw security replay sources must be filtered (parity 35B).
seen = {hashlib.sha1(o["text"].encode()).hexdigest() for o in train + val}
rep_pool, n_rep = reservoir(args.replay, args.replay_n * 3, args.seed, filt=passes)  # oversample for dedup
rep, dropped_dup = [], 0
for o in rep_pool:
    h = hashlib.sha1(o["text"].encode()).hexdigest()
    if h in seen:
        dropped_dup += 1; continue
    seen.add(h); rep.append(o)
    if len(rep) >= args.replay_n:
        break

def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()

def selection_hash(texts):
    h = hashlib.sha256()
    for t in sorted(texts):
        h.update(t.encode()); h.update(b"\n")
    return h.hexdigest()

for name, data in [("train", train), ("val", val), ("replay", rep)]:
    p = f"{args.out}/v3_{name}.jsonl"
    with open(p, "w") as f:
        for o in data:
            f.write(json.dumps(o) + "\n")
    print(name, len(data), sha(p)[:16], flush=True)

sel_hash = selection_hash([o["text"] for o in train + rep])
meta = {"n_src_scanned": n_src, "n_train": len(train), "n_val": len(val),
        "n_replay": len(rep), "replay_dedup_dropped": dropped_dup,
        "holdout": sorted(HOLD), "pre_cutoff_ids": len(pre_ids),
        "replay_source": args.replay, "selection_hash": sel_hash, "seed": args.seed}
json.dump(meta, open(f"{args.out}/selection_meta.json", "w"), indent=1)
print("SELECTION_HASH", sel_hash, flush=True)
print("SUBSET_DONE", flush=True)
