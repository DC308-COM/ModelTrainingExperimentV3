#!/usr/bin/env python3
"""Merge ALL shelves in the Dropbox training folder into one shuffled, globally
sha1-deduped JSONL for the full-corpus AWS run. Disk-based (telesto has ~12 GiB
free RAM): dedup keeps only a hash set in memory; shuffle is an external
random-key sort (GNU sort spills to disk). Reproducible: random.seed(42),
shelves processed in sorted filename order. Stdlib only."""
import json, hashlib, random, sys, os, subprocess, glob, time

SRC = "/NAS/Dropbox/Training Corpora/Qwen3.8-27B-2026-11-12"
WORK = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/corpus-work/full-merge-2026-11-19")
OUT_NAME = sys.argv[2] if len(sys.argv) > 2 else "combined_full_corpus.jsonl"
os.makedirs(WORK, exist_ok=True)
TMP = os.path.join(WORK, "sorttmp"); os.makedirs(TMP, exist_ok=True)
dedup = os.path.join(WORK, "dedup.jsonl")
keyed = os.path.join(WORK, "keyed.tsv")
sortedf = os.path.join(WORK, "sorted.tsv")
out = os.path.join(WORK, OUT_NAME)

t0 = time.time()
shelves = sorted(glob.glob(os.path.join(SRC, "*_corpus.jsonl")))
# exclude any pre-existing combined* so we don't double-count the old merge
shelves = [s for s in shelves if not os.path.basename(s).startswith("combined")]
print("SHELVES=%d" % len(shelves), flush=True)

seen = set(); counts = {}; total = 0; dups = 0
random.seed(42)
with open(dedup, "w") as fd, open(keyed, "w") as fk:
    for s in shelves:
        name = os.path.basename(s); n = 0
        for line in open(s):
            try:
                obj = json.loads(line)
                txt = obj["text"]
            except Exception:
                continue
            h = hashlib.sha1(txt.encode("utf-8")).hexdigest()
            if h in seen:
                dups += 1; continue
            seen.add(h)
            fd.write(line if line.endswith("\n") else line + "\n")
            fk.write("%.17f\t%s" % (random.random(), line if line.endswith("\n") else line + "\n"))
            n += 1; total += 1
        counts[name] = n
        print("loaded %s: %d (cum=%d)" % (name, n, total), flush=True)
print("DEDUP total=%d dups_removed=%d time=%.1fs" % (total, dups, time.time()-t0), flush=True)
del seen

print("EXTERNAL SORT start", flush=True)
with open(sortedf, "w") as fs:
    subprocess.run(["sort", "-t", "\t", "-k1,1", "-S", "2G", "--parallel=4",
                    "-T", TMP, keyed], stdout=fs, check=True)
print("SORT done time=%.1fs" % (time.time()-t0), flush=True)

print("STRIP KEY -> out", flush=True)
n_out = 0
with open(sortedf) as fs, open(out, "w") as fo:
    for line in fs:
        fo.write(line.split("\t", 1)[1]); n_out += 1
print("OUT lines=%d (expect %d) match=%s" % (n_out, total, n_out == total), flush=True)
assert n_out == total, "line count mismatch after shuffle"
print("MERGE_FULL DONE out=%s bytes=%d time=%.1fs" % (out, os.path.getsize(out), time.time()-t0), flush=True)
print("COUNTS=%s" % json.dumps(counts), flush=True)
