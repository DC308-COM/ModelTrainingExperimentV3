#!/usr/bin/env python3
"""Merge the 27B canonical shelves + the 2026-12-13 Qwen4 expansion shelves into
one shuffled, globally sha1-deduped JSONL for the Qwen4-35B-A3B CPT run.
Same semantics as merge_full_corpus.py (seed 42, external sort, disk-based)."""
import json, hashlib, random, sys, os, subprocess, glob, time

SRCS = ["/NAS/Dropbox/Training Corpora/Qwen3.8-27B-2026-11-12",
        "/NAS/Dropbox/Training Corpora/Qwen4-35B-2026-12-13"]
WORK = os.path.expanduser("~/corpus-work/merge-qwen4-2026-12-13")
OUT_NAME = "combined_qwen4_corpus.jsonl"
os.makedirs(WORK, exist_ok=True)
TMP = os.path.join(WORK, "sorttmp"); os.makedirs(TMP, exist_ok=True)
dedup = os.path.join(WORK, "dedup.jsonl")
keyed = os.path.join(WORK, "keyed.tsv")
sortedf = os.path.join(WORK, "sorted.tsv")
out = os.path.join(SRCS[1], OUT_NAME)

t0 = time.time()
shelves = []
for src in SRCS:
    shelves += sorted(glob.glob(os.path.join(src, "*_corpus.jsonl")))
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
print("MERGE_QWEN4 DONE out=%s bytes=%d time=%.1fs" % (out, os.path.getsize(out), time.time()-t0), flush=True)
print("COUNTS=%s" % json.dumps(counts), flush=True)
