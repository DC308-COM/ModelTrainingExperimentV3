#!/usr/bin/env python3
"""Extract PDF (and EPUB) books/papers into chunked JSONL for LoRA continued
pretraining. Stdlib only + poppler pdftotext. Runs on telesto's idle CPU while
the pod GPU trains. Output: one JSON object per chunk {text, file_name, source}.

  python3 extract_corpus.py --root "<dir>" --source acm-ai-ml \
      --out ~/acm-corpus/acm_corpus.jsonl --workers 4
"""
import argparse, json, re, subprocess, hashlib, zipfile, html
from multiprocessing import Pool
from pathlib import Path

CHUNK_CHARS = 3800   # ~950 Qwen tokens; trainer truncates at 1024
MIN_CHARS = 200

# ACM copyright/permission boilerplate (low training value, appears as a footer)
_PERM = re.compile(
    r"Permission to make digital or hard copies of all or part of this work.*?"
    r"(?:\n\s*\n|https?://\S+|$)", re.DOTALL | re.IGNORECASE)


def clean(text):
    text = text.replace("\x0c", "\n")
    text = _PERM.sub(" ", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)   # undo line-end hyphenation
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk(text):
    out, cur = [], ""
    for p in text.split("\n\n"):
        p = p.strip()
        if not p:
            continue
        if len(cur) + len(p) + 2 <= CHUNK_CHARS:
            cur = (cur + "\n\n" + p) if cur else p
        else:
            if cur:
                out.append(cur)
            while len(p) > CHUNK_CHARS:
                out.append(p[:CHUNK_CHARS])
                p = p[CHUNK_CHARS:]
            cur = p
    if cur:
        out.append(cur)
    return [c for c in out if len(c) >= MIN_CHARS]


def epub_text(path):
    """EPUB = zip of XHTML; strip tags with stdlib."""
    parts = []
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist()
                 if n.lower().endswith((".xhtml", ".html", ".htm"))]
        for n in sorted(names):
            try:
                raw = z.read(n).decode("utf-8", "ignore")
            except Exception:
                continue
            raw = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw,
                         flags=re.DOTALL | re.IGNORECASE)
            raw = re.sub(r"<[^>]+>", " ", raw)
            parts.append(html.unescape(raw))
    return "\n\n".join(parts)


def process(args):
    path, root, source = args
    path = Path(path)
    try:
        if path.suffix.lower() == ".pdf":
            r = subprocess.run(["pdftotext", "-enc", "UTF-8", str(path), "-"],
                               capture_output=True, timeout=180)
            text = r.stdout.decode("utf-8", "ignore")
        elif path.suffix.lower() == ".epub":
            text = epub_text(path)
        else:
            return []
        text = clean(text)
        if len(text) < MIN_CHARS:
            return []
        rel = str(path.relative_to(root))
        return [{"text": c, "file_name": rel, "source": source}
                for c in chunk(text)]
    except Exception:
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ext", default="pdf,epub")
    ap.add_argument("--limit", type=int, default=0, help="cap files (smoke test)")
    a = ap.parse_args()
    root = Path(a.root).expanduser().resolve()
    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    exts = tuple("." + e.strip().lower() for e in a.ext.split(","))
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in exts)
    if a.limit:
        files = files[:a.limit]
    print("ROOT=%s files=%d workers=%d" % (root, len(files), a.workers), flush=True)
    seen = set()
    n_chunks = n_files = n_dup = 0
    jobs = [(str(p), root, a.source) for p in files]
    with Pool(a.workers) as pool, open(out, "w") as f:
        for i, chunks in enumerate(pool.imap_unordered(process, jobs, chunksize=8)):
            if chunks:
                n_files += 1
                for c in chunks:
                    h = hashlib.sha1(c["text"].encode("utf-8")).hexdigest()
                    if h in seen:
                        n_dup += 1
                        continue
                    seen.add(h)
                    f.write(json.dumps(c, ensure_ascii=False) + "\n")
                    n_chunks += 1
            if (i + 1) % 500 == 0:
                print("%d/%d files_ok=%d chunks=%d dup=%d"
                      % (i + 1, len(files), n_files, n_chunks, n_dup), flush=True)
    print("DONE source=%s files_ok=%d chunks=%d dup=%d out=%s"
          % (a.source, n_files, n_chunks, n_dup, out), flush=True)


if __name__ == "__main__":
    main()
