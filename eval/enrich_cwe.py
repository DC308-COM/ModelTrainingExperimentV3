"""Enrich time_holdout expected fields from NVD structured data (CWE + CPE
product/version) — NEON staged update (2026-12-14).

Fixes vs. a7bed58:
  1. Supports NVD_API_KEY env var (50 req/30s vs 5 req/30s unauthenticated).
  2. Exponential backoff on HTTP 403/429/5xx with explicit failure logging
     (no silent skips that left 79/200 pre rows all-null).
  3. --only-missing resumes cleanly without re-fetching already-enriched rows.
  4. Replaces malformed multi-sentence regex product/vuln_class strings (>40
     chars or containing sentence periods) with clean NVD CPE data or null.
  5. --update-manifest recomputes SHA256 hashes in eval/manifest.json so the
     frozen suite never fails SHA256 verification.
"""
import argparse
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request

BASE = "https://services.nvd.nist.gov/rest/json/cves/2.0"


def fetch_cve(cve_id, api_key=None, tries=6):
    url = f"{BASE}?cveId={cve_id}"
    headers = {"User-Agent": "qwen4-eval-research/1.1"}
    if api_key:
        headers["apiKey"] = api_key
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r), None
        except urllib.error.HTTPError as e:
            wait = min(60, 4 * (2 ** attempt))
            if e.code in (403, 429, 500, 502, 503, 504):
                time.sleep(wait)
                continue
            return None, f"HTTP {e.code}"
        except Exception as e:
            time.sleep(min(60, 4 * (2 ** attempt)))
            if attempt == tries - 1:
                return None, f"{type(e).__name__}: {e}"
    return None, "exhausted retries"


def extract_nvd(cve):
    cwe = None
    for w in cve.get("weaknesses", []):
        for d in w.get("description", []):
            v = d.get("value", "")
            m = re.match(r"CWE-\d+", v)
            if m:
                cwe = m.group(0)
                break
        if cwe:
            break

    product = version = None
    # Reviewer fix: prefer application CPEs (cpe:2.3:a:) over OS CPEs (cpe:2.3:o:)
    candidates = []
    for cfg in cve.get("configurations", []):
        for node in cfg.get("nodes", []):
            for cm in node.get("cpeMatch", []):
                crit = cm.get("criteria", "")
                parts = crit.split(":")
                if len(parts) >= 6 and parts[0] == "cpe" and parts[1] == "2.3":
                    cpe_type = parts[2]
                    vendor = parts[3].replace("_", " ")
                    prod = parts[4].replace("_", " ")
                    p_str = f"{vendor} {prod}".strip() if vendor not in ("*", "-", prod) else prod
                    ver = parts[5]
                    v_str = None
                    if ver not in ("*", "-"):
                        v_str = ver
                    elif cm.get("versionEndExcluding"):
                        v_str = f"<{cm['versionEndExcluding']}"
                    elif cm.get("versionEndIncluding"):
                        v_str = f"<={cm['versionEndIncluding']}"
                    priority = 0 if cpe_type == "a" else (1 if cpe_type == "h" else 2)
                    candidates.append((priority, p_str, v_str))
    if candidates:
        candidates.sort(key=lambda x: x[0])
        _, product, version = candidates[0]
    return cwe, product, version


def _is_malformed(val, max_len=40):
    if not val:
        return True
    return len(val) > max_len or ". " in val


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description="Enrich time_holdout JSONL from NVD 2.0 API")
    ap.add_argument("--eval-dir", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--only-missing", action="store_true",
                    help="Skip rows that already have a non-null cwe and clean product.")
    ap.add_argument("--update-manifest", action="store_true",
                    help="Update component SHA256 hashes in manifest.json after enrichment.")
    args = ap.parse_args()

    api_key = os.environ.get("NVD_API_KEY")
    sleep_s = 0.7 if api_key else 6.5
    print(f"NVD enrichment starting (api_key={'set' if api_key else 'none'}, sleep={sleep_s}s)", flush=True)

    for name in ("time_holdout_post", "time_holdout_pre"):
        p = os.path.join(args.eval_dir, f"{name}.jsonl")
        rows = [json.loads(l) for l in open(p) if l.strip()]
        enriched = failed = skipped = cleaned = 0

        for i, r in enumerate(rows):
            exp = r.setdefault("expected", {})
            # Scrub malformed multi-sentence regex garbage first
            if exp.get("product") and _is_malformed(exp["product"], 40):
                exp["product"] = None
                cleaned += 1
            if exp.get("vuln_class") and _is_malformed(exp["vuln_class"], 35):
                exp["vuln_class"] = None
                cleaned += 1

            if args.only_missing and exp.get("cwe") and exp.get("product"):
                skipped += 1
                continue

            data, err = fetch_cve(r["id"], api_key=api_key)
            time.sleep(sleep_s)
            if not data or not data.get("vulnerabilities"):
                failed += 1
                print(f"  WARN {name} {r['id']} failed: {err or 'empty response'}", flush=True)
                continue

            cwe, product, version = extract_nvd(data["vulnerabilities"][0]["cve"])
            if cwe:
                exp["cwe"] = cwe
            if product:
                exp["product"] = product
            if version and not exp.get("version"):
                exp["version"] = version
            enriched += 1

            if (i + 1) % 25 == 0:
                print(f"{name} {i+1}/{len(rows)} enriched={enriched} skipped={skipped} "
                      f"failed={failed} scrubbed={cleaned}", flush=True)
                with open(p, "w") as f:
                    for rr in rows:
                        f.write(json.dumps(rr) + "\n")

        with open(p, "w") as f:
            for rr in rows:
                f.write(json.dumps(rr) + "\n")
        all_null = sum(1 for r in rows if not any(r.get("expected", {}).values()))
        print(f"{name} DONE enriched={enriched} skipped={skipped} failed={failed} "
              f"scrubbed={cleaned} all_null_remaining={all_null}/{len(rows)}", flush=True)

    if args.update_manifest:
        mp = os.path.join(args.eval_dir, "manifest.json")
        if os.path.exists(mp):
            m = json.load(open(mp))
            for name in ("time_holdout_post", "time_holdout_pre"):
                fp = os.path.join(args.eval_dir, f"{name}.jsonl")
                if name in m.get("components", {}):
                    m["components"][name]["sha256"] = sha256_file(fp)
            mc = os.path.join(args.eval_dir, "public_ood", "math_clean428.jsonl")
            if os.path.exists(mc) and "public_ood/math_clean428" not in m.get("components", {}):
                m["components"]["public_ood/math_clean428"] = {
                    "path": "public_ood/math_clean428.jsonl",
                    "n": sum(1 for _ in open(mc)),
                    "sha256": sha256_file(mc),
                }
            with open(mp, "w") as f:
                json.dump(m, f, indent=1)
            print(f"MANIFEST_UPDATED {mp}", flush=True)
    print("ENRICH_CWE_DONE", flush=True)


if __name__ == "__main__":
    main()
