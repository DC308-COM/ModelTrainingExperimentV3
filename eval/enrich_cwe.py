"""Enrich time_holdout expected fields from NVD structured data (CWE + CPE
product/version) — better than regex text parse. Rate-limited (5 req/30s no key).
Fills expected.cwe + product/version where the text parse was null. Run with any
python3 (urllib only). Updates time_holdout_post/pre.jsonl in place."""
import json, urllib.request, urllib.parse, time, os, re

EVAL = os.path.dirname(os.path.abspath(__file__))
BASE = "https://services.nvd.nist.gov/rest/json/cves/2.0"

def fetch_cve(cve_id, tries=4):
    url = BASE + "?cveId=" + cve_id
    for a in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "qwen4-eval-research/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except Exception as e:
            time.sleep(8)
    return None

def extract(cve):
    cwe = None
    for w in cve.get("weaknesses", []):
        for d in w.get("description", []):
            v = d.get("value", "")
            m = re.match(r"CWE-\d+", v)
            if m:
                cwe = m.group(0); break
        if cwe:
            break
    product = version = None
    for cfg in cve.get("configurations", []):
        for node in cfg.get("nodes", []):
            for cm in node.get("cpeMatch", []):
                crit = cm.get("criteria", "")
                parts = crit.split(":")
                if len(parts) >= 6 and parts[0] == "cpe:2.3":
                    product = parts[4].replace("_", " ")
                    version = parts[5] if parts[5] not in ("*", "-") else None
                    break
            if product:
                break
        if product:
            break
    return cwe, product, version

def main():
    for name in ("time_holdout_post", "time_holdout_pre"):
        p = os.path.join(EVAL, name + ".jsonl")
        rows = [json.loads(l) for l in open(p)]
        enriched = 0
        for i, r in enumerate(rows):
            data = fetch_cve(r["id"])
            time.sleep(6.5)
            if not data or not data.get("vulnerabilities"):
                continue
            cwe, product, version = extract(data["vulnerabilities"][0]["cve"])
            exp = r.setdefault("expected", {})
            if cwe:
                exp["cwe"] = cwe
            if product and not exp.get("product"):
                exp["product"] = product
            if version and not exp.get("version"):
                exp["version"] = version
            enriched += 1
            if (i + 1) % 25 == 0:
                print("%s %d/%d enriched=%d" % (name, i+1, len(rows), enriched), flush=True)
                with open(p, "w") as f:
                    for rr in rows:
                        f.write(json.dumps(rr) + "\n")
        with open(p, "w") as f:
            for rr in rows:
                f.write(json.dumps(rr) + "\n")
        print("%s DONE enriched=%d/%d" % (name, enriched, len(rows)), flush=True)
    print("ENRICH_CWE_DONE", flush=True)

if __name__ == "__main__":
    main()
