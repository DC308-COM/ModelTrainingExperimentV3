"""Qwen4 generalization-suite scoring harness (coordinator-adopted 2026-12-14).

THREE scoring methods (recorded in manifest.scoring):
  1. time_holdout  -> SPECIFIC-VULN RECALL: exact-match / judged QA on vuln-specific
     fields (affected product/version, vuln class, CWE, fix version). NOT template
     perplexity or cosine (the advisory boilerplate is trained; the specific vuln
     is the signal). Per-item expected fields in time_holdout_*.jsonl `expected`.
  2. novel_reasoning -> JUDGED reasoning correctness, rubric per reasoning_type
     (combination/application/analysis/multi_step/transfer). A judge model scores
     the response against the reference answer outline + rubric (0/0.5/1).
  3. gsm8k / math_clean428 -> EXACT answer match (numeric for GSM8K, boxed/final
     expression for MATH).

Scoreable the moment training ends: load the frozen suite, run the base/adapter
model on each item's `text`, score with the matching method. Judge protocol for
(1) fallback + (2): a frontier judge (teacher-independent of the trained base)
prompted with the rubric; log judge verdict + rationale per item.
"""
import re

# --- reasoning rubrics (novel_reasoning) ---
RUBRICS = {
    "combination": "Correctly fuses >=2 distinct concepts; the combination is coherent and "
                   "non-trivial; identifies the interaction/interface between them. 1=correct "
                   "fusion, 0.5=partial (one concept mishandled), 0=wrong/superficial.",
    "application": "Correctly applies the principle to the NEW scenario with valid reasoning "
                   "and (if quantitative) correct computation/units. 1=correct application, "
                   "0.5=right method wrong execution, 0=misapplied.",
    "analysis": "Correctly decomposes/analyzes; identifies the key mechanism, cause, or "
                "trade-off with sound justification. 1=correct analysis, 0.5=partial, 0=wrong.",
    "multi_step": "All required steps present and correctly ordered; intermediate results "
                  "valid; final conclusion follows. 1=complete correct chain, 0.5=minor step "
                  "error, 0=broken chain.",
    "transfer": "Correctly maps the source-domain structure to the target domain; the analogy "
                "is valid and the transferred insight is sound (not forced). 1=valid transfer, "
                "0.5=partial/strained, 0=invalid.",
}

# --- vuln-class normalization (map description phrases to canonical classes) ---
VULN_CLASS_CANON = {
    "cross site scripting": "XSS", "cross-site scripting": "XSS", "html injection": "XSS",
    "sql injection": "SQLi", "path traversal": "Path Traversal",
    "stack-based buffer overflow": "Stack Buffer Overflow", "buffer overflow": "Buffer Overflow",
    "heap buffer overflow": "Heap Buffer Overflow", "out-of-bounds write": "OOB Write",
    "code injection": "Code Injection", "command injection": "Command Injection",
    "server-side request forgery": "SSRF", "cross-site request forgery": "CSRF",
    "xml external entity": "XXE", "hard-coded credentials": "Hardcoded Credentials",
    "hard-coded cryptographic key": "Hardcoded Crypto Key", "session fixiation": "Session Fixation",
    "session fixation": "Session Fixation", "uncaught exception": "Uncaught Exception",
    "dynamically-determined object attributes": "Dynamic Object Attributes",
}


def parse_cve_expected(text):
    """Extract vuln-specific expected fields from a CVE description (VulDB/IBM style).
    Returns dict: product, version, vuln_class, fix_version (best-effort; CWE needs
    NVD enrichment — see enrich_cwe.py). These are the SPECIFIC-VULN recall targets."""
    exp = {"product": None, "version": None, "vuln_class": None, "fix_version": None, "cwe": None}
    # product + version: "in <vendor> <product> up to <ver>" / "in <product> <ver>"
    m = re.search(r"\bin\s+([A-Za-z0-9_.\- ]+?)\s+(?:up to|through)\s+([0-9][0-9A-Za-z_.\-/]*)", text)
    if m:
        exp["product"] = m.group(1).strip(); exp["version"] = m.group(2).strip().rstrip(".,")
    else:
        m = re.search(r"\bin\s+([A-Za-z0-9_.\- ]+?)\s+([0-9][0-9A-Za-z_.\-]*)", text)
        if m:
            exp["product"] = m.group(1).strip(); exp["version"] = m.group(2).strip().rstrip(".,")
        else:
            m = re.search(r"\b([A-Z][A-Za-z0-9_.\-]+(?:\s+[A-Z][A-Za-z0-9_.\-]+)*)\s+[0-9]+\.[0-9]", text)
            if m:
                exp["product"] = m.group(1).strip()
    # vuln class: "leads to / results in / causes / can lead to <class>"
    m = re.search(r"(?:leads to|results in|causes|can lead to|result in|leading to)\s+([a-z][a-z \-]+?)(?:\.| The| It| A | Executing| Performing| Such| This| Remote| Upgrading| Patch|$)", text)
    if m:
        raw = m.group(1).strip().lower()
        exp["vuln_class"] = VULN_CLASS_CANON.get(raw, raw)
    # fix version: "Upgrading to version <v>" / "upgrade ... to <v>"
    m = re.search(r"[Uu]pgrading to version\s+([0-9][0-9A-Za-z_.\-/]*)", text)
    if m:
        exp["fix_version"] = m.group(1).strip().rstrip(".,")
    return exp


def _norm(s):
    return re.sub(r"\s+", " ", str(s).strip().lower()) if s is not None else None


def score_time_holdout_recall(pred_fields, expected):
    """SPECIFIC-VULN RECALL: per-field exact match on product/version/vuln_class/
    fix_version/cwe. pred_fields = dict extracted from the model's answer (or judged
    QA). Returns {field: bool, recall: fraction of non-null expected fields matched}.
    Template perplexity/cosine are NOT used."""
    fields = ["product", "version", "vuln_class", "fix_version", "cwe"]
    hits, total = 0, 0
    per = {}
    for f in fields:
        e = expected.get(f)
        if e is None:
            continue
        total += 1
        ok = _norm(pred_fields.get(f)) == _norm(e)
        per[f] = ok
        hits += ok
    return {"per_field": per, "recall": (hits / total) if total else None,
            "fields_expected": total, "fields_matched": hits}


def score_novel_reasoning(judge_verdict):
    """JUDGED reasoning correctness. judge_verdict = {'score':0|0.5|1,'rationale':...}
    from a frontier judge prompted with RUBRICS[item.reasoning_type] + the reference
    answer outline. Returns the score. (Judge is teacher-independent of trained base.)"""
    return float(judge_verdict.get("score", 0.0))


def _extract_final_number(text):
    # GSM8K: final answer after ####, else last number
    m = re.search(r"####\s*(.+)", text)
    s = m.group(1) if m else text
    nums = re.findall(r"-?\d[\d,]*\.?\d*", s.replace(",", ""))
    return nums[-1] if nums else None


def score_exact_match(pred, gold, kind="gsm8k"):
    """EXACT answer match. gsm8k: numeric final answer. math: boxed/final expression
    normalized string equality. Returns bool."""
    if kind == "gsm8k":
        pn, gn = _extract_final_number(pred), _extract_final_number(gold)
        if pn is None or gn is None:
            return False
        try:
            return abs(float(pn) - float(gn)) < 1e-6
        except ValueError:
            return _norm(pn) == _norm(gn)
    # math: normalize boxed answer / final expression
    def box(s):
        m = re.findall(r"\\boxed\{([^}]*)\}", s)
        return m[-1] if m else s.strip().split("\n")[-1]
    return _norm(box(pred)) == _norm(box(gold))


def judge_prompt(item, response):
    """Build the judge prompt for novel_reasoning (rubric per reasoning_type) or
    time_holdout judged-QA fallback. Frontier judge, teacher-independent."""
    if item.get("suite") == "novel_reasoning":
        rt = item.get("reasoning_type", "analysis")
        return (f"Judge the reasoning correctness of the RESPONSE to the PROBE.\n"
                f"RUBRIC ({rt}): {RUBRICS.get(rt, RUBRICS['analysis'])}\n"
                f"PROBE: {item['text']}\nREFERENCE OUTLINE: {item.get('answer','')}\n"
                f"RESPONSE: {response}\nReturn JSON {{'score':0|0.5|1,'rationale':'...'}}.")
    return (f"Extract vuln-specific fields from the RESPONSE about {item.get('id')}.\n"
            f"EXPECTED: {item.get('expected')}\nRESPONSE: {response}\n"
            f"Return JSON {{product,version,vuln_class,fix_version,cwe}} (null if absent).")


def selection_hash(texts):
    """Canonical order-independent hash of the selected train+replay texts
    (sorted-text sha256). The frozen audit binds to this; the trainer aborts at
    startup if the loaded selection's hash != the audited hash (hard gate)."""
    import hashlib
    h = hashlib.sha256()
    for t in sorted(texts):
        h.update(t.encode("utf-8")); h.update(b"\n")
    return h.hexdigest()
