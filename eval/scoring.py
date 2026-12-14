"""Qwen4 generalization-suite scoring harness (NEON staged update 2026-12-14).

Fixes vs. a7bed58 / d4c6721:
  1. Balanced-brace \\boxed{...} parser for MATH (handles nested braces like
     \\boxed{\\frac{1}{2}} and \\boxed{\\sqrt{2}}) + LaTeX normalization.
  2. Tightened parse_cve_expected() regexes so product/vuln_class cannot match
     across sentence boundaries (eliminates 28 multi-sentence garbage strings).
  3. Fixed judge_prompt(): valid double-quoted JSON output schema, and removed
     ground-truth EXPECTED leakage from the time_holdout extraction prompt.
  4. Separated CWE classification (unseen label prediction) from in-context
     extraction fields in score_time_holdout_recall(), and added wilson_ci().
"""
import hashlib
import math
import re

# --- reasoning rubrics (novel_reasoning) ---
RUBRICS = {
    "combination": (
        "Correctly fuses >=2 distinct concepts; the combination is coherent and "
        "non-trivial; identifies the interaction/interface between them. "
        "1=correct fusion, 0.5=partial (one concept mishandled), 0=wrong/superficial."
    ),
    "application": (
        "Correctly applies the principle to the NEW scenario with valid reasoning "
        "and (if quantitative) correct computation/units. "
        "1=correct application, 0.5=right method wrong execution, 0=misapplied."
    ),
    "analysis": (
        "Correctly decomposes/analyzes; identifies the key mechanism, cause, or "
        "trade-off with sound justification. 1=correct analysis, 0.5=partial, 0=wrong."
    ),
    "multi_step": (
        "All required steps present and correctly ordered; intermediate results "
        "valid; final conclusion follows. 1=complete correct chain, 0.5=minor step "
        "error, 0=broken chain."
    ),
    "transfer": (
        "Correctly maps the source-domain structure to the target domain; the analogy "
        "is valid and the transferred insight is sound (not forced). "
        "1=valid transfer, 0.5=partial/strained, 0=invalid."
    ),
}

# --- vuln-class normalization (map description phrases to canonical classes) ---
VULN_CLASS_CANON = {
    "cross site scripting": "XSS", "cross-site scripting": "XSS",
    "cross-site scripting vulnerabilities": "XSS", "html injection": "XSS",
    "sql injection": "SQLi", "path traversal": "Path Traversal",
    "stack-based buffer overflow": "Stack Buffer Overflow",
    "buffer overflow": "Buffer Overflow",
    "heap buffer overflow": "Heap Buffer Overflow",
    "out-of-bounds write": "OOB Write",
    "out-of-bounds read": "OOB Read",
    "code injection": "Code Injection",
    "command injection": "Command Injection",
    "os command injection": "Command Injection",
    "server-side request forgery": "SSRF",
    "cross-site request forgery": "CSRF",
    "xml external entity": "XXE",
    "hard-coded credentials": "Hardcoded Credentials",
    "hard-coded cryptographic key": "Hardcoded Crypto Key",
    "session fixiation": "Session Fixation",
    "session fixation": "Session Fixation",
    "uncaught exception": "Uncaught Exception",
    "dynamically-determined object attributes": "Dynamic Object Attributes",
    "denial of service": "DoS",
    "use after free": "Use-After-Free",
    "use-after-free": "Use-After-Free",
    "integer overflow": "Integer Overflow",
    "privilege escalation": "Privilege Escalation",
    "information disclosure": "Information Disclosure",
}


def parse_cve_expected(text):
    """Best-effort vuln-specific field extraction from a CVE description.
    Tightened to forbid matching across sentence boundaries (periods/newlines)
    and cap product/vuln_class spans. Prefer NVD structured CPE/CWE via
    enrich_cwe.py whenever available."""
    exp = {"product": None, "version": None, "vuln_class": None, "fix_version": None, "cwe": None}
    first_sent = re.split(r"(?<=[.!?])\s+", text.strip())[0]

    # product + version within the first sentence, no periods inside product name
    m = re.search(
        r"\bin\s+([A-Za-z0-9_\- ]{2,45}?)\s+(?:up to|through|before|prior to)\s+([0-9][0-9A-Za-z_.\-/]*)",
        first_sent,
    )
    if m:
        prod = m.group(1).strip()
        if len(prod.split()) <= 6:
            exp["product"] = prod
            exp["version"] = m.group(2).strip().rstrip(".,;)")
    else:
        m = re.search(
            r"\bin\s+([A-Za-z0-9_\- ]{2,45}?)\s+([0-9]+\.[0-9][0-9A-Za-z_.\-]*)",
            first_sent,
        )
        if m and len(m.group(1).strip().split()) <= 6:
            exp["product"] = m.group(1).strip()
            exp["version"] = m.group(2).strip().rstrip(".,;)")

    # vuln class: short canonical phrase only (<= 6 words, no sentence breaks)
    m = re.search(
        r"(?:leads to|results in|causes|can lead to|result in|leading to|allows)\s+"
        r"([a-z][a-z\- ]{2,45}?)(?:[.,;]| The| It| A | Executing| Performing| Such| This| Remote| Upgrading| Patch|$)",
        text,
    )
    if m:
        raw = re.sub(r"^(?:a|an|the)\s+", "", m.group(1).strip().lower())
        if raw in VULN_CLASS_CANON:
            exp["vuln_class"] = VULN_CLASS_CANON[raw]
        elif len(raw.split()) <= 4:
            exp["vuln_class"] = raw

    # fix version: "Upgrading to version <v>" / "fixed in version <v>"
    m = re.search(
        r"(?:[Uu]pgrading to version|[Ff]ixed in versions?)\s+([0-9][0-9A-Za-z_.\-/]*)",
        text,
    )
    if m:
        exp["fix_version"] = m.group(1).strip().rstrip(".,;)")
    return exp


def _norm(s):
    if s is None:
        return None
    s = re.sub(r"\s+", " ", str(s).strip().lower())
    return s or None


def _norm_cwe(s):
    if s is None:
        return None
    m = re.search(r"cwe[-_\s]*0*(\d+)", str(s).strip().lower())
    return f"cwe-{m.group(1)}" if m else _norm(s)


def score_time_holdout_recall(pred_fields, expected):
    """SPECIFIC-VULN RECALL: per-field match on product/version/vuln_class/
    fix_version/cwe. Also reports `cwe_match` separately because CWE is absent
    from the CVE description text (true unseen taxonomy classification),
    whereas product/version/fix_version are in-context extraction."""
    fields = ["product", "version", "vuln_class", "fix_version", "cwe"]
    hits, total = 0, 0
    per = {}
    for f in fields:
        e = expected.get(f)
        if e is None:
            continue
        total += 1
        if f == "cwe":
            ok = _norm_cwe(pred_fields.get(f)) == _norm_cwe(e)
        else:
            ok = _norm(pred_fields.get(f)) == _norm(e)
        per[f] = ok
        hits += int(ok)
    return {
        "per_field": per,
        "recall": (hits / total) if total else None,
        "cwe_match": per.get("cwe"),
        "fields_expected": total,
        "fields_matched": hits,
    }


def score_novel_reasoning(judge_verdict):
    """JUDGED reasoning correctness (0 / 0.5 / 1) from a teacher-independent judge."""
    return float(judge_verdict.get("score", 0.0))


def _extract_final_number(text):
    m = re.search(r"####\s*(.+)", text)
    s = m.group(1) if m else text
    nums = re.findall(r"-?\d[\d,]*\.?\d*", s.replace(",", ""))
    return nums[-1] if nums else None


def extract_last_boxed(text):
    """Balanced-brace extractor for the last \\boxed{...} in a MATH solution.
    Handles nested braces such as \\boxed{\\frac{1}{2}} or \\boxed{\\sqrt{2}}."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        idx = text.rfind("\\fbox{")
        if idx == -1:
            return None
        start = idx + len("\\fbox{")
    else:
        start = idx + len("\\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth != 0:
        return None
    return text[start:i - 1]


def _strip_think(text):
    """Strip <think>...</think> reasoning blocks before final-answer extraction."""
    if not text:
        return ""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _norm_math_expr(s):
    if s is None:
        return None
    s = s.strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\$", "").replace("$", "")
    s = re.sub(r"\\(?:text|mathrm|operatorname)\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\[dt]frac", r"\\frac", s)
    s = re.sub(r"\\frac([0-9a-zA-Z])([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\[,;:!]", "", s)
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    s = re.sub(r"\s+", "", s)
    s = s.rstrip(".")
    return s.lower()


def score_exact_match(pred, gold, kind="gsm8k"):
    """EXACT answer match. gsm8k: numeric final answer (####). math: balanced
    \\boxed{...} (or last non-empty line) normalized equality."""
    pred = _strip_think(pred)
    if kind == "gsm8k":
        pn, gn = _extract_final_number(pred), _extract_final_number(gold)
        if pn is None or gn is None:
            return False
        try:
            return abs(float(pn) - float(gn)) < 1e-6
        except ValueError:
            return _norm(pn) == _norm(gn)

    def _get_math_ans(s):
        b = extract_last_boxed(s)
        if b is not None:
            return b
        lines = [ln.strip() for ln in s.strip().splitlines() if ln.strip()]
        return lines[-1] if lines else ""

    p_ans, g_ans = _norm_math_expr(_get_math_ans(pred)), _norm_math_expr(_get_math_ans(gold))
    if p_ans == g_ans:
        return True
    try:
        return abs(float(p_ans) - float(g_ans)) < 1e-6
    except (TypeError, ValueError):
        return False


def time_holdout_model_prompt(item):
    """Frozen prompt template for querying the evaluated model on time_holdout.
    CWE is NOT in item['text'] (unseen classification); product/version/vuln_class/
    fix_version test structured advisory extraction."""
    return (
        "Analyze the following vulnerability advisory and return ONLY a JSON object "
        "with keys \"product\", \"version\", \"vuln_class\", \"fix_version\", and \"cwe\" "
        "(e.g. \"CWE-79\"). Use null for any field that cannot be determined.\n\n"
        f"ADVISORY:\n{item['text']}"
    )


def judge_prompt(item, response):
    """Build the judge prompt for novel_reasoning (rubric per reasoning_type) or
    time_holdout blind field extraction (NEVER leaks expected ground truth)."""
    if item.get("suite") == "novel_reasoning":
        rt = item.get("reasoning_type", "analysis")
        return (
            "Judge the reasoning correctness of the RESPONSE to the PROBE.\n"
            f"RUBRIC ({rt}): {RUBRICS.get(rt, RUBRICS['analysis'])}\n"
            f"PROBE: {item['text']}\n"
            f"REFERENCE OUTLINE: {item.get('answer', '')}\n"
            f"RESPONSE: {response}\n"
            'Return ONLY valid JSON: {"score": 0 | 0.5 | 1, "rationale": "..."}.'
        )
    return (
        f"Extract the vulnerability fields reported in the RESPONSE for {item.get('id')}. "
        "Do not invent fields not stated in the RESPONSE.\n"
        f"RESPONSE: {response}\n"
        'Return ONLY valid JSON: {"product": null|str, "version": null|str, '
        '"vuln_class": null|str, "fix_version": null|str, "cwe": null|str}.'
    )


def wilson_ci(hits, total, z=1.96):
    """Wilson score 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return {"rate": None, "low": None, "high": None, "n": 0}
    p = hits / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / denom
    return {
        "rate": round(p, 4),
        "low": round(max(0.0, center - half), 4),
        "high": round(min(1.0, center + half), 4),
        "n": total,
    }


def selection_hash(texts):
    """Canonical order-independent hash of selected train+replay texts (sorted-text
    sha256). The frozen audit binds to this; trainer aborts on mismatch."""
    h = hashlib.sha256()
    for t in sorted(texts):
        h.update(t.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


# --- D10 decontamination helpers (used by trainer FrozenSuiteEvalCallback) ---
DECONTAM_NGRAM = 13
DECONTAM_DROP_RATE = 0.5
DECONTAM_DROP_RUN = 100
DECONTAM_QUARANTINE_RATE = 0.1
DECONTAM_QUARANTINE_RUN = 50


def _dc_normalize(t):
    t = t.lower()
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _grams(words, n):
    return zip(*(words[i:] for i in range(n)))


def _hash_gram(g):
    return int.from_bytes(hashlib.blake2b(" ".join(g).encode(), digest_size=8).digest(), "big")


def _max_run(flags):
    b = c = 0
    for f in flags:
        c = c + 1 if f else 0
        b = max(b, c)
    return b


def build_train_ngram_index(train_texts, n=DECONTAM_NGRAM):
    stream = _dc_normalize(" ".join(train_texts))
    words = stream.split()
    return set(_hash_gram(g) for g in _grams(words, n)) if len(words) >= n else set()


def decontaminate(eval_items, train_index, n=DECONTAM_NGRAM):
    kept, quarantined, dropped = [], [], []
    for it in eval_items:
        txt = it.get("text") or it.get("question") or it.get("input") or ""
        w = _dc_normalize(txt).split()
        if len(w) < n:
            dropped.append(dict(it, _decontam="too_short")); continue
        gl = list(_grams(w, n))
        flags = [_hash_gram(g) in train_index for g in gl]
        rate = sum(flags) / len(gl)
        run = _max_run(flags)
        rec = dict(it, _overlap_rate=round(rate, 4), _max_run=run)
        if rate >= DECONTAM_DROP_RATE or run >= DECONTAM_DROP_RUN:
            rec["_decontam"] = "hard_drop"; dropped.append(rec)
        elif rate >= DECONTAM_QUARANTINE_RATE or run >= DECONTAM_QUARANTINE_RUN:
            rec["_decontam"] = "quarantine"; quarantined.append(rec)
        else:
            rec["_decontam"] = "keep"; kept.append(rec)
    stats = {"eval_total": len(eval_items), "kept": len(kept),
             "quarantined": len(quarantined), "hard_dropped": len(dropped), "ngram": n}
    return kept, quarantined, dropped, stats
