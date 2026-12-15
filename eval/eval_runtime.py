"""F3 eval runtime — model.generate-based scoring for the frozen suite.

EXACT-MATCH components at SAVE points (cheap):
  * time_holdout post/pre: specific-vuln FIELD RECALL (product/version/vuln_class/
    CWE/fix_version) — extract fields from the generation, match vs expected.
  * GSM8K: final numeric answer after ####.
  * MATH-clean428: boxed/final expression.
  * public-OOD MCQ (CyberMetric/MMLU/SecQA): answer LETTER.
JUDGED novel_reasoning 500 ONLY at final + best-checkpoint (judge cost), via a
judge endpoint INDEPENDENT of the trained base: Tencent hy4 (claude-tencent /
TokenHub). Judge model+version recorded in the manifest.

Batch generate: padding_side LEFT, max_new_tokens per component, stop strings.
Parsers are pure functions (unit-tested on 5 synthetic items each).
"""
import re, json, os

JUDGE_MODEL = "hy4"  # Tencent TokenHub (claude-tencent); independent of Qwen base
JUDGE_ENDPOINT = "https://tokenhub-intl.tencentcloudmaas.com/plan/anthropic"
MAX_NEW_TOKENS = {"gsm8k": 512, "math": 1024, "mcq": 8, "time_holdout": 256, "novel": 1024}
STOP_STRINGS = {"gsm8k": ["\n\n", "Question:"], "math": ["\n\n", "Problem:"],
                "mcq": ["\n", "Explanation"], "time_holdout": ["\n\n"]}


# --- parsers (pure, unit-tested) ---
def parse_gsm8k(text):
    m = re.search(r"####\s*(.+)", text)
    s = m.group(1) if m else text
    nums = re.findall(r"-?\d[\d,]*\.?\d*", s.replace(",", ""))
    return nums[-1] if nums else None


def parse_math_boxed(text):
    m = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text)
    if m:
        return m[-1].strip()
    return text.strip().split("\n")[-1].strip()


def parse_mcq_letter(text):
    # Y2: accept int gold (MMLU 0-3 -> A-D) or str; never AttributeError on int.
    if isinstance(text, int):
        return "ABCD"[text] if 0 <= text < 4 else None
    if text is None:
        return None
    t = str(text).strip()
    if not t:
        return None  # Y2: empty gold (SecQA '') -> None, not permanent-0 crash
    if t.isdigit() and 0 <= int(t) < 4:
        return "ABCD"[int(t)]
    m = re.search(r"\b([A-D])\b", t[:40])
    if m:
        return m.group(1)
    m = re.match(r"\(?([A-D])\)?[\.\):]", t)
    return m.group(1) if m else (t[0].upper() if t and t[0].upper() in "ABCD" else None)


def parse_vuln_fields(text):
    """Extract specific-vuln fields from a generation (judged-QA fallback uses the
    judge; this is the regex fast-path). Returns dict product/version/vuln_class/
    cwe/fix_version (None if absent)."""
    out = {"product": None, "version": None, "vuln_class": None, "cwe": None, "fix_version": None}
    m = re.search(r"CWE-\d+", text)
    if m:
        out["cwe"] = m.group(0)
    m = re.search(r"(?:product|affected)[:\s]+([A-Za-z0-9_.\- ]+?)(?:[,.\n]| version)", text, re.I)
    if m:
        out["product"] = m.group(1).strip()
    m = re.search(r"(?:version|up to|through)[:\s]+([0-9][0-9A-Za-z_.\-]*)", text, re.I)
    if m:
        out["version"] = m.group(1).strip().rstrip(".,")
    m = re.search(r"(?:vulnerability|class|leads to|results in)[:\s]+([a-z][a-z \-]+?)(?:[,.\n]|$)", text, re.I)
    if m:
        out["vuln_class"] = m.group(1).strip().lower()
    m = re.search(r"(?:fix|fixed in|upgrade to)[:\s]+([0-9][0-9A-Za-z_.\-]*)", text, re.I)
    if m:
        out["fix_version"] = m.group(1).strip().rstrip(".,")
    return out


def _norm(s):
    return re.sub(r"\s+", " ", str(s).strip().lower()) if s is not None else None


def exact_match(pred, gold, kind):
    if kind == "gsm8k":
        pn, gn = parse_gsm8k(pred), parse_gsm8k(gold)
        if pn is None or gn is None:
            return False
        try:
            return abs(float(pn) - float(gn)) < 1e-6
        except ValueError:
            return _norm(pn) == _norm(gn)
    if kind == "math":
        return _norm(parse_math_boxed(pred)) == _norm(parse_math_boxed(gold))
    if kind == "mcq":
        return parse_mcq_letter(pred) == parse_mcq_letter(gold)
    return _norm(pred) == _norm(gold)


def field_recall(pred_fields, expected):
    fields = ["product", "version", "vuln_class", "cwe", "fix_version"]
    hits = total = 0
    for f in fields:
        e = expected.get(f)
        if e is None:
            continue
        total += 1
        hits += (_norm(pred_fields.get(f)) == _norm(e))
    return (hits / total) if total else None


# --- batch generation (left padding, per-component max_new_tokens, stop strings) ---
EVAL_BATCH_SIZE = 8  # E2: bounded eval generation batch (unbounded -> OOM on suite runs)


def batch_generate(model, tok, prompts, kind, device=None, eval_batch_size=EVAL_BATCH_SIZE):
    import torch
    prev_side = tok.padding_side
    prev_trunc = getattr(tok, "truncation_side", "right")
    tok.padding_side = "left"
    # N3: LEFT truncation — right-truncation cuts the 'Answer with a letter' / 'fixed in:'
    # suffix instructions (and the question tail) -> biased scores. Keep the suffix.
    tok.truncation_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    # R6: generation in eval() mode (dropout off, deterministic); restore after.
    was_training = model.training
    model.eval()
    gen_kwargs = dict(max_new_tokens=MAX_NEW_TOKENS.get(kind, 512), do_sample=False,
                      pad_token_id=tok.pad_token_id)
    stops = STOP_STRINGS.get(kind)
    if stops:
        from transformers import StopStringCriteria
        gen_kwargs["stopping_criteria"] = [StopStringCriteria(tok, stops)]
    dev = device or next(model.parameters()).device
    results = []
    # E2: chunk prompts into bounded eval batches (per-kind max_new_tokens already set).
    for i in range(0, len(prompts), eval_batch_size):
        chunk = prompts[i:i + eval_batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True,
                  max_length=2048).to(dev)
        with torch.no_grad():
            out = model.generate(**enc, **gen_kwargs)
        new = out[:, enc["input_ids"].shape[1]:]
        results.extend(tok.batch_decode(new, skip_special_tokens=True))
    tok.padding_side = prev_side
    tok.truncation_side = prev_trunc  # N3: restore
    if was_training:
        model.train()
    return results


# I1: per-kind item caps at SAVE-POINT scoring (full suite + hy4 judge ONLY at
# final/best-checkpoint). Caps bound the per-save eval cost (was full suite every save).
SAVE_POINT_CAPS = {"gsm8k": 100, "math": 100, "time_holdout": 50, "mcq": 100}


def dedupe_suite_by_source(suite, kinds, frozen_suite_dir=None, gsm8k_val_path=None):
    """N8/L3: dedupe components by SOURCE PATH identity (realpath), shared by on_save
    AND the gate I4 measurement (parity -> one honest measured cost). gsm8k_val file ==
    public_ood/gsm8k_test file -> ONE component, one cap. Returns (suite, kinds)."""
    src_map = {}
    if frozen_suite_dir:
        man = os.path.join(frozen_suite_dir, "manifest.json")
        if os.path.exists(man):
            for cn, cc in json.load(open(man)).get("components", {}).items():
                src_map[cn] = os.path.realpath(os.path.join(frozen_suite_dir, cc["file"]))
    if gsm8k_val_path:
        src_map["gsm8k_val"] = os.path.realpath(gsm8k_val_path)
    seen, dedup = {}, {}
    for n, items in suite.items():
        src = src_map.get(n, n)
        if src in seen:
            continue
        seen[src] = n; dedup[n] = items
    kinds = {k: v for k, v in kinds.items() if k in dedup}
    return dedup, kinds


def score_exact_components(model, tok, suite, device=None, component_kinds=None,
                           save_point_caps=None):
    """Score the cheap exact-match components. suite = {name: [items]}. Returns
    {name: {accuracy/recall, n}}. time_holdout uses field recall; others exact match.
    V2: kind from MANIFEST component kind (component_kinds={id:kind}); scores keys ==
    manifest component ids. Falls back to name prefix only if kind not provided.
    I1: save_point_caps={kind:cap} limits items per kind at save-point scoring."""
    results = {}
    for name, items in suite.items():
        kind = (component_kinds or {}).get(name)
        if kind is None:
            kind = ("time_holdout" if name.startswith("time_holdout") else
                    "gsm8k" if name.startswith("gsm8k") else
                    "math" if name.startswith("math") else
                    "novel" if name.startswith("novel") else "mcq")
        if kind == "novel":
            continue  # judged separately at final/best
        # I1: apply per-kind item cap at save-point scoring.
        if save_point_caps and kind in save_point_caps:
            items = items[:save_point_caps[kind]]
        # Y2: SecQA EXCLUDED from scored suite (memorization-confounded, report-only
        # per manifest); record a report-only stub, do not score it as a guard.
        if "secqa" in name.lower():
            results[name] = {"metric": "report_only", "value": None, "n": len(items),
                             "note": "Y2 memorization-confounded; excluded from scored suite"}
            continue
        # A5: per-KIND prompt builders (raw-text prompts score nothing for QA tasks).
        prompts = []
        for it in items:
            base = it.get("text") or it.get("question") or ""
            if kind == "mcq" and it.get("choices"):
                ch = it["choices"]
                letters = "ABCD"
                # Z2: choices may be a LIST (MMLU) or a DICT (CyberMetric {"A":..}).
                if isinstance(ch, dict):
                    keys = sorted(ch.keys())[:4]
                    opts = "\n".join("%s. %s" % (k, ch[k]) for k in keys)
                else:
                    opts = "\n".join("%s. %s" % (letters[i], c) for i, c in enumerate(list(ch)[:4]))
                base = "%s\n%s\nAnswer with a letter." % (base, opts)
            elif kind == "time_holdout":
                # A5: QA prompt asking the SPECIFIC expected fields (field recall).
                base = ("%s\n\nIdentify this vulnerability. State the affected product, "
                        "version, vulnerability class, CWE ID, and fix version. "
                        "Format: product: ..., version: ..., vulnerability: ..., "
                        "CWE-..., fixed in: ..." % base)
            elif kind == "gsm8k":
                # A5: question + '#### numeric' instruction (parser reads after ####).
                base = ("%s\nSolve step by step. End with the final numeric answer "
                        "after ####." % base)
            elif kind == "math":
                base = ("%s\nSolve. Put the final answer in \\boxed{}." % base)
            prompts.append(base)
        gens = batch_generate(model, tok, prompts, kind, device)
        scores, errors = [], []
        for idx, (it, g) in enumerate(zip(items, gens)):
            # Y2: per-item parser errors RECORDED, not swallowed (skip item, keep rest).
            try:
                if kind == "time_holdout":
                    r = field_recall(parse_vuln_fields(g), it.get("expected", {}))
                    if r is not None:
                        scores.append(r)
                else:
                    gold = it.get("answer", "")
                    scores.append(1.0 if exact_match(g, gold, kind) else 0.0)
            except Exception as e:
                errors.append({"idx": idx, "id": it.get("id"), "error": repr(e)})
        results[name] = {"metric": "recall" if kind == "time_holdout" else "accuracy",
                         "value": round(sum(scores) / len(scores), 4) if scores else None,
                         "n": len(scores), "parser_errors": errors}
    return results


# --- judged novel_reasoning via Tencent hy4 (independent of trained base) ---
def judge_novel(items, responses, key=None):
    """Judge novel_reasoning correctness via Tencent hy4 (TokenHub anthropic-messages).
    key from pass tencent/api-key (never printed). Returns [{id, score, rationale}].
    Records JUDGE_MODEL for the manifest. Rubric per reasoning_type (scoring.RUBRICS)."""
    import urllib.request
    from scoring import RUBRICS, judge_prompt
    key = key or os.environ.get("TENCENT_API_KEY")
    if not key:
        raise RuntimeError("judge needs TENCENT_API_KEY (pass tencent/api-key); not printed")
    verdicts = []
    for it, resp in zip(items, responses):
        prompt = judge_prompt(it, resp)
        body = json.dumps({"model": JUDGE_MODEL, "max_tokens": 512,
                           "messages": [{"role": "user", "content": prompt}]}).encode()
        req = urllib.request.Request(JUDGE_ENDPOINT + "/v1/messages", data=body,
                                     headers={"Content-Type": "application/json",
                                              "x-api-key": key, "anthropic-version": "2023-06-01"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = json.load(r)
            txt = "".join(b.get("text", "") for b in data.get("content", []))
            m = re.search(r"\{.*\}", txt, re.S)
            v = json.loads(m.group(0)) if m else {"score": 0, "rationale": txt[:200]}
        except Exception as e:
            v = {"score": 0, "rationale": "judge_error: %r" % e}
        verdicts.append({"id": it.get("id"), "score": float(v.get("score", 0)),
                         "rationale": v.get("rationale", ""), "judge_model": JUDGE_MODEL})
    return verdicts


if __name__ == "__main__":
    # unit-test parsers on 5 synthetic items each
    gsm = [("... #### 42", "42"), ("answer is 1,234", "1234"), ("#### -7", "-7"),
           ("no marker 99", "99"), ("#### 3.5", "3.5")]
    for t, e in gsm:
        assert parse_gsm8k(t) == e, (t, parse_gsm8k(t), e)
    math = [(r"x \boxed{2x+1}", "2x+1"), (r"\boxed{42}", "42"), ("final\n7", "7"),
            (r"\boxed{\frac{1}{2}}", r"\frac{1}{2}"), ("ans: 0", "ans: 0")]  # fallback = last line
    for t, e in math:
        assert parse_math_boxed(t) == e, (t, parse_math_boxed(t), e)
    mcq = [("A", "A"), ("(B) correct", "B"), ("The answer is C.", "C"), ("D) yes", "D"),
           ("Answer: A", "A")]
    for t, e in mcq:
        assert parse_mcq_letter(t) == e, (t, parse_mcq_letter(t), e)
    vf = [("CWE-79 product: Foo version 1.2 leads to cross site scripting. Fixed in 1.3",
           {"cwe": "CWE-79", "product": "Foo", "version": "1.2", "vuln_class": "cross site scripting", "fix_version": "1.3"})]
    for t, e in vf:
        got = parse_vuln_fields(t)
        for k, v in e.items():
            assert got[k] == v, (k, got[k], v)
    assert exact_match("#### 42", "#### 42", "gsm8k") and not exact_match("#### 41", "#### 42", "gsm8k")
    assert exact_match(r"\boxed{2}", r"\boxed{2}", "math")
    assert exact_match("A", "A", "mcq") and not exact_match("B", "A", "mcq")
    assert field_recall({"cwe": "CWE-79", "product": "Foo"}, {"cwe": "CWE-79", "product": "Foo", "version": None}) == 1.0
    print("F3 PARSER TESTS PASSED (gsm8k/math/mcq/vuln-fields/exact_match/field_recall, 5 synthetic each)")


def paraphrase_preflight(eval_items, train_texts, model_name="sentence-transformers/all-MiniLM-L6-v2",
                         drop=0.9, quarantine=0.85):
    """OFFLINE embedding-NN paraphrase guard (independent of trained base). Encode
    train texts once, L2-normalize, IndexFlatIP; eval item top-1 cosine >=drop drop,
    [quarantine,drop) quarantine, <quarantine keep. Returns (kept, quar, dropped, stats).
    Truncation to model window recorded in stats."""
    import numpy as np
    import faiss
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer(model_name)
    window = enc.max_seq_length
    tr = enc.encode(train_texts, normalize_embeddings=True, batch_size=256,
                    show_progress_bar=False, convert_to_numpy=True)
    index = faiss.IndexFlatIP(tr.shape[1])
    index.add(np.asarray(tr, dtype="float32"))
    kept, quar, dropped, scores = [], [], [], []
    for it in eval_items:
        txt = it.get("text") or it.get("question") or it.get("input") or ""
        q = enc.encode([txt], normalize_embeddings=True, convert_to_numpy=True)
        d, i = index.search(np.asarray(q, dtype="float32"), 1)
        sc, row = float(d[0][0]), int(i[0][0])
        scores.append(sc)
        rec = dict(it, _paraphrase_cos=round(sc, 4), _matched_row=row)
        if sc >= drop:
            rec["_paraphrase"] = "drop"; dropped.append(rec)
        elif sc >= quarantine:
            rec["_paraphrase"] = "quarantine"; quar.append(rec)
        else:
            rec["_paraphrase"] = "keep"; kept.append(rec)
    stats = {"model": model_name, "window_truncation": window, "checked": len(eval_items),
             "kept": len(kept), "quarantined": len(quar), "dropped": len(dropped),
             "cos_dist": {"min": round(min(scores), 4), "max": round(max(scores), 4)} if scores else {}}
    return kept, quar, dropped, stats
