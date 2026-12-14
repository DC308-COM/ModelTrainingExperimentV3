"""Shared utilities for the Qwen3.8-27B weight-space-programming experiment.

Pure inference + direct weight editing. NO training, NO gradients, NO LoRA.
Benchmarks: GSM8K (easy, near-ceiling) and MATH-500 (harder, more headroom).
"""
import os, re, json
import torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

MODEL_PATH = os.environ.get("WSP_MODEL", "/root/models/Qwen3.8-27B")
RESULTS = "/workspace/wsp/results"


def get_layers(model):
    """Decoder layer ModuleList. Qwen3_5ForConditionalGeneration nests the
    language model under .model, so the path is model.model.language_model.layers
    (state-dict prefix 'model.language_model.layers')."""
    return model.model.language_model.layers


def load_model(path=MODEL_PATH, dtype=torch.bfloat16):
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        path, dtype=dtype, device_map="cuda")
    model.eval()
    return model, tok


# ---------------- GSM8K ----------------
def load_gsm8k():
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    return [{"question": ex["question"], "answer": ex["answer"]} for ex in ds]


def norm(s):
    s = s.strip().replace(",", "").replace("$", "").replace(" ", "")
    if s.endswith(".0"):
        s = s[:-2]
    return s


def gold_number(ans):
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", ans)
    return norm(m.group(1)) if m else None


def extract_answer(text):
    ms = re.findall(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    if ms:
        return norm(ms[-1])
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return norm(nums[-1]) if nums else None


def build_prompt(tok, question):
    msg = [{"role": "user", "content":
            "Solve this grade-school math problem. Reason step by step, then give "
            "the final numeric answer on the last line after ####.\n\nProblem: "
            + question}]
    return tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def run_eval(model, tok, problems, max_new_tokens=1024, batch_size=16, verbose=False):
    records, correct, done = [], 0, 0
    for i in range(0, len(problems), batch_size):
        batch = problems[i:i + batch_size]
        prompts = [build_prompt(tok, p["question"]) for p in batch]
        enc = tok(prompts, return_tensors="pt", padding=True,
                  truncation=True, max_length=1024).to(model.device)
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        gen = out[:, enc["input_ids"].shape[1]:]
        texts = tok.batch_decode(gen, skip_special_tokens=True)
        for p, text in zip(batch, texts):
            gold = gold_number(p["answer"])
            pred = extract_answer(text)
            ok = (pred is not None and gold is not None and pred == gold)
            correct += int(ok); done += 1
            records.append({"question": p["question"], "gold": gold, "pred": pred,
                            "correct": ok, "output": text})
        if verbose:
            print(f"  {done}/{len(problems)} acc={correct/done:.3f}", flush=True)
    return (correct / len(problems) if problems else 0.0), records


# ---------------- MATH-500 ----------------
def load_math500():
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    return [{"problem": ex["problem"], "answer": ex["answer"],
             "level": ex.get("level"), "subject": ex.get("subject")} for ex in ds]


def extract_boxed(text):
    idx = text.rfind("\\boxed")
    if idx == -1:
        m = re.findall(r"answer is\s*[:\s]*([^\n]+)", text, re.I)
        if m:
            return m[-1].strip()
        return text.strip().split("\n")[-1].strip()
    i = idx + len("\\boxed")
    while i < len(text) and text[i] == " ":
        i += 1
    if i >= len(text):
        return ""
    if text[i] == "{":
        depth, start = 0, i
        while i < len(text):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    return text[start + 1:i]
            i += 1
        return text[start + 1:]
    m = re.match(r"\s*(\S+)", text[i:])
    return m.group(1) if m else ""


def _norm_math(s):
    s = s.strip()
    for a, b in [("\\left", ""), ("\\right", ""), ("\\!", ""), ("\\,", ""),
                 ("\\;", ""), ("\\:", ""), ("\\quad", ""), ("\\qquad", ""),
                 ("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"),
                 ("\\mathrm", ""), ("\\text", ""), ("$", ""), (" ", ""),
                 ("\\%", ""), ("%", "")]:
        s = s.replace(a, b)
    if s.endswith(".0"):
        s = s[:-2]
    while s.startswith("{") and s.endswith("}"):
        s = s[1:-1]
    return s


def math_equal(a, b):
    if a is None or b is None:
        return False
    na, nb = _norm_math(a), _norm_math(b)
    if na == nb:
        return True
    try:
        import sympy
        def to_expr(s):
            s = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", s)
            s = s.replace("\\pi", "pi").replace("\\sqrt", "sqrt")
            s = s.replace("\\cdot", "*").replace("\\times", "*")
            s = s.replace("{", "(").replace("}", ")").replace("\\", "")
            return sympy.sympify(s)
        ea, eb = to_expr(na), to_expr(nb)
        if sympy.simplify(ea - eb) == 0:
            return True
        if abs(float(ea) - float(eb)) < 1e-6:
            return True
    except Exception:
        pass
    return False


def build_math_prompt(tok, problem):
    msg = [{"role": "user", "content":
            "Solve this math problem. Show your reasoning, then put the final "
            "answer in \\boxed{}.\n\nProblem: " + problem}]
    return tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def run_math_eval(model, tok, problems, max_new_tokens=1536, batch_size=16, verbose=False):
    records, correct, done = [], 0, 0
    for i in range(0, len(problems), batch_size):
        batch = problems[i:i + batch_size]
        prompts = [build_math_prompt(tok, p["problem"]) for p in batch]
        enc = tok(prompts, return_tensors="pt", padding=True,
                  truncation=True, max_length=1536).to(model.device)
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        gen = out[:, enc["input_ids"].shape[1]:]
        texts = tok.batch_decode(gen, skip_special_tokens=True)
        for p, text in zip(batch, texts):
            gold = p["answer"]
            pred = extract_boxed(text)
            ok = math_equal(pred, gold)
            correct += int(ok); done += 1
            records.append({"problem": p["problem"], "gold": gold, "pred": pred,
                            "correct": ok, "output": text,
                            "level": p.get("level"), "subject": p.get("subject")})
        if verbose:
            print(f"  {done}/{len(problems)} acc={correct/done:.3f}", flush=True)
    return (correct / len(problems) if problems else 0.0), records


# ---------------- SecQA (cybersecurity knowledge MCQ) ----------------
def load_secqa(version="v1"):
    from datasets import load_dataset
    ds = load_dataset("zefang-liu/secqa", f"secqa_{version}", split="test")
    return [{"question": ex["Question"], "A": ex["A"], "B": ex["B"],
             "C": ex["C"], "D": ex["D"], "answer": ex["Answer"],
             "explanation": ex.get("Explanation", "")} for ex in ds]


def secqa_gold_letter(p):
    a = str(p["answer"]).strip()
    if a and a[0].upper() in "ABCD":
        return a[0].upper()
    for L in "ABCD":
        if str(p[L]).strip().lower() == a.lower():
            return L
    return None


def extract_letter(text):
    m = re.search(r"answer\s*(?:is|:)?\s*\(?([ABCD])\)?", text, re.I)
    if m:
        return m.group(1).upper()
    m = re.search(r"\b([ABCD])\b", text.strip().upper())
    return m.group(1) if m else None


def build_secqa_prompt(tok, p):
    opts = "\n".join(f"{L}. {p[L]}" for L in "ABCD")
    msg = [{"role": "user", "content":
            "Answer this cybersecurity multiple-choice question. Respond with only "
            "the letter (A, B, C, or D) of the correct option.\n\nQuestion: "
            + p["question"] + "\n\n" + opts + "\n\nAnswer:"}]
    return tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


@torch.no_grad()
def run_secqa_eval(model, tok, problems, max_new_tokens=32, batch_size=32, verbose=False):
    records, correct, done = [], 0, 0
    for i in range(0, len(problems), batch_size):
        batch = problems[i:i + batch_size]
        prompts = [build_secqa_prompt(tok, p) for p in batch]
        enc = tok(prompts, return_tensors="pt", padding=True,
                  truncation=True, max_length=1024).to(model.device)
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        gen = out[:, enc["input_ids"].shape[1]:]
        texts = tok.batch_decode(gen, skip_special_tokens=True)
        for p, text in zip(batch, texts):
            gold = secqa_gold_letter(p)
            pred = extract_letter(text)
            ok = (pred is not None and gold is not None and pred == gold)
            correct += int(ok); done += 1
            records.append({"question": p["question"], "gold": gold, "pred": pred,
                            "correct": ok, "output": text})
        if verbose:
            print(f"  {done}/{len(problems)} acc={correct/done:.3f}", flush=True)
    return (correct / len(problems) if problems else 0.0), records


# ---------------- harder security suite (MMLU + SecQA v2) ----------------
# SecQA v1 is at ceiling (100%) for this model; MMLU security subjects are
# graduate-level and leave headroom to measure knowledge gain. Normalized to the
# SecQA {question,A,B,C,D,answer} schema so run_secqa_eval works unchanged.
def load_mmlu(subject):
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", subject, split="test")
    out = []
    for ex in ds:
        ch = ex["choices"]
        out.append({"question": ex["question"], "A": ch[0], "B": ch[1],
                    "C": ch[2], "D": ch[3], "answer": chr(65 + int(ex["answer"])),
                    "explanation": "", "source": "mmlu_" + subject})
    return out


def load_hard_security():
    import random
    probs = load_mmlu("computer_security") + load_mmlu("college_computer_science")
    random.Random(1234).shuffle(probs)
    return probs


# ---------------- unified prompt / score (used by capture) ----------------
def build_benchmark_prompt(tok, p, benchmark):
    if benchmark == "gsm8k":
        return build_prompt(tok, p["question"])
    if benchmark == "secqa":
        return build_secqa_prompt(tok, p)
    return build_math_prompt(tok, p["problem"])


def score_benchmark(p, text, benchmark):
    if benchmark == "gsm8k":
        gold = gold_number(p["answer"]); pred = extract_answer(text)
        ok = (pred is not None and gold is not None and pred == gold)
    elif benchmark == "secqa":
        gold = secqa_gold_letter(p); pred = extract_letter(text)
        ok = (pred is not None and gold is not None and pred == gold)
    else:
        gold = p["answer"]; pred = extract_boxed(text); ok = math_equal(pred, gold)
    return gold, pred, ok


# ---------------- dispatch ----------------
def load_benchmark(name):
    if name == "gsm8k":
        return load_gsm8k()
    if name == "secqa":
        return load_secqa("v1")
    if name == "hardsec":
        return load_hard_security()
    return load_math500()


def run_benchmark(model, tok, problems, benchmark, max_new_tokens, batch_size, verbose):
    if benchmark == "gsm8k":
        return run_eval(model, tok, problems, max_new_tokens, batch_size, verbose)
    if benchmark in ("secqa", "hardsec"):
        return run_secqa_eval(model, tok, problems, max_new_tokens, batch_size, verbose)
    return run_math_eval(model, tok, problems, max_new_tokens, batch_size, verbose)


def default_mnt(benchmark):
    if benchmark == "gsm8k":
        return 1024
    if benchmark in ("secqa", "hardsec"):
        return 32
    return 1536


def save_json(obj, name):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
    return path
