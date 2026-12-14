"""Explicit yes/no for yes/no questions.

Reference answers to yes/no questions open with "Yes." or "No."; the official grading caps an element when the answer
never says which. When the first question asked is a yes/no question (it starts with an auxiliary such as "Can",
"Is", "Should", and is not an either/or question) and the answer does not already open with yes or no, one short call
to the same small model reads the question and the start of the answer and says whether the answer means yes, no or
neither; "Yes." or "No." is then put in front. Nothing else in the answer changes. Counts as 1 call.

CLI (apply to stored answers): python qa/yesno.py IN.jsonl OUT.jsonl
"""
from __future__ import annotations

import json
import os
import re
import sys

from polish import AUX_NEG, SENT_RE

YESNO = os.getenv("QA_YESNO", "on") != "off"
MAX_CALLS, MAX_GEN = 15, 12000

SYSTEM = """You decide whether an ANSWER says yes or no to a QUESTION.
- "no": the answer says the thing asked about is not true, not possible, not allowed, not supported by the data,
  not recommended, or that the user should not do it.
- "yes": the answer confirms it, or says the user can or should do it.
- "unclear": the answer does neither, or says it depends.
Judge only what the ANSWER states. Return JSON only: {"verdict": "yes" | "no" | "unclear"}"""


def yes_no_question(question: str) -> str:
    """The first question sentence when it is a yes/no question, else ''."""
    qs = [q for q in re.split(r"(?<=[.?!])\s+", (question or "").strip()) if q.endswith("?")][:1]
    if not qs:
        return ""
    m = re.match(r"(?:so\s+|and\s+|but\s+)?(\w+)\b", qs[0], re.I)
    aux = m.group(1).lower() if m else ""
    if aux not in AUX_NEG or re.search(r"\bor\b", qs[0], re.I) or \
            re.match(r"(?:so\s+|and\s+|but\s+)?(?:can|could|would|will)\s+you\b", qs[0], re.I):  # a request, not yes/no
        return ""
    return qs[0]


def needs_call(answer: str, question: str) -> str:
    q = yes_no_question(question)
    if not q or not answer or re.match(r"\s*(?:yes|no)\b", answer, re.I):
        return ""
    from polish import tighten
    if tighten(answer, question)[0].startswith("No. "):  # the deterministic rule already decides it at submit time
        return ""
    return q


def explicit(answer: str, question: str, calls: int = 0, gen: int = 0):
    """(answer, extra_calls, extra_gen, verdict)."""
    q = needs_call(answer, question)
    if not q or calls + 1 > MAX_CALLS or gen + 40 > MAX_GEN:
        return answer, 0, 0, ""
    from pipeline import MODEL, SEED, api
    head = " ".join(SENT_RE.split(answer.strip())[:2])[:700]
    schema = {"type": "object", "properties": {"verdict": {"type": "string", "enum": ["yes", "no", "unclear"]}},
              "required": ["verdict"]}
    try:
        r = api("/api/chat", {"model": MODEL, "stream": False, "think": False, "format": schema,
                              "messages": [{"role": "system", "content": SYSTEM},
                                           {"role": "user", "content": f"QUESTION: {q}\n\nANSWER: {head}"}],
                              "options": {"temperature": 0, "seed": SEED, "num_ctx": 2048, "num_predict": 20}})
    except Exception:
        return answer, 0, 0, ""
    g = int(r.get("eval_count", 0))
    try:
        v = json.loads(r["message"]["content"]).get("verdict", "")
    except (json.JSONDecodeError, AttributeError, KeyError):
        v = ""
    if v == "no":
        return "No. " + answer.strip(), 1, g, v
    if v == "yes":
        return "Yes. " + answer.strip(), 1, g, v
    return answer, 1, g, v or "unclear"


def apply(rec: dict, question: str) -> dict:
    if not YESNO:
        return rec
    from pipeline import answer_text
    ans, c, g, v = explicit(answer_text(rec.get("answer", "")), question, rec.get("calls", 0), rec.get("gen_tokens", 0))
    if c:
        rec = {**rec, "answer": ans, "calls": rec.get("calls", 0) + c, "gen_tokens": rec.get("gen_tokens", 0) + g}
        if isinstance(rec.get("trace"), dict):
            rec["trace"] = {**rec["trace"], "yesno": v}
    return rec


def main(src: str, dst: str):
    import pandas as pd
    from readers import ROOT
    q = pd.read_csv(ROOT / "Test.csv", keep_default_na=False).set_index("ID")["Question"].to_dict()
    rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
    n = changed = 0
    with open(dst, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            question = q.get(r["ID"], "")
            from pipeline import answer_text
            if needs_call(answer_text(r.get("answer", "")), question):
                n += 1
                new = apply(r, question)
                changed += new["answer"] != r["answer"]
                print(f"[{n}] {r['ID'][:8]} {new.get('trace', {}).get('yesno', '?'):8s} {str(new['answer'])[:110]}", flush=True)
                r = new
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"DONE: {n} yes/no calls, {changed} answers prefixed")


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(__file__))
    main(sys.argv[1], sys.argv[2])
