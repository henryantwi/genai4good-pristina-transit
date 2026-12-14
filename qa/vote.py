"""Self-consistency voting for the 2B writer (QA_VOTE, default off; QA_VOTE=3 samples three answers).

The greedy (temperature 0) answer is candidate 0; extra candidates are sampled at temperature VOTE_TEMP (0.5) with seeds
SEED+1, SEED+2, ... The pipeline keeps the medoid: the candidate that agrees most with the others on its yes/no
polarity and on the figures it states (figures already in the question are ignored). Ties go to the candidate whose
figures are best supported by the facts/excerpts, then to the greedy answer. Nothing outside the pipeline chooses.
Voting is skipped when the extra calls could break the per-question limits (15 calls, 12,000 generated tokens).
"""
from __future__ import annotations

import os
import re

try:  # optional per-run settings shipped with the code (the Kaggle notebook passes no QA_VOTE); env overrides
    import json as _json
    from pathlib import Path as _Path
    _CFG = _json.loads((_Path(__file__).with_name("run_config.json")).read_text(encoding="utf-8"))
except (OSError, ValueError):
    _CFG = {}
VOTE = int(os.getenv("QA_VOTE") or _CFG.get("QA_VOTE", 0) or 0)
VOTE_TEMP = float(os.getenv("QA_VOTE_TEMP") or _CFG.get("QA_VOTE_TEMP", 0.5))
# sampled re-runs (default off): the answer writer runs at QA_TEMP with seed QA_SEED instead of greedy temperature 0
SAMPLE_TEMP = float(os.getenv("QA_TEMP") or _CFG.get("QA_TEMP", 0) or 0)
SAMPLE_SEED = int(os.getenv("QA_SEED") or _CFG.get("QA_SEED", 42) or 42)
MAX_CALLS, MAX_TOKENS = 15, 12000
RESERVE_CALLS, RESERVE_TOKENS = 1, 400  # keep room for the later yes/no call

_NUM = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")
_NEG = re.compile(r"\b(?:not|no|cannot|can't|isn't|aren't|doesn't|don't|didn't|wasn't|weren't|won't|never|none)\b", re.I)


def _figs(text: str) -> set:
    out = set()
    for m in _NUM.findall(text or ""):
        v = m.replace(",", "").rstrip(".")
        try:
            f = float(v)
        except ValueError:
            continue
        out.add(f"{f:.6g}")
    return out


def polarity(answer: str) -> str:
    """'yes' / 'no' from an explicit lead, else 'neg' when the first sentence negates, else ''."""
    a = (answer or "").strip()
    m = re.match(r"(yes|no)\b", a, re.I)
    if m:
        return m.group(1).lower()
    first = re.split(r"(?<=[.!?])\s+", a)[0] if a else ""
    return "neg" if _NEG.search(first) else ""


def _same_pol(p: str, q: str) -> bool:
    norm = {"neg": "no"}
    return bool(p) and bool(q) and norm.get(p, p) == norm.get(q, q)


def pick(answers: list[str], question: str, support: str) -> tuple[int, dict]:
    """Index of the medoid answer and the scores used."""
    qf = _figs(question)
    figs = [_figs(a) - qf for a in answers]
    pols = [polarity(a) for a in answers]
    sup = _figs(support)
    yes_no_q = bool(re.match(r"\s*(?:is|are|was|were|do|does|did|can|could|should|would|will|has|have|had)\b",
                             re.split(r"(?<=[.?!])\s+", question.strip())[0] if question else "", re.I))
    scores = []
    for i in range(len(answers)):
        agree = 0.0
        for j in range(len(answers)):
            if i == j:
                continue
            u = figs[i] | figs[j]
            agree += (len(figs[i] & figs[j]) / len(u)) if u else 1.0
            if yes_no_q:
                agree += 1.0 if _same_pol(pols[i], pols[j]) or (not pols[i] and not pols[j]) else 0.0
        support_share = (len(figs[i] & sup) / len(figs[i])) if figs[i] else 1.0
        empty = 0 if (answers[i] or "").strip() else -10
        scores.append((agree + empty, support_share, 1 if i == 0 else 0))
    # a sample may replace the greedy answer only when its figures are at least as well supported by the sources
    ok = [i for i in range(len(answers)) if i == 0 or scores[i][1] >= scores[0][1] - 1e-9]
    best = max(ok, key=lambda i: scores[i])
    return best, {"scores": [tuple(round(x, 3) for x in s) for s in scores], "pick": best, "polarities": pols}


def room(calls: int, gen: int, per_call_calls: int, per_call_tokens: int, n_extra: int) -> int:
    """How many extra samples fit within the limits (keeping a reserve for later steps)."""
    k = 0
    while k < n_extra and (calls + (k + 1) * per_call_calls + RESERVE_CALLS <= MAX_CALLS
                           and gen + (k + 1) * max(per_call_tokens, 200) + RESERVE_TOKENS <= MAX_TOKENS):
        k += 1
    return k


def ask_vote(ask_fn, question, context, excerpts, manifest, calls, gen, seed, trace):
    """ask() with voting: returns (data, calls_used, tokens_used) where the counts cover every sample."""
    data, c, g = ask_fn(question, context, excerpts, manifest)
    if VOTE <= 1:
        return data, c, g
    k = room(calls + c, gen + g, max(c, 1), g, VOTE - 1)
    cands = [data]
    for s in range(1, k + 1):
        d2, c2, g2 = ask_fn(question, context, excerpts, manifest, temperature=VOTE_TEMP, seed=seed + s)
        c += c2
        g += g2
        cands.append(d2)
    if len(cands) > 1:
        support = question + "\n" + context + "\n" + "\n".join(x.get("text", "") for x in excerpts)
        i, info = pick([str(d.get("answer", "")) for d in cands], question, support)
        data = cands[i]
        trace["vote"] = {**info, "n": len(cands), "answers": [str(d.get("answer", ""))[:300] for d in cands]}
    return data, c, g
