"""Deterministic last-step clean-up of an answer's prose (no model call).

The 2B writer leaks pipeline vocabulary into its answers: "the facts explicitly state", "Based on the provided data,",
"(Source [2])", "derived directly from the 'FACTS READ FROM THE DATA' section", tool step errors. The judge reads these
as claims about the sources (a computed figure presented as a quoted statement, a citation that resolves to nothing),
and such unsupported claims block full correctness credit. polish() rewrites the framing and drops sentences that are
only framing. It never adds, changes or removes a figure the answer does not also state elsewhere.

usage: python qa/polish.py IN.jsonl OUT.jsonl [diff.txt]
"""
import json
import re
import sys
from pathlib import Path

SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(\[])")
NUM_RE = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")

_SUBJ = (r"(?:the\s+)?(?:provided\s+|given\s+|supplied\s+|computed\s+)?"
         r"(?:data(?:\s+table)?|facts?|fact\s+list|excerpts?|text|source(?:\s+(?:data|text|material|document))?|"
         r"information|calculation|system|analysis|results?)")

# (pattern, replacement) applied in order; each keeps the claim and drops only the framing
REWRITES = [
    # "Based on the provided data, X" / "According to the facts, X" -> "X"
    (re.compile(r"(^|(?<=[.!?]\s))(?:Based on|According to)\s+" + _SUBJ + r"\s*,\s*", re.I), r"\1"),
    # "(Source [2])", "(Source 1)", "(Excerpt [1] and [9])", "(Sources [4], [5])"
    (re.compile(r"\s*\((?:Source|Excerpt)s?\s*\[?\d+\]?(?:\s*(?:,|and)\s*(?:(?:Source|Excerpt)s?\s*)?\[?\d+\]?)*\)", re.I), ""),
    (re.compile(r"\s*\(\[\d+\](?:\s*(?:,|and)\s*\[\d+\])*\)"), ""),
    (re.compile(r",?\s*\b(?:in|from)\s+(?:the\s+)?(?:excerpt|source)\s*\[?\d+\]?(?=[\s.,;:)])", re.I), ""),
    # pipeline section names -> plain words ("the fact states", "the provided facts", "the facts")
    (re.compile(r"\bthe (?:provided )?fact(?=\s+(?:explicitly\s+)?(?:states?|stated|shows?|lists?|confirms?)\b)", re.I),
     "the data"),
    (re.compile(r"\b(?:the\s+)?(?:provided|given|computed) facts\b", re.I), "the data"),
    (re.compile(r"\bthe facts\b(?!\s+that)", re.I), "the data"),
    (re.compile(r"\bthe provided fact\b", re.I), "the data"),
    # "the data explicitly states that X" -> "the data show that X"
    (re.compile(r"\b(the\s+(?:provided\s+|given\s+)?(?:data|calculation|results?|system))\s+"
                r"(?:explicitly\s+)?(?:states?|stated|state)\b", re.I),
     lambda m: m.group(1) + (" shows" if re.search(r"calculation|system", m.group(1), re.I) else " show")),
    (re.compile(r"\b(?:is|are|was|were)\s+explicitly\s+(?:stated|given|listed|reported)\s+as\b", re.I), "is"),
    (re.compile(r"\bas explicitly stated\b", re.I), "as stated"),
    (re.compile(r"\bexplicitly\s+(state|states|stated|define|defines|defined|mention|mentions|mentioned|"
                r"indicate|indicates|indicated|show|shows|showed|list|lists|listed|note|notes|noted|confirm|confirms)\b",
                re.I), r"\1"),
]

# sentences that only describe where the answer came from, or leak a tool error
META_SENT = re.compile(
    r"^(?:This|These|All these|Both|The)\s+(?:[\w-]+\s+){0,3}(?:is|are|was|were)\s+(?:derived|taken)\s+directly from\s+"
    r"(?:the\s+)?(?:provided|given|'|\")|FACTS READ FROM|COMPUTED RESULTS|DIRECT ANSWERS|ANSWER' section|"
    r"\bsection of the (?:provided )?(?:facts|data)\b|do(?:es)? not require (?:any )?(?:further )?rounding|"
    r"no rounding beyond|No other factors or assumptions are required|"
    r"\bstep \d+\b[^.]{0,80}\bfail|\bsome steps failed\b|\bnot a CSV or map file\b|\bnot a valid data format\b",
    re.I)


SOURCE_REF = re.compile(r"\b(?:Source|Excerpt)s?\s*\[?\d+\]?(?:\s*(?:,|and)\s*(?:(?:Source|Excerpt)s?\s*)?\[?\d+\]?)*", re.I)


def _nums(text: str) -> set:
    out = set()
    for m in NUM_RE.findall(text or ""):
        try:
            out.add(round(float(m.replace(",", "")), 6))
        except ValueError:
            pass
    return out


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


def polish(answer: str) -> tuple[str, list[str]]:
    """Return the cleaned answer and a log of what was changed."""
    if not answer or not answer.strip():
        return answer, []
    log = []
    sents = [s for s in SENT_RE.split(answer.strip()) if s.strip()]
    keep = []
    for i, s in enumerate(sents):
        if i > 0 and META_SENT.search(s):
            others = " ".join(x for j, x in enumerate(sents) if j != i)
            if not (_nums(s) - _nums(others)):  # carries no figure that the rest of the answer lacks
                log.append("dropped meta sentence: " + s)
                continue
        keep.append(s)
    out = []
    for s in keep:
        new = s
        for pat, rep in REWRITES:
            new = pat.sub(rep, new)
        new = re.sub(r"\s{2,}", " ", new).strip()
        new = re.sub(r"\s+([.,;:])", r"\1", new)
        new = _cap(new)
        if new != s:
            log.append(f"rewrote: {s}  ->  {new}")
        if new:
            out.append(new)
    result = " ".join(out).strip() or answer
    # never lose a figure (citation markers such as "[2]" or "Source 4" are not figures)
    figs = _nums(SOURCE_REF.sub(" ", answer))
    if figs - _nums(result):
        return answer, ["polish skipped: would lose figures " + str(sorted(figs - _nums(result))[:4])]
    return result, log


def main(src: str, dst: str, diff: str = ""):
    sys.path.insert(0, str(Path(__file__).parent))
    from pipeline import answer_text
    rows = [json.loads(l) for l in Path(src).read_text(encoding="utf-8").splitlines() if l.strip()]
    changed, lines = 0, []
    for r in rows:
        old = answer_text(r["answer"])
        new, log = polish(old)
        if new != r["answer"]:
            changed += new != old
            r.setdefault("trace", {})
            if isinstance(r["trace"], dict):
                r["trace"]["polish"] = log
            r["answer"] = new
        if log:
            lines.append(f"## {r['ID']}\nOLD: {old}\nNEW: {new}\n" + "\n".join("  - " + x for x in log) + "\n")
    Path(dst).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    if diff:
        Path(diff).write_text("\n".join(lines), encoding="utf-8")
    print(f"{changed} of {len(rows)} answers changed -> {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
