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


EXPLAIN = re.compile(
    r"^(?:This|These|That|It|Which)\s+(?:means|implies|indicates|suggests|shows|represents|reflects|confirms|"
    r"figure|value|result|calculation|number|count|is (?:because|due|calculated|derived|consistent|based))\b|"
    r"^(?:Therefore|Thus|Hence|In summary|Overall|In conclusion|To summari[sz]e|Consequently|In other words)\b|"
    r"\b(?:is|was|were|are) (?:calculated|computed|obtained|found) (?:as|by)\b|\brounds? (?:to|up|down)\b|"
    r"\bwhich equals\b|^(?:The|This) (?:data|calculation|result)s? (?:shows?|confirms?|indicates?)\b", re.I)
CAVEAT = re.compile(r"\b(?:not|no|cannot|can't|never|none|only|exclud\w*|includ\w*|however|but|although|unless|"
                    r"instead|rather|caveat|note|whereas|while|except|beyond|outside|unknown|missing|null)\b", re.I)
AUX_NEG = {"can": r"\b(?:cannot|can ?not|can't)\b", "could": r"\b(?:could not|couldn't|cannot)\b",
           "should": r"\b(?:should not|shouldn't)\b", "is": r"\b(?:is not|isn't)\b", "are": r"\b(?:are not|aren't)\b",
           "does": r"\b(?:does not|doesn't)\b", "do": r"\b(?:do not|don't)\b", "was": r"\b(?:was not|wasn't)\b",
           "were": r"\b(?:were not|weren't)\b", "will": r"\b(?:will not|won't)\b", "would": r"\b(?:would not|wouldn't)\b",
           "has": r"\b(?:has not|hasn't)\b", "have": r"\b(?:have not|haven't)\b", "did": r"\b(?:did not|didn't)\b",
           "may": r"\b(?:may not|cannot)\b", "must": r"\b(?:must not|need not)\b"}


def tighten(answer: str, question: str = "", drop: bool = False) -> tuple[str, list[str]]:
    """Make an answer as tight as the 1-3 sentence references: keep the first sentence and every later sentence that
    adds a figure or a caveat; drop restatements of figures already given and explanation sentences ("This means ...",
    "is calculated as ...") that add no figure. A sentence is only ever dropped when all its figures were already
    stated, so no figure is lost. A yes/no question whose auxiliary verb the answer negates ("Can we ...?" ->
    "cannot") gets an explicit "No." in front."""
    if not answer or not answer.strip():
        return answer, []
    log = []
    sents = [s for s in SENT_RE.split(answer.strip()) if s.strip()]
    # Sentence dropping is OFF by default: blind-judged on 129 audited answers (2026-12-13) it removed required
    # qualitative answers (explain drops 9 better / 19 worse, restatement drops 3 / 9), while the explicit "No."
    # prefix scored 17 better / 1 worse.
    keep = [sents[0]] + ([] if drop else sents[1:])
    for s in (sents[1:] if drop else []):
        new_nums = _nums(SOURCE_REF.sub(" ", s)) - _nums(" ".join(keep))
        if new_nums:
            keep.append(s)
            continue
        if EXPLAIN.search(s) or (_nums(s) and not CAVEAT.search(s)):
            log.append("dropped: " + s)
            continue
        keep.append(s)
    out = " ".join(keep).strip()
    first_q = re.split(r"(?<=[.?!])\s+", question.strip())
    for qs in [q for q in first_q if q.endswith("?")][:1]:  # only when the first question asked is the yes/no one
        m = re.match(r"(?:so\s+|and\s+|but\s+)?(\w+)\b", qs, re.I)
        aux = m.group(1).lower() if m else ""
        if aux in AUX_NEG and not re.search(r"\bor\b", qs, re.I) and \
                not re.match(r"(?:so\s+|and\s+|but\s+)?(?:can|could|would|will)\s+you\b", qs, re.I):  # not either/or, not requests
            first = SENT_RE.split(out)[0]
            if not re.match(r"(?:yes|no)\b", out, re.I) and re.search(AUX_NEG[aux], first, re.I) \
                    and not re.search(r"\b(?:but|however|although|while)\b", first, re.I):
                out = "No. " + out
                log.append("prefixed No.")
            break
    return out, log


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
