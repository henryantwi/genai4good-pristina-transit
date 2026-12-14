"""Missing denominator of a tool count.

A tool fact says "A of B <label>" (e.g. "974 of 12,985 jointly valid cells", "blank in 134,303 of 336,295 rows").
The answer reports the count A but never gives the base B, which questions about "how many ... of those" or
"how many have no X" usually need. Insert the fact's own words "(of B <label>)" right after the answer's A
(and the noun that follows it). Text is copied verbatim from the tool fact.
"""
import re
from answer_guard import _present

OF = re.compile(r"(?<![\w.,])(?P<a>\d[\d,]*) of (?P<the>(?:the |all )?)(?P<b>\d[\d,]*)(?![\d.,]\d)(?P<lbl>(?: [A-Za-z_'-]+){0,4})")
STOP = re.compile(r"\b(?:IN|TOTAL|have|has|are|is|were|was|exceed\w*|with|in|from|for|that|which|where|and|or|the|lack|"
                  r"lacks|hold|holds|contain\w*|=|;)\b")
NOUN = re.compile(r"\s+(?:[A-Za-z][\w-]*\s+){0,3}?(?:rows?|records?|cells?|entries|features?|labels?|points?|links?|buildings?|"
                  r"trees?|casualt(?:y|ies)|collisions?|vehicles?|stops?|trips?|days?|dates?|configurations?|objects?|"
                  r"spaces?|values?|fields?|parcels?)\b")


def _v(s):
    return float(s.replace(",", ""))


def _label(lbl):
    words = lbl.split()
    out = []
    for w in words:
        if STOP.fullmatch(w) or w.isupper() and len(w) > 2:
            break
        out.append(w)
    return " ".join(out)


def apply(ans, ev, question, context, rec, manifest):
    tr = (rec or {}).get("trace") or {}
    facts = tr.get("facts") or []
    if not ans or not facts:
        return ans, ev
    done = set()
    for f in facts:
        f = re.sub(r"\s+", " ", str(f))
        for m in OF.finditer(f):
            a, b = m.group("a"), m.group("b")
            if not re.fullmatch(r"\d{1,3}(?:,\d{3})*", a) or not re.fullmatch(r"\d{1,3}(?:,\d{3})*", b):
                continue
            A, B = _v(a), _v(b)
            if A < 10 or B <= A or B < 20 or (a, b) in done:
                continue
            if re.fullmatch(r"(?:19|20)\d\d", a.replace(",", "")) or re.fullmatch(r"(?:19|20)\d\d", b.replace(",", "")):
                continue
            if _present(B, 0, ans):
                continue
            # the answer must state A exactly once, as a count
            occ = [x for x in re.finditer(rf"(?<![\w.,]){re.escape(a)}(?![\w.,%]|,\d|\.\d)", ans)]
            if not occ:
                continue
            o = occ[0]
            before = ans[:o.start()]
            if before.count("(") > before.count(")"):
                continue
            if re.search(r"(?:%|percent|row|line|page|cell [A-Z]|code)\s*$", ans[max(0, o.start() - 12):o.start()], re.I):
                continue
            lbl = _label(m.group("lbl"))
            pct = ""
            pm = re.match(r"\s*(?:\(|=)\s*(\d+(?:\.\d+)?)%", f[m.end("b") + len(m.group("lbl")):] if not lbl or
                          m.group("lbl").strip() == lbl else "")
            if pm and abs(100 * A / B - float(pm.group(1))) < 0.01 and not _present(float(pm.group(1)), len((pm.group(1) + ".").split(".")[1]), ans):
                pct = f"; {pm.group(1)}%"
            ins = f" (of {m.group('the')}{b}{(' ' + lbl) if lbl else ''}{pct})"
            pos = o.end()
            nm = NOUN.match(ans, pos)
            if nm:
                pos = nm.end()
            ans = ans[:pos] + ins + ans[pos:]
            done.add((a, b))
            return ans, ev
    return ans, ev
