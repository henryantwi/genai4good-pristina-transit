"""Deterministic guards applied to the written answer, using the facts the tools computed (no model call).

* lead_figures: the 2B writer often drops figures the question asked for ("compare the two interval lengths") although
  the lead ANSWER fact gives them. Re-add the fact segments whose figures are missing.
* foreign_units: the writer attaches units nobody stated ("8.9981 kWh" for a windspeed, kWh on dimensionless Y1/Y2,
  "$ ... credits"). Remove an energy/area/currency unit that occurs in none of the facts, excerpts, question or context.
"""
from __future__ import annotations

import re

NUM = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")
ASKS_FIGURES = re.compile(r"how (?:many|much|long|far)|\bwhat (?:is|was|are|were) the\b|\bgive\b|\bcompare\b|\breport\b|"
                          r"\bstate\b|\bdifference\b|\bpercent|\bshare\b|\btotal\b|\bcount\b|\bnumber of\b|\bvalues?\b|"
                          r"\bwhich\b|\bdenominator\b|\bboth\b|\beach\b", re.I)
SKIP_BEFORE = re.compile(r"(?:\bline|\blines|\bid|\bpage|\bepsg|\brow|\bcolumn|\bsheet|\bversion|\bv|\bobjectid|\bgisid|"
                         r"\bsrc_|\bfeature|#)\s*[:=]?\s*$", re.I)


def _vals(text: str):
    out = []
    for m in NUM.finditer(text):
        raw = m.group(0)
        if SKIP_BEFORE.search(text[max(0, m.start() - 12):m.start()]):
            continue
        if re.fullmatch(r"(?:19|20)\d{2}", raw):  # years
            continue
        if re.match(r"[\w-]", text[m.end():m.end() + 1] or " ") and not re.match(r"[a-zA-Z²%]", text[m.end():m.end() + 1]):
            continue  # part of an identifier such as 9b557e74-...
        s = raw.replace(",", "") if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", raw) else raw.split(",")[0]
        try:
            v = abs(float(s))
        except ValueError:
            continue
        d = len(s.split(".")[1]) if "." in s else 0
        if d == 0 and v <= 2:
            continue
        out.append((v, d))
    return out


def _present(v: float, d: int, text: str) -> bool:
    for w, _ in _vals(text) + [(abs(float(x.replace(",", ""))), 0) for x in re.findall(r"(?<![\w.])\d{1,2}(?![\w.,])", text)]:
        for dd in {d, min(d, 2), min(d, 1), 0}:
            if abs(round(v, dd) - round(w, dd)) < 1e-9 and (dd == d or round(w, dd) == w):
                return True
    return False


def _clean(seg: str) -> str:
    seg = re.sub(r"^\s*(?:ANSWER|YES|NO)\b\s*[:\-–]?\s*", "", seg.strip())
    seg = re.sub(r"\([^()]*\b(?:line|lines)\s+\d+[^()]*\)", "", seg)
    seg = re.sub(r"\s+:", ":", re.sub(r"\b[A-Z]{4,}\b", lambda m: m.group(0).lower(), seg))
    return re.sub(r"\s{2,}", " ", seg).strip(" ;,.")


def lead_figures(ans: str, question: str, facts: list) -> tuple[str, list[str]]:
    if not ans or not ASKS_FIGURES.search(question):
        return ans, []
    leads = [f["text"] for f in facts if re.match(r"\s*(?:ANSWER|YES\b|NO\b)", f.get("text", ""))][:2]
    if not leads:
        return ans, []
    add = []
    for lead in leads[:1]:
        segs = [s for s in re.split(r";\s+|(?<=[.])\s+(?=[A-Z])", lead) if s.strip()]
        for seg in segs:
            miss = [(v, d) for v, d in _vals(seg) if not _present(v, d, ans)]
            if miss and len(_vals(seg)) <= 8:
                c = _clean(seg)
                if 15 <= len(c) <= 260 and c not in add:
                    add.append(c)
            if len(add) >= 2:
                break
    if not add:
        return ans, []
    tail = " Figures from the data: " + "; ".join(add) + "."
    return ans.rstrip() + tail, ["added missing lead figures: " + "; ".join(add)]


UNIT_RE = re.compile(r"(?<=\d)(\s*)(kWh|MWh|GWh|TWh|kW|MW|GW|kVA|m²|m2|km²|km2)(?![\w²/])|([$€£])(?=\s?\d)")


def foreign_units(ans: str, support: str) -> tuple[str, list[str]]:
    """Remove units that no fact, excerpt, question or context uses."""
    low = support.lower()
    log = []

    def keep(u: str) -> bool:
        forms = {u.lower(), u.lower().replace("²", "2"), u.lower().replace("2", "²")}
        if u in "$€£":
            return u in support or {"$": "usd", "€": "eur", "£": "gbp"}[u] in low
        return any(re.search(r"(?<![a-z])" + re.escape(f) + r"(?![a-z])", low) for f in forms)

    def sub(m):
        u = m.group(2) or m.group(3)
        if keep(u):
            return m.group(0)
        log.append(f"removed unit '{u}' not used by any source")
        return ""
    new = UNIT_RE.sub(sub, ans)
    return re.sub(r"\s{2,}", " ", new), log


_AN = r"\d[\d,]*(?:\.\d+)?"
_ARITH = re.compile(rf"(?<![\w.,])(?<![-+*/\u2212\u2013\u00d7] )(?<![-+*/\u2212\u2013\u00d7])({_AN})\s*([-+\u2212\u2013])\s*({_AN})\s*=\s*({_AN})(?![\w.%])")


def fix_arith(ans: str) -> tuple[str, list[str]]:
    """A written 'a - b = c' / 'a + b = c' whose result is wrong (the 2B writer's subtraction slips) gets the
    correct result, also where that wrong result is repeated elsewhere in the answer. Only + and -: products
    and ratios are often rounded or rescaled to percent on purpose."""
    notes = []
    for m in list(_ARITH.finditer(ans)):
        a, o, b, z = m.groups()
        x, y, zz = (float(s.replace(",", "")) for s in (a, b, z))
        v = x + y if o == "+" else x - y
        dec = len(z.split(".")[1]) if "." in z else 0
        if abs(round(v, dec) - zz) < 10 ** -dec / 2 or v < 0:
            continue
        new = f"{v:,.{dec}f}" if "," in z or "," in a else f"{v:.{dec}f}"
        ans = re.sub(rf"(?<![\w.,]){re.escape(z)}(?![\w.,]|,\d)", new, ans)
        notes.append(f"{m.group(0)} -> {new}")
    return ans, notes
