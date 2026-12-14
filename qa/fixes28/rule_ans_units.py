"""Data route: the answer attaches metres ("11.37 m", "14000.0 m") to a figure that the stored facts give in another
length unit. Every fact clause holding that figure (at the answer's rounding) must say so:
  (a) the clause declares the figure in feet ("... (US survey feet): mean 11.3665") and the figure is not itself
      followed by a metre unit there  -> the answer's metre unit is replaced by the fact's own foot unit words;
  (b) the clause gives it as a raw model value converted to metres ("RefElevation 14000.0 raw = 14 m")
      -> the answer's metre unit is replaced by the fact's word "raw".
Nothing else changes; the unit words are copied from the fact.
"""
import re

NU = re.compile(r"(?<![\w.,])(-?\d[\d,]*(?:\.\d+)?)(\s?)(m|metres|meters|metre|meter)(?![\w²³/])")
NUM = re.compile(r"(?<![\w.,])-?\d[\d,]*(?:\.\d+)?(?![\d])")
FEET = re.compile(r"US survey feet|survey feet|\bfeet\b|\bft\b")
M_AFTER = re.compile(r"\s?(?:m|metres|meters|metre|meter)(?![\w²³])")


def _f(x):
    return float(x.replace(",", ""))


def apply(ans, ev, question, context, rec, manifest):
    if rec.get("route") != "data":
        return ans, ev
    tr = rec.get("trace") or {}
    facts = [str(x) for x in (tr.get("facts") or []) + (tr.get("results") or [])]
    if not facts:
        return ans, ev
    segs = [s for fa in facts for s in re.split(r";\s|\|\|", fa)]
    out = ans
    for m in reversed(list(NU.finditer(ans))):
        s = m.group(1)
        v = _f(s)
        dp = len(s.split(".")[1]) if "." in s else 0
        if dp == 0 and abs(v) < 100:
            continue
        hits = []
        for seg in segs:
            for fm in NUM.finditer(seg):
                try:
                    w = _f(fm.group(0))
                except ValueError:
                    continue
                if abs(round(w, dp) - v) < 1e-9 and (dp > 0 or w == v):
                    hits.append((seg, fm))
        if not hits:
            continue
        kinds = set()
        unit = None
        for seg, fm in hits:
            after = seg[fm.end():]
            if M_AFTER.match(after):
                kinds.add("metre")
            elif re.match(r"\s?raw\s*=\s*-?[\d.,]+\s?m\b", after):
                kinds.add("raw")
            elif FEET.search(seg[:fm.start()]) and not re.search(r"\bm\b|metres|meters", seg[:fm.start()][-60:]):
                kinds.add("feet")
                unit = unit or FEET.search(seg[:fm.start()]).group(0)
            else:
                kinds.add("other")
        if len(kinds) != 1 or kinds & {"metre", "other"}:
            continue
        rep = unit if kinds == {"feet"} else "raw"
        out = out[:m.start(3)] + rep + out[m.end(3):]
        if not m.group(2):
            out = out[:m.start(3)] + " " + out[m.start(3):]
    return out, ev


# ---------------------------------------------------------------------------------------------------------------
# (c) a conversion into a unit that no fact, question, context or evidence line uses ("(or 452 acres)",
#     "covering approximately 563,405 acres"): the writer's own conversion, unsupported and here usually wrong.
#     The parenthetical / participial clause carrying it is removed; the figure it restates stays.
FOREIGN = r"acres?|square (?:feet|foot|miles?|yards?)|sq\.? ?ft|miles?|yards?|inches|gallons?|°F|Fahrenheit|pounds|lbs?"
CONV_PAREN = re.compile(r"\s*\(\s*(?:or|i\.e\.|about|approximately|approx\.|roughly|~|≈)?\s*(?:about\s+|approximately\s+|roughly\s+)?"
                        r"\d[\d,]*(?:\.\d+)?\s?(?:million\s|thousand\s)?(" + FOREIGN + r")\s*\)")
CONV_CLAUSE = re.compile(r",?\s+(?:covering|spanning|totalling|totaling)\s+(?:an area of\s+)?(?:about\s+|approximately\s+|roughly\s+)?"
                         r"\d[\d,]*(?:\.\d+)?\s?(?:million\s|thousand\s)?(" + FOREIGN + r")(?![\w²])")


def _foreign_ok(u, support):
    return re.search(r"(?<![a-zA-Z])" + re.escape(u.rstrip("s")) + r"s?(?![a-zA-Z])", support, re.I) is not None


_apply_len = apply


def apply(ans, ev, question, context, rec, manifest):  # noqa: F811
    ans, ev = _apply_len(ans, ev, question, context, rec, manifest)
    if rec.get("route") != "data":
        return ans, ev
    tr = rec.get("trace") or {}
    support = " ".join(str(x) for x in (tr.get("facts") or []) + (tr.get("results") or [])) + " " + question + " " + \
        context + " " + " ".join(ev)
    for rx in (CONV_PAREN, CONV_CLAUSE):
        for m in reversed(list(rx.finditer(ans))):
            if _foreign_ok(m.group(1), support):
                continue
            ans = ans[:m.start()] + ans[m.end():]
    return ans, ev
