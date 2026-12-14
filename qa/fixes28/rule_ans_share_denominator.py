"""Answer lists several counts with their shares, "214 records (17.06%), and 165 records (13.38%)", the writer having
computed the shares itself. When the other listed shares (or the stored facts) pin down the common denominator D - a
whole number from the stored facts / answer such that a sibling pair N_i (P_i%) is exactly N_i/D at P_i's decimals -
and one listed share is not N/D for any such D and occurs in no fact, question or context, that share is recomputed
as N/D at its own decimals. Only counts (whole numbers) with a share in parentheses are touched; nothing else changes.
"""
import re

_N = r"\d[\d,]*(?:\.\d+)?"
PAIR = re.compile(rf"(?<![\w.,])(\d[\d,]*)(?![\d.,]\d)\s+(?:[A-Za-z][\w'-]*\s+){{0,3}}\(\s*(\d+\.\d+)\s?%\s*\)")
ANCHOR = re.compile(rf"(?<![\w.,])(\d[\d,]*)(?![\d.,]\d)\s+(?:[A-Za-z][\w'-]*\s+){{0,3}}(?:=\s*|\(\s*)?(\d+\.\d+)\s?%")


def _f(x):
    return float(x.replace(",", ""))


def _ok(n, d, p, dp):
    return d > 0 and abs(round(100.0 * n / d, dp) - p) < 1e-9


def apply(ans, ev, question, context, rec, manifest):
    pairs = [(m, _f(m.group(1)), m.group(2)) for m in PAIR.finditer(ans)]
    pairs = [(m, n, p) for m, n, p in pairs if 0 < _f(p) < 100 and not re.fullmatch(r"(?:19|20)\d\d", m.group(1))]
    if len(pairs) < 1:
        return ans, ev
    tr = rec.get("trace") or {}
    facts = " ".join(str(x) for x in (tr.get("facts") or []) + (tr.get("results") or []))
    support = facts + " " + question + " " + context
    # candidate denominators: whole numbers stated in the facts or the answer
    dens = {_f(x) for x in re.findall(r"(?<![\w.,])\d[\d,]*(?![\d.,]\d)", facts + " " + ans)}
    dens = {d for d in dens if d >= 10}
    # anchor pairs: shares stated in the answer that are N/D exactly (paren pairs and 'N ... = P%' forms)
    anchors = []
    for m in ANCHOR.finditer(ans):
        n, p = _f(m.group(1)), m.group(2)
        dp = len(p.split(".")[1])
        good = {d for d in dens if d >= n and _ok(n, d, _f(p), dp)}
        if good:
            anchors.append(good)
    # also the facts' own 'N = P% of D' style anchors are implicit: D must be in dens
    if not anchors:
        return ans, ev
    out = ans
    for m, n, p in reversed(pairs):
        dp = len(p.split(".")[1])
        pv = _f(p)
        if any(d >= n and _ok(n, d, pv, dp) for d in dens):
            continue  # consistent with some stated whole number
        if re.search(r"(?<![\d.])" + re.escape(p) + r"(?![\d])", support):
            continue  # the share is printed in a fact / the question
        # common denominator shared by all anchors
        common = set.intersection(*anchors) if anchors else set()
        common = {d for d in common if d >= n}
        if len(common) != 1:
            continue
        d = common.pop()
        new = f"{100.0 * n / d:.{dp}f}"
        if abs(_f(new) - pv) > 5:  # a different quantity, not a slip
            continue
        s, e = m.span(2)
        out = out[:s] + new + out[e:]
    return out, ev
