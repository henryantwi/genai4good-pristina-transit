"""A figure restated in another unit in parentheses ("360 seconds (3 minutes)", "1,200 m (1.2 km)") must be the same
quantity. When the parenthetical conversion is wrong for an exact, fixed conversion factor (time s/min/h, metres/km,
feet/metres), the parenthetical number is recomputed from the main figure (kept at the parenthetical's own decimals,
or the fewest decimals that are exact up to two). The main figure (the one the answer derived) is never changed.
"""
import re
from decimal import Decimal, ROUND_HALF_UP

FACT = {  # unit -> (dimension, size in base unit)
    "second": ("t", 1), "seconds": ("t", 1), "sec": ("t", 1), "secs": ("t", 1), "s": ("t", 1),
    "minute": ("t", 60), "minutes": ("t", 60), "min": ("t", 60), "mins": ("t", 60),
    "hour": ("t", 3600), "hours": ("t", 3600), "h": ("t", 3600), "hr": ("t", 3600), "hrs": ("t", 3600),
    "metre": ("l", 1), "metres": ("l", 1), "meter": ("l", 1), "meters": ("l", 1), "m": ("l", 1),
    "kilometre": ("l", 1000), "kilometres": ("l", 1000), "kilometer": ("l", 1000), "kilometers": ("l", 1000),
    "km": ("l", 1000),
    "foot": ("l", Decimal("0.3048")), "feet": ("l", Decimal("0.3048")), "ft": ("l", Decimal("0.3048")),
}
UNITS = "|".join(sorted(FACT, key=len, reverse=True))
N = r"\d[\d,]*(?:\.\d+)?"
PAT = re.compile(rf"(?<![\w.,])({N})\s?({UNITS})\b\s*\(\s*(?:about |approximately |approx\. |~|or |i\.e\.,? |=\s*)?"
                 rf"({N})\s?({UNITS})\b")


def _d(x):
    return Decimal(x.replace(",", ""))


def _fmt(v, dec, comma):
    q = v.quantize(Decimal(1).scaleb(-dec), rounding=ROUND_HALF_UP)
    return f"{q:,.{dec}f}" if comma else f"{q:.{dec}f}"


def apply(ans, ev, question, context, rec, manifest):
    out = ans
    for m in reversed(list(PAT.finditer(ans))):
        a, ua, b, ub = m.groups()
        fa, fb = FACT.get(ua.lower()), FACT.get(ub.lower())
        if not fa or not fb or fa[0] != fb[0] or fa[1] == fb[1]:
            continue
        true = _d(a) * Decimal(fa[1]) / Decimal(fb[1])
        dec = len(b.split(".")[1]) if "." in b else 0
        if abs(true - _d(b)) <= Decimal(5).scaleb(-dec - 1) + Decimal("1e-9"):
            continue  # correct at the stated precision
        if abs(true - _d(b)) <= Decimal("0.01") * abs(true):
            continue  # a rounding-level difference: leave it
        nd = dec
        while nd < 2 and abs(true - true.quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)) > Decimal("1e-9"):
            nd += 1
        new = _fmt(true, nd, "," in b or true >= 10000)
        s, e = m.span(3)
        out = out[:s] + new + out[e:] if out[s:e] == b else out
    return out, ev
