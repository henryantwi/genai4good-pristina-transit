"""The answer's own written arithmetic disagrees with itself.
 (a) "R (a + b - c = z)": a figure R immediately followed by a parenthetical +/- calculation whose stated result z is
     exactly right, but R != z (e.g. "the total ... is 62 (33 + 29 - 29 = 33)"). R is replaced by z, unless R is a
     figure the stored facts / question / context print (then R is a source figure and the bracket is another quantity).
 (b) a +/- chain with >= 2 operators "a + b - c = z" whose result is wrong beyond the rounding of its inputs: z is
     replaced by the exact result (at z's decimals), also where z is repeated elsewhere in the answer.
     (qa/answer_guard.fix_arith covers single 'a - b = c' only.)
Only + and - are evaluated; every new figure is exact arithmetic on figures written in the same answer.
"""
import re

_N = r"\d[\d,]*(?:\.\d+)?"
OPS = r"[-+−–]"
CHAIN = re.compile(rf"(?<![\w.,])({_N}(?:\s*{OPS}\s*{_N})+)\s*=\s*({_N})(?![\w.%]|,\d)")
PAREN = re.compile(rf"(?<![\w.,])({_N})(\s+[A-Za-z][\w-]*){{0,2}}\s*\(\s*({_N}(?:\s*{OPS}\s*{_N})+)\s*=\s*({_N})\s*\)")


def _f(x):
    return float(x.replace(",", ""))


def _dec(x):
    return len(x.split(".")[1]) if "." in x else 0


def _eval(expr):
    toks = re.findall(rf"({OPS})?\s*({_N})", expr)
    total, dmax = 0.0, 0
    for i, (op, num) in enumerate(toks):
        v = _f(num)
        dmax = max(dmax, _dec(num))
        if i == 0:
            total = v
        elif op == "+":
            total += v
        else:
            total -= v
    return total, len(toks), dmax


def _fmt(v, like):
    d = _dec(like)
    return f"{v:,.{d}f}" if "," in like or (abs(v) >= 1000 and "," in like) else f"{v:.{d}f}"


def apply(ans, ev, question, context, rec, manifest):
    tr = rec.get("trace") or {}
    support = " ".join(str(x) for x in (tr.get("facts") or []) + (tr.get("results") or [])) + " " + question + " " + context
    out = ans
    # (b) wrong chain results
    for m in reversed(list(CHAIN.finditer(out))):
        expr, z = m.group(1), m.group(2)
        if len(re.findall(OPS + r"\s*\d", expr)) < 2:
            continue
        if re.search(r"\d{4}\s*[-–]\s*\d{2,4}", expr) and re.search(r"(?:19|20)\d\d", expr):
            continue  # year ranges
        v, n, dmax = _eval(expr)
        tol = max(0.5 * 10 ** -_dec(z), n * 0.5 * 10 ** -dmax) + 1e-9
        if v < 0 or abs(v - _f(z)) <= tol:
            continue
        new = _fmt(v, z)
        out = re.sub(rf"(?<![\w.,]){re.escape(z)}(?![\w.,]|,\d)", new, out)
    # (a) the figure in front of a right calculation is not its result
    for m in reversed(list(PAREN.finditer(out))):
        r, expr, z = m.group(1), m.group(3), m.group(4)
        v, n, dmax = _eval(expr)
        if abs(v - _f(z)) > max(0.5 * 10 ** -_dec(z), n * 0.5 * 10 ** -dmax) + 1e-9:
            continue
        if abs(_f(r) - _f(z)) < 10 ** -max(_dec(r), _dec(z)) / 2 + 1e-9:
            continue
        if abs(round(_f(z), _dec(r)) - _f(r)) < 1e-9:
            continue  # R is z rounded
        if re.search(rf"(?<![\d.,]){re.escape(r)}(?![\d]|[.,]\d)", support):
            continue
        out = out[:m.start(1)] + _fmt(_f(z), z if _dec(z) else r) + out[m.end(1):]
    return out, ev
