"""Submit-time deterministic fixes (no model call), applied uniformly to every question in pipeline.submit().

Every rule reads only pipeline-held data: Question, Context, Source_IDs, the stored trace (facts/results/notes/
doc_quotes), evidence lines, parsed source chunks (readers.chunks_for) and the source files named in SourceManifest.
Evidence claims stay verbatim source/tool text; answer rules only re-round, re-compute, prefix an explicit verdict,
copy a tool fact's own span, or delete a unit/meta phrase/tangent sentence.

Groups (env flag, default "on"; "off" disables the group):
  QA_FIX_A  evidence: A1 conv_fill, A2 refill, A3 source re-attribution, A4 PDF page fix (strict)
  QA_FIX_B  explicit yes/no polarity: B1 explicit_no_extended (A/B/C), B2 lead clause / negated disjunction,
            B3 Yes contradicted by its own body, B4 later yes/no clause -> No.
  QA_FIX_C  precision/arithmetic: C1 Context unit precision (ROUND/RESTORE), C2 Context unit rounding,
            C3 tool working precision -> two decimals, C4 hectares from the m2 fact, C5 relative change/share check,
            C6 N-out-of-D share (printed-figure guard)
  QA_FIX_D  D1 computation companions (copy the inputs of a tool computation whose result the answer states)
  QA_FIX_E  E1 per-unit after a product total, E2 invented metre units, E3 invented time denominators,
            E4 prompt-leak phrase and control characters (answer here, evidence in apply_evidence)
  QA_FIX_F  F1 drop an unrelated tangent sentence
QA_FIX_RULES (optional, comma list such as "C1,C3") restricts the run to those rules (inside enabled groups).

Order in submit(): after tighten  D -> C -> E(answer) -> B -> F ; then evidence_fix.fill/widen ; then A -> E4(evidence).
"""
from __future__ import annotations

import math
import os
import re
from decimal import Decimal, ROUND_HALF_UP

from polish import AUX_NEG, SENT_RE
from readers import ROOT, chunks_for

GROUPS = {g: os.getenv(f"QA_FIX_{g}", "off" if g == "F" else "on") != "off" for g in "ABCDEF"}  # F tied 7/7 in blind judging: off by default
_RULES = {x.strip().upper() for x in os.getenv("QA_FIX_RULES", "").split(",") if x.strip()}


def on(rule: str) -> bool:
    return GROUPS.get(rule[0], False) and (not _RULES or rule in _RULES)


def any_on() -> bool:
    return any(GROUPS.values())


def _trace(rec):
    tr = (rec or {}).get("trace") or {}
    return tr if isinstance(tr, dict) else {}


def _tlist(tr, *keys):
    return [str(x) for k in keys for x in (tr.get(k) or [])]


# ============================================================================================ D1 computation companions
D_N = r"[-+]?\d[\d,]*(?:\.\d+)?"
D_UNIT2 = r"(?:\s?(?![x×]\s)[A-Za-z%²³/()*·]{1,14})?"
D_CHG = re.compile(rf"(?<![\w.:/-])(?P<a>{D_N}){D_UNIT2}\s*->\s*(?P<b>{D_N}){D_UNIT2}\s*(?:;\s*change\s*=?\s*|=\s*)(?P<c>{D_N})"
                   rf"(?:{D_UNIT2}\s*(?:=\s*|\(\s*)(?P<d>{D_N}))?")
D_ARI = re.compile(rf"(?<![\w.:/-])(?P<a>{D_N}){D_UNIT2}\s+(?P<op>[-+x×*/])\s+(?P<b>{D_N}){D_UNIT2}\s*=\s*(?P<c>{D_N})")
D_OPCH = re.compile(r"[-+x×*/(=]\s*$")
D_AN = re.compile(r"(?<![\w.,])[-+]?\d[\d,]*(?:\.\d+)?(?![\d])")
D_LBL = (r"(?:rows?|records?|configurations?|buildings?|cells?|points?|stops?|trips?|features?|entries|days?|labels?|"
         r"dwellings?|properties|vehicles?|accidents?|casualties|trees?)")
D_ROW = re.compile(rf"(?<![\w.:/-])(?P<f>{D_N})(?P<u>\s?(?![x×]\s)[A-Za-z%²³/*·]{{1,14}})?\s*(?P<cnt>\((?P<n1>\d[\d,]*) {D_LBL}\)|"
                   rf"(?:over|across|from|in) (?P<n2>\d[\d,]*) {D_LBL}\b)")
D_SH = re.compile(r"(?<![\w.:/-])(?P<a>\d[\d,]*(?:\.\d+)?) of (?:the |all )?(?P<b>\d[\d,]*(?:\.\d+)?)"
                  r"(?P<lbl>(?: [A-Za-z_'-]+){0,4}?)\s*(?:\(|=|:|,|is|are)?\s*(?P<c>\d[\d,]*(?:\.\d+)?)\s?%")


def _d_val(raw):
    s = raw.replace(',', '').lstrip('+')
    try:
        return float(s), (len(s.split('.')[1]) if '.' in s else 0)
    except ValueError:
        return None, 0


def _d_present(raw, ans):
    from answer_guard import _present
    v, d = _d_val(raw)
    if v is None:
        return True
    return _present(abs(v), d, ans)


def _d_sig(raw):
    return len(raw.replace(',', '').replace('.', '').lstrip('+-0'))


def _d_find(c, ans):
    """position (end, incl. a trailing unit) of the first answer number equal to c at the answer's rounding."""
    cv, cd = _d_val(c)
    if cv is None:
        return None
    for m in D_AN.finditer(ans):
        raw = m.group(0)
        if re.fullmatch(r"(19|20)\d\d", raw):
            continue
        if re.match(r"\d", ans[m.end():m.end() + 1] or ' '):
            continue
        v, d = _d_val(raw)
        if v is None:
            continue
        if raw.count(',') and not re.fullmatch(r"[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", raw):
            continue
        if d > cd:
            continue
        if abs(abs(round(cv, d)) - abs(v)) < 1e-9 and (d >= 1 or _d_sig(raw) >= 3):
            if (cv < 0) != (v < 0) and v != 0 and raw.startswith(('-', '+')):
                continue
            end = m.end()
            um = re.match(r"\s?(?:%|kWh/\(m²\*year\)|kWh/m²/(?:yr|year)|kWh/yr|kWh/year|kWh|MWh|GWh|kW|MW|m²|m2|km2|km²|kVA|kg|"
                          r"litres|L|W|metres|meters|m|s|seconds)(?![\w²/])", ans[end:])
            if um:
                end += um.end()
            return end
    return None


def _d_consistent(kind, a, b, op, c, d=None):
    A, B, C = _d_val(a)[0], _d_val(b)[0], _d_val(c)[0]
    if None in (A, B, C):
        return False

    def close(x, y):
        return abs(x - y) <= max(0.005 * abs(y), 10 ** -2)
    if kind == "chg":
        diff = B - A
        pct = 100 * diff / A if A else None
        ok = close(diff, C) or (pct is not None and close(pct, C))
        if d is not None and _d_val(d)[0] is not None and pct is not None:
            ok = ok or close(pct, _d_val(d)[0])
        return ok
    r = {"+": A + B, "-": A - B, "x": A * B, "×": A * B, "*": A * B, "/": (A / B if B else None)}.get(op)
    return r is not None and (close(r, C) or close(abs(r), abs(C)))


def _d_show_inputs(ans, facts, max_add=2):
    adds = []
    if not ans or not facts:
        return ans, adds
    covered = set()
    for f in facts:
        f = re.sub(r"\s+", " ", str(f))
        for pat in (D_CHG, D_ARI):
            for m in pat.finditer(f):
                if _d_present(m.group('a'), ans) and _d_present(m.group('b'), ans):
                    for t in (m.group('c'), m.groupdict().get('d')):
                        if t:
                            covered.add(round(abs(_d_val(t)[0]), 2))
    for f in facts:
        f = re.sub(r"\s+", " ", str(f))
        for kind, pat in (("chg", D_CHG), ("ari", D_ARI)):
            for m in pat.finditer(f):
                a, b, c = m.group('a'), m.group('b'), m.group('c')
                if re.fullmatch(r"(19|20)\d\d", a.replace(',', '')):
                    continue
                if kind == "ari":
                    if D_OPCH.search(f[:m.start()]) or re.match(r"\s*[-+x×*/]\s*\d", f[m.end():]):
                        continue
                    if re.search(r"\d{4}-\d\d|\d:\d\d", f[max(0, m.start() - 12):m.end() + 3]):
                        continue
                targets = [c] + ([m.group('d')] if kind == "chg" and m.group('d') else [])
                targets = [t for t in targets if (_d_sig(t) >= 3 or '.' in t) and round(abs(_d_val(t)[0]), 2) not in covered]
                if not targets or _d_present(a, ans) or _d_present(b, ans):
                    continue
                if not _d_consistent(kind, a, b, m.groupdict().get('op'), c, m.groupdict().get('d')):
                    continue
                pos = None
                for t in targets:
                    pos = _d_find(t, ans)
                    if pos is not None:
                        break
                if pos is None:
                    continue
                span = f[m.start():m.start('c')].rstrip(' =;').rstrip()
                span = re.sub(r";\s*change$", "", span).strip()
                if kind == "ari":
                    span = f[m.start():m.end()]
                if span in ans:
                    continue
                ans = ans[:pos] + f" ({span})" + ans[pos:]
                adds.append(span)
                if len(adds) >= max_add:
                    return ans, adds
    return ans, adds


def _d_row_companion(ans, facts, max_add=3):
    adds = []
    for f in facts or []:
        f = re.sub(r"\s+", " ", str(f))
        for m in D_ROW.finditer(f):
            F, n = m.group('f'), m.group('n1') or m.group('n2')
            if re.search(r"\d{4}-\d\d|\d:\d\d|\d-\d\d", f[max(0, m.start() - 8):m.end('f') + 3]):
                continue
            if (_d_sig(F) < 3 and '.' not in F) or _d_present(n, ans):
                continue
            pos = _d_find(F, ans)
            if pos is None:
                continue
            ins = " " + m.group('cnt')
            ans = ans[:pos] + ins + ans[pos:]
            adds.append(f"{F}{ins}")
            if len(adds) >= max_add:
                return ans, adds
    return ans, adds


def _d_share_inputs(ans, facts, max_add=2):
    adds = []
    for f in facts or []:
        f = re.sub(r"\s+", " ", str(f))
        for m in D_SH.finditer(f):
            a, b, c = m.group('a'), m.group('b'), m.group('c')
            if _d_present(a, ans) or _d_present(b, ans):
                continue
            if _d_sig(c) < 2 and '.' not in c:
                continue
            A, B, C = _d_val(a)[0], _d_val(b)[0], _d_val(c)[0]
            if not B or abs(100 * A / B - C) > max(0.005 * C, 0.01):
                continue
            pos = _d_find(c, ans)
            if pos is None:
                continue
            span = f[m.start():m.start('c')].rstrip(' (=:,').rstrip()
            span = re.sub(r"\s+(?:is|are)$", "", span)
            ans = ans[:pos] + f" ({span})" + ans[pos:]
            adds.append(span)
            if len(adds) >= max_add:
                return ans, adds
    return ans, adds


def _d1_present_spans(ans, rec):
    """the D1-style companion texts (built exactly as D1 builds them from trace facts) already present in the answer,
    so a second pass over D1's own output shields the same spans (idempotence)."""
    if (rec or {}).get("route") != "data" or not ans:
        return []
    out = []
    for f in _trace(rec).get("facts") or []:
        f = re.sub(r"\s+", " ", str(f))
        for kind, pat in (("chg", D_CHG), ("ari", D_ARI)):
            for m in pat.finditer(f):
                span = f[m.start():m.start('c')].rstrip(' =;').rstrip()
                span = re.sub(r";\s*change$", "", span).strip()
                if kind == "ari":
                    span = f[m.start():m.end()]
                out.append(f" ({span})")
        for m in D_SH.finditer(f):
            span = f[m.start():m.start('c')].rstrip(' (=:,').rstrip()
            out.append(" (" + re.sub(r"\s+(?:is|are)$", "", span) + ")")
        for m in D_ROW.finditer(f):
            if m.group('cnt').startswith("("):
                out.append(" " + m.group('cnt'))
    return [x for x in dict.fromkeys(out) if len(x) > 4 and x in ans]


def d1_companions(ans, rec, inserted=None):
    """`inserted` (a list) receives the literal texts D1 put into the answer, so apply_answer can shield these
    verbatim tool spans from the later C rules (which would otherwise re-round or 'correct' figures inside them)."""
    if (rec or {}).get("route") != "data":
        return ans, []
    facts = _trace(rec).get("facts") or []
    a1, adds1 = _d_show_inputs(ans, facts)
    a2, adds2 = _d_row_companion(a1, facts)
    a3, adds3 = _d_share_inputs(a2, facts)
    if inserted is not None:
        inserted.extend([f" ({s})" for s in adds1] + [x[x.index(" "):] for x in adds2] + [f" ({s})" for s in adds3])
    return a3, adds1 + adds2 + adds3


# ============================================================================================ C1 Context unit precision
C1_FAM = {"km²": "km2", "km2": "km2", "m²": "m2", "m2": "m2", "m³": "m3", "m3": "m3", "%": "pct", "percentage points": "pct",
          "kWh": "energy", "MWh": "energy", "GWh": "energy", "TWh": "energy", "kW": "power", "MW": "power", "GW": "power"}
C1_SKIPQ = re.compile(r"decimal|precision|precise|exact|unrounded|\bdigits?\b|significant", re.I)
C1_UNIT_ALT = r"km²|km2|m²|m2|m³|m3|%|percentage points|kWh|MWh|GWh|TWh|kW|MW|GW"
C1_RE = re.compile(r"(?<![\w.,])([+-]?)(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(\s*)(" + C1_UNIT_ALT + r")(?![\w²³/])")
C1_FACT_RE = re.compile(r"(?<![\w.,])([+-]?)(\d{1,3}(?:,\d{3})+|\d+)\.(\d+)(\s*)(" + C1_UNIT_ALT + r")(?![\w²³/])")


def _c1_rules(c: str) -> dict:
    r = {}
    if re.search(r"areas to 0\.1 km²", c): r["km2"] = 1
    if re.search(r"shares to 0\.01 percentage points", c): r["pct"] = 2
    if re.search(r"areas to 0\.1 m²", c): r["m2"] = 1
    if re.search(r"volumes to 0\.1 m³", c): r["m3"] = 1
    if re.search(r"percentages to 0\.1 percentage point", c): r["pct"] = 1
    if re.search(r"derived percentages to two decimals|percentages(?: and [\w ]+)? to two decimals|"
                 r"powers, energies, percentages and costs to two decimals", c):
        r.setdefault("pct", 2)
    if re.search(r"powers, energies, percentages and costs to two decimals", c):
        r["energy"] = 2; r["power"] = 2
    if re.search(r"(?:round|other) (?:derived figures|calculated results|other results|results) to two decimals", c, re.I) \
            and not re.search(r"except|or six|unless specified|NDVI", c):
        r.setdefault("pct", 2)
        for k in ("energy", "power", "km2", "m2", "m3"):
            r.setdefault(k, 2)
    if re.search(r"energy means in kWh (?:are rounded )?to one decimal", c, re.I):
        r["kwh_mean"] = 1
        r.setdefault("pct", 2)
    return r


def _c1_q(v: str, d: int) -> str:
    return str(Decimal(v).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))


def _c1_labelled_mean(num_plain: str, facts: str) -> bool:
    intp, _, dec = num_plain.partition(".")
    rx = re.compile(r"(?<![\w.,])(?:" + re.escape(intp) + "|" + re.escape(f"{int(intp):,}") + r")\." + re.escape(dec) + r"(?!\d)")
    hits = [m.start() for m in rx.finditer(facts)]
    return bool(hits) and all(re.search(r"\b(?:means?|medians?)\b(?:(?!total|sum\b)[^;|]){0,60}$", facts[max(0, h - 80):h], re.I)
                              for h in hits)


def _c1_unit(u):
    return u.replace("²", "2").replace("³", "3")


def _c1_fmt(sign, intp, newv):
    ip, _, dp = newv.partition(".")
    if "," in intp:
        ip = f"{int(ip):,}"
    return sign + ip + ("." + dp if dp else "")


def c1_unit_precision(ans, question, ctx, rec):
    rules = _c1_rules(ctx)
    if not rules or C1_SKIPQ.search(question):
        return ans, []
    route = (rec or {}).get("route") or ""
    facts_text = "\n".join(str(f) for f in _trace(rec).get("facts") or [])
    fvals = [(m.group(2).replace(",", "") + "." + m.group(3), m.group(5)) for m in C1_FACT_RE.finditer(facts_text)]
    log = []

    def sub(m):
        sign, intp, dec, sp, unit = m.groups()
        dec = dec or ""
        lit = intp + ("." + dec if dec else "")
        if re.search(r"(?<![\d.,])" + re.escape(lit) + r"(?![\d])", question):
            return m.group(0)
        fam = C1_FAM[unit]
        D = rules.get(fam)
        if fam == "energy" and unit == "kWh" and "kwh_mean" in rules:
            D = 1 if (dec and _c1_labelled_mean(intp.replace(",", "") + "." + dec, facts_text)) else None
        if D is None:
            return m.group(0)
        val = intp.replace(",", "") + ("." + dec if dec else "")
        if len(dec) > D:  # ROUND
            new = _c1_fmt(sign, intp, _c1_q(val, D))
            log.append(f"ROUND {m.group(0)} -> {new}{sp}{unit}")
            return new + sp + unit
        if route == "data" and 1 <= len(dec) < D:  # RESTORE
            same = [v for v, u in fvals if _c1_unit(u) == _c1_unit(unit)]
            if any(Decimal(v) == Decimal(val) for v in same):
                return m.group(0)
            cands = {v for v in same if len(v.split(".")[1]) > len(dec) and _c1_q(v, len(dec)) == _c1_q(val, len(dec))}
            if len({_c1_q(v, D) for v in cands}) == 1:
                new = _c1_fmt(sign, intp, _c1_q(next(iter(cands)), D))
                log.append(f"RESTORE {m.group(0)} -> {new}{sp}{unit}")
                return new + sp + unit
        return m.group(0)
    return C1_RE.sub(sub, ans), log


# ============================================================================================ C2 Context unit rounding
C2_WORD = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
C2_PREC = r"(?:(one|two|three|four|five|six|\d)\s+decimal|0\.(\d+))"
C2_UNIT = {
    "pct": r"\s?(?:%|percent\b|percentage points?\b|pp\b)",
    "m2": r"\s?(?:m²|m2\b|square met(?:re|er)s?\b)",
    "km2": r"\s?(?:km²|km2\b|square kilomet(?:re|er)s?\b)",
    "m3": r"\s?(?:m³|m3\b|cubic met(?:re|er)s?\b)",
    "ha": r"\s?(?:ha\b|hectares?\b)",
    "m": r"\s?(?:m\b(?![²³])|met(?:re|er)s?\b)",
    "km": r"\s?(?:km\b(?![²³])|kilomet(?:re|er)s?\b)",
    "kwp": r"\s?kWp\b",
    "kwh": r"\s?kWh\b(?!\s*/|/)",
}
C2_PATS = [
    ("pct", r"\b(?:percentages?|shares)\b[^.;,]{0,40}?\bto\s+" + C2_PREC),
    ("pct", r"\bderived (?:figures|percentages)\b[^.;]{0,20}?\bto\s+" + C2_PREC),
    ("pct", r"\b(?:calculated|other) results\b[^.;]{0,10}?\bto\s+" + C2_PREC),
    ("pct", r"\bother derived figures\b[^.;]{0,10}?\bto\s+" + C2_PREC),
    ("m2", r"\bareas?\b[^.;,]{0,30}?\bto\s+0\.(\d+)\s*m²()"),
    ("m2", r"\bareas\b[^.;]{0,40}?\bto\s+(one|two|three)\s+decimal()"),
    ("km2", r"\bareas?\b[^.;,]{0,30}?\bto\s+0\.(\d+)\s*km²()"),
    ("m3", r"\bvolumes?\b[^.;,]{0,30}?\bto\s+0\.(\d+)\s*m³()"),
    ("ha", r"\bhectares\b[^.;,]{0,10}?\bto\s+" + C2_PREC),
    ("m", r"\breported to 0\.(\d+)\s*m\b()"),
    ("m", r"\bdistances\b[^.;,]{0,10}?\bto\s+" + C2_PREC),
    ("km", r"\bdistances\b[^.;,]{0,10}?\bto\s+" + C2_PREC),
    ("kwp", r"\bkWp\b[^.;,]{0,10}?\bto\s+" + C2_PREC),
    ("kwh", r"\benergy means in kWh\b[^.;,]{0,20}?\bto\s+" + C2_PREC),
]
C2_NUM = re.compile(r"(?<![\w.,:])(-?\d{1,3}(?:,\d{3})+|-?\d+)\.(\d+)(?![\d.,]\d)")


def _c2_n(m):
    if m.group(1):
        return C2_WORD.get(m.group(1).lower(), None) or int(m.group(1))
    return len(m.group(2))


def c2_instructions(text: str) -> dict:
    """unit class -> allowed decimals, from Context + Question wording."""
    out = {}
    for cls, p in C2_PATS:
        for m in re.finditer(p, text, re.I):
            g = [x for x in m.groups()]
            if cls in ("m2", "km2", "m3") and len(g) == 2 and g[1] == "" and g[0] and g[0].isdigit():
                n = len(g[0])
            elif cls == "m" and g[1] == "" and g[0] and g[0].isdigit():
                n = len(g[0])
            elif cls == "m2" and g[0] and g[0].lower() in C2_WORD:
                n = C2_WORD[g[0].lower()]
            else:
                n = _c2_n(m)
            if n is not None and cls not in out:
                out[cls] = n
    return out


def _c2_hu(s: str, n: int) -> str:
    q = Decimal(1).scaleb(-n) if n else Decimal(1)
    return format(Decimal(s).quantize(q, rounding=ROUND_HALF_UP), "f")


def _c2_trace_nums(tr: dict) -> list:
    out = []
    for k in ("facts", "results", "notes"):
        for x in tr.get(k) or []:
            for m in re.finditer(r"(?<![\w.])-?\d+\.\d+", str(x).replace(",", "")):
                out.append(m.group(0))
    return out


def c2_unit_rounding(ans, ctx, q, rec):
    ins = c2_instructions(ctx + " " + q)
    if not ins:
        return ans, []
    qm = re.search(r"\bto\s+" + C2_PREC + r"|\b(one|two|three|four|five|six|\d)\s+decimal places?\b|"
                   r"\bgive (?:both |them |it )?(?:to )?(one|two|three|four|five|six|\d)\s+decimals", q, re.I)
    if qm:
        g = [x for x in qm.groups() if x]
        v = g[0]
        qn = C2_WORD.get(v.lower()) if v.lower() in C2_WORD else (int(v) if qm.group(1) or qm.group(3) or qm.group(4) else len(v))
        ins = {cls: qn for cls in ins}
    tn = _c2_trace_nums(_trace(rec))
    log = []

    def sub(m):
        intpart, frac = m.group(1), m.group(2)
        d = len(frac)
        rest = ans[m.end():m.end() + 25]
        for cls, n in ins.items():
            if d > n and re.match(C2_UNIT[cls], rest):
                raw = intpart.replace(",", "") + "." + frac
                src = raw
                cands = [t for t in tn if len(t.split(".")[1]) > d and _c2_hu(t, d) == raw.lstrip("+")]
                if cands:
                    rs = {_c2_hu(t, n) for t in cands}
                    if len(rs) == 1:
                        src = cands[0]
                new = _c2_hu(src, n)
                if "," in intpart:
                    ip, _, fp = new.partition(".")
                    neg = ip.startswith("-")
                    ip = format(int(ip.lstrip("-")), ",")
                    new = ("-" if neg else "") + ip + ("." + fp if fp else "")
                log.append(f"{m.group(0)}->{new} [{cls}:{n}]")
                return new
        return m.group(0)

    new = C2_NUM.sub(sub, ans)
    if new != ans:
        new = c2_tidy(new)
    return new, log


def c2_tidy(new):
    """tidy self-references created by rounding: '582.1 m³ (or 582.1 m³ rounded ...)', ', which rounds to 7.08%'."""
    U = r"(%|m²|m³|km²|km2|m2|ha|kWh|kWp)"

    def dup(mm):
        return "" if re.search(re.escape(mm.group(1)) + r"\s?" + re.escape(mm.group(2)), new[:mm.start()][-40:]) else mm.group(0)
    new = re.sub(r"\s*\((?:or |rounded from |derived from |calculated as )?\+?(-?[\d,.]+)\s?" + U + r"[^()\d]*\)", dup, new)
    return re.sub(r",? which rounds to \+?(-?[\d,.]+)\s?" + U, dup, new)


# ============================================================================================ C3 tool precision -> 2 dp
C3_CTX_OK = re.compile(r"round (?:all |other |the )?(?:derived figures|derived results|calculated results|other results|"
                       r"other derived figures|derived values|results|powers, energies, percentages and costs)[^.;]{0,40}?"
                       r"\bto two decimals", re.I)
C3_CTX_BAD = re.compile(r"\bexcept\b|\bunless\b|\bor six\b|where requested|\bthree decimals\b|\bsix decimals\b|"
                        r"\bfive decimals\b|keep intermediate precision", re.I)
C3_Q_BAD = re.compile(r"\b(?:three|four|five|six|3|4|5|6) decimals?\b|native precision|full precision|unrounded|"
                      r"exact value|as stored|raw value", re.I)
C3_NUM4 = re.compile(r"(?<![\w.,])(-?\d{1,3}(?:,\d{3})*|-?\d+)\.(\d{4,})(?![\d])")
C3_COORD = re.compile(r"coordinat|latitude|longitude|\blat\b|\blon\b|\blng\b|epsg|easting|northing|°|POINT|\bx\s*=|\by\s*=", re.I)


def _c3_rnd(intpart, dec):
    v = Decimal(intpart.replace(",", "") + "." + dec).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return f"{v:,.2f}" if "," in intpart else f"{v:.2f}"


def c3_tool_precision(ans, q, ctx, rec):
    rs = [x for x in re.split(r"(?<=[.;])\s+", ctx) if C3_CTX_OK.search(x)]
    if not rs or any(C3_CTX_BAD.search(x) for x in rs) or C3_Q_BAD.search(q):
        return ans, []
    trace_text = "\n".join(_tlist(_trace(rec), "facts", "results", "notes"))
    log = []

    def sub(m):
        whole = m.group(0)
        if whole not in trace_text or whole in q:
            return whole
        pre = ans[max(0, m.start() - 40):m.start()]
        post = ans[m.end():m.end() + 30]
        if C3_COORD.search(pre) or re.search(r"\[[^\]]*$", pre) or re.match(r"\s*,\s*-?\d+\.\d{5,}", post) \
                or re.search(r"-?\d+\.\d{5,}\s*,\s*$", pre):
            return whole
        if re.match(r"[^.;]{0,25}\bround", post):
            return whole
        new = _c3_rnd(m.group(1), m.group(2))
        if abs(float(new.replace(",", ""))) < 1:
            return whole
        sent = re.split(r"(?<=[.!?])\s+", ans)
        here = next((x for x in sent if whole in x), "")
        if re.search(r"(?<![\d.])" + re.escape(new) + r"(?![\d])", here.replace(whole, " ")):
            return whole
        log.append(f"{whole} -> {new}")
        return new

    return C3_NUM4.sub(sub, ans), log


# ============================================================================================ C4 hectares from m2 fact
C4_CTX = re.compile(r"hectares?\s+(?:\w+\s+)?to\s+(one|two|three|four|five|six|\d)\s+decimal", re.I)
C4_FACT = re.compile(r"(\d[\d,]*\.\d+)\s*m(?:2|²)\s*=\s*(\d+\.\d+)\s*ha\b")


def c4_hectares(ans, ctx, q, rec):
    m = C4_CTX.search(ctx + " " + q)
    if not m:
        return ans, []
    v = m.group(1).lower()
    n = C2_WORD.get(v, int(v) if v.isdigit() else 0)
    conv = {}
    for f in _trace(rec).get("facts") or []:
        for fm in C4_FACT.finditer(str(f)):
            conv.setdefault(fm.group(2), set()).add(fm.group(1).replace(",", ""))
    log = []

    def sub(mm):
        y = mm.group(1)
        if len(y.split(".")[1]) >= n or y not in conv or len(conv[y]) != 1:
            return mm.group(0)
        t = Decimal(next(iter(conv[y])))
        new = str((t / 10000).quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP))
        log.append(f"{y}->{new}")
        return new + mm.group(2)
    return re.sub(r"(?<![\d.,])(\d+\.\d+)(\s*(?:ha\b|hectares?\b))", sub, ans), log


# ============================================================================================ C5 relative change / share
C5_SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "bn": 1e9, "m": 1e6, "k": 1e3}
C5_N = r"(\d[\d,]*(?:\.\d+)?)(?!\s?%|\d)\s*(thousand|million|billion|bn)?"
C5_PCT = r"([+-]?\d+(?:\.\d+)?)\s?(?:%|percent\b)"
C5_PATS = [
    ("chg", re.compile(C5_PCT + r"[^.()\d]{0,12}\(?\s*from\s+" + C5_N + r"\s*(?:\w+\s){0,3}?to\s+" + C5_N, re.I), (1, 2, 3, 4, 5)),
    ("chg2", re.compile(r"from\s+" + C5_N + r"\s*(?:\w+\s){0,3}?to\s+" + C5_N + r"[^.%\d]{0,40}?" + C5_PCT, re.I), (5, 1, 2, 3, 4)),
    ("share", re.compile(r"(\d[\d,]*)\s+(?:out\s+of|of)\s+(?:the\s+)?(?:total\s+)?(?:of\s+)?(\d[\d,]*)\b[^.%\d]{0,40}?" + C5_PCT, re.I), None),
]


def _c5_val(num, sc):
    return float(num.replace(",", "")) * C5_SCALE.get((sc or "").lower(), 1)


def _c5_hu(x: float, n: int) -> str:
    return format(Decimal(repr(x)).quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP), "f")


def c5_pct_check(ans, ctx, q):
    ins = c2_instructions(ctx + " " + q)
    log = []
    out = ans
    for kind, rx, order in C5_PATS:
        for m in list(rx.finditer(out)):
            try:
                if kind == "share":
                    a, b = float(m.group(1).replace(",", "")), float(m.group(2).replace(",", ""))
                    xs = m.group(3)
                    if b == 0 or a > b:
                        continue
                    true = 100 * a / b
                else:
                    g = m.groups()
                    if all(re.fullmatch(r"(?:19|20)\d\d", g[i - 1] or "") for i in (order[1], order[3])):
                        continue
                    xs = g[order[0] - 1]
                    a = _c5_val(g[order[1] - 1], g[order[2] - 1])
                    b = _c5_val(g[order[3] - 1], g[order[4] - 1])
                    if a == 0:
                        continue
                    true = 100 * (b - a) / a
            except ValueError:
                continue
            x = abs(float(xs))
            d = len(xs.split(".")[1]) if "." in xs else 0
            if abs(abs(true) - x) <= 0.5 * 10 ** -d + 1e-9:
                continue
            if abs(abs(true) - x) <= 0.051 and d <= 1:
                continue
            n = ins.get("pct", max(d, 2))
            new = _c5_hu(abs(true), n)
            if xs.startswith(("+", "-")):
                new = ("-" if true < 0 else "+") + new
            log.append(f"{kind}: {xs}% -> {new}% (true {true:.4f})")
            s, e = m.span()
            seg = out[s:e]
            seg = re.sub(re.escape(xs) + r"(?=\s?(?:%|percent))", new, seg, count=1)
            out = out[:s] + seg + out[e:]
    return out, log


# ============================================================================================ C6 N-out-of-D share
C6_N = r"\d[\d,]*(?:\.\d+)?"
C6_PAIR = re.compile(rf"(?<![\d.,/])({C6_N})\s+out of\s+(?:the\s+|a\s+|all\s+)?(?:total\s+(?:of\s+)?)?({C6_N})(?![\d.,/%])")
C6_PCT = re.compile(r"(?<![\d.,])(\d+(?:\.\d+)?)\s?%")
C6_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4}
C6_CTX_DEC = re.compile(r"round[^.]{0,60}?percent\w*[^.]{0,40}?to (\w+) decimal", re.I)


def _c6_ctx_decimals(context):
    m = C6_CTX_DEC.search(context or "")
    if not m:
        return None
    w = m.group(1).lower()
    return C6_WORDS.get(w, int(w) if w.isdigit() else None)


def _c6_f(x):
    return float(x.replace(",", ""))


def _c6_fix_share(ans, context):
    pairs = []
    for m in C6_PAIR.finditer(ans):
        n, d = _c6_f(m.group(1)), _c6_f(m.group(2))
        if d > 0 and 0 <= n <= d and not (re.fullmatch(r"(19|20)\d\d", m.group(1)) and re.fullmatch(r"(19|20)\d\d", m.group(2))):
            pairs.append(n / d * 100)
    if not pairs:
        return ans, []
    cdec = _c6_ctx_decimals(context)
    notes = []
    for pm in list(C6_PCT.finditer(ans)):
        p = pm.group(1)
        pv = _c6_f(p)
        own = len(p.split(".")[1]) if "." in p else 0
        near = [r for r in pairs if abs(r - pv) < 1.0]
        if len(near) != 1:
            continue
        r = near[0]
        dec = cdec if cdec is not None else own
        right_own = abs(round(r, own) - pv) < 10 ** -own / 2 + 1e-9
        if right_own and dec <= own:
            continue
        new = f"{r:.{dec}f}"
        if new == p:
            continue
        notes.append((p, new))
    for p, new in dict(notes).items():
        ans = re.sub(rf"(?<![\d.,]){re.escape(p)}(?=\s?%)", new, ans)
    return ans, notes


def c6_share(ans, context, question):
    printed = set(re.findall(r"(?<![\d.,])(\d+(?:\.\d+)?)\s?(?:%|percent)", (question or "") + " " + (context or "")))
    new, notes = _c6_fix_share(ans, context)
    keep = [(p, q) for p, q in notes if p not in printed]
    if len(keep) == len(notes):
        return new, [f"{p}% -> {q}%" for p, q in notes]
    out = ans
    for p, q in dict(keep).items():
        out = re.sub(rf"(?<![\d.,]){re.escape(p)}(?=\s?%)", q, out)
    return out, [f"{p}% -> {q}%" for p, q in keep]


# ============================================================================================ E1-E4 unit/text clean-ups
E1_RES = re.compile(r"=\s*(-?[\d,.]+)\s*\*\s*(-?[\d,.]+)\s*=\s*(-?[\d,.]+)(?:\s*\(rounded\s*(-?[\d,.]+)\))?")
E1_PAT = re.compile(r"((?:[$€£]\s?)?(\d[\d,]*(?:\.\d+)?)(?:\s?(?:EUR|USD|GBP|euros?|dollars?|pounds?))?)\s+per\s+"
                    r"(m²|m2|square metres?|square meters?|kWh|MWh|unit|km|hour|day|month|year|person|household|vehicle|trip)\b")


def _e1_f(x):
    try:
        return float(x.replace(",", "").rstrip("."))
    except ValueError:
        return None


def e1_per_unit(ans, q, rec):
    log, prods = [], []
    for r in _trace(rec).get("results") or []:
        for m in E1_RES.finditer(str(r)):
            a, b, c, rr = m.groups()
            prods.append((_e1_f(a), _e1_f(b), _e1_f(c), _e1_f(rr) if rr else None))
    if not prods:
        return ans, log

    def sub(m):
        v = _e1_f(m.group(2)); unit = m.group(3)
        for a, b, c, rr in prods:
            if v is None or not any(x is not None and abs(v - x) < 0.006 for x in (c, rr)):
                continue
            for rate in (a, b):
                if rate is None:
                    continue
                rs = f"{rate:g}"
                if re.search(r"(?<![\d.])" + re.escape(rs) + r"(?:\.0+)?\s*(?:[$€£]|EUR|USD|GBP)?\s*(?:per|/)\s*" + re.escape(unit[:2]), q, re.I):
                    log.append(f"dropped 'per {unit}' after total {m.group(1)}")
                    return m.group(1)
        return m.group(0)
    return E1_PAT.sub(sub, ans), log


E2_LEN = re.compile(r"(?<=\d)\s*(?:meters|metres|meter|metre)\b")
E2_HAS = re.compile(r"\bmet(?:er|re)s?\b|\d\s?m\b|\(m\)|\bm\)|\bkm\b|\bft\b|\bfeet\b", re.I)


def e2_length_units(ans, question, ctx, rec):
    if (rec or {}).get("route") != "data" or not E2_LEN.search(ans):
        return ans, []
    sup = "\n".join([question, ctx] + _tlist(_trace(rec), "facts", "results", "notes")
                    + [str(e) for e in (rec or {}).get("evidence") or []])
    if E2_HAS.search(sup):
        return ans, []
    new = re.sub(r"\s{2,}", " ", E2_LEN.sub("", ans))
    return new, (["removed length unit not used by any source"] if new != ans else [])


E3_TU = {"day": r"day|d", "month": r"month|mo", "year": r"year|yr|a", "hour": r"hour|h", "week": r"week|wk"}
E3_AU = re.compile(r"(?<=\d)(\s?)((?:kWh|MWh|GWh|Wh|kW|MW|W)\s?(?:/\s?\(?(?:m²|m2|m\^2)\s?(?:[*·]\s?|/\s?)|/\s?|\s?per\s)"
                   r"(day|month|hour|week)\)?)(?![\w²])")


def _e3_has_time(sup, t):
    alts = E3_TU["year" if t == "yr" else t]
    return re.search(rf"(?:kWh|MWh|GWh|Wh|kW|MW|W)\s?/\s?\(?(?:(?:m²|m2)\s?[*·/]\s?)?(?:{alts})\b|\bper\s(?:{alts})\b", sup, re.I)


def e3_time_unit(ans, question, ctx, rec):
    if not E3_AU.search(ans):
        return ans, []
    sup = "\n".join([question, ctx] + _tlist(_trace(rec), "facts", "results", "notes", "doc_quotes")
                    + [str(e) for e in (rec or {}).get("evidence") or []])
    log = []

    def sub(m):
        t = m.group(3).lower()
        if _e3_has_time(sup, t) or re.search(rf"\b{t}", question, re.I):
            return m.group(0)
        log.append(m.group(2))
        return ""
    new = E3_AU.sub(sub, ans)
    if not log:
        return ans, []
    return re.sub(r"\s{2,}", " ", new), log


E4_LEAK = re.compile(r"(?<=[.!?] )(?:The data (?:shows?|show|indicates?) that\s+)?an? count above (?:0|zero) is not zero"
                     r"(?:\s*,?\s*(?:so|as|and|because)\s+|\s*[.;,]\s*)(\w)", re.I)
E4_CTRL = re.compile(r"\s*[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")


def e4_leak_answer(ans):
    log = []

    def rep(m):
        log.append("removed leak: " + m.group(0)[:-1].strip())
        return m.group(1).upper()
    new = E4_LEAK.sub(rep, ans)
    new2 = E4_CTRL.sub("", new)
    if new2 != new:
        log.append("stripped control chars (answer)")
    return new2, log


def e4_ctrl_evidence(ev):
    out = [E4_CTRL.sub("", e) for e in ev]
    return (out, ["stripped control chars (evidence)"]) if out != ev else (ev, [])


# ============================================================================================ B1-B4 yes/no polarity
B_AUX = "|".join(AUX_NEG)
B1_ALT_OR = re.compile(rf"(?:,\s*or\b|\bor\s+(?:{B_AUX}|what|which|how|where|when|why|who|whether|not)\b|\bor\s+(?:I|we|you|they|it)\s+(?:{B_AUX})\b)", re.I)
B1_REQUEST = re.compile(r"(?:can|could|would|will)\s+you\b", re.I)
B1_IMPOSSIBLE = re.compile(r"\b(?:cannot|can ?not|can't|could not|couldn't|not possible|impossible|unable|"
                           r"not be (?:determined|calculated|computed|derived|identified|mapped|counted)|there (?:is|are) no|"
                           r"no (?:data|information|field|way)\b)", re.I)
B1_HEDGE = re.compile(r"\b(?:but|however|although|while)\b", re.I)
B1_STOP = {"the", "a", "an", "of", "our", "my", "your", "correct", "right", "true", "real", "actual", "same", "overall"}


def _first_question(question):
    qs = [q for q in re.split(r"(?<=[.?!])\s+", (question or "").strip()) if q.endswith("?")][:1]
    return qs[0] if qs else ""


def _b1_rule_a(ans, q):
    m = re.match(r"(?:so\s+|and\s+|but\s+)?(\w+)\b", q, re.I)
    aux = m.group(1).lower() if m else ""
    if aux in AUX_NEG:
        rest = q
    else:
        if re.match(r"(?:what|which|how|where|when|why|who)\b", q, re.I):
            return ans, ""
        m2 = re.match(rf"[^?]{{3,160}}?,\s+({B_AUX})\s+(?!you\b)", q, re.I)
        if not m2:
            return ans, ""
        aux, rest = m2.group(1).lower(), q[m2.start(1):]
    if B1_REQUEST.match(rest) or B1_ALT_OR.search(rest):
        return ans, ""
    first = SENT_RE.split(ans.strip())[0]
    if re.search(AUX_NEG[aux], first, re.I) and not B1_HEDGE.search(first):
        return "No. " + ans.strip(), f"A: No. (aux {aux})"
    return ans, ""


def _b1_rule_b(ans, q):
    if not re.match(r"(?:[^?]{3,160}?,\s+)?(?:can|could)\s+you\s+(?!please\b)", q, re.I):
        return ans, ""
    if re.search(r",\s*or\b|\bor\s+(?:what|which|how|should|is|are|do|does|can)\b", q, re.I):
        return ans, ""
    if re.search(r"\bhow many\b|\bnumber of\b|\bcount of\b", q, re.I):
        return ans, ""
    first = SENT_RE.split(ans.strip())[0]
    if B1_IMPOSSIBLE.search(first) and not B1_HEDGE.search(first):
        return "No. " + ans.strip(), "B: No. (request cannot be done)"
    return ans, ""


def _b1_rule_c(ans, q):
    m0 = re.match(r"\s*Yes\b[.,:;]?\s*", ans)
    m = re.match(r"(?:is|was|are|were)\s+(?:that|this|it|these|those)\s+(.+)\?$", q, re.I)
    if not m0 or not m:
        return ans, ""
    head = next((w for w in re.findall(r"[A-Za-z]+", m.group(1)) if w.lower() not in B1_STOP and len(w) > 2), "")
    neg = re.search(r"\b(?:is|are|was|were)\s+(?:incorrect|wrong|not correct|not accurate|not right)\b", ans, re.I)
    if not neg and head:
        neg = re.search(r"\bnot\s+(?:the|a|an)?\s*(?:\w+\s+){0,2}" + re.escape(head) + r"\b", ans, re.I)
    if not neg:
        return ans, ""
    return "No. " + ans[m0.end():], f"C: Yes -> No ({neg.group(0)})"


def b1_explicit_no(ans, question):
    if not ans:
        return ans, []
    q = _first_question(question)
    if not q:
        return ans, []
    if re.match(r"\s*(?:yes|no)\b", ans, re.I):
        new, how = _b1_rule_c(ans, q)
        return new, [how] if how else []
    for rule in (_b1_rule_a, _b1_rule_b):
        new, how = rule(ans, q)
        if how:
            return new, [how]
    return ans, []


B2_LEAD = (r"(?:for|if|before|after|between|in|from|using|with|given|on|at|when|since|across|during|under|assuming|apart from|"
           r"besides|based on|beyond)")


def b2_lead_clause_no(ans, question):
    if not ans or re.match(r"\s*(?:yes|no)\b", ans, re.I):
        return ans, []
    qs = [q for q in re.split(r"(?<=[.?!])\s+", question.strip()) if q.endswith("?")][:1]
    if not qs:
        return ans, []
    q = qs[0]
    m = re.match(r"(?:so\s+|and\s+|but\s+)?(\w+)\b", q, re.I)
    aux = m.group(1).lower() if m else ""
    how = ""
    if aux not in AUX_NEG:
        m2 = re.match(B2_LEAD + r"\b[^,?]{2,160},\s*(\w+)\b", q, re.I)
        if not m2 or m2.group(1).lower() not in AUX_NEG:
            return ans, []
        aux = m2.group(1).lower()
        q = q[m2.start(1):]
        how = "lead-clause"
    if re.match(r"(?:can|could|would|will)\s+you\b", q, re.I):
        return ans, []
    first = SENT_RE.split(ans.strip())[0]
    if not re.search(AUX_NEG[aux], first, re.I) or re.search(r"\b(?:but|however|although|while)\b", first, re.I):
        return ans, []
    main = re.split(r",\s+(?:and|or|but)\s+|;\s*", q)[0]
    if re.search(r"\bor\b", main, re.I):
        om = re.search(r"(\S+)\s+or\s+(\S+)", main, re.I)
        phrase = re.escape(om.group(1)) + r"\s+or\s+" + re.escape(om.group(2).rstrip("?"))
        if not re.search(phrase, first, re.I):
            return ans, []
        how = (how + "+" if how else "") + "negated-disjunction"
    elif not how:
        return ans, []
    return "No. " + ans.strip(), [how]


B3_STOP = set("the a an of our your their its this that these those is are was were be to in on for by with and or as at it "
              "i we you they he she can could should would will do does did has have had not no yes from than into".split())
B3_ADJ = {"correct": "incorrect", "accurate": "inaccurate", "valid": "invalid", "fair": "unfair",
          "complete": "incomplete", "consistent": "inconsistent"}


def _b3_words(s):
    return [w for w in re.findall(r"[a-z][a-z0-9_]+", s.lower()) if w not in B3_STOP]


def b3_yes_flip(ans, question):
    from yesno import yes_no_question
    yq = yes_no_question(question)
    m = re.match(r"\s*yes\b[.,!]?\s*", ans, re.I)
    if not yq or not m:
        return ans, []
    body = ans[m.end():]
    qw = set(_b3_words(yq))
    for a, neg in B3_ADJ.items():
        if re.search(r"\b" + a + r"\b", yq, re.I) and re.search(r"\b(?:is|are|was|were)\s+(?:" + neg + r"|not\s+" + a + r")\b", body, re.I) \
                and not re.search(r"\b(?:is|are|was|were)\s+(?:also\s+)?" + a + r"\b", body, re.I):
            return "No. " + body[0].upper() + body[1:], [f"body calls it {neg}"]
    for n in re.finditer(r"(?:,|;|\bis|\bare|\bwas|\bwere)\s+not\s+(?:the\s+|a\s+|an\s+)?((?:[\w-]+\s+){1,4}[\w-]+)", body, re.I):
        nw = _b3_words(n.group(1))[:4]
        hit = [w for w in nw if w in qw]
        if len(hit) >= 3 or (len(hit) >= 2 and len(nw) == len(hit)):
            new = "No. " + body[0].upper() + body[1:] if body else "No."
            return new, [f"negated predicate 'not {n.group(1)}'"]
    return ans, []


B4_SUBJ = r"(?:I|we|you|it|that|this|they|those|these|there|the|our|my|its|their|a|an|such|each|all|any|both|he|she)\b"
B4_SUBORD = (r"(?:if|before|when|once|since|given|after|although|unless|using|for|in|under|with|within|starting|suppose|"
             r"assuming|on|at|from|to)\b")


def _b4_clauses(question):
    qs = [q for q in re.split(r"(?<=[.?!])\s+", question.strip()) if q.endswith("?")]
    out = []
    for i, q in enumerate(qs):
        clauses = [(q, 'whole')]
        for m in re.finditer(r"(,|;|\u2014|\s-\s|:)\s*(and\s+|but\s+|so\s+)?((?:%s)\s+%s[^?]*\?)" % ("|".join(AUX_NEG), B4_SUBJ), q, re.I):
            if m.group(2) or m.group(1) != "," or re.match(B4_SUBORD, q, re.I):
                intro = (not m.group(2)) and m.group(1) == "," and re.match(B4_SUBORD, q, re.I)
                clauses.append((m.group(3), 'intro' if intro else 'conj'))
        for j, (c, kind) in enumerate(clauses):
            if i == 0 and j == 0:
                continue
            m = re.match(r"(?:so\s+|and\s+|but\s+)?(\w+)\s+" + B4_SUBJ, c, re.I)
            if not m:
                continue
            aux = m.group(1).lower()
            if aux not in AUX_NEG or re.search(r"\bor\b", c, re.I) or re.match(r"(?:can|could|would|will)\s+you\b", c, re.I):
                continue
            out.append((aux, c, 'first_intro' if (i == 0 and kind == 'intro') else 'later'))
    return out


def b4_later_no(answer, question):
    if re.match(r"\s*(?:yes|no)\b", answer, re.I):
        return answer, []
    cl = _b4_clauses(question)
    if not cl:
        return answer, []
    sents = [s for s in SENT_RE.split(answer.strip()) if s.strip()]
    if any(re.match(r"(?:yes|no)\b", s, re.I) for s in sents):
        return answer, []
    aux, c, kind = cl[0]
    for k, s in enumerate(sents):
        m = re.search(AUX_NEG[aux], s, re.I)
        if m:
            if k == 0 and kind != 'first_intro':
                return answer, []
            if re.search(r"\b(?:but|although|while|whereas|unless|if)\b|(?<!^)\bhowever\b", s[:m.start()], re.I):
                return answer, []
            s = re.sub(r"^(?:However|Therefore|Thus|Hence|So),\s*", "", s)
            sents[k] = "No. " + s[:1].upper() + s[1:]
            return " ".join(sents), [f"No. on sentence {k + 1} (aux {aux}, {kind})"]
    return answer, []


# ============================================================================================ F1 tangent sentence
F1_STOP = set("""the a an of our your their its this that these those is are was were be been to in on for by with and or as at it
i we you they he she can could should would will do does did has have had not no yes from than into also only just there
which what when where who how why data show shows shown indicate indicates indicated note however additionally furthermore
moreover specific specifically provided given value values figure figures number total actual based using use used""".split())
F1_MARK = re.compile(r"^(?:Additionally|Furthermore|Moreover|However,? the data)\b", re.I)
F1_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z'\"(])")


def _f1_stems(s):
    return {w[:5] for w in re.findall(r"[a-z][a-z0-9_]+", s.lower()) if w not in F1_STOP and len(w) > 2} | \
           set(re.findall(r"\d+(?:\.\d+)?", s)) | {w.lower() for w in re.findall(r"\b[A-Z][A-Z0-9]{0,3}\b", s) if w not in ("I", "A")}


def f1_drop_tangent(ans, question):
    ss = F1_SENT.split(ans.strip())
    if len(ss) < 2:
        return ans, []
    qs = _f1_stems(question)
    keep, log = [ss[0]], []
    for s in ss[1:]:
        if F1_MARK.match(s) and not (_f1_stems(s) & qs):
            log.append("dropped: " + s)
            continue
        keep.append(s)
    return (" ".join(keep), log) if log else (ans, [])


# ============================================================================================ A1 conv_fill
A1_PH = re.compile(r"^\s*definitions and conventions used\s*$", re.I)
A1_STOP = set("""the and for that with this from are was were which data answer based have has had not but its it's into than then
them they their there these those what when where who whom will would should could can may might must does did done each
other such only also more most very same some your you our we us any all both per one two use used using give gives
given show shows how many much whether about over under between after before because while within without upon
file files supplied record records""".split())
A1_SKIP = re.compile(r"\bevidence\b|\bmandatory\b|worked case|organiser wording|\blicen[cs]e\b|CC BY|attribution|copyright|"
                     r"\\u00|<[a-z/]|class=|href|\bdoi\b|@|https?:", re.I)
A1_CTRL = re.compile(r"[\x00-\x08\x0b-\x1f]")


def _a1_words(t):
    out = set()
    for w in re.findall(r"[a-z][a-z0-9_]{3,}", (t or "").lower()):
        if w in A1_STOP:
            continue
        out.add(w[:-1] if w.endswith("s") and len(w) > 4 else w)
    return out


def _a1_paragraphs(text):
    cur = []
    for line in text.split("\n"):
        st = line.strip()
        heading = 3 <= len(st) <= 60 and not re.search(r"[.;:,!?)]$", st)
        if not st or re.match(r"\s*(?:[-+*#=]|\d+[.)]\s)", line) or heading:
            if cur:
                yield " ".join(cur)
            cur = []
            if heading:
                yield st
                continue
        if st:
            cur.append(st)
    if cur:
        yield " ".join(cur)


def _a1_units(text):
    for para in _a1_paragraphs(text):
        para = re.sub(r"\s+", " ", para).strip()
        sents = [s.strip(" -=#") for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(])|(?<=[a-z]{3}\.)\s+(?=[a-z_]{3,}\s)", para)]
        for i, s in enumerate(sents):
            if len(s) > 230 and ";" in s:
                for cl in s.split("; "):
                    yield cl.strip()
            yield s
            if i + 1 < len(sents) and len(s) + len(sents[i + 1]) < 220:
                yield s + " " + sents[i + 1]


def _a1_ok(s):
    return len(s) >= 30 and len(s.split()) >= 6 and not A1_SKIP.search(s) and re.search(r"[a-z]{3,}", s) and not A1_CTRL.search(s)


def _a1_cut(s, n=230):
    s = re.sub(r"[\r\n|]+", " ", s).strip()
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0]


def _a1_toks(t):
    out = []
    for w in re.findall(r"[a-z][a-z0-9_]{2,}", (t or "").lower()):
        if w in A1_STOP or len(w) < 4:
            out.append(None)
            continue
        out.append(w[:-1] if w.endswith("s") and len(w) > 4 else w)
    return out


def _a1_bigrams(t):
    tk = _a1_toks(t)
    return {(a, b) for a, b in zip(tk, tk[1:]) if a and b}


def _a1_best(sid, manifest, want, used, want_bi, min_w=3, min_score=8.5, k1=1.2, bb=0.75):
    cands = [(c, s) for c in chunks_for(sid, manifest[sid]["File"]) for s in _a1_units(c.get("text", "")) if _a1_ok(s)]
    if not cands:
        return None, "", 0
    df = {}
    for _, s in cands:
        for w in _a1_words(s):
            df[w] = df.get(w, 0) + 1
    N = len(cands)
    avg = sum(len(_a1_words(s)) for _, s in cands) / N
    b = (None, "", 0)
    for c, s in cands:
        if _a1_cut(s) in used:
            continue
        ws = _a1_words(s)
        shared = want & ws
        norm = (k1 + 1) / (1 + k1 * (1 - bb + bb * len(ws) / avg))
        sc = sum(math.log(1 + N / df[w]) for w in shared) * norm + 2.0 * len(want_bi & _a1_bigrams(s))
        if len(shared) >= min_w and sc >= min_score and sc > b[2]:
            b = (c, s, sc)
    return b


def a1_conv_fill(evidence, question, answer, manifest):
    want = _a1_words(question) | _a1_words(answer)
    want_bi = frozenset(_a1_bigrams(question) | _a1_bigrams(answer))
    used = {e.split(" | ")[-1] for e in evidence}
    out, log = [], []
    for e in evidence:
        parts = e.split(" | ")
        if len(parts) < 3 or not A1_PH.match(parts[-1]) or parts[0] not in manifest:
            out.append(e); continue
        sid = parts[0]
        fname = manifest[sid]["Original_File"]
        c, s, sc = _a1_best(sid, manifest, want, used, want_bi)
        if c is None:
            out.append(e); continue
        new = f"{sid} | {fname}, {c['loc']} | {_a1_cut(s)}"
        used.add(_a1_cut(s))
        out.append(new)
        log.append(f"conv_fill {sid} -> {c['loc']}")
    return (list(dict.fromkeys(out)), log) if log else (evidence, [])


# ============================================================================================ A2 refill
A2_YEAR = re.compile(r"^(?:19|20)\d\d$")
A2_HEADER = re.compile(r"^.{0,220}?\b\d{1,3} / \d{1,3}\s+(?=[A-Z])")
A2_PCT = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s?%")
A2_QUOTED = re.compile(r"(?:^|(?<=[\s(\[]))[\'\"\u2018\u201c]([^\'\"\u2018\u2019\u201c\u201d]{20,200}?)[\'\"\u2019\u201d](?=[\s.,;:)\]]|$)")
A2_ETAL = re.compile(r"\b([A-Z][A-Za-z'\-]+)\s+et al\.")
_CHUNKS: dict = {}


def _chunks(sid, manifest):
    if sid not in _CHUNKS:
        _CHUNKS[sid] = chunks_for(sid, manifest[sid]["File"])
    return _CHUNKS[sid]


def _a2_figs_y(text, drop=frozenset()):
    from evidence_fix import NUM
    out = set()
    for m in NUM.findall(text or ""):
        v = m.replace(",", "").rstrip(".")
        if len(v.replace(".", "")) >= 2 and v != "100" and v not in drop:
            out.add(v.rstrip("0").rstrip(".") if "." in v else v)
    return out


def _a2_sents(c):
    from evidence_fix import REFLIST
    loc0 = c.get("loc", "")
    pieces = re.split(r"\[page (\d+)\]", c.get("text", ""))
    segs = [(loc0, pieces[0])] + [(f"page {pieces[i]}" if loc0.startswith("page ") else loc0, pieces[i + 1])
                                  for i in range(1, len(pieces) - 1, 2)]
    for loc, seg in segs:
        for s in re.split(r"(?<=[.;!?])\s+|\n", seg):
            s = re.sub(r"\s+", " ", re.sub(r"https?://\S+|\[page \d+\]", " ", s)).strip()
            s = A2_HEADER.sub("", s)
            if len(s) < 25 or REFLIST.search(s):
                continue
            yield loc, s


def _a2_best_fig(answer, pool, drop=frozenset()):
    from evidence_fix import _words
    figs, words = _a2_figs_y(answer, drop), _words(answer)
    best = (None, "", 0.0)
    for c in pool:
        for sl, s in _a2_sents(c):
            sf = figs & _a2_figs_y(s)
            f, w = len(sf), len(words & _words(s))
            if f < 1 or w < 3 or (f == 1 and all(A2_YEAR.match(x) for x in sf) and len(figs) > 1):
                continue
            sc = 3 * f + 0.2 * w
            if sc > best[2]:
                best = (dict(c, loc=sl), s, sc)
    return best


def _a2_best_pct(text, pool, drop=frozenset()):
    from evidence_fix import _words
    figs, words = {p for p in A2_PCT.findall(text or "") if p not in drop}, _words(text)
    best = (None, "", 0.0)
    if not figs:
        return best
    for c in pool:
        for sl, s in _a2_sents(c):
            f, w = len(figs & set(A2_PCT.findall(s))), len(words & _words(s))
            if f < 1 or w < 3:
                continue
            sc = 3 * f + 0.2 * w
            if sc > best[2]:
                best = (dict(c, loc=sl), s, sc)
    return best


def _a2_best_wd(text, pool, min_words=5):
    from evidence_fix import _words
    words = _words(text)
    best = (None, "", 0.0)
    for c in pool:
        for sl, s in _a2_sents(c):
            if len(s) < 30:
                continue
            w = len(words & _words(s))
            if w >= min_words and w > best[2]:
                best = (dict(c, loc=sl), s, w)
    return best


def _a2_norm(x):
    return re.sub(r"[^a-z0-9]+", " ", x.lower()).strip()


def _a2_best_quote(answer, pool):
    qs = [_a2_norm(q) for q in A2_QUOTED.findall(answer or "") if len(_a2_norm(q).split()) >= 4]
    if not qs:
        return (None, "", 0)
    for q in sorted(qs, key=len, reverse=True):
        for c in pool:
            for sl, s in _a2_sents(c):
                if q in _a2_norm(s):
                    w = q.split()[:3]
                    m = re.search(r"[^a-z0-9]+".join(map(re.escape, w)), s, re.I)
                    if m and m.start() > 60:
                        st = s.rfind(" ", 0, m.start() - 40) + 1
                        s = s[st:]
                    return (dict(c, loc=sl), s, len(q))
    return (None, "", 0)


def a2_refill(evidence, answer, question, context, source_ids, man):
    from evidence_fix import PLACEHOLDER, _cut
    from pipeline import is_meta
    out, changed, how = [], False, []
    for e in evidence:
        parts = [p.strip() for p in e.split("|")]
        if len(parts) < 3 or not PLACEHOLDER.match(parts[-1]) or parts[0] not in man:
            out.append(e); continue
        sid, loc = parts[0], " | ".join(parts[1:-1])
        fname = man[sid]["Original_File"]
        if is_meta(fname):
            content = [s for s in source_ids if s in man and not is_meta(man[s]["Original_File"])]
            m = A2_ETAL.search(context or "")
            if m:
                named = [s for s in content if any(m.group(1) in c["text"] for c in _chunks(s, man)[:3])]
                content = named or content
            here = []
            pool = [c for s in content for c in _chunks(s, man)]
        else:
            where = loc.split(", ", 1)[1] if ", " in loc else loc
            pool = _chunks(sid, man)
            here = [c for c in pool if c.get("loc") == where]
        drop = frozenset(re.findall(r"\b(?:19|20)\d\d\b", context or ""))
        res, tag = (None, "", 0), ""
        qres = _a2_best_quote(answer, here + [c for c in pool if c not in here])
        if qres[0] is not None:
            res, tag = qres, "quote"
        steps = [] if tag else [
            ("fig@loc", lambda P: _a2_best_fig(answer, P, drop), here), ("fig@src", lambda P: _a2_best_fig(answer, P, drop), pool),
            ("figq@loc", lambda P: _a2_best_pct(question + " " + answer, P, drop), here),
            ("figq@src", lambda P: _a2_best_pct(question + " " + answer, P, drop), pool),
            ("wd@loc", lambda P: _a2_best_wd(question + " " + answer, P), here),
            ("wd@src", lambda P: _a2_best_wd(question + " " + answer, P), pool)]
        for nm, fn, pl in steps:
            if pl:
                res = fn(pl)
                if res[0] is not None:
                    tag = nm
                    break
        c, s, sc = res
        if c is None:
            out.append(e); continue
        out.append(f"{c['sid']} | {man[c['sid']]['Original_File']}, {c['loc']} | {_cut(s)}")
        changed = True
        how.append(f"refill {tag}")
    return (list(dict.fromkeys(out)), how) if changed else (evidence, [])


# ============================================================================================ A3 source re-attribution
_RAW: dict = {}


def _a3_raw(sid, manifest):
    if sid not in _RAW:
        try:
            _RAW[sid] = (ROOT / manifest[sid]["File"]).read_text(encoding="utf-8", errors="replace")[:5_000_000]
        except Exception:
            _RAW[sid] = ""
    return _RAW[sid]


def _a3_figs(claim):
    out = set()
    for m in re.finditer(r"(?<![\w.])\d[\d,]*\.?\d*", claim):
        v = m.group(0).rstrip(".").replace(",", "")
        if len(v.replace(".", "")) >= 4 and not re.fullmatch(r"(19|20)\d\d", v):
            out.add(v)
            if "." in v:
                out.add(v.rstrip("0").rstrip("."))
    return out


def _a3_in_source(claim, sid, manifest):
    """True when every '...'-separated segment of the claim is verbatim (whitespace-normalised) in the cited source."""
    def nz(x):
        return re.sub(r"\s+", " ", x).strip()
    segs = [nz(s) for s in re.split(r"\s*(?:\.\.\.|…)\s*", claim) if len(nz(s)) >= 20]
    if not segs:
        return False
    hay = nz(_a3_raw(sid, manifest))
    try:
        hay += " " + nz(" ".join(c.get("text", "") for c in _chunks(sid, manifest)))
    except Exception:
        pass
    return all(s in hay for s in segs)


def a3_reattribute(ev, sids, manifest, rec):
    if (rec or {}).get("route") != "data":
        return ev, []
    names = {s: manifest[s]["Original_File"] for s in sids if s in manifest}
    out, log = [], []
    for e in ev:
        parts = e.split(" | ")
        if len(parts) < 3 or parts[0] not in names:
            out.append(e); continue
        sid, loc, claim = parts[0], parts[1], " | ".join(parts[2:])
        fname = names[sid]
        new_sid = None
        named = [s for s, n in names.items() if s != sid and n != fname and re.search(r"(?<![\w.])" + re.escape(n) + r"(?![\w])", claim)]
        if named and not re.search(r"(?<![\w.])" + re.escape(fname) + r"(?![\w])", claim):
            cands = {names[s] for s in named}
            if len(cands) == 1:
                lead = min(named, key=lambda s: claim.find(names[s]))
                head = re.sub(r"^\s*(?:ANSWER|YES|NO)\b\s*[:\-]?\s*", "", claim)
                if 0 <= head.find(names[lead]) < 3:
                    new_sid = lead
        twins = [s for s, n in names.items() if s != sid and n == fname]
        if new_sid is None and twins:
            fs = _a3_figs(claim)
            if fs:
                fs = {v for v in fs if len(v.replace(".", "")) >= 6}

                def score(s):
                    txt = _a3_raw(s, manifest)
                    return sum(1 for v in fs if re.search(r"(?<![\d.])" + re.escape(v) + r"(?![\d])", txt))
                sc = {s: score(s) for s in [sid] + twins}
                best = max(sc, key=sc.get)
                if best != sid and sc[sid] == 0 and sc[best] >= 2 and list(sc.values()).count(sc[best]) == 1:
                    new_sid = best
        if new_sid and _a3_in_source(claim, sid, manifest):
            new_sid = None  # the claim is the cited source's own text (e.g. a guide line A1/A2 just quoted): keep it
        if new_sid:
            newloc = loc.replace(fname, names[new_sid], 1) if fname != names[new_sid] else loc
            out.append(" | ".join([new_sid, newloc, claim]))
            log.append(f"reattrib {sid}({fname}) -> {new_sid}({names[new_sid]})")
        else:
            out.append(e)
    return (out, log) if log else (ev, [])


# ============================================================================================ A4 PDF page fix (strict)
_PAGES: dict = {}


def _a4_norm(x):
    return re.sub(r"[^a-z0-9]+", " ", x.lower()).strip()


def _a4_page_texts(sid, man):
    if sid not in _PAGES:
        d = {}
        for c in _chunks(sid, man):
            loc0 = c.get("loc", "")
            pieces = re.split(r"\[page (\d+)\]", c.get("text", ""))
            segs = [(loc0, pieces[0])] + [(f"page {pieces[i]}", pieces[i + 1]) for i in range(1, len(pieces) - 1, 2)]
            for l, t in segs:
                d[l] = d.get(l, "") + " " + _a4_norm(t)
        _PAGES[sid] = d
    return _PAGES[sid]


def a4_fix_page(evidence, man):
    out, log = [], []
    for e in evidence:
        parts = e.split(" | ")
        sid = parts[0].strip() if parts else ""
        if len(parts) < 3 or sid not in man or not man[sid]["Original_File"].lower().endswith(".pdf"):
            out.append(e); continue
        m = re.search(r"\bpage (\d+)\b", parts[1])
        segs = [_a4_norm(x) for x in re.split(r"\.\.\.|\u2026", parts[-1])]
        segs = [x for x in segs if len(x.split()) >= 4]
        if not m or not segs or sum(len(x.split()) for x in segs) < 6:
            out.append(e); continue
        pg = _a4_page_texts(sid, man)
        cited = f"page {m.group(1)}"
        if any(x in pg.get(cited, "") for x in segs):
            out.append(e); continue
        good = [l for l, t in pg.items() if l.startswith("page ") and all(x in t for x in segs)]
        if len(good) == 1:
            parts[1] = parts[1][:m.start()] + good[0] + parts[1][m.end():]
            out.append(" | ".join(parts))
            log.append(f"fix_page {cited} -> {good[0]}")
        else:
            out.append(e)
    return (out, log) if log else (evidence, [])


# ============================================================================================ entry points
def _num_tokens(s):
    return re.findall(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?", s or "")


def apply_answer(ans, question, context, rec, info=None):
    """D -> C -> E(answer) -> B -> F on the post-tighten answer. When `info` is a dict, info['ev_answer'] receives the
    text evidence_fix.fill/widen should match against: the final answer, plus the figures group C re-rounded (so a
    re-rounded figure keeps the evidence stretch of the tool value it came from)."""
    log = []
    if not ans or not any_on():
        if info is not None:
            info["ev_answer"] = ans
        return ans, log
    q, c = question or "", context or ""

    def step(rule, res):
        nonlocal ans
        new, lg = res
        if new != ans:
            log.extend(f"{rule}: {x}" for x in (lg or ["changed"]))
            ans = new
    d1_ins = []
    if on("D1"):
        step("D1", d1_companions(ans, rec, d1_ins))
    # shield D1's inserted tool spans from group C: each becomes a digit-free private-use placeholder until C is done
    masks = {}
    if on("D1"):
        d1_ins += _d1_present_spans(ans, rec)
    for i, lit in enumerate(sorted(dict.fromkeys(x for x in d1_ins if x and x in ans), key=len, reverse=True)):
        ph = "" + chr(0xE100 + i) + ""
        masks[ph] = lit
        ans = ans.replace(lit, ph)
    pre_c = ans
    if on("C1"):
        step("C1", c1_unit_precision(ans, q, c, rec))
    if on("C2"):
        step("C2", c2_unit_rounding(ans, c, q, rec))
    if on("C3"):
        step("C3", c3_tool_precision(ans, q, c, rec))
    if on("C4"):
        step("C4", c4_hectares(ans, c, q, rec))
    if on("C5"):
        step("C5", c5_pct_check(ans, c, q))
    if on("C6"):
        step("C6", c6_share(ans, c, q))
    if ans != pre_c and on("C2"):  # C2's tidy also after a figure an earlier C rule already re-rounded
        step("C2", (c2_tidy(ans), ["tidy self-reference"]))
    post_c = ans
    for ph, lit in masks.items():
        ans = ans.replace(ph, lit)
    if on("E1"):
        step("E1", e1_per_unit(ans, q, rec))
    if on("E2"):
        step("E2", e2_length_units(ans, q, c, rec))
    if on("E3"):
        step("E3", e3_time_unit(ans, q, c, rec))
    if on("E4"):
        step("E4", e4_leak_answer(ans))
    if on("B1"):
        step("B1", b1_explicit_no(ans, q))
    if on("B2"):
        step("B2", b2_lead_clause_no(ans, q))
    if on("B3"):
        step("B3", b3_yes_flip(ans, q))
    if on("B4"):
        step("B4", b4_later_no(ans, q))
    if on("F1"):
        step("F1", f1_drop_tangent(ans, q))
    if info is not None:
        lost = [t for t in _num_tokens(pre_c) if t not in set(_num_tokens(post_c))] if post_c != pre_c else []
        info["ev_answer"] = ans + (" (" + " ".join(dict.fromkeys(lost)) + ")" if lost else "")
    return ans, log


def apply_evidence(ev, ans, question, context, source_ids, manifest, rec):
    """A (conv_fill -> refill -> re-attribution -> page fix) then E4's control-character strip, on the evidence lines
    built by evidence_fix.fill/widen for the final answer."""
    log = []
    if not ev or not any_on():
        return ev, log
    q, c = question or "", context or ""

    def step(rule, res):
        nonlocal ev
        new, lg = res
        if new != ev:
            log.extend(f"{rule}: {x}" for x in (lg or ["changed"]))
            ev = new
    if on("A1"):
        step("A1", a1_conv_fill(ev, q, ans or "", manifest))
    if on("A2"):
        step("A2", a2_refill(ev, ans or "", q, c, source_ids or [], manifest))
    if on("A3"):
        step("A3", a3_reattribute(ev, source_ids or [], manifest, rec))
    if on("A4"):
        step("A4", a4_fix_page(ev, manifest))
    if on("E4"):
        step("E4", e4_ctrl_evidence(ev))
    return ev, log
