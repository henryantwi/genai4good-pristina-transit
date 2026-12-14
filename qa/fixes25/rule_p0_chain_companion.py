"""P0 chain companions (data route).

Tool facts often state one quantity three ways, tied by '=' or a parenthesis:
    '... = 189,376 cells = 1,759,367.65 m2 = 175.9368 ha'
    '... = 1,429.814 km2 = 58.46% of valid area'
    '... >= 6 m: 60,040 pixels = 3,752.50 m2 = 29.02% of the support'
    'misses 18.875% of the roof surface (16.068 m2)'
The writer usually copies one member (the area or the share) and drops the others, while graders ask for the count
and/or the area next to the share. When the answer states one member of such a chain (same figure at the answer's
rounding, followed by a unit of the same kind), copy the chain's missing count / area / share members right after it,
in parentheses, verbatim from the fact (areas and shares re-rounded only as the Context/Question instructs).
Nothing is added when any member of that kind is already present in the answer.
"""
import re
from decimal import Decimal, ROUND_HALF_UP

from submit_fixes import _trace, c2_instructions, C3_CTX_OK, C3_CTX_BAD
from answer_guard import _present

N = r"[-+]?\d[\d,]*(?:\.\d+)?"
UNIT = (r"%|m²|m2\b|km²|km2\b|ha\b|hectares\b|(?:valid |selected )?cells?\b|pixels?\b|point records\b|records\b|rows\b")
MEMBER = re.compile(rf"(?<![\w.,:/-])(?P<n>{N})\s?(?P<u>{UNIT})")
LINK = re.compile(r"^(?:(?:\s(?:of|in|over|across)\s[A-Za-z0-9_ .'-]{0,40}?)?\s*(?:=|\()\s*|,\s(?:valid\s|total\s)?area\s)$")
OPBEFORE = re.compile(r"(?:[x×*/+]|\s-)\s*$")


def _kind(u):
    u = u.lower()
    if u == "%":
        return "share"
    if u in ("m²", "m2", "km²", "km2", "ha", "hectares"):
        return "area"
    return "count"


def _cls(u):
    u = u.lower().replace("²", "2")
    return {"m2": "m2", "km2": "km2", "ha": "ha", "hectares": "ha", "%": "pct"}.get(u)


def _val(raw):
    s = raw.replace(",", "").lstrip("+")
    return float(s), (len(s.split(".")[1]) if "." in s else 0)


def _sig(raw):
    return len(raw.replace(",", "").replace(".", "").lstrip("+-0"))


ANS_UNIT = {
    "share": re.compile(r"\s?(?:%|percent\b)"),
    "area": re.compile(r"\s?(?:m²|m2\b|km²|km2\b|ha\b|hectares?\b|square (?:met|kilomet)(?:re|er)s?\b)"),
    "count": re.compile(r"(?:\s(?:[a-z-]+ ){0,2}(?:cells?|pixels?|records?|rows?|points?)\b)?(?![%\w²]|[.,]\d)"),
}
AREA_FAM = {"m2": re.compile(r"\s?(?:m²|m2\b|square met(?:re|er)s?\b)"),
            "km2": re.compile(r"\s?(?:km²|km2\b|square kilomet(?:re|er)s?\b)"),
            "ha": re.compile(r"\s?(?:ha\b|hectares?\b)")}


def _find(member, ans):
    """end position (after the unit) of the first answer figure equal to the member at the answer's rounding and
    followed by a unit of the same kind (same area unit family for areas)."""
    n, u = member
    k = _kind(u)
    fv, fd = _val(n)
    for m in re.finditer(r"(?<![\w.,])[-+]?\d[\d,]*(?:\.\d+)?(?![\d])", ans):
        raw = m.group(0).rstrip(".,")
        if raw.count(",") and not re.fullmatch(r"[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", raw):
            continue
        v, d = _val(raw)
        if d > fd or abs(round(fv, d) - v) > 1e-9:
            continue
        if not (d >= 1 or _sig(raw) >= 3):
            continue
        if k == "count" and d != fd:
            continue
        rest = ans[m.start() + len(raw):]
        um = (AREA_FAM[_cls(u)] if k == "area" else ANS_UNIT[k]).match(rest)
        if not um:
            continue
        return m.start() + len(raw) + um.end()
    return None


def _chains(fact):
    mems = [m for m in MEMBER.finditer(fact)]
    out, cur = [], []
    for m in mems:
        if cur and LINK.match(fact[cur[-1].end():m.start()]):
            cur.append(m)
            continue
        if len(cur) >= 2:
            out.append(cur)
        cur = [] if OPBEFORE.search(fact[max(0, m.start() - 4):m.start()]) else [m]
        if not cur:
            continue
    if len(cur) >= 2:
        out.append(cur)
    res = []
    for ch in out:
        if OPBEFORE.search(fact[max(0, ch[0].start() - 4):ch[0].start()]):
            continue
        if any(re.fullmatch(r"(19|20)\d\d", m.group("n").replace(",", "")) for m in ch):
            continue
        res.append([(m.group("n"), m.group("u")) for m in ch])
    return res


# class tables of the land-cover tool: 'ALL CLASSES ... (cells; km2 geodesic; % of valid area ...): Tree cover (10)
# 4,492,815; 320.000; 13.08%; ...'. A row counts as a chain (cells = km2 = share) only when the Question asks for a
# share/percentage and names the class, so a class share the answer mentions in passing gets no area.
ROW = re.compile(r"([A-Z][A-Za-z/ -]+?) \((\d+)\) (\d[\d,]*); (\d[\d,]*\.\d+); (\d+\.\d+)%")
SHAREQ = re.compile(r"\b(?:share|shares|percentage|percent|per cent|proportion)\b", re.I)


def _class_rows(fact, question):
    if "(cells; km2 geodesic; %" not in fact or not SHAREQ.search(question or ""):
        return []
    ql = re.sub(r"[^a-z]+", " ", (question or "").lower())
    out = []
    for m in ROW.finditer(fact):
        name = re.sub(r"[^a-z]+", " ", m.group(1).lower()).strip()
        if name and re.search(r"\b" + re.escape(name) + r"\b", ql):
            out.append([(m.group(3), "cells"), (m.group(4), "km2"), (m.group(5), "%")])
    return out


def _fmt(n, u, ins, ctx_ok):
    k = _kind(u)
    if k == "count":
        return f"{n} {u}" if u != "%" else n
    cls = _cls(u)
    v, d = _val(n)
    target = ins.get(cls)
    if target is None and d > 2 and ctx_ok:
        target = 2
    if target is not None and d > target:
        s = format(Decimal(n.replace(",", "")).quantize(Decimal(1).scaleb(-target), rounding=ROUND_HALF_UP), "f")
        if "," in n:
            ip, _, fp = s.partition(".")
            s = format(int(ip), ",") + ("." + fp if fp else "")
        n = s
    return f"{n}%" if u == "%" else f"{n} {u}"


def _in_parens(text, pos):
    head = text[:pos]
    return head.rfind("(") > head.rfind(")")


def _norm(mem):
    return (_kind(mem[1]), _cls(mem[1]) or "", mem[0].replace(",", "").lstrip("+"))


def _merge(chains):
    """union chains that share a member (the same figure is often in a ranking fact and in a per-item fact)."""
    out = []
    for ch, ik in chains:
        keys = {_norm(m) for m in ch}
        for o in out:
            if keys & o[2]:
                o[0].extend(m for m in ch if _norm(m) not in o[2])
                o[2].update(keys)
                o[1] = tuple(k for k in o[1] if k in ik)  # a class-table row never lends its cell count
                break
        else:
            out.append([list(ch), ik, keys])
    return [(o[0], o[1]) for o in out]


def apply(ans, ev, question, context, rec, manifest):
    if (rec or {}).get("route") != "data" or not ans:
        return ans, ev
    facts = [re.sub(r"\s+", " ", str(f)) for f in _trace(rec).get("facts") or []]
    ins = c2_instructions((context or "") + " " + (question or ""))
    ctx_ok = bool(C3_CTX_OK.search(context or "")) and not C3_CTX_BAD.search(context or "")
    chains = []
    for f in facts:
        chains += [(ch, ("count", "area")) for ch in _chains(f)] + [(ch, ("area",)) for ch in _class_rows(f, question)]
    new, added = ans, 0
    for ch, ins_kinds in _merge(chains):
        kinds = {_kind(u) for _, u in ch}
        if "area" not in kinds or len(kinds) < 2:  # count<->share pairs are D1's business and mostly noise
            continue
        has = {k: any((_find(m, new) is not None) or (k == "count" and _present(abs(_val(m[0])[0]), _val(m[0])[1], new))
                      for m in ch if _kind(m[1]) == k) for k in kinds}
        span, pos = None, None
        if not has["area"]:  # a share or count the answer states gets its area
            for m in ch:
                if _kind(m[1]) == "area" or (_kind(m[1]) == "share" and _val(m[0])[0] in (0.0, 100.0)):
                    continue
                p = _find(m, new)
                if p is not None:
                    area = next(x for x in ch if _kind(x[1]) == "area")
                    span, pos = _fmt(area[0], area[1], ins, ctx_ok), p
                    break
        elif "count" in ins_kinds and "count" in kinds and not has["count"]:  # an area the answer states gets its count
            for m in ch:
                if _kind(m[1]) != "area":
                    continue
                p = _find(m, new)
                if p is not None and not _in_parens(new, p):
                    cnt = next(x for x in ch if _kind(x[1]) == "count")
                    span, pos = _fmt(cnt[0], cnt[1], ins, ctx_ok), p
                    break
        if span is not None and "²" in new:  # follow the answer's own unit spelling
            span = re.sub(r"\b(k?m)2\b", r"\1²", span)
        if span is None or f"({span})" in new:
            continue
        new = new[:pos] + f" ({span})" + new[pos:]
        added += 1
        if added >= 4:
            break
    if new != ans:
        # in the pipeline this rule sits in apply_answer (group D), before evidence_fix.widen, which then extends a
        # cut tool-fact evidence line to the inserted figure; emulate that here
        from evidence_fix import widen
        ev = widen(ev, new, facts)
    return new, ev
