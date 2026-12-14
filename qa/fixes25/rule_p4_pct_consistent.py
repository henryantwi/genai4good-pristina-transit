"""P4 rule: 'which count / denominator is consistent with the printed P%' - check the answer's claim by arithmetic.

Trigger: the question asks for a count (numerator) or a denominator that "is consistent with" one or more printed
percentages it quotes. The answer's claimed figure (first non-percentage number after 'consistent' in the sentence that
states it) is checked against the percentages using the other whole numbers the answer and question themselves give.
If the claim fails and exactly one candidate satisfies every percentage, the claimed number is replaced in that
sentence and the checking division is appended (computed from the answer's own figures). No sources, no references.
"""
import re
import readers

NUM = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(?![\d])")
PCT = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s?%")
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
Q_COUNT = re.compile(r"\b(?:count|numerator|number)\s+(?:is|would be|could be)?\s*consistent with\b", re.I)
Q_DEN = re.compile(r"\bdenominator\s+(?:is|would be|could be)?\s*consistent with\b", re.I)


def _pcts(q):
    out = []
    for m in PCT.finditer(q):
        s = m.group(1)
        out.append((float(s), len(s.split(".")[1]) if "." in s else 0))
    return list(dict.fromkeys(out))


def _ints(text):
    """Whole numbers stated in text (not percentages, not decimals, not years)."""
    out = []
    for m in NUM.finditer(text):
        if m.group(2) is not None:
            continue
        tail = text[m.end():m.end() + 2]
        if tail.lstrip().startswith("%"):
            continue
        v = int(m.group(1).replace(",", ""))
        if v < 2 or (1900 <= v <= 2100 and "," not in m.group(1)):
            continue
        out.append(v)
    return sorted(set(out))


def _ok(k, d, p, dec):
    return d > 0 and 0 <= k <= d and abs(100.0 * k / d - p) <= 0.5 * 10 ** -dec + 1e-9


def _fmt(v, comma):
    return f"{v:,}" if comma and v >= 1000 else str(v)


def _pc(k, d, dec):
    return f"{100.0 * k / d:.{dec}f}%"


def _claim(ans, noun):
    sents = SENT.split(ans.strip())
    for i, s in enumerate(sents):
        m = re.search(r"\bconsistent\b", s, re.I)
        if not m or not re.search(noun, s, re.I):
            continue
        for n in NUM.finditer(s, m.end()):
            if n.group(2) is not None or s[n.end():n.end() + 2].lstrip().startswith("%"):
                continue
            return sents, i, n
    return None


_cache = {}


def _sents(sid, manifest):
    if sid not in _cache:
        out = []
        try:
            for c in readers.chunks_for(sid, manifest[sid]["File"]):
                t = re.sub(r"\s+", " ", str(c.get("text", "")))
                if t.startswith("TABLE ROWS"):
                    continue
                out += [(c.get("loc", ""), x.strip()) for x in re.split(r"(?<=[.!?])\s+(?=[A-Z])", t) if 20 <= len(x) <= 300]
        except Exception:
            pass
        _cache[sid] = out
    return _cache[sid]


def _ev_add(ev, figs, question, manifest, cap=2):
    """Verbatim source sentences carrying figures of the check that no evidence line carries yet."""
    sids = [x for x in dict.fromkeys(e.split(" | ")[0].strip() for e in ev) if x in manifest]
    qw = set(re.findall(r"[a-z]{4,}", question.lower()))
    add = []
    for f in figs:
        pat = re.compile(r"(?<![\d.,])" + re.escape(f) + r"(?![\d]|[.,]\d)")
        if any(pat.search(e.split(" | ", 2)[-1]) for e in ev + add):
            continue
        best = None
        for sid in sids:
            for loc, t in _sents(sid, manifest):
                if pat.search(t) and " | " not in t and re.search(r"[.!?)]$", t):
                    sc = len(qw & set(re.findall(r"[a-z]{4,}", t.lower()))) + \
                        2 * sum(1 for g in figs if g != f and re.search(r"(?<![\d.,])" + re.escape(g) + r"(?![\d]|[.,]\d)", t))
                    if best is None or sc > best[0]:
                        best = (sc, f"{sid} | {manifest[sid].get('Original_File') or sid}, {loc} | {t}")
        if best and best[1] not in add:
            add.append(best[1])
        if len(add) >= cap:
            break
    return ev + add


def apply(ans, ev, question, context, rec, manifest):
    q = question or ""
    is_count, is_den = bool(Q_COUNT.search(q)), bool(Q_DEN.search(q))
    if not ans or is_count == is_den:
        return ans, ev
    pcts = _pcts(q)
    if not pcts:
        return ans, ev
    got = _claim(ans, r"\bcount\b|\bnumber\b|\bnumerator\b" if is_count else r"\bdenominator\b")
    if not got:
        return ans, ev
    sents, i, n = got
    claimed = int(n.group(1).replace(",", ""))
    cands = sorted(set(_ints(ans) + _ints(q)))
    comma = "," in ans or claimed >= 10000
    out_dec = max(2, max(d for _, d in pcts))

    if is_count:
        def assign(N, pool):
            # each printed percentage needs its own denominator from the pool
            used, pairs = set(), []
            for p, dec in pcts:
                ds = [d for d in pool if d not in used and d != N and _ok(N, d, p, dec)]
                if len(ds) != 1:
                    return None
                used.add(ds[0])
                pairs.append(ds[0])
            return pairs
        if len(pcts) < 2 or assign(claimed, cands):
            return ans, ev
        dens = cands
        top = max(dens) if dens else 0
        sols = [(N, assign(N, dens)) for N in range(1, top + 1)]
        sols = [(N, ds) for N, ds in sols if ds]
        if len(sols) != 1:
            return ans, ev
        N, ds = sols[0]
        check = "; ".join(f"{_fmt(N, comma)}/{_fmt(d, comma)} = {_pc(N, d, out_dec)}" for d in ds)
        new_val = N
    else:
        if len(pcts) != 1:
            return ans, ev
        p, dec = pcts[0]
        if any(_ok(k, claimed, p, dec) for k in cands if k != claimed):
            return ans, ev
        sols = [(d, k) for d in cands for k in cands if k != d and _ok(k, d, p, dec)]
        if len({d for d, _ in sols}) != 1 or len(sols) != 1:
            return ans, ev
        d, k = sols[0]
        check = f"{_fmt(k, comma)}/{_fmt(d, comma)} = {_pc(k, d, out_dec)}, whereas {_fmt(k, comma)}/{_fmt(claimed, comma)} = {_pc(k, claimed, out_dec)}"
        new_val = d

    s = sents[i]
    s = s[:n.start()] + _fmt(new_val, comma or "," in n.group(0)) + s[n.end():]
    s = re.sub(r"([.!?]?)$", lambda m: f" ({check})" + (m.group(1) or "."), s, count=1)
    sents[i] = s
    figs = [x for x in re.findall(r"\d[\d,]*(?:\.\d+)?", check)]
    figs = [f"{float(p):.{d}f}" for p, d in pcts] + [x for x in figs if "." not in x]
    return " ".join(sents), _ev_add(list(ev), list(dict.fromkeys(figs)), q, manifest)
