"""Exact facts from small annual series keyed by period labels ('1978/1979', '17/18') with descriptive column headers
('Energy (kWh) sold', 'Percent loss (%)', 'Number of customers').

The question names periods and columns in words; facts give the cells (with worksheet cell references), changes between
periods, extremes, combined totals over a period range, threshold screens and simple relations between two columns.
Percent columns stored as fractions are shown both ways; blank cells stay blank; formula cells are evaluated."""
import re
from functools import lru_cache

LABEL = re.compile(r"^\s*(\d{2}|\d{4})\s*/\s*(\d{2}|\d{4})\s*$")
STOP = {"of", "the", "per", "in", "at", "and", "a", "to", "by", "for", "kwh", "kva", "year", "average", "number", "percent", "growth"}


def _stem(w):
    w = w.lower()
    for suf in ("ings", "ing", "ed", "es", "s"):
        if len(w) > 4 and w.endswith(suf):
            return w[: -len(suf)]
    return w


ALIAS = {"sales": "sold", "sale": "sold", "sell": "sold", "selling": "sold", "purchases": "purchased", "purchase": "purchased",
         "accounts": "customers", "account": "customers", "peak": "maximum", "households": "customers"}


def _words(s):
    return [_stem(ALIAS.get(w.lower(), w)) for w in re.findall(r"[A-Za-z]+", str(s))]


def _full(lab):
    """'17/18' -> '2017/2018'; '1978/1979' unchanged."""
    m = LABEL.match(str(lab))
    if not m:
        return str(lab)
    a, b = m.groups()
    if len(a) == 2:
        a = ("19" if int(a) > 50 else "20") + a
    if len(b) == 2:
        b = ("19" if int(b) > 50 else "20") + b
    return f"{a}/{b}"


@lru_cache(maxsize=8)
def load(path: str):
    """(label, header list, rows [(label, {header: value}, row number)], formulas {(row, header): text}, extent)"""
    import openpyxl
    wbv = openpyxl.load_workbook(path, data_only=True)
    wbf = openpyxl.load_workbook(path, data_only=False)
    ws, wf = wbv.worksheets[0], wbf.worksheets[0]
    vals = [list(r) for r in ws.iter_rows(values_only=True)]
    fml = [list(r) for r in wf.iter_rows(values_only=True)]
    head = [str(h).strip() if h is not None else "" for h in vals[0]]
    ncol = max(i for i, h in enumerate(head) if h) + 1
    rows, formulas = [], {}
    for i, r in enumerate(vals[1:], start=2):
        lab = r[0]
        if lab is None or not LABEL.match(str(lab)):
            continue
        d = {}
        for j in range(1, ncol):
            v, f = r[j] if j < len(r) else None, fml[i - 1][j] if j < len(fml[i - 1]) else None
            if isinstance(f, str) and f.startswith("="):
                formulas[(i, head[j])] = f
                if v is None:
                    v = _eval(f, fml, head)
            d[head[j]] = v
        rows.append((str(lab).strip(), d, i))
    return head[:ncol], rows, formulas, ws.dimensions


def _eval(f, fml, head):
    """=(B42-B41)/B41 style formulas over plain numeric cells."""
    def cell(m):
        col = ord(m.group(1)) - 65
        v = fml[int(m.group(2)) - 1][col]
        return repr(float(v)) if isinstance(v, (int, float)) else "None"
    expr = re.sub(r"\$?([A-Z])\$?(\d+)", cell, f[1:])
    if "None" in expr or not re.fullmatch(r"[\d.eE+\-*/() ]+", expr):
        return None
    try:
        return eval(expr, {"__builtins__": {}}, {})
    except Exception:
        return None


def is_period(path: str) -> bool:
    if not path.lower().endswith((".xlsx", ".xlsm")):
        return False
    try:
        head, rows, _, _ = load(path)
        return len(rows) >= 5 and re.search(r"year|period", head[0], re.I) is not None
    except Exception:
        return False


def _col_letter(head, h):
    return chr(65 + head.index(h))


def _is_pct(h, rows):
    vs = [d.get(h) for _, d, _ in rows if isinstance(d.get(h), (int, float))]
    return bool(re.search(r"percent|%|factor", h, re.I)) and vs and max(abs(v) for v in vs) <= 1.5


def _hu(x, nd=2, scale=1):
    """HALF_UP to nd decimals with thousands separators, from the value as written (x scale exactly): 2.345 -> 2.35, not 2.34."""
    from decimal import Decimal, ROUND_HALF_UP
    v = Decimal(repr(float(x))) * scale
    if v and len(v.as_tuple().digits) >= 16:  # binary noise of a sum/product (2999.7449999999997): 15 significant digits first
        v = v.quantize(Decimal(1).scaleb(v.adjusted() - 14))
    return f"{v.quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP):,}"


def _fmt(v, pct=False):
    if v is None:
        return "blank (no value)"
    if isinstance(v, str):
        return v
    if pct:
        return f"{_hu(v, 4, 100)}% (the cell stores the fraction {v:.10g})"
    return _hu(v) if isinstance(v, float) and v != int(v) else f"{v:,.0f}"


def _match_cols(q, head):
    """columns whose distinctive words appear in the question, best first."""
    qw = set(_words(q))
    qs = " ".join(_words(q))
    out = []
    generic = {"energy", "monthly", "load", "factor", "system", "power", "total", "value"}
    allw = [w for h in head[1:] for w in set(_words(h)) if w not in STOP]
    for h in head[1:]:
        hw = [w for w in _words(h) if w not in STOP]
        if not hw:
            continue
        hits = sum(1 for w in hw if w in qw or _stem(w) in qw)
        uniq = any(w in qw and w not in generic and allw.count(w) == 1 for w in hw)
        if hits == len(hw) or (hits >= 2 and hits >= len(hw) / 2) or uniq:
            out.append((hits / len(hw) + (0.5 if "growth" in h.lower() and "growth" in qs else 0) -
                        (0.6 if "growth" in h.lower() and "growth" not in qs else 0), h))
    out.sort(key=lambda x: -x[0])
    res = [h for s, h in out if s > 0]
    if re.search(r"growth|stored fraction|published (?:growth|percentage)", q, re.I):  # 'Percent growth' columns follow the column they describe
        for h in list(res):
            i = head.index(h)
            if i + 1 < len(head) and set(_words(head[i + 1])) <= {"percent", "growth", "energy"} and head[i + 1] not in res:
                res.insert(res.index(h) + 1, head[i + 1])
    return res


def facts(books, question: str, context: str):
    q = question
    lead, out = [], []
    cellvals = []
    qmul = re.sub(r"100\s*(?:\u00d7|x|\*)", " ", q)
    qlabels = re.findall(r"\b(\d{2,4}\s*/\s*\d{2,4})\b", q)
    for label, path in books:
        head, rows, formulas, dims = load(path)
        bylab = {lab: (d, i) for lab, d, i in rows}
        byfull = {_full(lab): lab for lab, _, _ in rows}
        cols = _match_cols(q, head)
        labs = []
        exact_any = any(re.sub(r"\s", "", x) in {l for l, _, _ in load(pp)[1]} for _, pp in books for x in qlabels)
        for x in qlabels:
            x = re.sub(r"\s", "", x)
            lab = x if x in bylab else (byfull.get(_full(x)) if (not exact_any or re.search(r"\bmatch", q, re.I)
                                                                  or (len(x) > 5 and cols)) else None)
            if lab and lab not in labs:
                labs.append(lab)
        if not cols and len(head) == 2 and labs:
            cols = [head[1]]
        pct = {h: _is_pct(h, rows) for h in head[1:]}
        # ---- populated records, extent --------------------------------------------------------------------------
        cal_q = re.search(r"calendar|january|december|financial year|fiscal|\binterval\b|month boundar|start(?:s|ing)? and end", q, re.I)
        if re.search(r"how many (?:period )?records|populated|period labels|longer than|records are supplied|first and last|"
                     r"\b(?:final|last|latest|most recent|earliest|first|end(?:ing)?|opening|closing)\s+(?:\w+\s+)?"
                     r"(?:records?|periods?|rows?|labels?|entr(?:y|ies)|years?)\b|\b(?:span|extent|cover)", q, re.I) or cal_q:
            (lead if cols else out).append((f"{label}: {len(rows)} populated period records (worksheet rows {rows[0][2]}-{rows[-1][2]}); first period label "
                         f"'{rows[0][0]}' (cell A{rows[0][2]}), last (final) period label '{rows[-1][0]}' (cell A{rows[-1][2]}); "
                         f"sheet extent {dims} includes empty formatted rows/columns; columns: "
                         + "; ".join(f"{_col_letter(head, h)} = '{h}'" for h in head), label))
        # ---- split-year labels vs calendar years ---------------------------------------------------------------------
        k = 0 if re.search(r"\b(?:first|earliest|opening)\b", q, re.I) and not re.search(r"\b(?:final|last|latest|most recent)\b", q, re.I) else -1
        # several workbooks: the calendar-year fact goes to the one(s) whose chosen record spans a year the question names
        qyears = set(re.findall(r"\b(?:19|20)\d{2}\b", q))
        span_books = [lb for lb, pp in books if cal_q and load(pp)[1] and qyears & set(_full(str(load(pp)[1][k][0])).split("/"))]
        if cal_q and rows and (not span_books or label in span_books):
            lab, _, i = rows[k]
            a, b = _full(lab).split("/") if LABEL.match(str(lab)) else (lab, lab)
            months = [c for c in head if re.search(r"january|february|march|april|\bmay\b|june|july|august|september|october|"
                                                   r"november|december", c, re.I)]
            split = a != b
            if split:
                txt = (f"{'FIRST' if k == 0 else 'FINAL'} RECORD of {label} is labelled '{lab}' (worksheet row {i}, cell A{i}): a SPLIT-YEAR "
                       f"period label naming two calendar years ({a} and {b}), not a single calendar year; the workbook "
                       + (f"headers mention months ({', '.join(months)})" if months else "does not state which months the label covers")
                       + " - a January-to-December (calendar-year) interval is not documented by the label; only a dictionary or "
                         "catalogue line that defines the period's start and end months could establish it")
                yn = re.search(r"(?:^|[.?!,;:]\s*|\b(?:and|but|so)\s+)(?:can|may|could|should|is|are|does|do|would)\s+"
                               r"(?:i|we|it|this|that|these|those|they|the|one)\b", q, re.I)
                if yn and re.search(r"calendar|january", q, re.I):
                    txt = (f"ANSWER: NO - the {'first' if k == 0 else 'final'} record is labelled '{lab}', a split-year period spanning "
                           f"{a} and {b}, so it cannot simply be called calendar year {b} with a known January-to-December interval. " + txt)
                lead.insert(0, (txt, label))
        # ---- range 'A through B' combined -------------------------------------------------------------------------
        rng = re.search(r"(\d{2,4}/\d{2,4})\s*(?:through|until|\u2013|-)\s*(\d{2,4}/\d{2,4})", q) or (
            re.search(r"combined|in total|altogether", q, re.I) and re.search(r"(\d{2,4}/\d{2,4})\s*to\s*(\d{2,4}/\d{2,4})", q))
        if rng and len(labs) >= 2:
            a, b = (re.sub(r"\s", "", x) for x in rng.groups())
            a, b = (x if x in bylab else byfull.get(_full(x)) for x in (a, b))
            if a in bylab and b in bylab:
                ia, ib = [l for l, _, _ in rows].index(a), [l for l, _, _ in rows].index(b)
                sel = rows[ia:ib + 1]
                pur = next((h for h in head if re.search(r"purchas", h, re.I) and not pct[h]), None)
                sold = next((h for h in head if re.search(r"\bsold\b", h, re.I) and not pct[h]), None)
                loss = next((h for h in head if re.search(r"loss", h, re.I)), None)
                if pur and sold:
                    P = sum(d[pur] for _, d, _ in sel)
                    S = sum(d[sold] for _, d, _ in sel)
                    txt = (f"COMBINED {a} THROUGH {b} ({len(sel)} periods): total {pur} = {_hu(P)}; total {sold} = {_hu(S)}; "
                           f"(purchases - sales) / purchases = {100 * (P - S) / P:.4f}%")
                    if loss:
                        lv = [d[loss] for _, d, _ in sel if isinstance(d[loss], (int, float))]
                        txt += (f"; simple average of the {len(lv)} reported '{loss}' values = {100 * sum(lv) / len(lv):.4f}% "
                                f"(values {', '.join(f'{100 * v:.4f}%' for v in lv)}); difference combined - simple average = "
                                f"{100 * (P - S) / P - 100 * sum(lv) / len(lv):+.4f} percentage points")
                    lead.insert(0, (txt, label))
        # ---- cells for the named periods -------------------------------------------------------------------------
        show = cols or [h for h in head[1:]]
        for lab in labs:
            d, i = bylab[lab]
            cells = []
            for h in show:
                c = f"{_col_letter(head, h)}{i}"
                f = formulas.get((i, h))
                cells.append(f"{h} (cell {c}) = {_fmt(d.get(h), pct[h])}" + (f" [formula {f}]" if f else ""))
            lead.append((f"PERIOD {lab} ({label}, worksheet row {i}): " + "; ".join(cells), label))
            blanks = [h for h in show if d.get(h) is None]
            if blanks and re.search(r"blank|zero|empty|missing", q, re.I):
                lead.insert(0, (f"PERIOD {lab}: BLANK CELLS, NOT ZERO: " + "; ".join(f"{h} (cell {_col_letter(head, h)}{i}) is blank (no value)"
                                                                        for h in blanks)
                                + ". Reported values: " + "; ".join(f"{h} = {_fmt(d.get(h), pct[h])}" for h in show if h not in blanks),
                                label))
            avg = [h for h in show if re.search(r"\baverage\b|\bmean\b", h, re.I) and isinstance(d.get(h), float) and d[h] != int(d[h])]
            if avg and re.search(r"fraction|decimal|unique households|invalid|whole number|count of", q, re.I):
                h = avg[0]
                lead.insert(0, (f"PERIOD {lab}: {h} = {_hu(d[h])} (two decimals). The column header calls it an AVERAGE per year, so a "
                                f"fractional value is expected and does not make the figure invalid; but it is an average of claims, not a "
                                f"count of unique households (the source does not say how households map to claims)", label))
            # relations between two matched value columns in one period
            num = [h for h in show if isinstance(d.get(h), (int, float)) and not pct[h]]
            if len(num) >= 2 and re.search(r"\bper \w", q, re.I):
                a, b = num[0], num[1]
                lead.append((f"PERIOD {lab}: {a} per {b} = {_fmt(d[a])} / {_fmt(d[b])} = {d[a] / d[b]:,.4f}", label))
            if len(num) >= 2 and re.search(r"\u00d7|multipl|\btimes\b", qmul):
                pc = [h for h in show if pct[h] and isinstance(d.get(h), (int, float))]
                if pc:
                    a = num[0]
                    lead.insert(0, (f"PERIOD {lab}: {a} x {pc[0]} = {_fmt(d[a])} x {d[pc[0]]:.10g} = {_hu(d[a] * d[pc[0]])}", label))
            elif num and re.search(r"\u00d7|multipl|\btimes\b", qmul):
                pc = [h for h in show if pct[h] and isinstance(d.get(h), (int, float))]
                if pc:
                    a = num[0]
                    lead.insert(0, (f"PERIOD {lab}: {a} x {pc[0]} = {_fmt(d[a])} x {d[pc[0]]:.10g} = {_hu(d[a] * d[pc[0]])}", label))
            cellvals.append((_full(lab), label, {h: d.get(h) for h in show}))
            if len(labs) == 1 and re.search(r"consecutive|previous|preceding|unchanged|exactly|growth|zero", q, re.I):
                k = [l for l, _, _ in rows].index(lab)
                if k > 0:
                    pl, pd_, pi = rows[k - 1]
                    ch = [f"{h}: {_fmt(pd_.get(h), pct[h])} (cell {_col_letter(head, h)}{pi}) -> {_fmt(d.get(h), pct[h])}"
                          + (f"; change {'+' if d[h] >= pd_[h] else ''}{_hu(d[h] - pd_[h])}" if isinstance(d.get(h), (int, float)) and isinstance(pd_.get(h), (int, float))
                             and not pct[h] else "") for h in show]
                    key = [f"{h} {pd_[h]:,.0f} -> {d[h]:,.0f}: change {d[h] - pd_[h]:+,.0f}"
                           + (" (NOT exactly unchanged)" if d[h] != pd_[h] else " (exactly unchanged)")
                           for h in show if not pct[h] and isinstance(d.get(h), (int, float)) and isinstance(pd_.get(h), (int, float))]
                    lead.insert(0, ((f"ANSWER: {'; '.join(key)}. " if key else "") + f"PREVIOUS PERIOD {pl} -> {lab}: " + "; ".join(ch), label))
                else:
                    lead.append((f"PERIOD {lab} is the FIRST record in {label}: there is no preceding period in the workbook to "
                                 f"recompute its growth from", label))
            lossc = next((h for h in head if re.search(r"loss", h, re.I)), None)
            pur = next((h for h in head if re.search(r"purchas", h, re.I) and not pct[h]), None)
            sold = next((h for h in head if re.search(r"\bsold\b", h, re.I) and not pct[h]), None)
            if lossc and pur and sold and re.search(r"loss|not sold|gap", q, re.I) and isinstance(d.get(pur), (int, float)):
                calc = 100 * (d[pur] - d[sold]) / d[pur]
                pub = d.get(lossc)
                pubp = 100 * pub if isinstance(pub, (int, float)) and abs(pub) < 1.5 else pub
                pub2 = _hu(pub, 2, 100) if isinstance(pub, (int, float)) and abs(pub) < 1.5 else (
                    _hu(pub) if isinstance(pub, (int, float)) else None)
                lead.insert(0, (f"PERIOD {lab} LOSS CHECK: PUBLISHED loss = {pub2 if pub2 is not None else pubp}% (cell stores the fraction {pub}); COMPUTED "
                             f"100 x (purchased - sold) / purchased = {_hu(calc)}% ("
                             + ("the same to two decimals" if pub2 is not None and pub2 == _hu(calc) else
                                "DIFFERENT to two decimals - keep the published source figure")
                             + f"); detail: 100 x ({_hu(d[pur])} - {_hu(d[sold])}) / {_hu(d[pur])} = {calc:.4f}%; energy purchased "
                             f"but not sold = {_hu(d[pur] - d[sold])} kWh = {(d[pur] - d[sold]) / 1e6:,.4f} GWh", label))
        # ---- changes between periods ------------------------------------------------------------------------------
        if len(labs) >= 2 and not rng:
            a, b = labs[0], labs[1]
            if re.search(r"\bfrom\b|\bbase\b|relative to|compare|change|grow|increase|differ", q, re.I):
                if re.search(r"relative to\s+(\d{2,4}/\d{2,4})", q):
                    base = re.sub(r"\s", "", re.search(r"relative to\s+(\d{2,4}/\d{2,4})", q).group(1))
                    base = base if base in bylab else byfull.get(_full(base), a)
                    a, b = base, (b if base == a else a)
                da, db = bylab[a][0], bylab[b][0]
                ch = []
                for h in show:
                    va, vb = da.get(h), db.get(h)
                    if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                        if pct[h]:
                            ch.append(f"{h}: {100 * va:.4f}% -> {100 * vb:.4f}% = {100 * (vb - va):+.4f} percentage points")
                        else:
                            ch.append(f"{h}: {_fmt(va)} -> {_fmt(vb)}; change {'+' if vb >= va else ''}{_hu(vb - va)} = "
                                      f"{100 * (vb - va) / va:+.4f}% of the {a} value")
                if ch:
                    dirn = ""
                    lv = [(h, db[h] - da[h]) for h in show if not pct[h] and isinstance(da.get(h), (int, float))
                          and isinstance(db.get(h), (int, float))]
                    if len(lv) >= 2 and re.search(r"same direction|opposite|both (?:rise|fall|go)", q, re.I):
                        s1, s2 = lv[0][1] > 0, lv[1][1] > 0
                        dirn = (f"{'SAME' if s1 == s2 else 'OPPOSITE'} DIRECTIONS: {lv[0][0]} {'rose' if s1 else 'fell'} "
                                f"({100 * lv[0][1] / da[lv[0][0]]:+.2f}%) while {lv[1][0]} {'rose' if s2 else 'fell'} "
                                f"({100 * lv[1][1] / da[lv[1][0]]:+.2f}%). ")
                    ans = "; ".join(f"{h} changed by {100 * (db[h] - da[h]) / da[h]:+.2f}%" for h in show
                                    if not pct[h] and isinstance(da.get(h), (int, float)) and isinstance(db.get(h), (int, float)) and da[h])
                    lead.insert(0, (dirn + (f"ANSWER (ordinary percentages, base {a}): {ans}. " if ans else "")
                                    + f"CHANGE {a} -> {b} (base {a}): " + "; ".join(ch), label))
        # ---- extremes --------------------------------------------------------------------------------------------
        if re.search(r"largest|highest|lowest|smallest|most|least|peak|maximum record", q, re.I) and not labs and cols:
            for h in cols[:2]:
                vs = [(d[h], lab, i) for lab, d, i in rows if isinstance(d.get(h), (int, float))]
                if not vs:
                    continue
                hi, lo = max(vs), min(vs)
                um = re.search(r"\b(kVA|MVA|kW|MW)\b", h)
                unit = f" {um.group(1)} (a power/capacity unit, not energy)" if um else ""
                lead.append((f"{h} ({label}): HIGHEST {_fmt(hi[0], pct[h])}{unit} in period {hi[1]} (cell {_col_letter(head, h)}{hi[2]}"
                             + (f", = {hi[0] / 1e6:,.4f} GWh" if re.search(r"kwh", h, re.I) else "")
                             + f"); LOWEST {_fmt(lo[0], pct[h])} in {lo[1]} (cell {_col_letter(head, h)}{lo[2]})", label))
        # ---- threshold screens -----------------------------------------------------------------------------------
        conds = []
        for op, v, unit, rest in re.findall(r"(strictly above|above|more than|over|at least|below|under|less than|at most)\s+"
                                            r"([\d,]+(?:\.\d+)?)\s*(%?)\s*((?:(?!\b(?:strictly above|above|at least|below|under|more than|less than|at most|over)\b)[A-Za-z ]){0,40})", q, re.I):
            val = float(v.replace(",", ""))
            cand = _match_cols(rest + " " + q[max(0, q.find(v) - 40):q.find(v)], head)
            cand = [h for h in cand if pct[h] == bool(unit)] or cand
            if cand:
                h = cand[0]
                conds.append((h, op.lower(), val / 100 if unit and pct[h] else val))
        if conds and len({c[0] for c in conds}) == len(conds):
            ok = []
            for lab, d, i in rows:
                good = True
                for h, op, val in conds:
                    x = d.get(h)
                    if not isinstance(x, (int, float)):
                        good = False
                        break
                    good &= {"strictly above": x > val, "above": x > val, "more than": x > val, "over": x > val,
                             "at least": x >= val, "below": x < val, "under": x < val, "less than": x < val,
                             "at most": x <= val}[op]
                if good:
                    ok.append(f"{lab} (" + ", ".join(f"{h} {_fmt(d[h], pct[h])}" for h, _, _ in conds) + ")")
            lead.insert(0, (f"SCREEN " + " AND ".join(f"{h} {op} {_fmt(v, pct[h])}" for h, op, v in conds)
                            + f": {len(ok)} qualifying periods: " + ("; ".join(ok) or "none"), label))
    # one value from each of two workbooks for the same period: ratio
    if re.search(r"divided by|as a percentage of|share of|\bratio", q, re.I):
        byp = {}
        for full, lab_, vals in cellvals:
            byp.setdefault(full, []).append((lab_, vals))
        for full, lst in byp.items():
            if len(lst) == 2:
                (la, va), (lb, vb) = lst
                xa = next(((h, v) for h, v in va.items() if isinstance(v, (int, float))), None)
                xb = next(((h, v) for h, v in vb.items() if isinstance(v, (int, float))), None)
                if xa and xb:
                    (ha, a), (hb, b) = sorted([xa, xb], key=lambda x: x[1])
                    lead.insert(0, (f"PERIOD {full} ACROSS WORKBOOKS: {ha} {_fmt(a)} / {hb} {_fmt(b)} = {a / b:.6f} = {100 * a / b:.4f}%",
                                    la))
    return lead + out
