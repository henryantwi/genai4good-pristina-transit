"""Exact facts from a large named-column CSV of simulation records that comes with a data-dictionary workbook
(one row per CSV parameter: name, type, display name, unit, description).

CSV line numbers count the header as line 1, so data record k is on line k + 1.  The question (and a 'Shortlist:'
definition in the context) picks records, columns and the arithmetic; facts lead with the figure asked for."""
import re
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache

import pandas as pd

GE, LE = "≥", "≤"


def _hdr(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return [h.strip() for h in f.readline().strip().split(",")]
    except Exception:
        return []


@lru_cache(maxsize=4)
def dictionary(path: str):
    """{csv_name: {type, name, unit, desc, row}} from a workbook whose first sheet lists parameters row by row."""
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb.worksheets[0]
    rows = [list(r) for r in ws.iter_rows(values_only=True)]
    wb.close()
    if not rows:
        return {}
    head = [str(h or "").strip().lower() for h in rows[0]]
    ix = lambda *keys: next((i for i, h in enumerate(head) if any(k in h for k in keys)), None)
    iu, it, ide = ix("unit"), ix("type"), ix("descr")
    idn = next((i for i, h in enumerate(head) if h in ("paramters_name", "parameters_name", "parameter_name", "display name", "label")),
               None)
    out = {}
    for n, r in enumerate(rows[1:], start=2):
        if not r or not r[0]:
            continue
        g = lambda i: (str(r[i]).strip() if i is not None and i < len(r) and r[i] is not None else "")
        out[str(r[0]).strip()] = {"type": g(it), "name": g(idn), "unit": g(iu), "desc": g(ide), "row": n}
    return out


def find(paths):
    """(csv (label, path), dictionary (label, path)) when a CSV's headers are mostly listed in a workbook dictionary."""
    csvs = [(l, p) for l, p in paths if p.lower().endswith(".csv")]
    books = [(l, p) for l, p in paths if p.lower().endswith((".xlsx", ".xlsm"))]
    for cl, cp in csvs:
        h = _hdr(cp)
        if len(h) < 12:
            continue
        for bl, bp in books:
            try:
                d = dictionary(bp)
            except Exception:
                continue
            if d and sum(1 for x in h if x in d) >= 0.6 * len(h):
                return (cl, cp), (bl, bp)
    return None


@lru_cache(maxsize=2)
def load(path: str):
    df = pd.read_csv(path, keep_default_na=False, na_values=[""], low_memory=False)
    df.index = df.index + 2  # CSV line number
    return df


def _g(v, nd=4):
    if isinstance(v, float):
        return f"{v:,.{nd}f}".rstrip("0").rstrip(".") if abs(v - round(v)) > 1e-12 else f"{v:,.0f}"
    return f"{v:,}" if isinstance(v, int) else str(v)


def _r2(x):
    return str(Decimal(repr(float(x))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _D(x):
    """exact decimal of a number as written (no binary-float noise in products and quotients)."""
    return x if isinstance(x, Decimal) else Decimal(repr(float(x)) if isinstance(x, float) else str(x))


def _h(x, nd=2):
    """HALF_UP to nd decimals with thousands separators (reported figures; ':,.2f' rounds binary floats, e.g. 2999.745 -> 2999.74)."""
    return f"{_D(x).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP):,}"


def _named(q, cols, d):
    """columns mentioned by exact name (or name with spaces) or by dictionary display name, in question order."""
    hits = []
    for c in cols:
        pats = [re.escape(c), re.escape(c.replace("_", " "))]
        dn = d.get(c, {}).get("name")
        if dn and len(dn) > 6:
            pats.append(re.escape(dn))
        m = min((m.start() for p in pats for m in re.finditer(r"(?<![\w-])" + p + r"(?![\w-])", q, re.I)), default=None)
        if m is not None:
            hits.append((m, c))
    # drop a column whose match is inside a longer matched name (Heating_Energy inside Total_Heating_Energy)
    # a distinctive word of one column only ('HVAC', 'Occupancy', 'Photovoltaic')
    generic = {"energy", "total", "building", "insulation", "value", "temperature", "heating", "usage", "rating", "factor",
               "primary", "conversion", "interior", "water", "domestic", "density", "level", "simple", "file", "type", "power",
               "systems", "efficiency", "ratio", "rate", "area", "intensity", "change"}
    toks = {c: [w for w in re.findall(r"[a-z]+", c.lower()) if len(w) >= 4 and w not in generic] for c in cols}
    for c, ws in toks.items():
        if any(c == x for _, x in hits):
            continue
        for w in ws:
            if sum(w in v for v in toks.values()) == 1:
                m = re.search(r"(?<![A-Za-z])" + w + r"(?![a-z-])", q, re.I)
                if m:
                    hits.append((10 ** 6 + m.start(), c))
                    break
    out = [c for _, c in sorted(hits)]
    return [c for c in out if not any(o != c and c in o and re.search(re.escape(o), q, re.I) and
                                          not re.search(r"(?<![\w])" + re.escape(c) + r"(?![\w])", re.sub(re.escape(o), " ", q, flags=re.I))
                                          for o in out)]


def _lines(q, df):
    ls = [int(x) for x in re.findall(r"\blines?\s+(\d+)", q, re.I)]
    for m in re.finditer(r"\blines\s+(\d+)\s*(?:and|&|,)\s*(\d+)", q, re.I):
        ls += [int(m.group(1)), int(m.group(2))]
    if re.search(r"\bfirst (?:data )?record|\bfirst (?:data )?row", q, re.I):
        ls.insert(0, df.index[0])
    out = []
    for x in ls:
        if x in df.index and x not in out:
            out.append(x)
    return out


def _value_cond(item, df, cats):
    """'Historical weather' / 'Terraced type' / 'renewable usage Yes' -> (column, value)."""
    words = re.findall(r"[A-Za-z0-9]+", item.lower())
    best = None
    for c in cats:
        vals = {str(v).lower(): v for v in df[c].dropna().unique()}
        cw = set(re.findall(r"[a-z0-9]+", c.lower().replace("_", " ")))
        for w in range(len(words), 0, -1):
            for i in range(len(words) - w + 1):
                ph = " ".join(words[i:i + w])
                if ph in vals:
                    score = w + len(cw & set(words)) * 2
                    if best is None or score > best[0]:
                        best = (score, c, vals[ph])
    return (best[1], best[2]) if best else None


def shortlist(ctx, df, cols, d):
    m = re.search(r"Shortlist\s*:\s*([^.]+(?:\.\d+[^.]*)*)\.", ctx, re.I)
    if not m:
        return None
    cats = [c for c in cols if df[c].dtype == object or str(df[c].dtype) in ("str", "string")]
    conds = []
    for item in [x.strip() for x in m.group(1).split(",") if x.strip()]:
        nm = re.search(r"([A-Za-z_\-]+)\s*(" + GE + "|" + LE + r"|>=|<=|>|<|=)\s*(-?\d+(?:\.\d+)?)", item)
        if nm and nm.group(1) in cols:
            op = {GE: ">=", LE: "<="}.get(nm.group(2), nm.group(2))
            conds.append((nm.group(1), op, float(nm.group(3))))
            continue
        vc = _value_cond(item, df, cats)
        if vc:
            conds.append((vc[0], "==", vc[1]))
    if not conds:
        return None
    mask = pd.Series(True, index=df.index)
    for c, op, v in conds:
        s = df[c]
        if op == "==":
            mask &= s.astype(str) == str(v)
        else:
            mask &= {">=": s >= v, "<=": s <= v, ">": s > v, "<": s < v, "=": s == v}[op]
    txt = ", ".join(f"{c} {op if op != '==' else '='} {_g(v)}" for c, op, v in conds)
    return txt, df[mask], conds


def facts(paths, question: str, context: str = ""):
    """paths: [(label, path)] for every source of the question.  Returns [(text, label)]."""
    f = find(paths)
    if not f:
        return []
    (cl, cp), (bl, bp) = f
    q = question
    df = load(cp)
    d = dictionary(bp)
    cols = list(df.columns)
    named = _named(q, cols, d)
    lines = _lines(q, df)
    lead, out = [], []
    num = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    eui = next((c for c in cols if re.search(r"intensity|\bEUI\b", c, re.I)), None)
    if re.search(r"\bEUI\b", q) and eui and eui not in named:
        named.append(eui)

    # ---- dictionary: units, descriptions, header mismatches ------------------------------------------------------
    for c in named:
        if c in d and re.search(r"\bunit|\bmean|people|per square|label|dictionary|workbook|readme|kW\b|measure|definition", q, re.I):
            e = d[c]
            lead.append((f"DICTIONARY ({bl}, row {e['row']}) {c}: type {e['type']}; display name '{e['name']}'; unit '{e['unit']}'; "
                         f"description: {e['desc']}", bl))
    if re.search(r"header|lookup fails|mismatch|not in the csv|import expects", q, re.I):
        only_d = [k for k in d if k not in cols]
        only_c = [c for c in cols if c not in d]
        lead.insert(0, ((f"THE ONLY MISMATCH: workbook name {', '.join(repr(k) for k in only_d)} vs CSV header {', '.join(repr(c) for c in only_c)}; "
                         f"every other name matches. " if len(only_d) == 1 and len(only_c) == 1 else "")
                        + f"HEADER CHECK: dictionary names missing from the CSV header: {', '.join(only_d) or 'none'}; CSV headers "
                        f"missing from the dictionary: {', '.join(only_c) or 'none'}"
                        + "".join(f"; dictionary '{k}' ({d[k]['unit']}): {d[k]['desc'][:120]}" for k in only_d)
                        + "".join(f"; CSV '{c}' (line 1 column {cols.index(c) + 1})" for c in only_c), cl))

    # ---- whole-file counts --------------------------------------------------------------------------------------------
    if re.search(r"how many (?:data )?rows (?:are )?(?:actually|in)\b|records are|rows are actually|million|row counts?|separate the", q, re.I):
        lead.append((f"{cl}: {len(df):,} data rows (CSV lines 2-{df.index[-1]:,}; line 1 is the header); each row is one simulated "
                     f"configuration, not a surveyed home", cl))
    cats = [c for c in cols if not pd.api.types.is_numeric_dtype(df[c])]
    for c in cats:
        vals = [str(v) for v in df[c].dropna().unique()]
        hit = [v for v in vals if re.search(r"(?<!\w)" + re.escape(v) + r"(?!\w)", q, re.I)]
        if c in named or len(hit) >= 2:
            vc = df[c].astype(str).value_counts()
            if len(vc) <= 12 and re.search(r"row counts?|separate|cases|groups?", q, re.I):
                lead.insert(0, (f"ROW COUNTS BY {c}: " + "; ".join(f"{k} = {v:,}" for k, v in vc.items()) + f" (total {len(df):,})", cl))

    # ---- distinct values / unique key ---------------------------------------------------------------------------------
    if re.search(r"distinct|different values|unique key|\bID\b|join", q, re.I):
        for c in named[:2]:
            u = df[c].nunique()
            lead.insert(0, (f"DISTINCT {c}: {u:,} different values ({', '.join(_g(v) for v in sorted(df[c].dropna().unique())[:12])}) "
                            f"across {len(df):,} rows; a unique key needs {len(df):,} distinct values, so it is "
                            f"{'NOT ' if u < len(df) else ''}a unique key", cl))

    # ---- documented range vs data -------------------------------------------------------------------------------------
    for c in named:
        if c in d and c in num:
            rm = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:to|-|–)\s*(-?\d+(?:\.\d+)?)", d[c]["unit"])
            if rm and re.search(r"range|minimum|maximum|below|above|bound", q, re.I):
                lo, hi = float(rm.group(1)), float(rm.group(2))
                s = df[c]
                lead.insert(0, (f"RANGE {c}: CSV minimum {_g(s.min())}, maximum {_g(s.max())}; documented range ({bl}) {_g(lo)} to {_g(hi)}; "
                                f"rows below {_g(lo)}: {int((s < lo).sum()):,}; rows above {_g(hi)}: {int((s > hi).sum()):,}; "
                                f"rows inside: {int(s.between(lo, hi).sum()):,} of {len(df):,}", cl))

    # ---- shortlist ---------------------------------------------------------------------------------------------------
    sl = shortlist(context, df, cols, d)
    if sl and re.search(r"shortlist", q, re.I):
        txt, sub, conds = sl
        lead.insert(0, (f"SHORTLIST ({txt}): {len(sub):,} simulation rows (configurations)", cl))
        if eui and len(sub):
            srt = sub.assign(_line=sub.index).sort_values([eui, "_line"])
            first = srt.iloc[0]
            if re.search(r"lowest|first|inspect", q, re.I):
                lead.insert(0, (f"SHORTLIST LOWEST {eui}: CSV line {int(first['_line'])} with {eui} = {float(first[eui]):.10f} "
                                f"(= {_r2(first[eui])} to two decimals); next lines "
                                + "; ".join(f"{int(r['_line'])}: {r[eui]:.6f}" for _, r in srt.iloc[1:4].iterrows()), cl))
            k = re.search(r"(?:review|top|first)\s+(\d+)|(\d+)(?:st|nd|rd|th)\b", q, re.I)
            if k:
                n = int(k.group(1) or k.group(2))
                if n <= len(srt):
                    full = srt.iloc[n - 1]
                    rnd = sub.assign(_line=sub.index, _r=sub[eui].map(lambda x: float(_r2(x)))).sort_values(["_r", "_line"])
                    rr = rnd.iloc[n - 1]
                    same = int(full["_line"]) == int(rr["_line"])
                    lead.insert(0, (f"{n}TH SHORTLISTED RECORD: full-precision {eui} sort selects CSV line {int(full['_line'])} "
                                    f"({full[eui]:.10f}); sorting on {eui} rounded to two decimals with CSV line as tie-break selects "
                                    f"line {int(rr['_line'])} ({rr[eui]:.10f}, rounded {_r2(rr[eui])}) - "
                                    + ("the SAME record" if same else
                                       f"a DIFFERENT record: both round to {_r2(full[eui])}" if _r2(full[eui]) == _r2(rr[eui]) else
                                       "a DIFFERENT record")
                                    + f". Records {n - 1}-{n + 1} at full precision: "
                                    + "; ".join(f"line {int(r['_line'])} {r[eui]:.10f}" for _, r in srt.iloc[max(0, n - 2):n + 1].iterrows()),
                                    cl))
        for c in named:
            if c in d and c in num:
                rm = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:to|-)\s*(-?\d+(?:\.\d+)?)", d[c]["unit"])
                bm = re.search(r"upper (?:\w+ )?bound of (\d+(?:\.\d+)?)|bound of (\d+(?:\.\d+)?)", q, re.I)
                if bm:
                    b = float(bm.group(1) or bm.group(2))
                    ex = int((sub[c] > b).sum())
                    lead.insert(0, (f"SHORTLIST WITH {c} <= {_g(b)} ADDED: excludes {ex:,} of the {len(sub):,} shortlisted rows "
                                    f"({c} values above {_g(b)}: {', '.join(_g(v) for v in sorted(sub.loc[sub[c] > b, c].unique()))}); "
                                    f"{len(sub) - ex:,} remain - a substantive filter, not a formatting change", cl))

    # ---- group means ---------------------------------------------------------------------------------------------------
    if eui and re.search(r"\bmean\b|\baverag", q, re.I):
        filt = []
        for c in cats:
            for v in df[c].dropna().astype(str).unique():
                if re.search(r"(?<!\w)" + re.escape(v) + r"\s+(?:weather|only|type|rows|case)", q, re.I) or \
                        re.search(r"within\s+" + re.escape(v) + r"\b", q, re.I):
                    filt.append((c, v))
        sub = df
        for c, v in filt:
            sub = sub[sub[c].astype(str) == v]
        by = [c for c in named if c in cats and c not in [x for x, _ in filt]]
        by = by or [c for c in cats if re.search(re.escape(c.split("_")[0]), q, re.I) and c not in [x for x, _ in filt]][:1]
        for c in by[:1]:
            g = sub.groupby(sub[c].astype(str))[eui].agg(["mean", "size"])
            ftxt = (" within " + ", ".join(f"{a} = {b}" for a, b in filt)) if filt else ""
            txt = (f"MEAN {eui} BY {c}{ftxt}: " + "; ".join(f"{k}: {r['mean']:.4f} ({int(r['size']):,} rows)" for k, r in g.iterrows()))
            if len(g) == 2:
                a, b = g.index[0], g.index[1]
                txt += f"; {b} minus {a} = {g.loc[b, 'mean'] - g.loc[a, 'mean']:+.4f}"
            txt += (f"; all {len(sub):,} rows{ftxt}: mean {sub[eui].mean():.4f}; equal-weight average of the {len(g)} group means = "
                    f"{g['mean'].mean():.4f} (differs because the groups have different row counts)")
            lead.insert(0, (txt, cl))

    # ---- rating letter check -------------------------------------------------------------------------------------------
    simple = next((c for c in cols if re.search(r"simple", c, re.I)), None)
    full = next((c for c in cols if c != simple and re.search(r"rating", c, re.I)), None)
    if simple and full and re.search(r"first letter|disagree", q, re.I):
        bad = df[df[simple].astype(str) != df[full].astype(str).str[0]]
        lead.insert(0, (f"RATING CHECK: {len(bad):,} of {len(df):,} rows have {simple} different from the first letter of {full}"
                        + (f" (e.g. line {bad.index[0]}: {bad.iloc[0][simple]} vs {bad.iloc[0][full]})" if len(bad) else "")
                        + "; agreement only shows internal consistency of simulated labels, not official certificates for addresses", cl))

    # ---- named records ------------------------------------------------------------------------------------------------
    for ln in lines:
        r = df.loc[ln]
        show = named or cols
        lead.append((f"CSV LINE {ln} (data record {ln - 1}): " + "; ".join(
            f"{c} = {_g(r[c], 10) if isinstance(r[c], float) else r[c]}" + (f" [{d[c]['unit']}]" if c in d and d[c]['unit'] else "")
            for c in show), cl))
    if len(lines) == 2:
        a, b = lines
        ra, rb = df.loc[a], df.loc[b]
        diff = [c for c in cols if str(ra[c]) != str(rb[c])]
        m = re.search(r"from line (\d+) to line (\d+)", q, re.I)
        base, new = (int(m.group(1)), int(m.group(2))) if m and int(m.group(1)) in lines and int(m.group(2)) in lines else (a, b)
        txt = f"LINES {a} vs {b}: {len(diff)} of {len(cols)} fields differ: " + "; ".join(
            f"{c} {_g(ra[c])} vs {_g(rb[c])}" for c in diff)
        if eui and re.search(r"\bEUI\b|change", q, re.I):
            x0, x1 = df.loc[base, eui], df.loc[new, eui]
            txt = (f"{eui} CHANGE FROM LINE {base} TO LINE {new}: {x0:.4f} -> {x1:.4f} = {100 * (x1 - x0) / x0:+.2f}% of line {base}. "
                   + txt + ". Several inputs differ, so the change cannot be attributed to one of them")
        lead.insert(0, (txt, cl))
        pct = [c for c in named if c in d and "%" in d[c]["unit"]]
        am = re.search(r"(\d+(?:\.\d+)?)\s*m(?:²|2)\b", q)
        if pct and am:
            A = float(am.group(1))
            c = pct[0]
            ga, gb = A * ra[c] / 100, A * rb[c] / 100
            lead.insert(0, (f"{c} APPLIED TO {_g(A)} m²: line {a}: {_g(ra[c])}% -> {ga:.4f} m²; line {b}: {_g(rb[c])}% -> {gb:.4f} m²; "
                            f"increase line {a} -> line {b} = {gb - ga:+.4f} m²", cl))

    # ---- record arithmetic --------------------------------------------------------------------------------------------
    if lines:
        r = df.loc[lines[0]]
        expr = re.search(r"\(([A-Za-z_\-/ ×*+()\d.]+)\)\s*/\s*([A-Za-z_\-]+)", q)
        if expr:
            e = (expr.group(1) + ")/" + expr.group(2)).replace("×", "*")
            e = "(" + e
            names = sorted(set(re.findall(r"[A-Za-z_][A-Za-z_\-]*", e)), key=len, reverse=True)
            if all(n in cols for n in names):
                env = {f"v{i}": float(r[n]) for i, n in enumerate(names)}
                ee = e
                for i, n in enumerate(names):
                    ee = re.sub(r"(?<![\w-])" + re.escape(n) + r"(?![\w-])", f"v{i}", ee)
                val = eval(ee, {"__builtins__": {}}, env)
                cmp_ = f"; reported {eui} = {r[eui]:.10f} (two decimals {_r2(r[eui])}); computed two decimals {_r2(val)}: " + (
                    "MATCH" if _r2(val) == _r2(r[eui]) else "NO MATCH") if eui else ""
                lead.insert(0, (f"FORMULA on CSV line {lines[0]}: {e} = {val:.6f}" + cmp_, cl))
        # sums / differences of named columns against a reported total
        tot = next((c for c in named if re.search(r"^total", c, re.I)), None)
        if tot and re.search(r"\b(?:add|plus|minus|sum)\b", q, re.I):
            # words such as 'lighting plus equipment minus photovoltaic generation'
            unit = d.get(tot, {}).get("unit")
            wcomp = []
            for m in re.finditer(r"(?:^|\b(plus|minus|add|and)\s+)?\b(lighting|equipment|photovoltaic|water|heating)\b", q, re.I):
                w = m.group(2).lower()
                c = next((c for c in cols if w in c.lower() and c != tot and d.get(c, {}).get("unit") == unit), None)
                if c and c not in [x for _, x in wcomp]:
                    wcomp.append((-1 if (m.group(1) or "").lower() == "minus" else 1, c))
            ncomp = [(-1 if re.search(r"minus\s+" + re.escape(c), q, re.I) else 1, c) for c in named if c != tot]
            comp = wcomp if len(wcomp) > len(ncomp) else ncomp
            if comp:
                val = sum(s * float(r[c]) for s, c in comp)
                expr_t = " ".join(f"{'-' if s < 0 else '+'} {c} {_g(float(r[c]))}" for s, c in comp).lstrip("+ ")
                lead.insert(0, (f"CSV LINE {lines[0]}: {expr_t} = {val:,.4f}; reported {tot} = {_g(float(r[tot]))}; gap reported - calculated "
                                f"= {float(r[tot]) - val:+,.4f}" + (f" (calculated exceeds the reported total by {val - float(r[tot]):,.4f})"
                                                                     if val > float(r[tot]) else "")
                                + "; the files do not itemise the remainder, so the gap cannot be assigned to a specific component", cl))
        # hypothetical quantity x per-area field
        am = re.search(r"(\d+(?:\.\d+)?)\s*m(?:²|2)\b", q)
        days = re.search(r"(\d+)\s*days", q)
        hours = re.search(r"(\d+(?:\.\d+)?)\s*hours", q)
        for c in dict.fromkeys(named + [c for c in cols if c not in named and re.search(c.split("_")[0].lower() + r"\w*\s+(?:density|rate|usage)", q, re.I)
                          or (c.lower().startswith("domestic_hot") and re.search(r"hot.water", q, re.I))
                          or (c.lower().startswith("lighting") and re.search(r"lighting density", q, re.I))]):
            unit = d.get(c, {}).get("unit", "")
            if not am or not re.search(r"/m|per m", unit):
                continue
            A = _D(am.group(1))
            v = _D(float(r[c]))
            # exact decimal arithmetic, every reported figure rounded HALF_UP (exact value kept alongside)
            if re.search(r"W/m", unit):
                P = v * A
                txt = (f"{c} {_g(float(v))} {unit} x {_g(float(A))} m² = {_h(P)} W installed (= {_h(P / 1000, 4)} kW = "
                       f"{_h(P / 1000)} kW to two decimals HALF_UP)")
                if hours:
                    H = _D(hours.group(1))
                    E = P * H / 1000
                    txt += (f"; x {_g(float(H))} h = {_h(P * H)} Wh = {E.normalize():,f} kWh exactly = {_h(E)} kWh per year "
                            f"(two decimals HALF_UP)")
            elif re.search(r"day", unit):
                L = v * A
                txt = f"{c} {_g(float(v))} {unit} x {_g(float(A))} m² = {_h(L)} litres per day"
                if days:
                    n = int(days.group(1))
                    txt += f"; x {n} days = {_h(L * n)} litres per year"
                    cp = re.search(r"(\d+(?:\.\d+)?)\s*kJ", q)
                    dt = re.search(r"(\d+(?:\.\d+)?)\s*K\b", q)
                    eff = re.search(r"efficiency\s*(?:of\s*)?(0?\.\d+|\d(?:\.\d+)?)", q, re.I)
                    if cp and dt:
                        kj = L * n * _D(cp.group(1)) * _D(dt.group(1))
                        txt += (f"; useful heat = {_h(L * n)} kg x {cp.group(1)} kJ/(kg K) x {dt.group(1)} K = {_h(kj)} kJ = "
                                f"{_h(kj / 3600)} kWh (HALF_UP)")
                        if eff:
                            txt += (f"; input energy = {_h(kj / 3600)} / {eff.group(1)} = {_h(kj / 3600 / _D(eff.group(1)))} kWh "
                                    f"(HALF_UP)")
            else:
                continue
            lead.insert(0, (f"CSV LINE {lines[0]} (first data record = line {df.index[0]}) HYPOTHETICAL {_g(A)} m²: " + txt, cl))
    # ---- should components be added? whole-file identity of a total and its parts ------------------------------------
    tot = next((c for c in named if re.search(r"^total", c, re.I)), None)
    parts = [c for c in named if c != tot and c in num]
    if tot and parts and not lines and re.search(r"\badd|together|sum|double", q, re.I):
        sub_parts = [c for c in parts if c.lower() in tot.lower() or any(w in tot.lower() for w in c.lower().split("_") if len(w) > 4)]
        dd = (df[tot] - df[parts].sum(axis=1)).abs()
        lead.insert(0, (f"IDENTITY over all {len(df):,} rows: {tot} - ({' + '.join(parts)}): max |difference| {dd.max():.4f}, mean "
                        f"|difference| {dd.mean():.4f}; rows within 0.02: {int((dd <= 0.02).sum()):,}; so {tot} already contains "
                        f"{' and '.join(parts)} - adding all three would double count. Dictionary: "
                        + "; ".join(f"{c} = {d[c]['desc']}" for c in [tot] + parts if c in d), cl))
    return lead[:10] + out
