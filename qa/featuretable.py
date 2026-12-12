"""Exact facts from small numeric tables whose columns the question names directly (X1 = 0.98, Y2 <= 11, row 26, cell I32).

Operations, chosen from the question text: filters on named columns (= and thresholds), groups for a column given several
values, a hypothetical score formula over columns, worksheet rows and cells, distinct values / pairs / templates, identity checks
between columns, counts of one column exceeding another, Pareto-optimal rows, and a join of a CSV against a workbook copy.
Worksheet rows are physical rows (header = row 1)."""
import itertools
import re
from functools import lru_cache

import pandas as pd

OPS = {"=": "==", "==": "==", "≤": "<=", "<=": "<=", "≥": ">=", ">=": ">=", "<": "<", ">": ">"}


@lru_cache(maxsize=8)
def load(path: str):
    """(frame, kind, sheet, extra) with numeric columns; frame index = physical row number (workbook) or file line (CSV)."""
    if path.lower().endswith((".xlsx", ".xlsm")):
        import openpyxl
        wb = openpyxl.load_workbook(path, data_only=True)
        best = None
        sheets = {}
        for ws in wb.worksheets:
            rows = [[c.value for c in r] for r in ws.iter_rows()]
            nonempty = sum(1 for r in rows for v in r if v not in (None, ""))
            sheets[ws.title] = (ws.dimensions, nonempty)
            if rows and (best is None or nonempty > best[1]):
                best = (ws, nonempty, rows)
        ws, _, rows = best
        head = [str(v).strip() if v is not None else "" for v in rows[0]]
        ncol = max(i for i, h in enumerate(head) if h) + 1
        data = [r[:ncol] for r in rows[1:]]
        last = max((i for i, r in enumerate(data) if any(v not in (None, "") for v in r)), default=-1)
        df = pd.DataFrame(data[:last + 1], columns=head[:ncol])
        df.index = range(2, 2 + len(df))
        extra_cells = sum(1 for r in rows for v in r[ncol:] if v not in (None, ""))
        blank_below = len(rows) - 1 - (last + 1)
        return df.apply(pd.to_numeric, errors="coerce"), "worksheet", ws.title, {
            "sheets": sheets, "dims": ws.dimensions, "extra_cells": extra_cells, "blank_rows_below": blank_below,
            "ncol": ncol, "raw": rows}
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.index = range(2, 2 + len(df))
    return df.apply(pd.to_numeric, errors="coerce"), "csv", "", {}


def is_table(path: str, question: str) -> bool:
    if not path.lower().endswith((".csv", ".xlsx", ".xlsm")):
        return False
    try:  # cheap header check before loading the whole table
        if path.lower().endswith(".csv"):
            head = open(path, encoding="utf-8-sig", errors="replace").readline().strip().split(",")
        else:
            import openpyxl
            wb = openpyxl.load_workbook(path, read_only=True)
            head = []
            for ws in wb.worksheets:
                first = next(ws.iter_rows(max_row=1, values_only=True), ())
                head = [str(v) for v in first if v not in (None, "")]
                if head:
                    break
            wb.close()
        if not head or sum(bool(re.fullmatch(r"[A-Za-z]{1,2}\d{1,3}", h.strip())) for h in head) < 0.8 * len(head):
            return False
    except Exception:
        return False
    try:
        df = load(path)[0]
    except Exception:
        return False
    if len(df) > 50000 or len(df.columns) > 40:
        return False
    heads = [c for c in df.columns if c]
    coded = heads and sum(bool(re.fullmatch(r"[A-Za-z]{1,2}\d{1,3}", c)) for c in heads) >= 0.8 * len(heads)
    if not coded:  # only tables whose columns are short codes (X1 ... Y2): questions name those codes directly
        return False
    named = [c for c in heads if re.search(r"(?<![\w.])" + re.escape(c) + r"(?![\w])", question)]
    return bool(named) or bool(re.search(r"worksheet|workbook|\bsheet|missing|cell [A-Z]{1,2}\d+|[A-Z]\d+:[A-Z]\d+", question, re.I))


def _g(x):
    return f"{x:.10g}" if isinstance(x, float) else str(x)


def _hu(x, nd=2, num=None, den=None):
    """HALF_UP to nd decimals with thousands separators; num/den give an exact ratio (100 * 1 / 8 = 12.5 -> 12.50, 0.125 -> 0.13)."""
    from decimal import Decimal, ROUND_HALF_UP
    v = Decimal(num) / Decimal(den) if den else x if isinstance(x, Decimal) else Decimal(repr(float(x)))
    if v and not den and not isinstance(x, Decimal) and len(v.as_tuple().digits) >= 16:  # float noise: 15 significant digits first
        v = v.quantize(Decimal(1).scaleb(v.adjusted() - 14))
    return f"{v.quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP):,}"


def _dsum(s):
    """exact decimal sum of the values as written (no binary-float accumulation)."""
    from decimal import Decimal
    return sum((Decimal(repr(float(v))) for v in s.dropna()), Decimal(0))


def _where(kind, sheet, i):
    return f"worksheet '{sheet}' row {i}" if kind == "worksheet" else f"CSV line {i}"


def _rowtxt(df, i, cols):
    return ", ".join(f"{c}={_g(df.at[i, c])}" for c in cols)


def _conds(question, cols):
    """[(col, op, value)] for 'COL = v', 'COL ≤ v' ...; 'X7 = 0 with ... X7 = 0.10' gives two '=' entries."""
    out = []
    for c, op, v in re.findall(r"(?<![\w.])([A-Za-z]\w{0,3})\s*(==|=|≤|<=|≥|>=|<|>)\s*(-?\d+(?:\.\d+)?)(?![\w.]*\s*[×*+/-]\s*[A-Za-z])", question):
        if c in cols:
            out.append((c, OPS[op], float(v)))
    # 'when X7 goes from 0.10 to 0.40': two values of one column
    for c, a, b in re.findall(r"(?<![\w.])([A-Za-z]\w{0,3})\s+(?:goes|changes|moves|increases|rises|falls|drops)?\s*from\s+"
                              r"(-?\d+(?:\.\d+)?)\s+to\s+(-?\d+(?:\.\d+)?)", question):
        if c in cols:
            out = [x for x in out if x[0] != c] + [(c, "==", float(a)), (c, "==", float(b))]
    return out


def _mask(df, conds):
    m = pd.Series(True, index=df.index)
    for c, op, v in conds:
        s = df[c]
        m &= {"==": (s - v).abs() < 1e-9, "<=": s <= v + 1e-12, ">=": s >= v - 1e-12, "<": s < v, ">": s > v}[op]
    return m


def _mentioned(question, cols):
    return [c for c in cols if re.search(r"(?<![\w.])" + re.escape(c) + r"(?![\w])", question)]


def _ext(df, idx, c, fn):
    v = getattr(df.loc[idx, c], fn)()
    rows = [i for i in idx if abs(df.at[i, c] - v) < 1e-12]
    return v, rows


def facts(tables, question: str, context: str):
    """tables: [(label, path)].  Returns [(text, label)]."""
    q = question
    out = []
    loaded = []
    for label, path in tables:
        try:
            df, kind, sheet, extra = load(path)
        except Exception:
            continue
        loaded.append((label, path, df, kind, sheet, extra))
    # prefer the workbook when the question talks about worksheets / cells, else the first table naming the columns
    loaded.sort(key=lambda x: 0 if (x[3] == "worksheet") == bool(re.search(r"worksheet|workbook|cell", q, re.I)) else 1)
    if not loaded:
        return []
    label, path, df, kind, sheet, extra = loaded[0]
    cols = [c for c in df.columns if c]
    resp = [c for c in cols if c.upper().startswith("Y")] if any(c.upper().startswith("X") for c in cols) else []
    feats = [c for c in cols if c not in resp]
    named = _mentioned(q, cols)
    conds = _conds(q, cols)
    eq = {}
    for c, op, v in conds:
        if op == "==":
            eq.setdefault(c, []).append(v)
    fixed = [(c, "==", vs[0]) for c, vs in eq.items() if len(vs) == 1] + [x for x in conds if x[1] != "=="]
    vary = [(c, vs) for c, vs in eq.items() if len(vs) > 1]
    where = lambda i: _where(kind, sheet, i)
    loc = f"{label}" + (f" worksheet '{sheet}'" if kind == "worksheet" else "")
    targets = [c for c in named if c not in {x[0] for x in conds}] or [c for c in resp if c in named] or resp
    # columns whose values are reported for chosen rows: the targets, every response (a response used only as a range filter
    # is still asked for when the question wants 'both/all responses'), and every column filtered by a range (<, <=, >, >=)
    all_resp = re.search(r"\b(?:both|all|each|every)\b[^.?;]*\b(?:responses?|outputs?|targets?|loads?)\b", q, re.I)
    report = list(dict.fromkeys(targets + (resp if all_resp else []) + [c for c, op, _ in conds if op != "=="]))

    # ---- score formula "S = (Y1 + Y2) / 2" or "αY1 + (1 − α)Y2" --------------------------------------------------------
    score = None
    m = re.search(r"\b[A-Z]\s*=\s*([()\s\w.+\-*/×]+?)(?:[.,;?]\s|[.?]?$)", q)
    if m and sum(1 for c in cols if re.search(r"(?<![\w.])" + c + r"(?!\w)", m.group(1))) >= 2:
        expr = m.group(1).replace("×", "*")
        if re.fullmatch(r"[()\s\w.+\-*/]+", expr):
            score = expr

    # ---- filtered rows -------------------------------------------------------------------------------------------------
    if fixed or vary:
        mask = _mask(df, fixed)
        sub = df[mask]
        # only a column fixed by '==' is constant in the filtered rows; a range-filtered column still varies, so keep it
        show = [c for c in cols if c not in {x[0] for x in fixed if x[1] == "=="}]
        cond_txt = ", ".join(f"{c} {'=' if op == '==' else op} {_g(v)}" for c, op, v in fixed) or "all rows"
        each_txt = f"; each of the {len(sub)} rows with {cond_txt}: "
        rowvals = lambda i, skip=(): ", ".join(f"{c} = {_g(df.loc[i, c])}" for c in report if c in df.columns and c not in skip)
        lines = "; ".join(f"row {i}: {_rowtxt(df, i, show)}" for i in sub.index[:40])
        txt = f"ROWS WITH {cond_txt} in {loc}: {len(sub)} rows" + (f" ({lines})" if len(sub) <= 40 else "")
        stats = []
        for c in targets:
            if c in df.columns and len(sub) and df[c].notna().any():
                lo, rlo = _ext(df, sub.index, c, "min")
                hi, rhi = _ext(df, sub.index, c, "max")
                stats.append(f"{c}: mean {sub[c].mean():.4f}, smallest {_g(lo)} at row(s) {rlo}"
                             + (f" (TIE: {len(rlo)} rows)" if len(rlo) > 1 else "")
                             + f", largest {_g(hi)} at row(s) {rhi}, spread largest - smallest = {hi - lo:.4f}")
        if stats:
            txt += ". " + "; ".join(stats)
        if fixed:
            out.append((txt, label))
        wm = re.search(r"which\s+([A-Z]{1,2}\d{1,3})\s+(?:setting|value|level)", question, re.I)
        ext = re.search(r"smallest|lowest|minimum|largest|highest|maximum", question, re.I)
        if fixed and wm and ext and wm.group(1).upper() in df.columns and len(sub):
            k = wm.group(1).upper()
            how = "min" if re.match(r"smallest|lowest|minimum", ext.group(0), re.I) else "max"
            for c in targets:
                if c in df.columns and c != k and sub[c].notna().any():
                    v, rr = _ext(df, sub.index, c, how)
                    ks = [_g(df.loc[i, k]) for i in rr]
                    out.insert(0, (f"{'SMALLEST' if how == 'min' else 'LARGEST'} {c} among the {len(sub)} rows with {cond_txt}: "
                                   f"{c} = {_g(v)} at {k} = {' and '.join(ks)} (row(s) {', '.join(map(str, rr))})"
                                   + (f" - a TIE between {len(rr)} {k} settings" if len(rr) > 1 else "")
                                   + "; " + "; ".join(f"row {i}: {rowvals(i, (k,))}" for i in rr)
                                   + each_txt + "; ".join(f"{k} = {_g(df.loc[i, k])}: {rowvals(i, (k,))}" for i in sub.index[:12]),
                                   label))
        varying = [c for c in feats if c in sub.columns and c not in {x[0] for x in fixed} and sub[c].nunique() > 1]
        if fixed and ext and not wm and score is None and len(sub) > 1 and len(varying) == 1:
            k = varying[0]
            seg, heads = [], []
            for c in targets:
                if c in df.columns and c != k and sub[c].notna().any():
                    how = "min" if re.search(r"smallest|lowest|minimum", question, re.I) else "max"
                    v, rr = _ext(df, sub.index, c, how)
                    seg.append(f"{'LOWEST' if how == 'min' else 'HIGHEST'} {c} = {_g(v)} at {k} = {' and '.join(_g(df.loc[i, k]) for i in rr)}"
                               f" (row(s) {', '.join(map(str, rr))})" + (f" - a TIE between {len(rr)} {k} codes" if len(rr) > 1 else ""))
                    # the chosen row(s) with every reported value (all responses, range-filtered columns)
                    heads.append(f"{'LOWEST' if how == 'min' else 'HIGHEST'} {c} = {_g(v)} at {k} code "
                                 f"{' and '.join(_g(df.loc[i, k]) for i in rr)} ("
                                 + "; ".join(f"row {i}: {rowvals(i, (k,))}" for i in rr) + ")"
                                 + (f" - a TIE between {len(rr)} {k} codes" if len(rr) > 1 else ""))
            if seg:
                out.insert(0, ("ANSWER: " + "; ".join(heads) + ". "
                               + f"AMONG THE {len(sub)} ROWS WITH {cond_txt} (only {k} varies): " + "; ".join(seg) + each_txt
                               + "; ".join(f"row {i}, {k} = {_g(df.loc[i, k])}: {rowvals(i, (k,))}" for i in sub.index[:12]), label))
        if score is not None and len(sub):
            env = {c: sub[c] for c in cols if re.search(r"(?<![\w.])" + c + r"(?!\w)", score)}
            try:
                s = eval(score, {"__builtins__": {}}, env)
                lo = s.min()
                rl = [i for i in s.index if abs(s[i] - lo) < 1e-12]
                out.insert(0, (f"SCORE {score} over the {len(sub)} rows with {cond_txt}: minimum = {lo:.4f} at row(s) "
                               + ", ".join(f"{i} ({_rowtxt(df, i, ([c for c in varying if c not in env] or [c for c in show if c not in env][:2]) + list(env))}, score "
                                           f"{s[i]:.4f})" for i in rl)
                               + (f" - a TIE between {len(rl)} rows" if len(rl) > 1 else "")
                               + "; all scores: " + "; ".join(f"row {i} {s[i]:.4f}" for i in s.index[:24]), label))
            except Exception:
                pass
        for c, vs in vary:
            parts = []
            for v in vs:
                g = sub[(sub[c] - v).abs() < 1e-9]
                parts.append((v, g))
            desc = []
            for v, g in parts:
                desc.append(f"{c} = {_g(v)}: {len(g)} rows" + "".join(
                    f", mean {t} = {g[t].mean():.4f}" + (f" (values {', '.join(_g(x) for x in g[t])})" if len(g) <= 8 else "")
                    for t in targets if t in df.columns and t != c))
            base = parts[0][1]
            chg = []
            for t in targets:
                if t in df.columns and t != c and len(base) and len(parts[-1][1]) and base[t].mean():
                    a, b = base[t].mean(), parts[-1][1][t].mean()
                    chg.append(f"{t} change {c} {_g(parts[0][0])} -> {_g(parts[-1][0])}: {b - a:+.4f} = {100 * (b - a) / a:+.2f}% "
                               f"of the {c} = {_g(parts[0][0])} value")
            other = [x for x in feats if x not in {c} | {y[0] for y in fixed}]
            match = ""
            if other and len(parts) == 2:
                ka = {tuple(r) for r in parts[0][1][other].itertuples(index=False)}
                kb = {tuple(r) for r in parts[1][1][other].itertuples(index=False)}
                match = (f". Other varying features ({', '.join(other)}): {len(ka & kb)} settings shared by both groups; "
                         f"{c} = {_g(parts[0][0])} rows take {', '.join(o + ' in ' + str(sorted(set(parts[0][1][o]))) for o in other)}; "
                         f"{c} = {_g(parts[1][0])} rows take {', '.join(o + ' in ' + str(sorted(set(parts[1][1][o]))) for o in other)}")
            out.insert(0, (f"GROUPS BY {c} (with {cond_txt}): " + "; ".join(desc) + (". " + "; ".join(chg) if chg else "")
                           + match, label))
            out.insert(0, (f"MEANS BY {c} ({cond_txt}): " + "; ".join(
                f"{c} = {_g(v)}: " + ", ".join(f"mean {t} = {g[t].mean():.4f}" for t in targets if t in df.columns and t != c)
                + f" (from {len(g)} rows)" for v, g in parts), label))

    # ---- physical rows and cells ---------------------------------------------------------------------------------------
    rws = [int(x) for x in re.findall(r"\brows?\s+(\d+)(?:\s*(?:and|,|&)\s*(\d+))?", q, re.I) for x in x if x]
    if rws and kind == "worksheet":
        out.insert(0, ("WORKSHEET ROWS: " + "; ".join(f"row {i}: {_rowtxt(df, i, cols)}" for i in rws if i in df.index), label))
        for i in rws[:1] if len(rws) == 1 else []:
            for a, b in re.findall(r"(?<![\w.])([A-Za-z]\w{0,3}) as a percentage of ([A-Za-z]\w{0,3})\b", q):
                if a in cols and b in cols and df.at[i, b]:
                    out.insert(1, (f"ROW {i}: {a} as a percentage of {b} = {_g(df.at[i, a])} / {_g(df.at[i, b])} x 100 = "
                                   f"{100 * df.at[i, a] / df.at[i, b]:.4f}%", label))
            for expr, b in re.findall(r"([A-Za-z]\w{0,3}(?:\s*\+\s*[A-Za-z]\w{0,3})+)\s+(?:is\s+)?below\s+([A-Za-z]\w{0,3})\b", q):
                names = re.findall(r"[A-Za-z]\w{0,3}", expr)
                if all(n in cols for n in names) and b in cols:
                    tot = sum(df.at[i, n] for n in names)
                    out.insert(1, (f"ROW {i}: {expr} = {' + '.join(_g(df.at[i, n]) for n in names)} = {_g(tot)}; {b} = "
                                   f"{_g(df.at[i, b])}; {b} - ({expr}) = {_g(df.at[i, b] - tot)} (it is {_g(df.at[i, b] - tot)} below "
                                   f"{b})", label))
        if "α" in q or re.search(r"\balpha\b", q, re.I):
            ys = [c for c in resp if re.search(re.escape(c) + r"(?!\w)", q)][:2]
            if len(rws) >= 2 and len(ys) == 2:
                a, b = rws[:2]
                d1, d2 = df.at[a, ys[0]] - df.at[b, ys[0]], df.at[a, ys[1]] - df.at[b, ys[1]]
                # score_a - score_b = alpha*d1 + (1-alpha)*d2 = 0
                if abs(d1 - d2) > 1e-12:
                    al = -d2 / (d1 - d2)
                    lo_pref = a if d2 < 0 else b if d2 > 0 else "tie"
                    hi_pref = a if d1 < 0 else b if d1 > 0 else "tie"
                    out.insert(0, (f"ANSWER: rows {a} and {b} TIE at alpha = {al:.2f}; for alpha < {al:.2f} row {lo_pref} is preferred; for "
                                   f"alpha > {al:.2f} row {hi_pref} is preferred. "
                                   f"WEIGHTED SCORE alpha*{ys[0]} + (1-alpha)*{ys[1]} for rows {a} and {b}: difference row {a} - row "
                                   f"{b} = alpha*({d1:.4f}) + (1-alpha)*({d2:.4f}); TIE at alpha = {al:.6f} (= {al:.2f}); for alpha "
                                   f"below {al:.4f} row {lo_pref} is preferred (lower score; at alpha = 0 only {ys[1]} counts), for alpha "
                                   f"above it row {hi_pref} is preferred (at alpha = 1 only {ys[0]} counts)", label))
    for cell in re.findall(r"\bcell\s+([A-Z]{1,2})(\d+)\b", q):
        for lab2, path2, d2, k2, sh2, ex2 in loaded:
            if k2 != "worksheet":
                continue
            ci = sum((ord(ch) - 64) * 26 ** p for p, ch in enumerate(reversed(cell[0]))) - 1
            r = int(cell[1])
            raw = ex2["raw"][r - 1][ci] if r - 1 < len(ex2["raw"]) and ci < len(ex2["raw"][r - 1]) else None
            col_name = d2.columns[ci] if ci < len(d2.columns) else "?"
            txt = f"CELL {cell[0]}{cell[1]} of worksheet '{sh2}' ({col_name}, row {r}) = {raw!r}"
            fe = [c for c in d2.columns if c and not c.upper().startswith("Y")]
            for lab3, path3, d3, k3, _, _ in loaded:
                if k3 == "csv" and r in d2.index:
                    key = d2.loc[r, fe]
                    mm = (d3[fe].sub(key.values, axis=1).abs() < 1e-9).all(axis=1)
                    for i in d3.index[mm]:
                        v3 = d3.at[i, col_name]
                        txt += (f"; CSV {lab3} line {i} with the same {len(fe)} feature values has {col_name} = {_g(v3)}; "
                                f"difference workbook - CSV = {raw - v3:+.6f} (absolute {abs(raw - v3):.3f})"
                                if isinstance(raw, (int, float)) else "")
            out.insert(0, (txt, lab2))

    # ---- whole-table checks ------------------------------------------------------------------------------------------
    wbk = [x for x in loaded if x[3] == "worksheet"]
    if wbk and kind != "worksheet" and re.search(r"worksheet|nonempty|non-empty|missing|[A-Z]\d+:[A-Z]\d+", q, re.I):
        label, path, df, kind, sheet, extra = wbk[0]
    if re.search(r"which (?:worksheet|sheet)|nonempty|non-empty", q, re.I) and kind == "worksheet":
        out.insert(0, (f"WORKBOOK SHEETS: " + "; ".join(f"'{k}' extent {d} with {n:,} nonempty cells" for k, (d, n) in extra["sheets"].items())
                       + f". The data sit on '{sheet}': {len(df)} nonempty sample rows (rows 2-{df.index[-1]}) and {len(cols)} data "
                       f"columns ({', '.join(cols)}); the formatted extent {extra['dims']} includes blank rows", label))
    if re.search(r"missing", q, re.I) and kind == "worksheet":
        na = int(df[cols].isna().sum().sum())
        out.insert(0, (f"MISSING CELLS in the data table rows 2-{df.index[-1]} x {len(cols)} columns ({cols[0]}..{cols[-1]}): {na}; "
                       f"blank rows below the table within the sheet extent {extra['dims']}: {extra['blank_rows_below']}; nonempty "
                       f"cells outside the {len(cols)} data columns: {extra['extra_cells']} (empty formatted cells are not observations)",
                       label))
    if re.search(r"distinct|how many different|which .* (?:codes|values) .*occur|actually occur", q, re.I) and not fixed:
        tg = [c for c in named]
        rng = re.search(r"\b([A-Za-z])(\d+)\s+to\s+\1(\d+)\b", q)
        if rng:
            tg = [f"{rng.group(1)}{k}" for k in range(int(rng.group(2)), int(rng.group(3)) + 1) if f"{rng.group(1)}{k}" in cols]
            sizes = df.groupby(tg).size()
            out.insert(0, (f"DISTINCT ({', '.join(tg)}) TEMPLATES: {len(sizes)}; configurations per template: "
                           + "; ".join(f"{dict(zip(tg, k))}: {v}" for k, v in sizes.items()), label))
        elif re.search(r"for each", q, re.I) and len(tg) >= 2:
            a, b = tg[0], tg[1]
            g = df.groupby(a)[b].nunique()
            out.insert(0, ((f"ANSWER: each {a} value has exactly 1 (one) {b} value. EVERY {a} VALUE HAS EXACTLY ONE {b} VALUE ({len(g)} {a} values, 1 distinct {b} each), so NO: {a} cannot "
                            f"be varied with {b} held fixed (compactness and {b} change together). " if g.max() == 1 else "")
                           + f"DISTINCT {b} VALUES PER {a}: " + "; ".join(f"{a} = {_g(k)}: {v} distinct {b} ({sorted(df[df[a] == k][b].unique().tolist())})"
                                                                     for k, v in g.items())
                           + f". Each {a} value has {'one single' if g.max() == 1 else 'several'} {b} value(s), so {a} "
                           + ("cannot be varied with " + b + " held fixed" if g.max() == 1 else "can vary within a fixed " + b), label))
        elif len(tg) >= 2 and re.search(r"pairs?", q, re.I):
            a, b = tg[0], tg[1]
            pr = df.groupby([a, b]).size()
            only = []
            for x, y in ((a, b), (b, a)):
                for v, gg in df.groupby(x)[y]:
                    if gg.nunique() == 1 and df[y].nunique() > 1:
                        only.append(f"{x} = {_g(v)} occurs only with {y} = {_g(gg.iloc[0])} ({len(gg)} rows)")
            full = df[a].nunique() * df[b].nunique()
            out.insert(0, ((f"NO - only {len(pr)} of the {full} possible ({a}, {b}) pairs occur. " if len(pr) < full else
                            f"YES - all {full} ({a}, {b}) pairs occur. ") + ("; ".join(only) + ". " if only else "")
                           + f"DISTINCT ({a}, {b}) PAIRS: {len(pr)} occur (of {df[a].nunique()} x {df[b].nunique()} = "
                           f"{df[a].nunique() * df[b].nunique()} combinations of the distinct values); {a} values "
                           f"{sorted(df[a].unique().tolist())}; {b} values {sorted(df[b].unique().tolist())}; pairs: "
                           + "; ".join(f"({_g(x)}, {_g(y)}) x{n}" for (x, y), n in pr.items()), label))
        else:
            for c in tg:
                vc = df[c].value_counts().sort_index()
                out.insert(0, (f"DISTINCT {c} VALUES: {len(vc)} ({'; '.join(f'{_g(k)}: {v} rows' for k, v in vc.items())})", label))
    m = re.search(r"\bexcept\s+([A-Za-z]\w{0,3})\b", q)
    if m and m.group(1) in cols and re.search(r"fixed|hold", q, re.I):
        v = m.group(1)
        keep = [c for c in feats if c != v]
        g = df.groupby(keep)[v].agg(["size", "nunique"])
        allv = df[v].nunique()
        nfull = int((g['nunique'] == allv).sum())
        out.insert(0, (f"MATCHED GROUPS holding {', '.join(keep)} fixed: {len(g)} groups; "
                       + (f"YES - EVERY one of the {len(g)} groups contains all {allv} {v} values" if nfull == len(g) else
                          f"NO - only {nfull} of the {len(g)} groups contain all {allv} {v} values")
                       + f"; group sizes {g['size'].value_counts().to_dict()} (size: number of groups)",
                       label))
    ident = re.search(r"([A-Za-z]\w{0,3})\s*=\s*([A-Za-z]\w{0,3}(?:\s*[+\-]\s*(?:\d+(?:\.\d+)?\s*[×*]\s*)?[A-Za-z]\w{0,3})+)", q)
    if ident and ident.group(1) in cols:
        rhs = ident.group(2).replace("×", "*")
        names = re.findall(r"[A-Za-z]\w{0,3}", rhs)
        if all(n in cols for n in names):
            val = eval(rhs, {"__builtins__": {}}, {n: df[n] for n in names})
            diff = (df[ident.group(1)] - val).abs()
            bad = diff[diff > 1e-9]
            out.insert(0, (f"IDENTITY {ident.group(1)} = {ident.group(2)} over all {len(df)} rows: {len(bad)} rows violate it "
                           f"(|difference| > 1e-9); largest |difference| {diff.max():.3g}", label))
    m = re.search(r"\b([A-Za-z]\w{0,3})\s+(?:is\s+)?(?:larger|greater|higher|bigger)\s+than\s+([A-Za-z]\w{0,3})\b", q)
    if m and m.group(1) in cols and m.group(2) in cols:
        a, b = m.group(1), m.group(2)
        n = int((df[a] > df[b]).sum())
        pc = _hu(0, num=100 * n, den=len(df))
        out.insert(0, (f"ANSWER: {a} > {b} (strictly larger) in {n} rows = {pc}% of {len(df)}; rows where they are equal are NOT counted. "
                       f"{a} > {b} in {n} of {len(df)} rows = {pc}%; equal in {int((df[a] == df[b]).sum())}; "
                       f"{a} < {b} in {int((df[a] < df[b]).sum())}", label))
    if re.search(r"pareto", q, re.I):
        ys = [c for c in resp if c in named][:2] or resp[:2]
        pts = df[ys].dropna()
        front = [i for i in pts.index if not ((pts[ys[0]] <= pts.at[i, ys[0]]) & (pts[ys[1]] <= pts.at[i, ys[1]])
                                             & ((pts[ys[0]] < pts.at[i, ys[0]]) | (pts[ys[1]] < pts.at[i, ys[1]]))).any()]
        out.insert(0, (f"PARETO-OPTIMAL ROWS minimising {ys[0]} and {ys[1]} ({where(0).split(' row')[0]}): {len(front)} rows: "
                       + "; ".join(f"row {i} ({ys[0]} {_g(df.at[i, ys[0]])}, {ys[1]} {_g(df.at[i, ys[1]])})" for i in front[:30]), label))
    if len(loaded) >= 2 and re.search(r"\bjoin|exact replacement|cells? differ|same (?:eight|\w+) feature", q, re.I):
        w = [x for x in loaded if x[3] == "worksheet"]
        c_ = [x for x in loaded if x[3] == "csv"]
        if w and c_:
            dw, dc = w[0][2], c_[0][2]
            fe = [c for c in dw.columns if c and c in dc.columns and not c.upper().startswith("Y")]
            ys = [c for c in dw.columns if c and c in dc.columns and c.upper().startswith("Y")]
            kw = dw.round(9).groupby(fe).size()
            kc = dc.round(9).groupby(fe).size()
            mg = dw.round(9).reset_index().merge(dc.round(9).reset_index(), on=fe, suffixes=("_w", "_c"))
            dif = {y: mg[(mg[y + "_w"] - mg[y + "_c"]).abs() > 1e-10] for y in ys}
            out.insert(0, (f"JOIN {w[0][0]} ('{w[0][4]}', {len(dw)} rows) with {c_[0][0]} ({len(dc)} rows) on the {len(fe)} features "
                           f"({', '.join(fe)}): {len(set(kw.index) & set(kc.index))} feature tuples match ({len(mg)} matched row pairs); "
                           + "; ".join(f"{y} cells differing by more than 1e-10: {len(d)}"
                                       + (" (" + "; ".join(f"worksheet row {int(r['index_w'])} {_g(r[y + '_w'])} vs CSV line {int(r['index_c'])} "
                                                            f"{_g(r[y + '_c'])}" for _, r in d.head(6).iterrows()) + ")" if len(d) else "")
                                       for y, d in dif.items()), w[0][0]))
    if not fixed and not vary and named and re.search(r"\bsum", q, re.I):
        for c in named:
            ndist = len(df[[f for f in feats if f in df.columns]].drop_duplicates())
            out.insert(0, ((f"NO - the {len(df)} rows are {ndist} distinct combinations of the input features {', '.join(feats)} "
                            f"(a grid of design settings), not {len(df)} real buildings of one city; {c} has no unit or time "
                            f"period in the data, so a sum of {c} is NOT a city's annual consumption and should not be given a "
                            f"unit such as kWh. " if re.search(r"\b(?:label|call|city|annual|interpret)", q, re.I) else "")
                           + f"SUM OF ALL {len(df)} {c} VALUES in {loc} = {_hu(_dsum(df[c]))} (no unit is defined by the data; "
                           f"mean {df[c].mean():.4f})", label))
    return out
