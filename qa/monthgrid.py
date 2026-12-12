"""Exact facts from a month-by-year grid CSV: first column holds month names (possibly misspelt, e.g. 'Febuary') and
a 'Totals' row; the other columns are years.  Facts: populated / blank months per year, recomputed totals vs the Totals
row, peak months, and month-range subtotals with percentage change."""
import re
from functools import lru_cache

import pandas as pd

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]


def _month(s):
    s = str(s).strip().lower()
    for i, m in enumerate(MONTHS):
        if s == m or (len(s) >= 3 and s[:3] == m[:3]):
            return i + 1
    return None


@lru_cache(maxsize=4)
def load(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    first = df.columns[0]
    rows = {}
    total = None
    for _, r in df.iterrows():
        k = str(r[first]).strip()
        if re.match(r"totals?$", k, re.I):
            total = r
        elif _month(k):
            rows[_month(k)] = r
    years = [c for c in df.columns[1:] if re.fullmatch(r"\s*(19|20)\d\d\s*", str(c))]
    return first, rows, total, years


def is_grid(path):
    if not path.lower().endswith(".csv"):
        return False
    try:
        _, rows, _, years = load(path)
        return len(rows) >= 10 and len(years) >= 2
    except Exception:
        return False


def _v(x):
    try:
        return float(str(x).replace(",", "").strip())
    except ValueError:
        return None


def facts(paths, question: str, context: str = ""):
    q = question
    out = []
    for label, path in paths:
        if not is_grid(path):
            continue
        first, rows, total, years = load(path)
        qy = sorted([y for y in years if re.search(r"\b" + y.strip() + r"\b", q)], key=lambda y: q.find(y.strip())) or years
        if re.search(r"(?:" + "|".join(MONTHS) + r")\s+(?:through|to)", q, re.I):
            qy = sorted(qy)
        colm = re.search(r"\b((?:19|20)\d\d) column", q)
        if colm and colm.group(1) in [y.strip() for y in qy]:
            qy = sorted(qy, key=lambda y: y.strip() != colm.group(1))
        lead = []
        for y in qy:
            vals = {m: _v(rows[m][y]) for m in sorted(rows)}
            pop = [m for m, v in vals.items() if v is not None]
            blank = [m for m, v in vals.items() if v is None]
            s = sum(vals[m] for m in pop)
            tv = _v(total[y]) if total is not None else None
            peak = max(pop, key=lambda m: vals[m]) if pop else None
            lead.append((f"{label} column {y}: {len(pop)} populated months"
                         + (f" ({MONTHS[pop[0] - 1].title()}-{MONTHS[pop[-1] - 1].title()})" if pop else "")
                         + f"; blank months: {', '.join(MONTHS[m - 1].title() for m in blank) or 'none'}; sum of the populated months = {s:,.0f}"
                         + (f"; Totals row = {tv:,.0f} ({'AGREES' if abs(s - tv) < 0.5 else f'DIFFERS by {tv - s:+,.0f}'})" if tv is not None
                            else "; Totals row blank")
                         + (f"; highest month {MONTHS[peak - 1].title()} = {vals[peak]:,.0f}" if peak else "")
                         + ("; a partial-year sum is not a full-year figure" if blank else ""), label))
        rng = re.search(r"(" + "|".join(MONTHS) + r")\s+(?:through|to|-|–)\s+(" + "|".join(MONTHS) + r")", q, re.I)
        if rng:
            a, b = MONTHS.index(rng.group(1).lower()) + 1, MONTHS.index(rng.group(2).lower()) + 1
            subs = {}
            for y in qy:
                vals = [_v(rows[m][y]) for m in range(a, b + 1) if m in rows]
                if all(v is not None for v in vals):
                    subs[y] = sum(vals)
            if subs:
                ys = list(subs)
                txt = (f"{label} {MONTHS[a - 1].title()}-{MONTHS[b - 1].title()} SUBTOTALS: "
                       + "; ".join(f"{y} = {subs[y]:,.0f}" for y in ys))
                if len(ys) >= 2:
                    txt += f"; change {ys[0]} -> {ys[-1]} = {subs[ys[-1]] - subs[ys[0]]:+,.0f} = {100 * (subs[ys[-1]] - subs[ys[0]]) / subs[ys[0]]:+.2f}% of {ys[0]}"
                lead.insert(0, (txt, label))
        if re.search(r"highest|peak", q, re.I) and len(qy) >= 2:
            seg = []
            for y in qy:
                vals = {m: _v(rows[m][y]) for m in rows if _v(rows[m][y]) is not None}
                pk = max(vals, key=vals.get)
                seg.append(f"{y}: {MONTHS[pk - 1].title()} {vals[pk]:,.0f}")
            lead.insert(0, (f"{label} PEAK MONTH PER YEAR: " + "; ".join(seg), label))
        if re.search(r"co2|carbon|emission|tonnes", q, re.I):
            lead.insert(0, (f"NOT DIRECTLY CONVERTIBLE: {label} gives only month-by-year numbers with no unit, no energy carrier and no "
                            f"emission factor in the file; converting a total (e.g. {qy[0]} Totals row) to tonnes of CO2 needs the unit of "
                            f"the values (e.g. kWh), what was measured (electricity, gas, ...) and an emission factor for that year and "
                            f"scope from a documented source", label))
        out += lead
    return out
