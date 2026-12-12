"""Exact facts from a small yearly table (one row per year: cumulative and annual columns, e.g. net cumulative balance,
annual net, annual plantings, annual removals stored as negatives).  Facts: the full table, column totals, cumulative
change between two years reconciled with the annual entries, and question-defined hypothetical arithmetic."""
import re
from functools import lru_cache

import pandas as pd


@lru_cache(maxsize=4)
def load(path):
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        head = f.readline()
    sep = ";" if head.count(";") > head.count(",") else ","
    df = pd.read_csv(path, sep=sep, encoding="utf-8-sig", keep_default_na=False, na_values=[""])
    df.columns = [str(c).strip() for c in df.columns]
    return df


def year_col(df):
    return next((c for c in df.columns if re.fullmatch(r"annee|année|year|yr", c, re.I)), None)


def is_yeartable(path):
    if not path.lower().endswith(".csv"):
        return False
    try:
        with open(path, "rb") as f:
            if sum(1 for _ in zip(range(60), f)) >= 45:
                return False
        df = load(path)
    except Exception:
        return False
    yc = year_col(df)
    if not yc or not (2 <= len(df) <= 40):
        return False
    num = [c for c in df.columns if c != yc and pd.api.types.is_numeric_dtype(df[c])]
    return len(num) >= 2 and any(re.search(r"cumul", c, re.I) for c in num)


def _n(x):
    return f"{x:,.0f}" if float(x) == int(x) else f"{x:,.2f}"


def facts(paths, question: str, context: str = ""):
    q = question
    out = []
    for label, path in paths:
        if not is_yeartable(path):
            continue
        df = load(path)
        yc = year_col(df)
        num = [c for c in df.columns if c != yc and pd.api.types.is_numeric_dtype(df[c])]
        cum = next(c for c in num if re.search(r"cumul", c, re.I))
        ann = next((c for c in num if c != cum and re.search(r"net|solde", c, re.I)), None)
        plant = next((c for c in num if re.search(r"plant", c, re.I)), None)
        rem = next((c for c in num if re.search(r"abatt|remov|fell|cut", c, re.I)), None)
        other = [c for c in df.columns if c not in num and c != yc]
        rows = "; ".join(f"{int(r[yc])}" + "".join(f" {c}={r[c]}" for c in other) + ": " + ", ".join(f"{c} {_n(r[c])}" for c in num)
                         for _, r in df.iterrows())
        lead = [(f"{label} ({len(df)} rows): {rows}", label)]
        years = [int(y) for y in re.findall(r"\b(20\d\d)\b", q) if int(y) in set(df[yc].astype(int))]
        last = df.iloc[-1]
        # totals across the published rows
        tot_q = re.search(r"total|across|sum|added every|altogether|since", q, re.I)
        if tot_q:
            seg = [f"sum of {c} = {_n(df[c].sum())}" for c in (plant, rem, ann) if c]
            lead.insert(0, (f"{label} TOTALS over {len(df)} entries ({int(df[yc].min())}-{int(df[yc].max())}): " + "; ".join(seg)
                            + f"; latest cumulative {cum} ({int(last[yc])}) = {_n(last[cum])}; adding every {cum} entry would give "
                            f"{_n(df[cum].sum())}, which double counts (each cumulative entry already includes the earlier years)"
                            + (f"; removals are stored as negative numbers ({rem})" if rem and (df[rem] < 0).any() else ""), label))
        # one year
        if len(years) == 1 and not tot_q and not re.search(r"hypothetical|benchmark", q, re.I):
            r = df[df[yc].astype(int) == years[0]].iloc[0]
            seg = ", ".join(f"{c} {_n(r[c])}" for c in num)
            chk = ""
            if plant and rem and ann:
                chk = f"; {plant} + {rem} = {_n(r[plant])} + ({_n(r[rem])}) = {_n(r[plant] + r[rem])} vs {ann} {_n(r[ann])}"
            lead.insert(0, (f"{label} {years[0]}: {seg}{chk}; planted {_n(r[plant]) if plant else '-'}, removed {_n(abs(r[rem])) if rem else '-'} "
                            f"(stored as {_n(r[rem]) if rem else '-'})", label))
        # change in cumulative between two years
        if len(years) >= 2 and (not tot_q or re.search(r"reconcil|go up|went up|between", q, re.I)):
            a, b = sorted(years)[0], sorted(years)[-1]
            ra = df[df[yc].astype(int) == a].iloc[0]
            rb = df[df[yc].astype(int) == b].iloc[0]
            mid = df[(df[yc].astype(int) > a) & (df[yc].astype(int) <= b)]
            txt = f"{cum} {a} -> {b}: {_n(ra[cum])} -> {_n(rb[cum])} = {rb[cum] - ra[cum]:+,.0f}"
            if ann:
                txt += (f"; {ann} entries after {a} up to {b}: " + " + ".join(f"{int(x[yc])} {_n(x[ann])}" for _, x in mid.iterrows())
                        + f" = {_n(mid[ann].sum())} ({'MATCHES' if abs(mid[ann].sum() - (rb[cum] - ra[cum])) < 0.5 else 'does not match'} the cumulative change)")
            lead.insert(0, (txt, label))
        # benchmark / hypothetical arithmetic on the latest cumulative figure
        bench = re.search(r"(\d[\d,]*)\s*(?:net additional trees|benchmark)|benchmark (?:of )?(\d[\d,]*)", q, re.I)
        add = re.search(r"add\s+(\d[\d,]*)\s+plantings?", q, re.I)
        sub = re.search(r"(\d[\d,]*)\s+removals?", q, re.I)
        if bench or add:
            base = float(last[cum])
            txt = f"STARTING POINT: published {int(last[yc])} {cum} = {_n(base)}"
            val = base
            if add:
                p = float(add.group(1).replace(",", ""))
                m = float(sub.group(1).replace(",", "")) if sub else 0
                val = base + p - m
                txt += f"; hypothetical {_n(base)} + {_n(p)} plantings - {_n(m)} removals = {_n(val)}"
            if bench:
                bv = float((bench.group(1) or bench.group(2)).replace(",", ""))
                txt += (f"; vs benchmark {_n(bv)}: {val - bv:+,.0f} ({'ABOVE / passes' if val >= bv else 'BELOW / fails'}); "
                        f"{_n(val)} is {100 * val / bv:.2f}% of the benchmark ({100 * (val - bv) / bv:+.2f}%)")
            lead.insert(0, (txt, label))
        out += lead
    return out
