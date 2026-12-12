"""Exact facts from a wide load-diagram CSV: one timestamp column, then one numeric column per client/meter at a regular
interval (e.g. 15-minute average power in kW).  Facts follow what the question names: series columns, date labels,
clock-time labels, caps in kW, tariffs in currency per kWh, budgets and savings shortlists.
Energy uses the file's own interval: kWh = kW x interval hours (15 min -> divide by 4)."""
import datetime as dt
import itertools
import re
from functools import lru_cache

import pandas as pd

MONTHS = {m.lower(): i for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July", "August",
                                              "September", "October", "November", "December"], 1)}


def _sniff(path):
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        head, first = f.readline(), f.readline()
    d = max(";,\t", key=head.count)
    return d, head.strip().split(d), first.strip().split(d)


def is_series(path: str) -> bool:
    try:
        if not path.lower().endswith((".csv", ".txt")):
            return False
        d, cols, first = _sniff(path)
        return (len(cols) >= 3 and len(first) == len(cols)
                and bool(re.match(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}", first[0]))
                and all(re.fullmatch(r"-?\d+(?:[.,]\d+)?", v) for v in first[1:]))
    except Exception:
        return False


@lru_cache(maxsize=4)
def load(path: str):
    d, cols, _ = _sniff(path)
    df = pd.read_csv(path, sep=d, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    ts = df.columns[0]
    out = pd.DataFrame({"label": df[ts]})
    out["t"] = pd.to_datetime(df[ts], errors="coerce")
    for c in df.columns[1:]:
        out[c] = pd.to_numeric(df[c].str.replace(",", ".", regex=False), errors="coerce")
    step = out["t"].diff().median()
    return out, list(df.columns[1:]), ts, (step.total_seconds() / 3600 if pd.notna(step) else 0.25)


def _q_dates(text):
    out = []
    for y, m, d in re.findall(r"\b(\d{4})-(\d{2})-(\d{2})(?![ T]\d{2}:\d{2})", text):
        out.append(dt.date(int(y), int(m), int(d)))
    for d, mon, y in re.findall(r"\b(\d{1,2})\s*(" + "|".join(MONTHS) + r")\s*(\d{4})\b", text, re.I):
        out.append(dt.date(int(y), MONTHS[mon.lower()], int(d)))
    for mon, d, y in re.findall(r"\b(" + "|".join(MONTHS) + r")\s+(\d{1,2}),?\s*(\d{4})\b", text, re.I):
        out.append(dt.date(int(y), MONTHS[mon.lower()], int(d)))
    # '25 March and 28 October 2012': a day-month without its own year takes the next year written after it
    for m in re.finditer(r"\b(\d{1,2})\s*(" + "|".join(MONTHS) + r")\b(?!\s*,?\s*\d{4})", text, re.I):
        y = re.search(r"\b(\d{4})\b", text[m.end():])
        if y:
            out.append(dt.date(int(y.group(1)), MONTHS[m.group(2).lower()], int(m.group(1))))
    seen, res = set(), []
    for x in out:
        if x not in seen:
            seen.add(x)
            res.append(x)
    return res


def _f(x, d=2):
    return f"{x:,.{d}f}"


def _last_sunday(y, m):
    import datetime as dt
    d = dt.date(y, m, 31)
    return d - dt.timedelta(days=(d.weekday() + 1) % 7)


def notes_facts(meta_paths, question: str, series):
    """Publisher notes (JSON 'additional_info' / 'variable_info') that settle zero, clock-change, unit and identity questions.
    meta_paths: [(label, path)] of JSON metadata files.  Returns [(text, label)]."""
    import json
    q = question
    sents, lab = [], None
    for label, p in meta_paths:
        try:
            d = json.load(open(p, encoding="utf-8", errors="replace"))
        except Exception:
            continue
        d = d.get("data", d) if isinstance(d, dict) else {}
        info = d.get("additional_info") or {}
        txt = " ".join(str(info.get(k) or "") for k in ("summary", "variable_info")) if isinstance(info, dict) else ""
        txt += " " + str(d.get("abstract") or "")
        ss = [s.strip() for s in re.split(r"(?<=[.])\s+|\r?\n", txt) if len(s.strip()) > 15]
        if ss:
            sents, lab = ss, label
            break
    if not sents:
        return []
    pick = lambda pat: [s for s in sents if re.search(pat, s, re.I)]
    out = []
    years = sorted({int(y) for y in re.findall(r"\b(20\d\d)\b", q)})
    if re.search(r"autumn|october|repeated hour|25 hours|duplicat|extra hour|fall back", q, re.I):
        s = pick(r"october")
        if s:
            out.append((f"PUBLISHER ON THE AUTUMN (OCTOBER) CLOCK CHANGE: '{s[0]}' So the repeated hour is NOT supplied as separate rows: "
                        f"the rows labelled 01:00-01:45 on that day each hold the AGGREGATE of the two clock hours; duplicating the "
                        f"supplied rows cannot recover two separately observed hour profiles (the split is not in the data)", lab))
    if re.search(r"march|spring|23 hours|physical hours|one-to-one|elapsed", q, re.I):
        s = pick(r"march")
        if s:
            out.append((f"PUBLISHER ON THE SPRING (MARCH) CLOCK CHANGE: '{s[0]}' So that day has only 23 physical hours although it has 96 "
                        f"rows: the 01:00-01:45 rows are placeholders for a clock hour that did not exist", lab))
    if re.search(r"physical hours|one-to-one|elapsed|uniform", q, re.I):
        for y in years:
            sp, au = _last_sunday(y, 3), _last_sunday(y, 10)
            both = pick(r"all days present|march|october")
            out.insert(0, (f"NO - 96 ROWS DO NOT PROVE 24 PHYSICAL HOURS: {sp:%d %B %Y} is the March clock-change day (23 hours; per the publisher "
                           f"the 01:00-02:00 values are zero) and {au:%d %B %Y} is the October clock-change day (25 hours; the "
                           f"01:00-02:00 values aggregate two hours). The publisher: " + " ".join(f"'{x}'" for x in both)
                           + " So rows do not map one-to-one to elapsed quarter-hours on those days", lab))
    if re.search(r"missing|observed zero|every zero|zeros? (?:mean|are|is)|no missing", q, re.I):
        s = pick(r"missing|created after|considered zero|march")
        if s:
            out.insert(0, (f"NO - NOT EVERY ZERO IS AN OBSERVED ZERO LOAD. The publisher: " + " ".join(f"'{x}'" for x in s)
                           + " 'No missing values' only means no blank cells: zeros also stand for clients that did not yet exist and for "
                           f"the non-existent March clock hour", lab))
    if re.search(r"municipal|ward|address|location|which (?:of these )?clients|identify|building type|sector", q, re.I):
        s = pick(r"each column|\d+ points")
        out.insert(0, (f"NO - the file has only a timestamp label and anonymous client columns ({', '.join(series)}); there is no client "
                       f"name, type, address, ward or location field, so clients cannot be identified as municipal offices or mapped to "
                       f"wards from the supplied fields. The publisher: " + " ".join(f"'{x}'" for x in s[:3]), lab))
    if re.search(r"original|describe|how many client|client series", q, re.I):
        s = pick(r"\d+ points|clients")
        if s:
            s = sorted(s, key=lambda x: not re.search(r"\d+ points", x))[:1]
            out.insert(0, (f"PUBLISHER DESCRIPTION OF THE ORIGINAL DATASET: " + " ".join(f"'{x}'" for x in s)
                           + f" The supplied teaching CSV has {len(series)} client series columns ({', '.join(series)}), a subset of those",
                           lab))
    if re.search(r"measur|unit|kw\b|what is the field", q, re.I):
        s = pick(r"\bkW\b|kWh")
        if s:
            out.append((f"PUBLISHER UNITS: " + " ".join(f"'{x}'" for x in s), lab))
    return out


def facts(path: str, label: str, question: str, context: str):
    df, series, tscol, hrs = load(path)
    q = question
    named = [s for s in series if re.search(r"\b" + re.escape(s) + r"\b", q, re.I)]
    days = _q_dates(q)
    lead, out = [], []
    per = int(round(24 / hrs)) if hrs else 96
    conv = f"kWh = kW x {hrs:g} h per row (divide by {1 / hrs:g})" if hrs else ""
    df["date"] = df["t"].dt.date

    # ---- file coverage -------------------------------------------------------------------------------------
    if re.search(r"how many (?:client|series|meter|column)|client series|first and last|last timestamp|"
                 r"first timestamp|20\d\d (?:row|timestamp)|rows? carry|per day|readings per day|every date|endpoint|"
                 r"\b20\d\d row\b", q, re.I) or not (named or days):
        cnt = df.groupby("date").size()
        odd = cnt[cnt != per]
        rowsq = re.search(r"\brows?\b|timestamp|date|label|per day|every|endpoint|first and last|coverage|complete", q, re.I)
        txt = f"FILE COVERAGE: {len(series)} client series columns ({', '.join(series)})"
        if rowsq or not re.search(r"how many (?:client|series|meter|column)|client series", q, re.I):
            txt += (f"; {len(df):,} timestamp rows in total; first timestamp label {df['label'].iloc[0]}, last timestamp label "
                    f"{df['label'].iloc[-1]}; interval {hrs * 60:g} minutes ({per} rows per complete date); {len(cnt):,} date labels, "
                    f"of which {(cnt == per).sum():,} are complete; date labels with a different count: "
                    + (", ".join(f"{k} ({v} row{'s' if v != 1 else ''})" for k, v in odd.items()) or "none"))
        lead.append((txt, label))
        for y in sorted(set(int(x) for x in re.findall(r"\b(20\d\d)\b", q))):
            sel = df[df["t"].dt.year == y]
            ndays = 366 if (y % 4 == 0 and (y % 100 or y % 400 == 0)) else 365
            if 0 < len(sel) < per:
                lead.insert(0, (f"NO - the {y} label is NOT a year of {y} consumption: only {len(sel):,} row(s) carry a {y} timestamp "
                                f"({sel['label'].iloc[0]}{' to ' + str(sel['label'].iloc[-1]) if len(sel) > 1 else ''}), "
                                f"far fewer than one complete day ({per} rows). The file's actual first timestamp is {df['label'].iloc[0]} "
                                f"and its last is {df['label'].iloc[-1]}; a reading labelled {sel['label'].iloc[-1]} marks the end of the "
                                f"last interval of the previous day, so the year label misleads", label))
            lead.append((f"ROWS WITH A {y} TIMESTAMP LABEL: {len(sel):,} rows on {sel['date'].nunique()} date labels; "
                         + (f"{y} IS A LEAP YEAR: 366 days x {per} = {366 * per:,}, i.e. {per} rows more than a 365-day year "
                            f"({365 * per:,}) because of 29 February - not duplicate readings; " if ndays == 366 else
                            f"{ndays}-day year x {per} rows per day = {ndays * per:,}; ")
                         + f"first {sel['label'].iloc[0] if len(sel) else '-'}, "
                         f"last {sel['label'].iloc[-1] if len(sel) else '-'}", label))

    # ---- explicit timestamp labels (yyyy-mm-dd hh:mm) -------------------------------------------------------------
    for lab in re.findall(r"\b(\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2})", q):
        row = df[df["label"].str.startswith(lab.replace("T", " "))]
        cols = named or series
        for _, r in row.iterrows():
            lead.append((f"VALUES AT LABEL {r['label']}: " + "; ".join(f"{c} = {r[c]:g} kW" for c in cols), label))

    # ---- series-level checks (first/last positive, zero years) --------------------------------------------------
    if named and re.search(r"first positive|last positive|ends? with zero|all zero|closure|operating|no electricity", q, re.I):
        for c in named:
            pos = df[df[c] > 0]
            yrs = df.groupby(df["t"].dt.year)[c].agg(lambda s: int((s > 0).sum()))
            if re.search(r"can we report|operating|no (?:electricity )?demand|closure|closed", q, re.I) and pos['t'].iloc[0].year > df['t'].iloc[0].year:
                lead.append((f"{c}: ALL-ZERO YEARS ARE NOT EVIDENCE OF ZERO DEMAND: the publisher states that clients created after 2011 "
                             f"have their consumption recorded as zero before they existed, so {c}'s zeros before its first positive "
                             f"value ({pos['label'].iloc[0]}) cannot be reported as a customer operating with no demand", label))
            lead.append((f"{c}: first positive value at label {pos['label'].iloc[0]} ({pos[c].iloc[0]:g} kW); last positive "
                         f"value at label {pos['label'].iloc[-1]} ({pos[c].iloc[-1]:g} kW); positive rows per year: "
                         + ", ".join(f"{y}: {n:,}" for y, n in yrs.items())
                         + "; the publisher: clients created after 2011 have consumption recorded as zero before they existed",
                         label))

    # ---- per-day statistics for named series --------------------------------------------------------------------
    cols = named or []
    for day in days:
        d = df[df["date"] == day]
        if not len(d):
            lead.append((f"NO ROWS are labelled {day:%d %B %Y} in the file", label))
            continue
        for c in cols:
            v = d[c]
            nz = v[v != 0]
            z = d[v == 0]
            mx = d.loc[v.idxmax()]
            energy = v.sum() * hrs
            txt = (f"{c} ON THE {len(d)} ROWS LABELLED {day:%d %B %Y}: ENERGY = {_f(energy)} kWh ({conv}; sum of the power "
                   f"column {_f(v.sum())} kW is NOT energy); mean of all {len(v)} reported power values (zeros kept) = "
                   f"{_f(v.mean())} kW; highest reported power {_f(mx[c])} kW at label {mx['label']}")
            if re.search(r"zero|drop", q, re.I) or len(z):
                txt += (f"; zero rows = {len(z)}" + (f" (labels {z['label'].iloc[0][11:16]} to {z['label'].iloc[-1][11:16]})"
                                                    if len(z) else "")
                        + f"; mean after dropping zeros = {_f(nz.mean()) if len(nz) else 'n/a'} kW over {len(nz)} rows")
                if len(z) and re.search(r"01:00|confined|clock|missing hour", q, re.I):
                    hh = z["t"].dt.hour
                    inside = int(((hh == 1)).sum())
                    txt += (f"; zero rows with labels 01:00-01:45 = {inside}, outside that hour = {len(z) - inside}"
                            f" (all zero labels: {', '.join(x[11:16] for x in z['label'])})")
            if re.search(r"divid|/ ?96|by 96", q, re.I):
                txt += (f"; daily kWh total / {len(v)} = {_f(energy / len(v))}, which is NOT the mean power "
                        f"(it equals the mean power x {hrs:g})")
                lead.insert(0, (f"MEAN REPORTED {c} POWER ON {day:%d %B %Y} = {_f(v.mean())} kW (the average of the {len(v)} reported kW "
                                f"values). The colleague's method is WRONG: daily kWh total {_f(energy)} / {len(v)} = {_f(energy / len(v))}, "
                                f"which is only {hrs:g} x the mean power because {conv}", label))
            lead.append((txt, label))
        if not cols:
            allz = d[(d[series] == 0).all(axis=1)]
            lead.append((f"DATE LABEL {day:%d %B %Y}: {len(d)} rows, labels {d['label'].iloc[0][11:16]} to "
                         f"{d['label'].iloc[-1][11:16]} at a fixed {hrs * 60:g}-minute step; rows where ALL {len(series)} series are "
                         f"zero = {len(allz)}" + (f" (labels {', '.join(x[11:16] for x in allz['label'])})" if len(allz) else ""),
                         label))
        if len(cols) >= 2 and re.search(r"combined|simultaneous|total|cap|together|sum", q, re.I):
            tot = d[cols].sum(axis=1)
            i = tot.idxmax()
            seps = {c: d[c].max() for c in cols}
            txt = (f"COMBINED {' + '.join(cols)} ON {day:%d %B %Y}: highest simultaneous total = {_f(tot.max())} kW at label "
                   f"{d.loc[i, 'label']}; sum of the separate daily maxima = {' + '.join(_f(x) for x in seps.values())} = "
                   f"{_f(sum(seps.values()))} kW (maxima at different labels, so this overstates the simultaneous peak by "
                   f"{_f(sum(seps.values()) - tot.max())} kW)")
            for cap in [float(x.replace(",", "")) for x in re.findall(r"(\d[\d,]*(?:\.\d+)?)\s*kW\b", q)]:
                exc = (tot - cap).clip(lower=0)
                n = int((exc > 0).sum())
                txt = ((f"ENERGY REMOVED BY THE {cap:g} kW CAP = {_f(exc.sum() * hrs)} kWh. " if n and re.search(r"energy|kWh", q, re.I) else
                        f"NO - the {cap:g} kW cap is exceeded. " if n else f"YES - the {cap:g} kW cap covers every label. ")
                       + f"CAP {cap:g} kW ON COMBINED {' + '.join(cols)}, {day:%d %B %Y}: {n} of {len(d)} labels exceed the cap"
                       + (f"; largest excess = {_f(exc.max())} kW at label {d.loc[exc.idxmax(), 'label']}; energy removed by "
                          f"capping = sum of excess {_f(exc.sum())} kW x {hrs:g} h = {_f(exc.sum() * hrs)} kWh" if n else
                          "; the cap covers every label") + ". " + txt)
            lead.insert(0, (txt, label))
        # tariff: currency per kWh before / after a clock label
        rates = re.findall(r"[€$£]\s?(\d+(?:\.\d+)?)\s*/\s*kWh", q)
        cut = re.search(r"before (\d{1,2}):(\d{2})", q)
        if rates and cut and cols:
            hm = int(cut.group(1)) * 60 + int(cut.group(2))
            mins = d["t"].dt.hour * 60 + d["t"].dt.minute
            for c in cols:
                e1, e2 = d.loc[mins < hm, c].sum() * hrs, d.loc[mins >= hm, c].sum() * hrs
                r1, r2 = float(rates[0]), float(rates[-1])
                lead.insert(0, (f"TARIFF {c} {day:%d %B %Y} (literal labels): labels before {cut.group(1)}:{cut.group(2)} "
                                f"({int((mins < hm).sum())} rows) = {_f(e1, 4)} kWh x {r1:g} = {_f(e1 * r1)}; remaining labels "
                                f"({int((mins >= hm).sum())} rows) = {_f(e2, 4)} kWh x {r2:g} = {_f(e2 * r2)}; TOTAL CHARGE = "
                                f"{_f(e1 * r1 + e2 * r2)} (currency)", label))
        # savings shortlist under a budget
        offers = re.findall(r"\b(" + "|".join(map(re.escape, series)) + r")\b[^.;]*?save\s*(\d+(?:\.\d+)?)\s*%[^.;]*?[€$£]\s?([\d,]+)", q)
        bud = re.search(r"budget (?:is|of)?\s*[€$£]\s?([\d,]+)", q, re.I)
        if len(offers) >= 2 and bud:
            B = float(bud.group(1).replace(",", ""))
            opts = [(c, float(p), float(cost.replace(",", "")), d[c].sum() * hrs * float(p) / 100) for c, p, cost in offers]
            best = []
            for k in range(1, len(opts) + 1):
                for sub in itertools.combinations(opts, k):
                    cst = sum(x[2] for x in sub)
                    if cst <= B:
                        best.append((sum(x[3] for x in sub), cst, [x[0] for x in sub]))
            best.sort(key=lambda x: (-x[0], x[1]))
            each = "; ".join(f"{c}: {p:g}% of {_f(d[c].sum() * hrs)} kWh = {_f(s)} kWh saved for {cst:,.0f}" for c, p, cst, s in opts)
            feas = "; ".join(f"{'+'.join(n)} costs {c:,.0f} saves {_f(s)} kWh" for s, c, n in best)
            if best:
                lead.insert(0, (f"BUDGET {B:,.0f} SHORTLIST ({day:%d %B %Y} energy baseline): BEST SUBSET = "
                                f"{' + '.join(best[0][2])}, saving {_f(best[0][0])} kWh at cost {best[0][1]:,.0f}. Each project: "
                                f"{each}. All affordable subsets: {feas}", label))

    if named and len(days) >= 2:
        ds = sorted(x for x in days if (df["date"] == x).any())
        for c in named:
            e = [df.loc[df["date"] == x, c].sum() * hrs for x in ds]
            if len(e) >= 2 and e[0]:
                lead.insert(0, (f"{c} ENERGY CHANGE {ds[0]:%d %B %Y} -> {ds[-1]:%d %B %Y}: {_f(e[0])} kWh -> {_f(e[-1])} kWh; "
                                f"change = {e[-1] - e[0]:+,.2f} kWh = {100 * (e[-1] - e[0]) / e[0]:+.2f}% of the {ds[0]:%d %B %Y} value",
                                label))
    if re.search(r"six.figure|looks like|decimal|what is the field|measur", q, re.I):
        sep, cols_, first = _sniff(path)
        pick = [(c, v) for c, v in zip(cols_[1:], first[1:]) if "," in v and (not named or c in named)]
        if pick:
            c, v = pick[0]
            lead.append(((f"NO - NOT A SIX-FIGURE LOAD. " if re.search(r"six.figure", q, re.I) else "")
                         + f"NUMBER FORMAT: fields are separated by '{sep}' and use a DECIMAL COMMA: the first {c} value '{v}' "
                         f"= {v.replace(',', '.')} (about {float(v.replace(',', '.')):,.2f} kW), not a "
                         f"{len(v.replace(',', ''))}-digit number. Each value is the average power in kW over the "
                         f"{hrs * 60:g}-minute interval ending at the label; {conv}", label))
    return lead + out
