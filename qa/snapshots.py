"""Exact facts from yearly snapshots of one register: two or more small CSVs with identical headers whose file names
carry the year (certificates-2022.csv, certificates-2023.csv, ...), one row per named entity (a building).

Annualised proxy = listed floor area (m²) x listed intensity (kWh/m²/yr); the common cohort is the set of names in every
snapshot; numeric 'Valid Until' values are read as Excel 1900-system serials (1899-12-30 + n days) when asked."""
import re
from functools import lru_cache

import pandas as pd


@lru_cache(maxsize=8)
def _load(path):
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def find(paths):
    """{year: (label, path)} for CSVs sharing one header whose names carry a year, or None."""
    groups = {}
    for label, path in paths:
        if not path.lower().endswith(".csv"):
            continue
        y = re.search(r"(?<!\d)(19\d\d|20\d\d)(?!\d)", label)
        if not y:
            continue
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                h = f.readline().strip()
        except Exception:
            continue
        groups.setdefault(h, {})[int(y.group(1))] = (label, path)
    best = max(groups.values(), key=len, default={})
    if len(best) < 2:
        return None
    df = _load(next(iter(best.values()))[1])
    if len(df) > 5000 or not any(re.search(r"m²|m2|area", c, re.I) for c in df.columns):
        return None
    return dict(sorted(best.items()))


def _roles(df):
    cols = list(df.columns)
    name = next((c for c in cols if df[c].dtype == object or str(df[c].dtype) in ("str", "string")), None)
    for c in cols:  # prefer a text column whose values are mostly unique names
        if not pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() >= 0.8 * len(df) and re.search(r"build|name|site", c, re.I):
            name = c
            break
    area = next((c for c in cols if re.search(r"m²|\bm2\b|area", c, re.I) and "/" not in c), None)
    heat = next((c for c in cols if re.search(r"heat", c, re.I) and re.search(r"kwh", c, re.I)), None)
    elec = next((c for c in cols if re.search(r"elec", c, re.I) and re.search(r"kwh", c, re.I)), None)
    idc = next((c for c in cols if c.strip().lower() == "id"), None)
    rating = next((c for c in cols if re.search(r"current rating", c, re.I)), None)
    prev = next((c for c in cols if re.search(r"previous", c, re.I)), None)
    valid = next((c for c in cols if re.search(r"valid", c, re.I)), None)
    return dict(name=name, area=area, heat=heat, elec=elec, id=idc, rating=rating, prev=prev, valid=valid)


def _f(x, nd=2):
    return f"{x:,.{nd}f}"


def _serial(n):
    return (pd.Timestamp("1899-12-30") + pd.Timedelta(days=int(n))).strftime("%Y-%m-%d (%d %B %Y)")


def facts(paths, question: str, context: str = ""):
    snaps = find(paths)
    if not snaps:
        return []
    q = question
    years = list(snaps)
    dfs = {y: _load(p) for y, (l, p) in snaps.items()}
    lab = {y: l for y, (l, p) in snaps.items()}
    R = _roles(dfs[years[-1]])
    nm, A, Hh, E = R["name"], R["area"], R["heat"], R["elec"]
    if not (nm and A):
        return []
    lead, out = [], []
    names_all = set.intersection(*[set(d[nm].astype(str)) for d in dfs.values()])
    qy = [int(y) for y in re.findall(r"(?<!\d)(20\d\d|19\d\d)(?!\d)", q) if int(y) in dfs]
    want_h = bool(Hh and re.search(r"heat", q, re.I))
    want_e = bool(E and re.search(r"electric", q, re.I))
    both = re.search(r"heating[- ]plus[- ]electricity|heating and electricity|energy use\b|energy proxy", q, re.I) or (want_h and want_e) or not (want_h or want_e)
    cols = [c for c in ([Hh, E] if both else [Hh] if want_h else [E]) if c]
    ptxt = " + ".join(cols)

    def proxy(df, c=None):
        cc = [c] if c else cols
        return df[A] * df[cc].sum(axis=1)

    # ---- named entities -------------------------------------------------------------------------------------------
    named = []
    every = sorted(set().union(*[set(d[nm].astype(str)) for d in dfs.values()]), key=len, reverse=True)
    for n in every:
        if re.search(r"(?<!\w)" + re.escape(n) + r"(?!\w)", q, re.I) and not any(n in m for m in named):
            named.append(n)

    # ---- counts / cohort -------------------------------------------------------------------------------------------
    if re.search(r"how many (?:buildings|entries|rows)|listed in each|all three|twice as long|cohort|newly", q, re.I):
        new = set(dfs[years[-1]][nm].astype(str)) - set().union(*[set(dfs[y][nm].astype(str)) for y in years[:-1]])
        lead.append(("ANSWER: buildings listed per year: " + "; ".join(f"{y} = {len(d)}" for y, d in dfs.items())
                     + f"; listed in all {len(years)} years = {len(names_all)}; only in {years[-1]} = {len(new)}. "
                     + (f"NO - the {len(new)} names that appear only in {years[-1]} cannot be called newly built: the files only show they "
                      f"were not listed before. " if re.search(r"newly|new build|newly built", q, re.I) else "")
                     + "ROWS PER SNAPSHOT: " + "; ".join(f"{y} ({lab[y]}): {len(d)} buildings" for y, d in dfs.items())
                     + f"; present in all {len(years)} snapshots (common cohort, by exact {nm}): {len(names_all)}; names only in "
                     f"{years[-1]}: {len(new)}. A name absent from earlier snapshots only shows it was not listed there, not that the "
                     "building is newly built", lab[years[-1]]))

    # ---- IDs across snapshots ----------------------------------------------------------------------------------------
    if R["id"] and re.search(r"\bIDs?\b|join", q):
        for n in named[:2]:
            ids = {y: d.loc[d[nm].astype(str) == n, R["id"]].tolist() for y, d in dfs.items()}
            pres = [y for y, v in ids.items() if v]
            txt = (f"ANSWER: {n} IDs by snapshot: " + "; ".join(f"{y} = ID {', '.join(map(str, v)) or 'absent'}" for y, v in ids.items())
                   + ". " + f"{n} IS PRESENT IN {'ALL ' + str(len(ids)) if len(pres) == len(ids) else str(len(pres)) + ' of ' + str(len(ids))} "
                   f"SNAPSHOTS, with " + ", ".join(f"ID {', '.join(map(str, v))} in {y}" for y, v in ids.items() if v)
                   + (f" (the ID CHANGES between snapshots)" if len({tuple(v) for v in ids.values() if v}) > 1 else "")
                   + f". {n} IDs: " + "; ".join(f"{y}: {', '.join(map(str, v)) or 'absent'}" for y, v in ids.items()))
            others = []
            for y, v in ids.items():
                for i in v:
                    for y2, d2 in dfs.items():
                        if y2 != y:
                            hit = d2.loc[d2[R["id"]] == i, nm].tolist()
                            if hit and hit[0] != n:
                                others.append(f"ID {i} ({y}) is '{hit[0]}' in {y2}")
                            elif not hit:
                                others.append(f"ID {i} ({y}) does not occur in {y2}")
            txt += (". " + "; ".join(dict.fromkeys(others)) if others else "") + f". IDs are not stable across snapshots: join on {nm}, not ID"
            lead.insert(0, (txt, lab[years[-1]]))

    # ---- per named entity values and changes -------------------------------------------------------------------------
    idq = bool(R["id"] and re.search(r"\bIDs?\b|join", q))
    for n in ([] if idq else named[:3]):
        rows = {y: d[d[nm].astype(str) == n] for y, d in dfs.items()}
        parts = []
        vals = {}
        for y, r in rows.items():
            if not len(r):
                parts.append(f"{y}: not listed")
                continue
            r = r.iloc[0]
            seg = [f"{R['rating']} {r[R['rating']]}" if R["rating"] else "", f"{A} {r[A]:,.0f}"]
            seg += [f"{c} {r[c]}" for c in (Hh, E) if c]
            if R["prev"]:
                seg.append(f"{R['prev']} {r[R['prev']] if pd.notna(r[R['prev']]) else 'blank'}")
            p = float(r[A] * sum(float(r[c]) for c in cols))
            vals[y] = p
            seg.append(f"annualised {ptxt} proxy = {r[A]:,.0f} m² x {'(' + ' + '.join(str(r[c]) for c in cols) + ')' if len(cols) > 1 else r[cols[0]]} = {_f(p)} kWh/yr")
            parts.append(f"{y}: " + "; ".join(s for s in seg if s))
        txt = f"{n} BY SNAPSHOT: " + " || ".join(parts)
        ys = [y for y in (qy or years) if y in vals]
        if len(ys) >= 2:
            a, b = ys[0], ys[-1]
            txt = (f"{n} {ptxt.upper()} PROXY {a} -> {b}: {_f(vals[a])} -> {_f(vals[b])} kWh/yr; change {vals[b] - vals[a]:+,.2f} = "
                   f"{100 * (vals[b] - vals[a]) / vals[a]:+.2f}% of {a}. A certificate-to-certificate change is not a measured "
                   f"retrofit saving. " + txt)
            if E and want_e and not both:
                ea = float(rows[a].iloc[0][E]); eb = float(rows[b].iloc[0][E])
                txt = (f"{n} {E} {a} -> {b}: {ea} -> {eb} = {eb - ea:+.2f} kWh/m²/yr ({100 * (eb - ea) / ea:+.2f}%)"
                       + (f"; {R['rating']} {rows[a].iloc[0][R['rating']]} -> {rows[b].iloc[0][R['rating']]}" if R["rating"] else "")
                       + ". " + txt)
        lead.insert(0, (txt, lab[years[-1]]))

    # ---- two named entities: compare proxies -------------------------------------------------------------------------
    if len(named) >= 2 and re.search(r"larger|bigger|which has|between", q, re.I):
        y = qy[-1] if qy else years[-1]
        d = dfs[y]
        c = Hh if want_h and not want_e else E if want_e and not want_h else None
        seg = []
        for n in named[:2]:
            r = d[d[nm].astype(str) == n]
            if len(r):
                r = r.iloc[0]
                v = float(r[A] * (r[c] if c else sum(float(r[x]) for x in cols)))
                seg.append((v, f"{n}: intensity {r[c] if c else ' + '.join(str(r[x]) for x in cols)} kWh/m²/yr x {r[A]:,.0f} m² = {_f(v)} kWh/yr"))
        if len(seg) == 2:
            big = max(seg)[1].split(":")[0]
            lead.insert(0, (f"{y} ANNUALISED {(c or ptxt).upper()} PROXY: " + "; ".join(s for _, s in seg)
                            + f"; LARGER annual proxy: {big} (a higher intensity does not mean a larger annual total when floor "
                            f"area differs)", lab[y]))

    # ---- totals: every row vs common cohort --------------------------------------------------------------------------
    if re.search(r"every listed row|all rows|in all three|common|cohort|gone up|total", q, re.I) and not named and             re.search(r"proxy|energy|gone up|total", q, re.I):
        a = qy[0] if qy else years[0]
        b = qy[-1] if len(qy) > 1 else years[-1]
        if re.search(r"since the (\d{4})", q):
            a = int(re.search(r"since the (\d{4})", q).group(1))
            b = years[-1]
        if a in dfs and b in dfs and a != b:
            ta, tb = proxy(dfs[a]).sum(), proxy(dfs[b]).sum()
            ca = proxy(dfs[a][dfs[a][nm].astype(str).isin(names_all)]).sum()
            cb = proxy(dfs[b][dfs[b][nm].astype(str).isin(names_all)]).sum()
            lead.insert(0, (f"ANNUALISED {ptxt} PROXY TOTALS {a} -> {b}: every listed row {_f(ta)} ({len(dfs[a])} rows) -> {_f(tb)} kWh/yr "
                            f"({len(dfs[b])} rows) = {100 * (tb - ta) / ta:+.2f}%; common cohort only ({len(names_all)} buildings in all "
                            f"{len(years)} snapshots) {_f(ca)} -> {_f(cb)} kWh/yr = {100 * (cb - ca) / ca:+.2f}%", lab[b]))

    # ---- simple vs area-weighted mean ---------------------------------------------------------------------------------
    if re.search(r"average|mean", q, re.I) and re.search(r"weight", q, re.I):
        c = E if want_e or not want_h else Hh
        seg = []
        for y in (qy or years):
            d = dfs[y]
            if re.search(r"common|all three|cohort", q, re.I):
                d = d[d[nm].astype(str).isin(names_all)]
            seg.append(f"{y} ({len(d)} buildings): simple mean {d[c].mean():.2f}; floor-area-weighted mean sum(area x {c}) / sum(area) = "
                       f"{(d[A] * d[c]).sum() / d[A].sum():.2f}")
        lead.insert(0, (f"{c} AVERAGES{' (common cohort)' if re.search(r'common|all three|cohort', q, re.I) else ''}: " + "; ".join(seg), lab[years[-1]]))

    # ---- hypothetical cut ----------------------------------------------------------------------------------------------
    cut = re.search(r"(\d+(?:\.\d+)?)\s*%", q)
    if cut and re.search(r"cut|reduc|sav", q, re.I):
        y = qy[-1] if qy else years[-1]
        d = dfs[y].copy()
        c = E if want_e or not want_h else Hh
        d["_p"] = d[A] * d[c]
        top = d.sort_values("_p", ascending=False).iloc[0]
        hi = d.sort_values(c, ascending=False).iloc[0]
        f = float(cut.group(1)) / 100
        lead.insert(0, (f"LARGEST {cut.group(1)}% REDUCTION IN {y} = {top[nm]}: {_f(f * top['_p'])} kWh/yr (= {f:g} x {top[A]:,.0f} m² x "
                        f"{top[c]} {c}); highest {c} is {hi[nm]} ({hi[c]} kWh/m²/yr, "
                        f"reduction {_f(f * hi['_p'])} kWh/yr) - {'the SAME building' if hi[nm] == top[nm] else 'a DIFFERENT building'}", lab[y]))

    # ---- top intensity ----------------------------------------------------------------------------------------------------
    if re.search(r"tops|highest|largest", q, re.I) and not cut:
        y = qy[-1] if qy else years[-1]
        for c in [x for x in (Hh, E) if x and re.search(x.split()[0][:5], q, re.I)]:
            r = dfs[y].sort_values(c, ascending=False).iloc[0]
            out.append((f"{y} HIGHEST {c}: {r[nm]} {r[c]} kWh/m²/yr ({r[A]:,.0f} m²)", lab[y]))

    # ---- blank previous rating ----------------------------------------------------------------------------------------------
    if R["prev"] and re.search(r"no previous|previous rating value|blank", q, re.I):
        for y in (qy or years):
            d = dfs[y]
            b = d[d[R["prev"]].isna()]
            lead.insert(0, (f"{y}: {len(b)} row(s) with a blank {R['prev']}: " + "; ".join(
                f"{r[nm]} (ID {r[R['id']]}, {R['rating']} {r[R['rating']]})" for _, r in b.iterrows())
                + ". A blank cell does not show this is the first certificate or a new building", lab[y]))

    # ---- a column named in the question: what the sources say about it --------------------------------------------------
    docs = ""
    for l, pth in paths:
        if pth.lower().endswith((".md", ".txt", ".json")):
            try:
                docs += open(pth, encoding="utf-8", errors="replace").read()
            except Exception:
                pass
    for c in dfs[years[-1]].columns:
        if c in (nm, A, Hh, E) or len(c) < 4 or not re.search(re.escape(c), q, re.I):
            continue
        if re.search(r"\bunit|tonnes?|publish|meaning|mean\b|what is missing|multiply", q, re.I):
            vals = "; ".join(f"{n} {y}: {dfs[y].loc[dfs[y][nm].astype(str) == n, c].iloc[0]}" for n in named[:2] for y in years
                             if (dfs[y][nm].astype(str) == n).any())
            lead.insert(0, (f"COLUMN '{c}': {vals}. The header gives no unit (no tonnes, kg per m², period or scope), and the supplied "
                            + ("notes mention it" if re.search(re.escape(c), docs, re.I) else "notes and metadata do not define it")
                            + "; treating it as annual tonnes or multiplying it by floor area would need a documented unit basis",
                            lab[years[-1]]))
    # ---- serial dates ---------------------------------------------------------------------------------------------------------
    for n in re.findall(r"(?<![\d.])(4\d{4})(?![\d.])", q):
        lead.insert(0, (f"{R['valid'] or 'value'} {n} as an Excel 1900-system serial: 1899-12-30 + {n} days = {_serial(int(n))}. The year "
                        "in the snapshot's file name is not an expiry date", lab[years[-1]]))
    return lead + out
