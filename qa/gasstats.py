"""Exact facts from gas-network open-data exports (';'-separated CSV + DatasetMetadata.json field list):

(A) monthly climate-correction tables: annee, mois, version and per-operator columns consommation_brute_<op>,
    consommation_corrigee_<op>, correction_climatique_<op> (units from the metadata, e.g. GWh), plus profile ratios;
(B) annual regional / sector tables: annee_consommation, region label, sector label, delivery-point count and
    consommation_annuelle_en_mwh.

The question picks the operator, month(s)/year(s), region(s) and sector; facts lead with the figure asked for."""
import json
import re
import unicodedata
from functools import lru_cache

import pandas as pd

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
OPS = {"grdf": "grdf", "grtgaz b": "grtgazb", "grt gaz b": "grtgazb", "grtgaz h": "grtgazh", "grt gaz h": "grtgazh",
       "terega": "tigfh", "tigf": "tigfh"}
SECTORS = {"residential": "residentiel", "household": "residentiel", "tertiary": "tertiaire", "commercial": "tertiaire",
           "services": "tertiaire", "industry": "industrie", "industrial": "industrie", "agriculture": "agriculture",
           "agricultural": "agriculture"}


def _fold(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


@lru_cache(maxsize=6)
def _load(path):
    df = pd.read_csv(path, sep=";", encoding="utf-8-sig", keep_default_na=False, na_values=[""], low_memory=False)
    df.columns = [c.strip().lstrip("﻿") for c in df.columns]
    return df


def _head(path):
    try:
        with open(path, encoding="utf-8-sig", errors="replace") as f:
            return [h.strip() for h in f.readline().split(";")]
    except Exception:
        return []


def kind(path):
    if not path.lower().endswith(".csv"):
        return None
    h = set(_head(path))
    if {"annee", "mois"} <= h and any(c.startswith("correction_climatique_") for c in h):
        return "monthly"
    if "nombre_points_de_livraison" in h and any("consommation" in c for c in h) and any("region" in c for c in h):
        return "regional"
    return None


def _units(paths):
    u = {}
    for _, p in paths:
        if not p.lower().endswith(".json"):
            continue
        try:
            d = json.load(open(p, encoding="utf-8", errors="replace"))
        except Exception:
            continue
        for f in d.get("fields", []) if isinstance(d, dict) else []:
            a = f.get("annotations")
            if isinstance(a, str):
                m = re.search(r"'unit':\s*'([^']+)'", a)
                a = {"unit": m.group(1)} if m else {}
            if isinstance(a, dict) and a.get("unit"):
                u[f.get("name")] = a["unit"]
    return u


def _months(q):
    out = []
    for m in re.finditer(r"\b(" + "|".join(MONTHS) + r")\s+(20\d\d)\b", q, re.I):
        out.append((int(m.group(2)), MONTHS.index(m.group(1).lower()) + 1))
    return out


def _monthly(df, q, label, units):
    fq = _fold(q)
    op = next((v for k, v in OPS.items() if re.search(r"\b" + k + r"\b", fq)), "grdf")
    raw, cor, cc = f"consommation_brute_{op}", f"consommation_corrigee_{op}", f"correction_climatique_{op}"
    if raw not in df or not re.search(r"grdf|grt|terega|raw|corrected|climat|correction|roll up|month", q, re.I):
        return []
    if re.search(r"hypothetical", q, re.I) and re.search(r"\bP0\d", q):
        return []
    u = units.get(raw, "GWh")
    for c in (raw, cor, cc):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.sort_values(["annee", "mois"])
    out = []
    for y, m in _months(q):
        r = df[(df["annee"] == y) & (df["mois"] == m)]
        name = f"{MONTHS[m - 1].title()} {y}"
        if not len(r):
            out.append((f"{op.upper()} {name}: no row in {label}", label))
            continue
        r = r.iloc[0]
        d = r[cor] - r[raw]
        out.append((f"{op.upper()} {name} ({label}, version '{r['version']}', published {r.get('date_d_integration', '')}): raw "
                    f"consumption ({raw}) = {r[raw]:,.0f} {u}; climate-corrected ({cor}) = {r[cor]:,.0f} {u}; published climate "
                    f"correction ({cc}) = {r[cc]:+,.0f} {u}; corrected - raw = {d:+,.0f} {u}"
                    + (f" (differs from the published correction by {d - r[cc]:+,.0f} {u})" if abs(d - r[cc]) > 1e-9 else
                       " (equals the published correction)")
                    + f"; adjustment as % of raw = {100 * d / r[raw]:+.2f}% (published correction / raw = {100 * r[cc] / r[raw]:+.2f}%)",
                    label))
        prof = re.search(r"\bP0?(\d{2,3})\b", q)
        if prof:
            p = f"p{int(prof.group(1)):03d}"
            rc = [c for c in df.columns if p in c]
            if rc:
                out.append((f"{name} profile {p.upper()} ratios: " + "; ".join(f"{c} = {r[c]}" for c in rc), label))
    years = sorted({int(y) for y in re.findall(r"\b(20\d\d)\b", q)})
    if re.search(r"roll up|whole|annual|over \d{4}|all twelve|total|which month|biggest|largest", q, re.I):
        for y in years:
            s = df[df["annee"] == y]
            if not len(s):
                continue
            R, C, K = s[raw].sum(), s[cor].sum(), s[cc].sum()
            vers = s["version"].value_counts().to_dict()
            txt = ((f"{op.upper()} {y}: THE CLIMATE-CORRECTED TOTAL IS {100 * C / R:.2f}% OF THE RAW TOTAL (i.e. {100 * (C - R) / R:+.2f}% above raw). "
                    if re.search(r"percent|%|ratio", q, re.I) else
                    f"{op.upper()} {y} ANSWER: raw {R / 1000:,.3f} TWh; climate-corrected {C / 1000:,.3f} TWh; difference corrected - raw = "
                    f"{C - R:+,.0f} GWh (= {(C - R) / 1000:+,.3f} TWh). ")
                   + f"{op.upper()} {y} ROLL-UP ({len(s)} monthly rows; versions {vers}): raw {R:,.0f} {u} = {R / 1000:,.3f} TWh; "
                   f"climate-corrected {C:,.0f} {u} = {C / 1000:,.3f} TWh; corrected - raw = {C - R:+,.0f} {u}; sum of published "
                   f"corrections = {K:+,.0f} {u}; corrected / raw = {100 * C / R:.2f}% (annual totals, i.e. weighted by consumption; "
                   f"the simple mean of the monthly ratios is {100 * (s[cor] / s[raw]).mean():.2f}%)") if u == "GWh" else \
                f"{op.upper()} {y}: raw {R:,.0f} {u}; corrected {C:,.0f} {u}; corrected/raw {100 * C / R:.2f}%"
            out.insert(0, (txt, label))
            if re.search(r"which month|biggest|largest|magnitude", q, re.I):
                i = s[cc].abs().idxmax()
                r = s.loc[i]
                out.insert(0, (f"{op.upper()} {y} LARGEST |published climate correction|: {MONTHS[int(r['mois']) - 1].title()} {y} = "
                               f"{r[cc]:+,.0f} {u} ({'upward' if r[cc] > 0 else 'downward'} adjustment: corrected {r[cor]:,.0f} vs raw "
                               f"{r[raw]:,.0f}); next: " + "; ".join(
                                   f"{MONTHS[int(x['mois']) - 1].title()} {x[cc]:+,.0f}" for _, x in s.loc[s[cc].abs().sort_values(
                                       ascending=False).index[1:4]].iterrows()), label))
    return out


def _regional(df, q, label):
    fq = _fold(q)
    year_c = next(c for c in df.columns if "annee" in c)
    reg_c = next(c for c in df.columns if c.startswith("libelle_region"))
    sec_c = next((c for c in df.columns if "secteur" in c and c.startswith("libelle")), None)
    pts = "nombre_points_de_livraison"
    con = next(c for c in df.columns if c.startswith("consommation"))
    regs = [r for r in df[reg_c].dropna().unique() if re.search(r"\b" + re.escape(_fold(r)) + r"\b", fq)]
    regs.sort(key=lambda r: fq.find(_fold(r)))
    secs = []
    if sec_c:
        for k, v in SECTORS.items():
            if re.search(r"\b" + k, fq):
                secs += [s for s in df[sec_c].dropna().unique() if _fold(s).replace("?", "e").startswith(v[:6]) or
                         _fold(s).startswith(v[:4]) and v[:4] in ("resi", "tert", "indu", "agri") and _fold(s)[:4] == v[:4]]
        secs = list(dict.fromkeys(secs))
    years = sorted({int(y) for y in re.findall(r"\b(20\d\d)\b", q)})
    if not regs or not years:
        return []
    out, per = [], {}
    for reg in regs:
        for y in years:
            s = df[(df[reg_c] == reg) & (pd.to_numeric(df[year_c], errors="coerce") == y)]
            if secs:
                s = s[s[sec_c].isin(secs)]
            P, C = s[pts].sum(), s[con].sum()
            if not P:
                continue
            per[(reg, y)] = (C, P)
            out.append((f"{reg} {y}{' ' + '/'.join(secs) if secs else ''} ({label}, {len(s)} rows): {con} = {C:,.3f} MWh; {pts} = {P:,.0f}; "
                        f"per delivery point = {C:,.3f} / {P:,.0f} = {C / P:,.4f} MWh = {1000 * C / P:,.1f} kWh per point (per delivery "
                        f"point, not per resident)", label))
    if len(regs) == 1 and len(years) >= 2:
        a, b = (regs[0], years[0]), (regs[0], years[-1])
        if a in per and b in per:
            (ca, pa), (cb, pb) = per[a], per[b]
            out.insert(0, (f"{regs[0]} {years[0]} -> {years[-1]}{' ' + '/'.join(secs) if secs else ''}: total consumption {ca:,.3f} -> {cb:,.3f} MWh "
                           f"= {100 * (cb - ca) / ca:+.2f}%; delivery points {pa:,.0f} -> {pb:,.0f} = {100 * (pb - pa) / pa:+.2f}%; per point "
                           f"{ca / pa:,.4f} -> {cb / pb:,.4f} MWh = {100 * (cb / pb - ca / pa) / (ca / pa):+.2f}% (base {years[0]})", label))
    if len(regs) >= 2:
        y = years[-1]
        base = next((r for r in regs if re.search(_fold(r) + r"\s+as the baseline|baseline\s+" + _fold(r), fq)), regs[-1])
        other = next(r for r in regs if r != base)
        if (base, y) in per and (other, y) in per:
            vb = per[(base, y)][0] / per[(base, y)][1]
            vo = per[(other, y)][0] / per[(other, y)][1]
            out.insert(0, (f"{y}{' ' + '/'.join(secs) if secs else ''} PER DELIVERY POINT: {other} {vo:,.4f} MWh vs {base} {vb:,.4f} MWh; "
                           f"{other} is {100 * (vo - vb) / vb:+.2f}% relative to {base} (baseline)", label))
    return out


def facts(paths, question: str, context: str = ""):
    units = _units(paths)
    out = []
    for label, path in paths:
        k = kind(path)
        if k == "monthly":
            out += _monthly(_load(path).copy(), question, label, units)
        elif k == "regional":
            out += _regional(_load(path), question, label)
    return out
