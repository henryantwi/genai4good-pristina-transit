"""Exact facts from STATS19-format road-safety files (collision / vehicle / casualty CSVs, revisions CSV, code-list workbook).

Facts are built from what the question names: police-force areas (labels from the code list), vehicle groups (bus or coach,
e-scooter), casualty groups (age bands, pedestrians, passengers), severity and severity adjustment, dates, clock-time windows,
individual collision indexes, code look-ups and the historical-revisions file.  Each fact leads with its figure.
"""
import datetime as dt
import re
from functools import lru_cache

import pandas as pd

WEEKDAY = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = {m.lower(): i for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July", "August",
                                              "September", "October", "November", "December"], 1)}


def kind(path: str) -> str:
    """'collision' | 'vehicle' | 'casualty' | 'revisions' | 'codes' | ''"""
    p = path.lower()
    try:
        if p.endswith(".csv"):
            head = open(path, encoding="utf-8-sig", errors="replace").readline().lower()
            cols = set(c.strip() for c in head.split(","))
            if "previously_published_value" in cols and "replacement_value" in cols:
                return "revisions"
            if "casualty_class" in cols and "casualty_severity" in cols:
                return "casualty"
            if "vehicle_type" in cols and "vehicle_reference" in cols:
                return "vehicle"
            if "police_force" in cols and "collision_severity" in cols:
                return "collision"
        elif p.endswith((".xlsx", ".xls")):
            x = pd.read_excel(path, sheet_name=None, nrows=3)
            if any({"field name", "code/format", "label"} <= set(map(str, d.columns)) for d in x.values()):
                return "codes"
    except Exception:
        return ""
    return ""


@lru_cache(maxsize=8)
def _csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


@lru_cache(maxsize=4)
def _codes(path: str):
    """{(table, field): [(code, label, note)]} from every code-list sheet; returns (codes, sheet name)."""
    x = pd.read_excel(path, sheet_name=None, dtype=str)
    for name, d in x.items():
        d.columns = [str(c) for c in d.columns]
        if {"field name", "code/format", "label"} <= set(d.columns):
            out = {}
            for _, r in d.fillna("").iterrows():
                out.setdefault((r.get("table", "").strip(), r["field name"].strip()), []).append(
                    (r["code/format"].strip(), r["label"].strip(), r.get("note", "").strip()))
            return out, name
    return {}, ""


def _n(s):
    return pd.to_numeric(s, errors="coerce")


def _fmt(x, d=2):
    return f"{x:,.{d}f}"


def _pct(a, b):
    return 100.0 * a / b if b else float("nan")


def _dates(col):
    return pd.to_datetime(col, format="%d/%m/%Y", errors="coerce")


def _minutes(col):
    t = col.str.extract(r"^(\d{1,2}):(\d{2})")
    return _n(t[0]) * 60 + _n(t[1])


def _label(codes, table, field, code):
    labs = [lab for c, lab, _ in codes.get((table, field), []) if c == str(code)]
    return " / ".join(dict.fromkeys(labs)) if labs else "?"


def _forces(text, codes):
    """police-force codes named in text (longest label first, no overlaps)."""
    found, low = [], text.lower()
    for c, lab, _ in sorted(codes.get(("collision", "police_force"), []), key=lambda x: -len(x[1])):
        if lab and re.search(r"\b" + re.escape(lab.lower()) + r"\b", low):
            low = low.replace(lab.lower(), " ")
            found.append((c, lab))
    order = {lab: text.lower().find(lab.lower()) for _, lab in found}
    return sorted(found, key=lambda x: order[x[1]])


def _q_dates(question):
    """explicit calendar dates: numeric dd/mm/yyyy (as written) and '30 March 2025' forms."""
    out = []
    for d, m, y in re.findall(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", question):
        out.append((f"{d}/{m}/{y}", dt.date(int(y), int(m), int(d))))
    for d, mon, y in re.findall(r"\b(\d{1,2})\s*(" + "|".join(MONTHS) + r")\s*(\d{4})\b", question, re.I):
        out.append((f"{d} {mon} {y}", dt.date(int(y), MONTHS[mon.lower()], int(d))))
    return out


def facts(paths: dict, question: str, context: str):
    """paths: {kind: (label, path)}.  Returns [(text, label)]."""
    q = question
    ql = q.lower()
    codes, sheet = _codes(paths["codes"][1]) if "codes" in paths else ({}, "")
    col = _csv(paths["collision"][1]) if "collision" in paths else None
    veh = _csv(paths["vehicle"][1]) if "vehicle" in paths else None
    cas = _csv(paths["casualty"][1]) if "casualty" in paths else None
    rev = _csv(paths["revisions"][1]) if "revisions" in paths else None
    L = {k: v[0] for k, v in paths.items()}
    lead, out = [], []

    gb = re.search(r"\bGB\b|great britain|across the (?:whole|entire|full)|\ball (?:GB )?(?:casualties|collisions|records)\b", q, re.I)
    forces = _forces(q, codes)
    if not forces and not gb:
        forces = _forces(context, codes)
    areas = [(c, lab) for c, lab in forces] or [(None, "Great Britain (whole file)")]

    def area_col(code):
        return col if code is None else col[col["police_force"] == code]

    def area_idx(code):
        return set(area_col(code)["collision_index"])

    def in_area(df, code):
        return df if code is None else df[df["collision_index"].isin(area_idx(code))]

    # ---- individual collision indexes ---------------------------------------------------------------
    ids = re.findall(r"\b(\d{4}[0-9A-Z]{2}[0-9A-Z]{7})\b", q)
    vref = re.search(r"vehicle\s*(?:ref(?:erence)?\s*)?(\d+)", q, re.I)
    cref = re.search(r"casualty\s*(?:ref(?:erence)?\s*)?(\d+)", q, re.I)
    for cid in ids:
        if rev is not None:
            r = rev[rev["accident_index"] == cid]
            if len(r):
                ch = "; ".join(f"{x['variable']}: {x['previously_published_value']} -> {x['replacement_value']}" for _, x in r.iterrows())
                lead.append((f"REVISION RECORD for collision {cid}: event (accident) year {r['accident_year'].iloc[0]}, "
                             f"effective date of change {', '.join(dict.fromkeys(r['effective_date_of_change']))} (dd/mm/yyyy); "
                             f"{len(r)} changed field(s), old -> new: {ch}. It is a revision of an existing {r['accident_year'].iloc[0]} "
                             f"collision, not a new collision in the change year.", L["revisions"]))
        if cas is not None:
            c = cas[cas["collision_index"] == cid]
            if vref is not None:
                c = c[c["vehicle_reference"] == vref.group(1)]
            if cref is not None:
                c = c[c["casualty_reference"] == cref.group(1)]
            for _, x in c.iterrows():
                age = x["age_of_casualty"]
                txt = (f"CASUALTY {cid} vehicle {x['vehicle_reference']} casualty {x['casualty_reference']}: age_of_casualty = {age}"
                       + (" (age 0 is a valid recorded age: under one year old, not missing; -1 means missing)" if age == "0" else "")
                       + f"; casualty_class {x['casualty_class']} = {_label(codes, 'casualty', 'casualty_class', x['casualty_class'])}"
                       + f"; casualty_type {x['casualty_type']} = {_label(codes, 'casualty', 'casualty_type', x['casualty_type'])}"
                       + f"; severity {_label(codes, 'casualty', 'casualty_severity', x['casualty_severity'])}")
                if veh is not None:
                    v = veh[(veh["collision_index"] == cid) & (veh["vehicle_reference"] == x["vehicle_reference"])]
                    for _, y in v.iterrows():
                        txt += (f". ASSOCIATED VEHICLE {y['vehicle_reference']} (same collision_index + vehicle_reference): "
                                f"vehicle_type {y['vehicle_type']} = {_label(codes, 'vehicle', 'vehicle_type', y['vehicle_type'])}; "
                                f"age_of_driver = {y['age_of_driver']}; sex_of_driver = "
                                f"{_label(codes, 'vehicle', 'sex_of_driver', y['sex_of_driver'])}")
                        if x["casualty_class"] != "1":
                            txt += (f". The casualty is NOT the driver (casualty_class {x['casualty_class']}), so the casualty's age "
                                    f"({age}) is not the driver's age ({y['age_of_driver']})")
                lead.append((txt, L["casualty"]))

    # ---- historical revisions file --------------------------------------------------------------------
    if rev is not None and re.search(r"revision|change rows", q, re.I) and not ids:
        yrs = _n(rev["accident_year"])
        eff = _dates(rev["effective_date_of_change"])
        lead.append((f"HISTORICAL REVISIONS FILE: {len(rev)} change rows (one row per changed field); "
                     f"{rev['accident_index'].nunique()} distinct collision IDs (accident_index); event years "
                     f"{int(yrs.min())}-{int(yrs.max())}; effective dates of change {eff.min():%d/%m/%Y} to {eff.max():%d/%m/%Y}. "
                     f"These are corrections to previously published collisions, not newly reported 2025 collisions, so neither "
                     f"number should be added to the collision total.", L["revisions"]))

    # ---- code look-ups named in the question ("casualty_type 23", "vehicle_type 9") ---------------------
    for field, code in re.findall(r"\b([a-z_]+_(?:type|class|flag|severity))\s*(?:=|code)?\s*(-?\d+)\b", q):
        entries = [(t, lab, note) for (t, f), v in codes.items() if f == field for c, lab, note in v if c == code]
        if not entries:
            continue
        labs = "; ".join(f"'{lab}'" + (f" ({note})" if note else "") for _, lab, note in entries)
        txt = f"CODE LIST ({sheet}) {field} = {code}: {len(entries)} label(s): {labs}"
        if len(entries) > 1:
            txt += ". The code is specification-dependent (different meanings in different specifications), so one label cannot be assumed"
        tab = entries[0][0]
        df = {"casualty": cas, "vehicle": veh, "collision": col}.get(tab)
        if df is not None and field in df.columns:
            sel = df[df[field] == code]
            txt = (f"{field} = {code} selects {len(sel):,} {tab} rows (whole file, {len(df):,} rows). " + txt)
            if "escooter_flag" in df.columns:
                txt += f". Of those rows, {int((sel['escooter_flag'] == '1').sum()):,} have escooter_flag = 1"
        lead.append((txt, L.get("codes", L.get(tab, ""))))

    # ---- severity and severity adjustment --------------------------------------------------------------
    if cas is not None and col is not None and re.search(r"serious|fatal|severity|adjust|injury.based", q, re.I):
        rows = []
        for code, lab in areas:
            c = in_area(cas, code)
            sev = c["casualty_severity"]
            fat, ser, sli = int((sev == "1").sum()), int((sev == "2").sum()), int((sev == "3").sum())
            nonfat = c[sev != "1"]
            adj = _n(nonfat["casualty_adjusted_severity_serious"]).sum()
            adj_sl = _n(nonfat["casualty_adjusted_severity_slight"]).sum()
            ibr = int((c["casualty_injury_based"] == "1").sum())
            fz = int((_n(c[sev == "1"]["casualty_adjusted_severity_serious"]).fillna(0) == 0).sum())
            area = f"{lab}" + (f" (police_force {code})" if code else "")
            if re.search(r"injury.based|uncertain|share|proportion|reporting", q, re.I):
                rows.append((ibr / len(c) if len(c) else 0, lab))
                lead.append((f"{area.upper()} INJURY-BASED REPORTING SHARE: {ibr:,} of {len(c):,} casualty records have "
                             f"casualty_injury_based = 1 = {_pct(ibr, len(c)):.2f}% (the rest, {len(c) - ibr:,} = "
                             f"{_pct(len(c) - ibr, len(c)):.2f}%, were recorded on the severity-based / non-injury-based system)",
                             L["casualty"]))
            lead.append((f"{area.upper()} SERIOUS CASUALTIES: recorded serious = {ser:,}; severity-adjusted serious = {adj:.2f} "
                         f"(sum of casualty_adjusted_severity_serious over the {len(nonfat):,} non-fatal casualty records; an estimate "
                         f"as if every force used injury-based reporting); adjusted minus recorded = {adj - ser:+,.2f} "
                         f"({_pct(adj - ser, ser):+.2f}% of recorded)", L["casualty"]))
            if re.search(r"fatal|plus", q, re.I):
                lead.append((f"{area.upper()} ADJUSTED SERIOUS PLUS FATAL: {adj:.2f} adjusted serious + {fat:,} recorded fatal "
                             f"casualties = {adj + fat:.2f}. The {fat:,} fatal casualty records carry adjustment value 0 "
                             f"({fz:,} of them are 0) because fatal casualties are excluded from the adjustment (not given a "
                             f"probability), NOT because there were no fatalities", L["casualty"]))
            out.append((f"{area} casualty records: {len(c):,} total = fatal {fat:,} + serious {ser:,} + slight {sli:,}; "
                        f"adjusted slight {adj_sl:.2f}", L["casualty"]))
        if len(rows) > 1:
            rows.sort()
            lead.insert(0, (f"GREATER REPORTING-SYSTEM UNCERTAINTY = {rows[0][1].upper()}. Reason: {rows[0][1]} has the LOWER "
                            f"injury-based share ({100 * rows[0][0]:.2f}%) than {rows[-1][1]} ({100 * rows[-1][0]:.2f}%). The guidance: "
                            f"greater uncertainty applies where a larger proportion was recorded on the non-injury-based system; "
                            f"{rows[-1][1]}'s estimate (higher injury-based share) is the MORE reliable one", L["casualty"]))

    # ---- casualty age groups and the child time-window screen -------------------------------------------
    if cas is not None and not ids and re.search(r"under\s*-?\s*1[0-9]|child|\bages?\b", q, re.I):
        m = re.search(r"under\s*-?\s*(\d+)", q, re.I)
        lim = int(m.group(1)) if m else 16
        window = re.search(r"window|school|08:00|15:00", q, re.I)
        for code, lab in areas:
            c = in_area(cas, code)
            age = _n(c["age_of_casualty"])
            kid = c[(age >= 0) & (age < lim)]
            miss, zero, known = int((age < 0).sum() + age.isna().sum()), int((age == 0).sum()), int((age >= 0).sum())
            area = lab + (f" (police_force {code})" if code else "")
            if window and col is not None:
                cc = col.set_index("collision_index")
                d = _dates(cc["date"])
                mins = _minutes(cc["time"])
                ok = (d.dt.dayofweek < 5) & (((mins >= 480) & (mins < 540)) | ((mins >= 900) & (mins < 960)))
                win_ids = set(cc.index[ok])
                kw = kid[kid["collision_index"].isin(win_ids)]
                ped = int((kw["casualty_class"] == "3").sum())
                lead.append((f"{area.upper()} UNDER-{lim} CASUALTIES IN THE WEEKDAY TIME WINDOWS (age 0-{lim - 1}, Monday-Friday "
                             f"by collision date, 08:00-08:59 or 15:00-15:59 collision time): {len(kw):,} casualties in "
                             f"{kw['collision_index'].nunique():,} separate collisions"
                             + (f"; pedestrians (casualty_class 3) among them = {ped:,} = {_pct(ped, len(kw)):.2f}% of the "
                                f"{len(kw):,}; this is a time-window screen, not a verified school-journey population"
                                if re.search(r"pedestrian|walk|school", q, re.I) else ""), L["casualty"]))
            lead.append((f"{area.upper()} CASUALTIES UNDER {lim} (recorded age 0-{lim - 1}, age 0 included): {len(kid):,} "
                         f"of {len(c):,} casualty records = {_pct(len(kid), len(c)):.2f}% of ALL casualties; = "
                         f"{_pct(len(kid), known):.2f}% of the {known:,} with a KNOWN age; age missing (-1) = {miss:,}; "
                         f"age recorded as 0 (valid, under one year) = {zero:,}", L["casualty"]))

    # ---- vehicle groups: bus or coach, e-scooter ----------------------------------------------------------
    groups = []
    if re.search(r"\bbus(?:es)?\b|\bcoach", q, re.I):
        groups.append(("bus or coach (vehicle_type 11)", "vehicle_type", "11"))
    if re.search(r"e-?scooter", q, re.I):
        groups.append(("e-scooter (escooter_flag = 1)", "escooter_flag", "1"))
    if veh is not None and groups:
        for code, lab in areas:
            area = lab + (f" (police_force {code})" if code else "")
            v = in_area(veh, code)
            c = in_area(cas, code) if cas is not None else None
            for gname, field, val in groups:
                gv = v[v[field] == val]
                ncol = gv["collision_index"].nunique()
                lead.append((f"{area.upper()} {gname.upper()} VEHICLE RECORDS: {len(gv):,} vehicle records in {ncol:,} distinct "
                             f"collisions (a collision can hold more than one such vehicle)", L["vehicle"]))
                if c is None:
                    continue
                if field == "escooter_flag" and "escooter_flag" in c.columns and re.search(r"casualt", q, re.I):
                    ce = c[c["escooter_flag"] == "1"]
                    lead.append((f"{area.upper()} E-SCOOTER-FLAGGED CASUALTY RECORDS (casualty escooter_flag = 1, casualty was "
                                 f"using an e-scooter): {len(ce):,} casualty records in {ce['collision_index'].nunique():,} "
                                 f"distinct collisions. This differs from the {len(gv):,} e-scooter VEHICLE records: casualty "
                                 f"records count injured people (an e-scooter rider may be uninjured, a collision may injure "
                                 f"several users), vehicle records count vehicles", L["casualty"]))
                if field == "vehicle_type":
                    key = set(zip(gv["collision_index"], gv["vehicle_reference"]))
                    linked = c[[k in key for k in zip(c["collision_index"], c["vehicle_reference"])]]
                    inv = c[c["collision_index"].isin(set(gv["collision_index"]))]
                    cls = lambda df, k: int((df["casualty_class"] == k).sum())
                    lead.append((f"{area.upper()} CASUALTIES LINKED TO THE {gname.upper()} VEHICLE RECORDS THEMSELVES "
                                 f"(matched on collision_index + vehicle_reference): {len(linked):,} casualties; passengers "
                                 f"(casualty_class 2) = {cls(linked, '2'):,} = {_pct(cls(linked, '2'), len(linked)):.2f}% of them; "
                                 f"pedestrians (class 3) = {cls(linked, '3'):,}; drivers/riders (class 1) = {cls(linked, '1'):,}",
                                 L["casualty"]))
                    lead.append((f"{area.upper()} ALL CASUALTIES IN COLLISIONS INVOLVING A {gname.upper()}: {len(inv):,} casualties "
                                 f"in the {ncol:,} collisions; pedestrians = {cls(inv, '3'):,}; passengers = {cls(inv, '2'):,}. "
                                 f"Pedestrians: {cls(inv, '3'):,} in bus-involved collisions vs {cls(linked, '3'):,} linked to the "
                                 f"bus vehicle record itself, difference {cls(inv, '3') - cls(linked, '3'):,}", L["casualty"]))

    if veh is not None and re.search(r"\broute|per passenger|passenger journey", q, re.I):
        cols = [x for x in veh.columns if re.search(r"route|journey|passenger|operator|service", x)]
        lead.append((f"VEHICLE TABLE FIELDS: there is no bus route, operator or passenger-journey field ({len(veh.columns)} columns; "
                      f"journey-related column(s) only: {', '.join(cols) or 'none'} - journey_purpose_of_driver is the driver's trip "
                      f"purpose). The files hold no passenger-journey counts (exposure), so routes cannot be ranked per passenger "
                      f"journey", L["vehicle"]))

    # ---- dates, weekdays and clock times --------------------------------------------------------------
    if col is not None:
        dts = _q_dates(q)
        for code, lab in areas:
            a = area_col(code)
            d = _dates(a["date"])
            area = lab + (f" (police_force {code})" if code else "")
            for raw, day in dts:
                n = int((d.dt.date == day).sum())
                lead.append((f"{area.upper()} COLLISIONS ON {raw}: read as day/month/year = {day:%A} {day.day} {day:%B %Y}; "
                             f"{n:,} collisions recorded that date", L["collision"]))
            wd = sorted((w for w in WEEKDAY if re.search(r"\b" + w, q, re.I)), key=lambda w: q.lower().find(w.lower()))
            tm = re.findall(r"\b(\d{1,2}):(\d{2})\b", q)
            if wd and len(tm) >= 2:
                lo, hi = int(tm[0][0]) * 60 + int(tm[0][1]), int(tm[1][0]) * 60 + int(tm[1][1])
                mins = _minutes(a["time"])
                n = int(((d.dt.day_name() == wd[0]) & (mins >= lo) & (mins < hi)).sum())
                lead.append((f"{area.upper()} COLLISIONS DATED {wd[0].upper()} (calendar date) WITH TIME {tm[0][0]}:{tm[0][1]} "
                             f"inclusive to {tm[1][0]}:{tm[1][1]} exclusive: {n:,} collisions. They stay on {wd[0]} by calendar "
                             f"date (the guidance uses the calendar date, not a renamed previous-evening shift)", L["collision"]))
        if re.search(r"day_of_week|weekday code|disagree", q, re.I):
            d = _dates(col["date"])
            want = ((d.dt.dayofweek + 1) % 7 + 1).astype("Int64").astype(str)  # 1 = Sunday ... 7 = Saturday
            bad = int((want != col["day_of_week"]).sum())
            lead.append((f"DAY_OF_WEEK CHECK (whole collision file, {len(col):,} collisions): {bad:,} rows disagree with the weekday "
                         f"of their dd/mm/yyyy date (code 1 = Sunday ... 7 = Saturday); {len(col) - bad:,} agree", L["collision"]))
        if re.search(r"\bUTC\b|time ?zone|clock.change|GMT|BST", q, re.I):
            entry = codes.get(("collision", "time"), [("(HH:MM)", "", "")])[0]
            lead.append((f"TIME FIELD: 'time' is a local clock time {entry[0]} with no time-zone or UTC-offset field in the "
                         f"collision table; the date is dd/mm/yyyy. A fixed one-hour subtraction is not supported by the files: "
                         f"the offset depends on the time-zone policy (GMT vs BST changes at the clock change), which the data "
                         f"does not record", L["collision"]))

    if not lead and col is not None:
        for code, lab in areas:
            a = area_col(code)
            out.insert(0, (f"{lab.upper()}: {len(a):,} collision records"
                           + (f", {len(in_area(veh, code)):,} vehicle records" if veh is not None else "")
                           + (f", {len(in_area(cas, code)):,} casualty records" if cas is not None else "")
                           + " (police-reported personal-injury road collisions in the supplied snapshot)", L["collision"]))
    return lead + out
