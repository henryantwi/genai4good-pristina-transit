"""Exact facts from daily / hourly rental-count tables (one row per date, or per date and hour label) with columns
dteday, cnt, casual, registered and calendar / weather codes (season, yr, mnth, hr, holiday, weekday, workingday,
weathersit, normalised temp / atemp / hum / windspeed), plus the documents that describe them (a Readme and a
publisher-metadata JSON).

The question picks the measure (dates, hours, flags, totals); facts lead with the figure asked for."""
import json
import re
from functools import lru_cache

import pandas as pd

NEED = {"dteday", "cnt", "casual", "registered"}
MONTHS = {m: i + 1 for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                           "september", "october", "november", "december"])}
NAMED_DAYS = {"christmas day": (12, 25), "christmas eve": (12, 24), "new year's day": (1, 1), "new year’s day": (1, 1),
              "independence day": (7, 4), "new year's eve": (12, 31), "boxing day": (12, 26)}
WEEKDAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]


def kind(path: str):
    if not path.lower().endswith(".csv"):
        return None
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            head = set(f.readline().strip().split(","))
    except Exception:
        return None
    if not NEED <= head:
        return None
    return "hour" if "hr" in head else "day"


@lru_cache(maxsize=4)
def load(path: str):
    df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    df["date"] = pd.to_datetime(df["dteday"])
    return df


def _dates(q):
    """dates named in the question, in order (ranges 'd1-d2 Month yyyy' expand)."""
    out = []
    for m in re.finditer(r"(\d{1,2})\s*(?:–|-|to|and)\s*(\d{1,2})\s+(" + "|".join(MONTHS) + r")\s+(20\d\d)", q, re.I):
        a, b, mo, y = int(m.group(1)), int(m.group(2)), MONTHS[m.group(3).lower()], int(m.group(4))
        out += [pd.Timestamp(y, mo, d) for d in range(a, b + 1)]
    for m in re.finditer(r"(?<![\d–-])(\d{1,2})\s+(" + "|".join(MONTHS) + r")\s+(20\d\d)", q, re.I):
        out.append(pd.Timestamp(int(m.group(3)), MONTHS[m.group(2).lower()], int(m.group(1))))
    for m in re.finditer(r"(" + "|".join(MONTHS) + r")\s+(\d{1,2}),?\s+(20\d\d)", q, re.I):
        out.append(pd.Timestamp(int(m.group(3)), MONTHS[m.group(1).lower()], int(m.group(2))))
    for m in re.finditer(r"\b(20\d\d)-(\d\d)-(\d\d)\b", q):
        out.append(pd.Timestamp(int(m.group(1)), int(m.group(2)), int(m.group(3))))
    for name, (mo, d) in NAMED_DAYS.items():
        m = re.search(re.escape(name) + r"\D{0,12}(20\d\d)", q, re.I)
        if m:
            out.append(pd.Timestamp(int(m.group(1)), mo, d))
    seen = []
    for d in out:
        if d not in seen:
            seen.append(d)
    return seen


def _ds(d):
    return f"{d:%Y-%m-%d} ({d:%d %B %Y}, {WEEKDAYS[(d.dayofweek + 1) % 7]})"


def _docs(paths):
    """field descriptions from the Readme text and the metadata JSON: {source: {field: description}}, extras."""
    docs, extra = {}, {}
    for label, path in paths:
        try:
            if path.lower().endswith(".json"):
                d = json.load(open(path, encoding="utf-8", errors="replace"))
                d = d.get("data", d)
                docs[label] = {v.get("name"): (v.get("description") or "") + (f" [units {v['units']}]" if v.get("units") else "")
                               for v in d.get("variables", []) if isinstance(v, dict)}
                for k in ("num_instances", "has_missing_values", "name"):
                    if k in d:
                        extra.setdefault(label, {})[k] = d[k]
            else:
                txt = open(path, encoding="utf-8", errors="replace").read()
                fields = {}
                for m in re.finditer(r"^\s*[-+]\s*(\w+)\s*:\s*(.*)$", txt, re.M):
                    fields[m.group(1)] = m.group(2).strip()
                w = re.search(r"weathersit\s*:\s*\n((?:\s*-\s*\d:.*\n)+)", txt)
                if w:
                    fields["weathersit"] = "; ".join(x.strip(" -\t") for x in w.group(1).strip().split("\n"))
                if fields:
                    docs[label] = fields
        except Exception:
            continue
    return docs, extra


def _rate(q, word):
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:credits?|points?|units?|[$€£])?\s*(?:per|for each|each)\s+(?:\w+\s+){0,2}?" + word, q, re.I)
    return float(m.group(1)) if m else None


def facts(paths, question: str, context: str = ""):
    """paths: [(label, path)] for every source of the question.  Returns [(text, label)]."""
    q = question
    day = next(((l, p) for l, p in paths if kind(p) == "day"), None)
    hour = next(((l, p) for l, p in paths if kind(p) == "hour"), None)
    if not (day or hour):
        return []
    docs, extra = _docs([(l, p) for l, p in paths if not kind(p) and p.lower().endswith((".txt", ".json", ".md"))])
    D = load(day[1]) if day else None
    H = load(hour[1]) if hour else None
    dl = day[0] if day else None
    hl = hour[0] if hour else None
    lead, out = [], []
    dates = _dates(q)

    # ---- period / yr codes / record counts -----------------------------------------------------------------------
    if re.search(r"period|yr codes?|\byr\b|daily records|catalogue|actually in", q, re.I) or (
            not dates and re.search(r"how many (?:daily|hourly)? ?(?:records|rows)", q, re.I)):
        for lab, df in ((dl, D), (hl, H)):
            if df is None:
                continue
            ym = df.groupby("yr")["date"].agg(lambda s: sorted(set(s.dt.year)))
            lead.append((f"{lab}: {len(df):,} records (rows); dteday from {df['date'].min():%Y-%m-%d} to {df['date'].max():%Y-%m-%d}; "
                         f"{df['date'].nunique():,} distinct dates; yr codes: " + "; ".join(f"yr={k} -> calendar year "
                                                                                              f"{'/'.join(map(str, v))}" for k, v in ym.items())
                         + f"; instant runs {df['instant'].min()}-{df['instant'].max()}", lab))
        for lab, ex in extra.items():
            if "num_instances" in ex and H is not None and re.search(r"catalogue|metadata|17,?3\d\d|instances", q, re.I):
                lead.insert(0, (f"RECORD COUNT: {hl} has {len(H):,} hourly rows; {lab} (publisher metadata) states num_instances = "
                                f"{ex['num_instances']:,}; difference = {ex['num_instances'] - len(H):+,} "
                                f"(metadata minus file)", hl))

    # ---- missing hour labels ---------------------------------------------------------------------------------------
    if H is not None:
        cnt = H.groupby("date").size()
        full = set(range(24))
        miss = {d: sorted(full - set(g["hr"])) for d, g in H.groupby("date")}
        if D is not None:
            for d in D["date"]:
                if d not in miss:
                    miss[d] = sorted(full)
        n_abs = sum(len(v) for v in miss.values())
        aff = [d for d, v in miss.items() if v]
        if re.search(r"missing|absent|all 24|every (?:date|hour)|blank|coverage|unrecorded|dropped", q, re.I):
            blanks = int(H.isna().sum().sum())
            if not dates or re.search(r"count the absent|all 24|every date|blank", q, re.I):
                lead.append((f"ABSENT DATE-HOUR PAIRS in {hl}: {n_abs:,} absent date-hour pairs (expected {len(miss):,} dates x 24 = "
                             f"{len(miss) * 24:,}; recorded {len(H):,} rows) on {len(aff):,} affected dates; blank (empty) hourly cells: "
                             f"{blanks}; dates with fewest rows: " + ", ".join(f"{d:%Y-%m-%d} ({24 - len(miss[d])} rows)" for d in
                                                                              sorted(aff, key=lambda d: len(miss[d]), reverse=True)[:4])
                             + ". 'No missing values' in the metadata refers to blank cells, not to absent hour rows", hl))
        for d in (dates if re.search(r"hour|coverage|leap|unrecorded|missing|absent", q, re.I) else []):
            if d in miss:
                g = H[H["date"] == d]
                lead.insert(0, (f"HOURLY COVERAGE {_ds(d)} in {hl}: {len(g)} hourly rows; hour labels present "
                                f"{g['hr'].min() if len(g) else '-'}..{g['hr'].max() if len(g) else '-'}"
                                f" (first hour label {g['hr'].min() if len(g) else '-'}, last {g['hr'].max() if len(g) else '-'}); "
                                f"absent hour label(s): {', '.join(map(str, miss[d])) or 'none'}; rows' cnt total "
                                f"{int(g['cnt'].sum()):,}", hl))
            elif re.search(r"leap|29 february", q, re.I):
                lead.insert(0, (f"{d:%Y-%m-%d} has NO rows in {hl}", hl))

    # ---- annual totals ---------------------------------------------------------------------------------------------
    if re.search(r"annual|grow|per year|each year|from 20\d\d to 20\d\d", q, re.I) and D is not None:
        a = D.groupby(D["date"].dt.year)["cnt"].sum()
        ys = sorted(a.index)
        if len(ys) >= 2:
            y0, y1 = ys[0], ys[-1]
            lead.insert(0, (f"ANNUAL RENTALS ({dl}, sum of daily cnt): {y0} = {a[y0]:,}; {y1} = {a[y1]:,}; change {a[y1] - a[y0]:+,} = "
                            f"{100 * (a[y1] - a[y0]) / a[y0]:+.2f}% of the {y0} total", dl))

    # ---- reconcile daily vs hourly ---------------------------------------------------------------------------------
    if D is not None and H is not None and re.search(r"reconcil|daily[^.?]*disagree|hourly file|match the hourly", q, re.I):
        hs = H.groupby("date")["cnt"].sum()
        m = D.set_index("date")["cnt"]
        diff = (m - hs.reindex(m.index).fillna(0)).loc[lambda s: s != 0]
        lead.insert(0, (f"RECONCILIATION: total rentals {dl} (sum of cnt) = {int(D['cnt'].sum()):,}; {hl} = {int(H['cnt'].sum()):,}; "
                        f"dates where the daily cnt differs from the sum of that date's hourly cnt: {len(diff)}", dl))

    # ---- cnt = casual + registered -----------------------------------------------------------------------------------
    if re.search(r"casual plus registered|casual \+ registered|equal casual|cnt always", q, re.I):
        parts = []
        for lab, df in ((dl, D), (hl, H)):
            if df is not None:
                bad = int((df["cnt"] != df["casual"] + df["registered"]).sum())
                parts.append(f"{lab}: {bad} of {len(df):,} rows where cnt != casual + registered")
        allok = all(re.search(r": 0 of", x) for x in parts)
        lead.insert(0, (("YES - cnt EQUALS casual + registered in EVERY row of both files (0 exceptions). " if allok else
                         "NO - some rows differ. ") + "CNT CHECK (every row): " + "; ".join(parts), dl or hl))

    # ---- weather category ------------------------------------------------------------------------------------------
    w = re.search(r"weather (?:category|situation|code|sit)\s*(\d)|weathersit\s*=?\s*(\d)", q, re.I)
    if w and H is not None:
        k = int(w.group(1) or w.group(2))
        g = H[H["weathersit"] == k]
        desc = next((v.get("weathersit") for v in docs.values() if v.get("weathersit")), "")
        lead.insert(0, (f"WEATHERSIT {k} in {hl}: {len(g)} recorded hourly rows; mean cnt {g['cnt'].mean():.2f}; cnt values "
                        f"{', '.join(map(str, g['cnt'].tolist()[:10]))}; dates {', '.join(sorted(set(g['dteday'])))}"
                        + (f"; documented code meanings: {desc[:300]}" if desc else ""), hl))
        if D is not None:
            out.append((f"WEATHERSIT {k} in {dl}: {int((D['weathersit'] == k).sum())} daily rows", dl))

    # ---- working days ---------------------------------------------------------------------------------------------
    wd_q = re.search(r"working ?day", q, re.I)
    hr_m = re.search(r"\b(?:hour|hr)\s*(?:label\s*)?=?\s*(\d{1,2})\b", q, re.I)
    if wd_q and D is not None and re.search(r"daily|per date|one observation", q, re.I) and not hr_m:
        g = D.groupby("workingday")["cnt"].agg(["mean", "size"])
        lead.insert(0, (f"MEAN DAILY CNT by workingday ({dl}, one row per date): workingday=1: {g.loc[1, 'mean']:,.2f} over "
                        f"{g.loc[1, 'size']} dates; workingday=0 (other days): {g.loc[0, 'mean']:,.2f} over {g.loc[0, 'size']} dates", dl))
    if wd_q and H is not None and re.search(r"highest mean|which hour|peak hour", q, re.I):
        parts = []
        for f, name in ((1, "working days (workingday=1)"), (0, "other days (workingday=0)")):
            g = H[H["workingday"] == f].groupby("hr")["cnt"].agg(["mean", "size"])
            h = g["mean"].idxmax()
            parts.append(f"{name}: hour label {h} with mean cnt {g.loc[h, 'mean']:.2f} over {g.loc[h, 'size']} recorded rows "
                         f"(runner-up hour {g['mean'].drop(h).idxmax()} at {g['mean'].drop(h).max():.2f})")
        lead.insert(0, ("HIGHEST MEAN HOURLY CNT (recorded rows only): " + "; ".join(parts), hl))
    if hr_m and H is not None:
        h = int(hr_m.group(1))
        sel = H if not wd_q else H[H["workingday"] == 1]
        g = sel[sel["hr"] == h]
        if D is not None:
            wdates = D[D["workingday"] == 1]["date"] if wd_q else D["date"]
        else:
            wdates = pd.Series(sorted(set(sel["date"])))
        n = len(wdates)
        lead.insert(0, (f"HOUR {h}{' ON WORKING DAYS' if wd_q else ''} ({hl}): {len(g)} recorded rows, total cnt {int(g['cnt'].sum()):,}, "
                        f"mean over recorded rows = {g['cnt'].mean():.4f}; {n} {'working ' if wd_q else ''}dates, so "
                        f"{n - len(g)} of them have no hour-{h} row; mean over every {'working ' if wd_q else ''}date treating an absent "
                        f"hour as zero = {int(g['cnt'].sum()):,} / {n} = {g['cnt'].sum() / n:.4f}", hl))

    # ---- months ----------------------------------------------------------------------------------------------------
    if re.search(r"\bmonth\b", q, re.I) and D is not None:
        ys = [int(y) for y in re.findall(r"\b(20\d\d)\b", q)]
        sel = D[D["date"].dt.year.isin(ys)] if ys else D
        g = sel.groupby([sel["date"].dt.year, sel["date"].dt.month])["cnt"].sum().sort_values(ascending=False)
        (y, mo), v = g.index[0], g.iloc[0]
        lead.insert(0, (f"MONTHLY RENTALS ({dl}{', ' + '/'.join(map(str, ys)) if ys else ''}): highest {pd.Timestamp(y, mo, 1):%B %Y} "
                        f"= {v:,}; next: " + "; ".join(f"{pd.Timestamp(a, b, 1):%B %Y} {c:,}" for (a, b), c in g.iloc[1:4].items()), dl))

    # ---- extremes of daily cnt ---------------------------------------------------------------------------------------
    for word, asc in (("lowest|least|fewest|minimum", True), ("highest|most|largest|peak|maximum", False)):
        if D is not None and re.search(r"(?:" + word + r")[\w ]{0,25}(?:daily|demand|cnt|rentals|date)", q, re.I) and \
                not re.search(r"\bmonth\b|hour label|which hour", q, re.I):
            r = D.sort_values("cnt", ascending=asc).iloc[0]
            d = r["date"]
            nrow = int((H["date"] == d).sum()) if H is not None else None
            hrs = sorted(H[H["date"] == d]["hr"]) if H is not None else []
            lead.insert(0, (f"{'LOWEST' if asc else 'HIGHEST'} DAILY CNT ({dl}): {_ds(d)} cnt = {int(r['cnt']):,} rentals (casual "
                            f"{int(r['casual']):,} = {100 * r['casual'] / r['cnt']:.2f}%, registered {int(r['registered']):,} = "
                            f"{100 * r['registered'] / r['cnt']:.2f}%); weathersit {int(r['weathersit'])}, holiday {int(r['holiday'])}, "
                            f"workingday {int(r['workingday'])}"
                            + (f"; {hl} has {nrow} hourly rows for that date (hour labels {', '.join(map(str, hrs))})" if nrow is not None else "")
                            + ". cnt counts rental events, not unique people; absent hourly rows show that nothing was recorded, not "
                              "that the service was closed", dl))

    # ---- budgets over dates ----------------------------------------------------------------------------------------
    rc, rr, rd = _rate(q, "casual"), _rate(q, "registered"), _rate(q, "(?:of those )?dates?")
    if (rc is not None or rr is not None) and dates:
        src = D if D is not None else H.groupby("date")[["casual", "registered", "cnt"]].sum().reset_index()
        sel = src[src["date"].isin(dates)]
        cs, rg = int(sel["casual"].sum()), int(sel["registered"].sum())
        nd = int((sel["cnt"] > 0).sum())
        tot = (rc or 0) * cs + (rr or 0) * rg + (rd or 0) * nd
        lead.insert(0, (f"TOTAL BUDGET = {tot:,.2f} credits. BUDGET for {', '.join(f'{d:%Y-%m-%d}' for d in dates)} (both dates together): casual rentals {cs:,} x {rc or 0:g} = {(rc or 0) * cs:,.2f}; "
                        f"registered rentals {rg:,} x {rr or 0:g} = {(rr or 0) * rg:,.2f}; dates with at least one recorded rental {nd} x "
                        f"{rd or 0:g} = {(rd or 0) * nd:,.2f}; TOTAL = {tot:,.2f} credits. Per date: "
                        + "; ".join(f"{r['date']:%Y-%m-%d} casual {int(r['casual']):,}, registered {int(r['registered']):,}, cnt {int(r['cnt']):,}"
                                    for _, r in sel.iterrows()), dl or hl))

    # ---- named dates: flags and values ------------------------------------------------------------------------------
    if dates and D is not None:
        for d in dates[:3]:
            r = D[D["date"] == d]
            if len(r):
                r = r.iloc[0]
                txt = (f"DAILY ROW {_ds(d)} ({dl}, instant {int(r['instant'])}): holiday={int(r['holiday'])}; weekday={int(r['weekday'])}; "
                       f"workingday={int(r['workingday'])}; season={int(r['season'])}; weathersit={int(r['weathersit'])}; "
                       f"temp={r['temp']:.6f}; cnt={int(r['cnt']):,} (casual {int(r['casual']):,}, registered {int(r['registered']):,})")
                (lead if re.search(r"working ?day|holiday|flag|temp|cnt|rentals", q, re.I) else out).append((txt, dl))
                if H is not None and re.search(r"\btemp|temperature", q, re.I):
                    g = H[H["date"] == d]
                    rec = g["temp"].mean()
                    z = g["temp"].sum() / 24
                    okr, okz = round(rec, 6) == round(r['temp'], 6), round(z, 6) == round(r['temp'], 6)
                    lead.insert(0, (f"ANSWER: recorded-hours mean {rec:.6f} {'= daily temp ' + format(r['temp'], '.6f') + ' (MATCHES)' if okr else '(does NOT match)'}; "
                                    f"zero-filled mean {z:.6f} {'(MATCHES)' if okz else '(does NOT match)'}; so the "
                                    f"{'RECORDED-HOURS MEAN' if okr else 'ZERO-FILLED MEAN' if okz else 'neither mean'} matches the daily temp to six decimals"
                                    + f". TEMP CHECK {d:%Y-%m-%d}: daily temp ({dl}) = {r['temp']:.6f}; mean hourly temp over the {len(g)} "
                                    f"recorded hours = {rec:.6f}; sum / 24 (absent hour as zero) = {z:.6f}; matches daily to 6 decimals: "
                                    f"recorded-hours mean {'YES' if round(rec, 6) == round(r['temp'], 6) else 'no'}, zero-filled "
                                    f"{'YES' if round(z, 6) == round(r['temp'], 6) else 'no'}", hl))

    # ---- instant join -----------------------------------------------------------------------------------------------
    m = re.search(r"instant\s*(?:=\s*)?(\d+)", q, re.I)
    if m or re.search(r"\bjoin\b.*\binstant\b|\binstant\b.*\bjoin", q, re.I):
        k = int(m.group(1)) if m else 2
        parts = []
        for lab, df in ((dl, D), (hl, H)):
            if df is not None:
                r = df[df["instant"] == k]
                if len(r):
                    r = r.iloc[0]
                    parts.append(f"{lab}: instant {k} = dteday {r['dteday']}" + (f", hr {int(r['hr'])}" if "hr" in df else " (a whole day)"))
        lead.insert(0, (f"ANSWER - NO, do not join on instant. INSTANT {k}: " + "; ".join(parts) + ". instant is each file's own record index (row number), so the two "
                        "files' instants refer to different things; join on dteday (and hr) instead", dl or hl))

    # ---- first / last hourly row conversions -----------------------------------------------------------------------
    which = "first" if re.search(r"\bfirst (?:hourly )?(?:row|record)", q, re.I) else "last" if re.search(
        r"\blast (?:hourly )?(?:row|record)", q, re.I) else None
    if which and (H is not None or D is not None):
        df, lab = (H, hl) if H is not None and not re.search(r"daily row|day\.csv", q, re.I) else (D, dl)
        r = df.iloc[0 if which == "first" else -1]
        conv = []
        for f in ("temp", "atemp", "hum", "windspeed"):
            if not re.search({"temp": r"\btemp\b|temperature|celsius", "atemp": r"atemp|feeling", "hum": r"\bhum\b|humidity",
                              "windspeed": r"wind"}[f], q, re.I):
                continue
            for src, fields in docs.items():
                desc = fields.get(f, "")
                m1 = re.search(r"divided to (\d+)", desc)
                m2 = re.search(r"t_min\s*=\s*([+-]?\d+).*?t_max\s*=\s*([+-]?\d+)", desc)
                if m2:
                    lo, hi = float(m2.group(1)), float(m2.group(2))
                    conv.append(f"{f} under {src} ((t-t_min)/(t_max-t_min), t_min={lo:g}, t_max={hi:g}): {r[f]} x ({hi:g} - ({lo:g})) + "
                                f"({lo:g}) = {lo + r[f] * (hi - lo):.4f}")
                elif m1:
                    k = float(m1.group(1))
                    conv.append(f"{f} under {src} (values divided by {k:g}): {r[f]} x {k:g} = {r[f] * k:.4f}"
                                + (" %" if f == "hum" else ""))
        undo = sorted({c.split(" = ")[-1] for c in conv if c.startswith("windspeed")})
        lead.insert(0, ((f"UNDOING THE WINDSPEED SCALING: stored {r['windspeed']} x 67 = {', '.join(undo)} (a number with no stated unit). "
                         if undo and re.search(r"undo|multiply|division", q, re.I) else "")
                        + f"{which.upper()} ROW of {lab} (instant {int(r['instant'])}, dteday {r['dteday']}"
                        + (f", hr {int(r['hr'])}" if "hr" in df else "") + f"): temp {r['temp']}, atemp {r['atemp']}, hum {r['hum']}, "
                        f"windspeed {r['windspeed']}, cnt {int(r['cnt'])}. " + "; ".join(conv)
                        + (". Neither document gives a physical unit for windspeed (no m/s or km/h stated)" if re.search(
                            r"wind", q, re.I) and not any(re.search(r"m/s|km/h|metres|meters", v.get('windspeed', ''), re.I)
                                                          for v in docs.values()) else ""), lab))

    # ---- season legend ------------------------------------------------------------------------------------------------
    if re.search(r"\bseason", q, re.I):
        parts = [f"{src} says season: {f['season']}" for src, f in docs.items() if f.get("season")]
        if D is not None:
            mm = D.groupby("season")["mnth"].agg(lambda s: sorted(set(s)))
            first = D.groupby("season")["dteday"].min()
            parts.append(f"data ({dl}): " + "; ".join(f"season {k} covers months {v} (first date {first[k]})" for k, v in mm.items()))
        lead.insert(0, ("SEASON CODES: " + " || ".join(parts), dl or hl))

    # ---- what the tables cannot tell -----------------------------------------------------------------------------------
    if re.search(r"station|nearest|availab|location", q, re.I):
        cols = list((D if D is not None else H).columns.drop("date"))
        lead.insert(0, (f"COLUMNS ({dl or hl}): {', '.join(cols)}{' (+ hr in ' + hl + ')' if H is not None else ''}. These are system-wide "
                        "counts per date / hour: no station identifier, station location, bike availability (docks or bikes "
                        "on hand) or trip origin is recorded", dl or hl))
    if re.search(r"\bhum\b|humidity", q, re.I) and not which:
        desc = next((f"{src}: hum = {f['hum']}" for src, f in docs.items() if f.get("hum")), "")
        if desc:
            lead.insert(0, (f"HUMIDITY CONVERSION: {desc}; so a stored hum value x 100 = relative humidity %", dl or hl))
    return lead + out
