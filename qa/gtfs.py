"""Exact timetable look-ups on GTFS feeds (zip archives or loose .txt tables), with no model involved.

departures(): trips leaving a stop on a date and time window, optionally only those that later reach another stop.
journey():    earliest arrivals from one stop to another, direct or with one transfer (optional interchange stops
              and minimum transfer time).
Stops are matched by name: "TERMINAL ONE/TERMINAL1" means either name. Boarding/alighting restrictions
(pickup_type / drop_off_type = 1) and the service calendar (calendar.txt, calendar_dates.txt) are respected.
"""
from __future__ import annotations

import datetime as dt
import difflib
import re

import pandas as pd

WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
         "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30}
MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                      "september", "october", "november", "december"], start=1)}


class GtfsError(Exception):
    pass


def is_feed(ts: dict) -> bool:
    return {"stops", "stop_times", "trips"} <= set(ts)


def norm(s) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(s).upper())


def secs(t) -> int | None:
    m = re.fullmatch(r"\s*(\d{1,2})[:.](\d{2})(?::(\d{2}))?\s*", str(t or ""))
    return int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3] or 0) if m else None


def hhmm(s: int) -> str:
    h, r = divmod(int(s), 3600)
    m, x = divmod(r, 60)
    return f"{h:02d}:{m:02d}" + (f":{x:02d}" if x else "")


def parse_date(text: str):
    text = str(text or "")
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", text) or re.search(r"\b(\d{4})(\d{2})(\d{2})\b", text)
    if m:
        return dt.date(int(m[1]), int(m[2]), int(m[3]))
    m = re.search(r"\b(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})", text)
    if m and m[2].lower() in MONTHS:
        return dt.date(int(m[3]), MONTHS[m[2].lower()], int(m[1]))
    return None


def parse_minutes(text) -> int | None:
    t = str(text or "").strip().lower()
    if re.fullmatch(r"\d+(\.\d+)?", t):
        return int(float(t))
    m = re.search(r"at least (\w+) min", t) or re.search(r"(\w+)[- ]minutes?", t)
    if m:
        w = m[1]
        return int(w) if w.isdigit() else WORDS.get(w)
    return None


def build(feeds: list[tuple[str, dict]]):
    """feeds: [(label, {part: DataFrame})] -> one stop_times table with trip, route and stop details."""
    rows, stops_all = [], []
    for label, ts in feeds:
        st = ts["stop_times"].copy()
        trips = ts["trips"].copy()
        stops = ts["stops"].copy()
        routes = ts.get("routes")
        for df in (st, trips, stops):
            for c in ("trip_id", "stop_id", "route_id", "service_id"):
                if c in df.columns:
                    df[c] = df[c].astype(str)
        stops["feed"] = label
        stops_all.append(stops)
        t = trips[[c for c in ("trip_id", "route_id", "service_id", "direction_id", "trip_headsign") if c in trips.columns]]
        if routes is not None:
            r = routes.copy()
            r["route_id"] = r["route_id"].astype(str)
            t = t.merge(r[[c for c in ("route_id", "route_short_name", "route_long_name") if c in r.columns]], on="route_id", how="left")
        st = st.merge(t, on="trip_id", how="left").merge(stops[["stop_id", "stop_name"]], on="stop_id", how="left")
        st["feed"] = label
        st["arr"] = st["arrival_time"].map(secs)
        st["dep"] = st["departure_time"].map(secs)
        st["arr"] = st["arr"].fillna(st["dep"])
        st["dep"] = st["dep"].fillna(st["arr"])
        st["seq"] = pd.to_numeric(st["stop_sequence"], errors="coerce")
        st["no_pickup"] = pd.to_numeric(st.get("pickup_type", 0), errors="coerce").fillna(0).astype(int) == 1
        st["no_dropoff"] = pd.to_numeric(st.get("drop_off_type", 0), errors="coerce").fillna(0).astype(int) == 1
        st["key"] = st["stop_name"].map(norm)
        st["trip"] = label + ":" + st["trip_id"]
        rows.append(st)
    cals = {label: (ts.get("calendar"), ts.get("calendar_dates")) for label, ts in feeds}
    return pd.concat(rows, ignore_index=True), pd.concat(stops_all, ignore_index=True), cals


def services_on(cal, cd, day) -> set:
    ok = set()
    d = int(day.strftime("%Y%m%d"))
    if cal is not None and len(cal):
        wd = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"][day.weekday()]
        for r in cal.to_dict("records"):
            if str(r.get(wd)).split(".")[0] == "1" and int(r["start_date"]) <= d <= int(r["end_date"]):
                ok.add(str(r["service_id"]))
    if cd is not None and len(cd):
        for r in cd.to_dict("records"):
            if int(r["date"]) == d:
                (ok.add if int(r["exception_type"]) == 1 else ok.discard)(str(r["service_id"]))
    return ok


def _on(st: pd.DataFrame, day, cals):
    if day is None:
        return st, "all service days (no date given)"
    keep = pd.Series(False, index=st.index)
    runs = []
    for label, (cal, cd) in cals.items():
        ok = services_on(cal, cd, day)
        runs.append(f"{label}: {', '.join(sorted(ok)) or 'none'}")
        keep |= (st["feed"] == label) & st["service_id"].astype(str).isin(ok)
    return st[keep], f"services running on {day.isoformat()} ({day.strftime('%A')}): " + "; ".join(runs)


def route_ends(st: pd.DataFrame, route: str) -> str:
    """Where the named route's trips start and end (helps fix a stop name such as 'airport')."""
    if not route:
        return ""
    r = _route_ok(st, route)
    if r.empty:
        return f"; no route {route!r} (route ids: {sorted(st['route_id'].dropna().astype(str).unique())[:40]})"
    r = r.sort_values(["trip", "seq"])
    ends = r.groupby("trip")["stop_name"].agg(["first", "last"]).value_counts().head(6)
    return f"; trips of route {route} run " + ", ".join(f"{a} -> {b}" for (a, b), _ in ends.items())


def match_stops(stops: pd.DataFrame, names: str, hint: str = ""):
    """Stops whose name equals one of the '/'-separated names (normalised); falls back to contains, then closest."""
    wanted = [n.strip() for n in re.split(r"/|\bor\b|;", str(names or "")) if n.strip()]
    if not wanted:
        raise GtfsError("no stop name given")
    keys = stops["stop_name"].map(norm)
    found, how = set(), []
    for w in wanted:
        k = norm(w)
        hit = set(keys[keys == k])
        if not hit:
            hit = set(keys[keys.str.contains(k, regex=False)]) if len(k) >= 4 else set()
        if not hit:
            close = difflib.get_close_matches(k, sorted(set(keys)), n=1, cutoff=0.75)
            hit = set(close)
        if hit:
            found |= hit
            how.append(f"{w!r} -> " + ", ".join(sorted(stops.loc[keys.isin(hit), "stop_name"].unique())[:4]))
        else:
            how.append(f"{w!r} -> no stop")
    if not found:
        names_all = sorted(stops["stop_name"].dropna().astype(str).unique())
        near = set()
        for w in wanted:
            near |= set(difflib.get_close_matches(w.upper(), names_all, n=4, cutoff=0.4))
            near |= {n for n in names_all if any(t in n.upper() for t in re.findall(r"[A-Za-z]{4,}", w.upper()))}
        raise GtfsError("no stop matches " + "; ".join(how) + ". Use exact stop names"
                        + (f"; similar stop names: {sorted(near)[:12]}" if near else "") + hint)
    return found, "; ".join(how)


def _route_ok(df, route):
    if not route:
        return df
    rs = [norm(r) for r in re.split(r"[/,]|\band\b|\bor\b", str(route)) if r.strip()]
    m = df["route_id"].map(norm).isin(rs)
    if "route_short_name" in df.columns:
        m |= df["route_short_name"].map(norm).isin(rs)
    return df[m]


def _label(r) -> str:
    rid = r["route_id"]
    return f"{rid}" + (f" ({r['route_long_name']})" if isinstance(r.get("route_long_name"), str) else "")


def departures(st, stops, cals, from_stop, to_stop="", route="", day=None, after="", before=""):
    st, cal_note = _on(st, day, cals)
    o, o_how = match_stops(stops, from_stop, route_ends(st, route))
    lo, hi = secs(after) or 0, secs(before) or 10 ** 7
    origin = st[st["key"].isin(o) & ~st["no_pickup"] & (st["dep"] >= lo) & (st["dep"] < hi)]
    origin = _route_ok(origin, route)
    notes = [f"origin {o_how}", cal_note, f"departures from {hhmm(lo)}" + (f" up to (not incl.) {hhmm(hi)}" if before else "")]
    if to_stop:
        d, d_how = match_stops(stops, to_stop, route_ends(st, route))
        notes.append(f"destination {d_how}")
        dest = st[st["key"].isin(d) & ~st["no_dropoff"]][["trip", "seq", "arr", "stop_name"]]
        j = origin.merge(dest, on="trip", suffixes=("", "_d"))
        j = j[j["seq_d"] > j["seq"]].sort_values(["dep", "arr_d"]).drop_duplicates("trip")
    else:  # a trip that ends at this stop does not depart from it
        last = st.groupby("trip")["seq"].max()
        origin = origin[origin["seq"] < origin["trip"].map(last)]
        j = origin.sort_values("dep").drop_duplicates("trip")
    out = []
    for r in j.to_dict("records"):
        line = f"route {_label(r)} trip {r['trip_id']} departs {r['stop_name']} {hhmm(r['dep'])}"
        if to_stop:
            line += f", arrives {r['stop_name_d']} {hhmm(r['arr_d'])}"
        out.append((line, {r["trip"].split(":", 1)[0]}))
    return out, notes


def journey(st, stops, cals, from_stop, to_stop, via_stop="", day=None, after="", min_transfer=0, route="", max_options=5):
    """Earliest arrivals, direct or with one transfer."""
    st, cal_note = _on(st, day, cals)
    hint = route_ends(st, route)
    o, o_how = match_stops(stops, from_stop, hint)
    d, d_how = match_stops(stops, to_stop, hint)
    v, v_how = (match_stops(stops, via_stop, hint) if via_stop else (None, "any stop with the same name"))
    lo, mt = secs(after) or 0, int(min_transfer or 0) * 60
    notes = [f"origin {o_how}", f"destination {d_how}", f"interchange {v_how}", cal_note,
             f"leave from {hhmm(lo)}", f"minimum transfer {mt // 60} min"]
    cols = ["trip", "trip_id", "route_id", "route_long_name", "seq", "dep", "arr", "stop_name", "key", "no_pickup", "no_dropoff"]
    st = st[[c for c in cols if c in st.columns]]
    if "route_long_name" not in st.columns:
        st = st.assign(route_long_name=None)
    board = st[st["key"].isin(o) & ~st["no_pickup"] & (st["dep"] >= lo)]
    board = _route_ok(board, route)
    later = board.merge(st, on="trip", suffixes=("", "_x"))
    later = later[later["seq_x"] > later["seq"]]
    options = []
    # direct
    direct = later[later["key_x"].isin(d) & ~later["no_dropoff_x"]]
    for r in direct.to_dict("records"):
        r["feed"] = r["trip"].split(":", 1)[0]
        options.append((r["arr_x"], -r["dep"], 1, [(r, r["dep"], r["arr_x"], r["stop_name"], r["stop_name_x"])]))
    # one transfer: alight at an interchange, board another trip that reaches the destination
    alight = later[~later["no_dropoff_x"] & ~later["key_x"].isin(d) & ~later["key_x"].isin(o)]
    if v is not None:
        alight = alight[alight["key_x"].isin(v)]
    reach = st[st["key"].isin(d) & ~st["no_dropoff"]][["trip", "seq", "arr", "stop_name"]]
    second = st[~st["no_pickup"]].merge(reach, on="trip", suffixes=("", "_d"))
    second = second[second["seq_d"] > second["seq"]]
    if v is not None:
        second = second[second["key"].isin(v)]
    if len(alight) and len(second):
        a = alight[["trip", "trip_id", "route_id", "route_long_name", "dep", "stop_name", "arr_x", "stop_name_x", "key_x"]]
        a = a.assign(g=a["key_x"] if v is None else "VIA")
        b = second.assign(g=second["key"] if v is None else "VIA")
        j = a.merge(b, on="g", suffixes=("_1", "_2"))
        j = j[(j["trip_1"] != j["trip_2"]) & (j["dep_2"] >= j["arr_x"] + mt)]
        j = j.sort_values(["arr_d", "dep_1"], ascending=[True, False]).drop_duplicates(["trip_1", "trip_2"])
        for r in j.head(200).to_dict("records"):
            l1 = ({"route_id": r["route_id_1"], "route_long_name": r["route_long_name_1"], "trip_id": r["trip_id_1"], "feed": r["trip_1"].split(":", 1)[0]},
                  r["dep_1"], r["arr_x"], r["stop_name_1"], r["stop_name_x"])
            l2 = ({"route_id": r["route_id_2"], "route_long_name": r["route_long_name_2"], "trip_id": r["trip_id_2"], "feed": r["trip_2"].split(":", 1)[0]},
                  r["dep_2"], r["arr_d"], r["stop_name_2"], r["stop_name_d"])
            options.append((r["arr_d"], -r["dep_1"], 2, [l1, l2]))
    options.sort(key=lambda x: (x[0], x[1], x[2]))
    out, seen = [], set()
    for arr, _, n, legs in options:
        desc = "; then ".join(f"route {_label(l[0])} trip {l[0]['trip_id']} {l[3]} {hhmm(l[1])} -> {l[4]} {hhmm(l[2])}" for l in legs)
        if desc in seen:
            continue
        seen.add(desc)
        if n == 2:
            wait = (legs[1][1] - legs[0][2]) // 60
            desc += f" (transfer wait {wait} min)"
        out.append((f"arrive {hhmm(arr)}: {desc}", {l[0]["feed"] for l in legs}))
        if len(out) >= max_options:
            break
    return out, notes


FARE_TABLES = ("fare_attributes", "fare_rules", "fare_products", "fare_leg_rules", "fare_media")


def _ids(df, col):
    return df[col].astype(str).str.strip().replace({"": None, "nan": None}).dropna() if df is not None and col in df.columns else pd.Series([], dtype=str)


def profile(feeds: list[tuple[str, dict]]):
    """Facts describing the feeds themselves (no timetable search): files, agencies, stops, routes, calendars,
    fare and accessibility fields, and how the feeds overlap. Returns [(text, label)]."""
    out, stop_sets, route_sets, stop_frames = [], {}, {}, []
    for label, ts in feeds:
        ag = ts.get("agency")
        names = ", ".join(sorted(set(_ids(ag, "agency_name")))) or "n/a"
        stops, routes, trips = ts.get("stops"), ts.get("routes"), ts.get("trips")
        sid = _ids(stops, "stop_id")
        rid = _ids(routes, "route_id")
        stop_sets[label], route_sets[label] = set(sid), set(rid)
        if stops is not None:
            stop_frames.append(stops.assign(_feed=label))
        out.append((f"feed {label}: agency {names}; files {', '.join(sorted(ts))}; stops.txt {len(stops) if stops is not None else 0} rows, "
                    f"{sid.nunique()} distinct stop_id; routes.txt {len(rid)} route_id ({', '.join(sorted(set(rid)))}); "
                    f"trips.txt {len(trips) if trips is not None else 0} trips", label))
        cal = ts.get("calendar")
        if cal is not None and len(cal):
            days = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
            rows = []
            for r in cal.astype(str).to_dict("records")[:6]:
                on = [d[:3] for d in days if r.get(d, "0").strip() in ("1", "1.0")]
                rows.append(f"service {r.get('service_id')}: runs {'/'.join(on) or 'no weekday'} from start_date {r.get('start_date')} to end_date {r.get('end_date')}")
            cd = ts.get("calendar_dates")
            out.append((f"feed {label} calendar.txt: " + "; ".join(rows)
                        + (f"; calendar_dates.txt has {len(cd)} exception rows" if cd is not None else "; no calendar_dates.txt")
                        + " (weekday flags only apply between start_date and end_date)", label))
    labels = [l for l, _ in feeds]
    if len(feeds) > 1:
        allstops = pd.concat(stop_frames, ignore_index=True) if stop_frames else None
        rows = len(allstops) if allstops is not None else 0
        distinct = set().union(*stop_sets.values())
        shared = set.intersection(*stop_sets.values())
        line = (f"DISTINCT stop_id VALUES ACROSS ALL FEEDS = {len(distinct)}; the concatenated stops.txt files have {rows} rows because "
                f"{len(shared)} stop_id values appear in more than one feed and are counted twice"
                + (f" (e.g. {', '.join(sorted(shared)[:5])})" if shared else ""))
        if allstops is not None:
            nm = _ids(allstops, "stop_name").str.upper().nunique()
            if {"stop_lat", "stop_lon"} <= set(allstops.columns):
                loc = allstops[["stop_lat", "stop_lon"]].astype(str).drop_duplicates().shape[0]
                line += f"; {nm} distinct stop names and {loc} distinct coordinate pairs"
            ps = _ids(allstops, "parent_station")
            line += (f"; parent_station filled for {len(ps)} rows" if "parent_station" in allstops.columns else "; no parent_station column")
            line += " (a stop_id is a GTFS stopping point record, not necessarily one physical stop)"
        out.insert(0, (line, labels[0]))
        union = set().union(*route_sets.values())
        parts = [f"{len(union)} distinct route_id across feeds"]
        for l in labels:
            others = set().union(*(route_sets[o] for o in labels if o != l))
            only = sorted(route_sets[l] - others)
            parts.append(f"{l} alone has {len(route_sets[l])}; {len(only)} route_id only in {l}" + (f" ({', '.join(only)})" if only else ""))
        out.append(("routes: " + "; ".join(parts), labels[0]))
    fares = sorted({t for _, ts in feeds for t in ts if t in FARE_TABLES})
    wc = sorted({f"{t}.{c}" for _, ts in feeds for t, df in ts.items() if hasattr(df, "columns") for c in df.columns if "wheelchair" in str(c).lower()})
    out.append(((f"fare files present: {', '.join(fares)}" if fares else
                 "no fare files (fare_attributes.txt / fare_rules.txt / fare_products.txt) in any feed: prices are not given, which does not mean the service is free")
                + "; " + (f"accessibility fields present: {', '.join(wc)}" if wc else
                          "no wheelchair_accessible (trips.txt) or wheelchair_boarding (stops.txt) field in any feed: accessibility is unknown, not confirmed"),
                labels[0]))
    return out
