"""Exact facts from a GTFS Schedule feed that includes station internals (pathways.txt, levels.txt, transfers.txt):
location-type breakdowns, active trips on a date (service windows then calendar_dates exceptions), bike/wheelchair
flags, overnight times (>24h) as local and UTC clock times, trip durations, through (type-4) transfers, pathway routing
with directed links (reverse only bidirectional records) under mode filters given in the reading guide/context
(unrestricted, a 'model without stairs' mode set, and that set minus lifts), entrance comparison (geodesic nearest and
fastest modelled route), WGS84 geodesic radius counts with station-key collapsing, level indices, wheelchair inheritance
from parents, route-type filters, calendar end dates, shapes and agency/fare facts.  Everything is computed from the
feed; stop/trip identifiers are read from the question and its context."""
import csv
import heapq
import re
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from functools import lru_cache

MODE = {"1": "walkway", "2": "stairs", "3": "moving walkway", "4": "escalator", "5": "lift", "6": "fare gate", "7": "exit gate"}
LOC = {"0": "stop/platform", "1": "station", "2": "entrance/exit", "3": "generic node", "4": "boarding area"}
MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august", "september",
                                       "october", "november", "december"], 1)}
NAMED_DAYS = {"boxing day": (12, 26), "christmas day": (12, 25), "new year's day": (1, 1), "new year’s day": (1, 1)}


def _table(path):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def find(paths):
    t = {}
    for _, p in paths:
        m = re.search(r"(?:^|__)([a-z_]+)\.txt$", p.replace("\\", "/").split("/")[-1])
        if m and m.group(1) in ("stops", "pathways", "trips", "stop_times", "calendar", "calendar_dates", "routes", "transfers",
                                "levels", "agency", "shapes"):
            t[m.group(1)] = p
    if "pathways" in t and "stops" in t:
        guide = ""
        for _, p in paths:
            if p.lower().endswith((".txt", ".md")) and not re.search(r"__(?:stops|pathways|trips|stop_times|calendar|calendar_dates|routes|"
                                                                      r"transfers|levels|agency|shapes)\.txt$", p):
                try:
                    guide += open(p, encoding="utf-8", errors="replace").read()
                except Exception:
                    pass
        t["_guide"] = guide
        return t
    return None


@lru_cache(maxsize=16)
def _load(path):
    return _table(path)


def _year(text):
    m = re.search(r"dates are in (\d{4})|\b(20\d\d)\b", text)
    return int(m.group(1) or m.group(2)) if m else date.today().year


def _dates_in(text, year):
    out = []
    for k, (mo, d) in NAMED_DAYS.items():
        if k in text.lower():
            out.append((k, date(year, mo, d)))
    for m in re.finditer(r"\b(\d{1,2})\s+(January|February|March|April|May|June|July|August|September|October|November|December)(?:\s+(\d{4}))?", text):
        out.append((m.group(0), date(int(m.group(3) or year), MONTHS[m.group(2).lower()], int(m.group(1)))))
    return out


def _services(cal, cd, day, exceptions=True):
    wd = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"][day.weekday()]
    ds = day.strftime("%Y%m%d")
    on = {r["service_id"] for r in cal if r["start_date"] <= ds <= r["end_date"] and r.get(wd) == "1"}
    if exceptions:
        for r in cd:
            if r["date"] == ds:
                if r["exception_type"] == "1":
                    on.add(r["service_id"])
                elif r["exception_type"] == "2":
                    on.discard(r["service_id"])
    return on


def _secs(t):
    if not t:
        return None
    h, m, s = (int(x) for x in t.split(":"))
    return h * 3600 + m * 60 + s


def _fmt(s):
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


@lru_cache(maxsize=2)
def _geod():
    from pyproj import Geod
    return Geod(ellps="WGS84")


def _dist(a, b):
    _, _, d = _geod().inv(float(a["stop_lon"]), float(a["stop_lat"]), float(b["stop_lon"]), float(b["stop_lat"]))
    return d


def _graph(pw, modes=None, all_bidir=False):
    g = defaultdict(list)
    for r in pw:
        if modes is not None and r["pathway_mode"] not in modes:
            continue
        t = float(r["traversal_time"]) if r.get("traversal_time", "") != "" else None
        if t is None:
            continue
        g[r["from_stop_id"]].append((r["to_stop_id"], t, r))
        if r.get("is_bidirectional") == "1" or all_bidir:
            g[r["to_stop_id"]].append((r["from_stop_id"], t, r))
    return g


def _dijkstra(g, a, b):
    dist, prev = {a: 0.0}, {}
    pq = [(0.0, a)]
    while pq:
        d, u = heapq.heappop(pq)
        if u == b:
            break
        if d > dist.get(u, 1e18):
            continue
        for v, t, r in g.get(u, []):
            nd = d + t
            if nd < dist.get(v, 1e18):
                dist[v] = nd
                prev[v] = (u, r, t)
                heapq.heappush(pq, (nd, v))
    if b not in dist:
        return None, []
    legs, x = [], b
    while x != a:
        u, r, t = prev[x]
        legs.append((u, x, r["pathway_mode"], t, r["pathway_id"]))
        x = u
    return dist[b], legs[::-1]


def _legs_txt(legs, stops):
    nm = lambda s: f"{s}" + (f" ({stops[s]['stop_name']})" if s in stops and stops[s].get("stop_name") else "")
    return " -> ".join(f"{nm(u)} -[{MODE.get(m, m)} {t:g}s]-> " for u, v, m, t, _ in legs[:1]) + \
        " -> ".join(f"{nm(v)}" + (f" -[{MODE.get(legs[i + 1][2], legs[i + 1][2])} {legs[i + 1][3]:g}s]" if i + 1 < len(legs) else "")
                    for i, (u, v, m, t, _) in enumerate(legs))


WB = {"1": " (1 = wheelchair ACCESSIBLE)", "2": " (2 = NOT wheelchair accessible)", "0": " (0 = no information)", "": " (blank = inherit parent)"}


def facts(paths, question, context=""):
    T = find(paths)
    if not T:
        return []
    q, ctx = question, context
    qc = q + " " + ctx
    ql = q.lower()
    guide = T.get("_guide", "") + " " + ctx
    year = _year(ctx + " " + guide)
    out = []

    def add(t):
        if t and t not in out:
            out.append(t)

    stops_l = _load(T["stops"])
    stops = {r["stop_id"]: r for r in stops_l}
    pw = _load(T["pathways"])
    # mode sets from the context / guide
    m = re.search(r"(?:step-free|without stairs) (?:model )?permits (?:modes )?([\d ,and]+)", guide)
    sf = set(re.findall(r"\d", m.group(1))) if m else {"1", "5", "6", "7"}
    lift = "5"

    # ---------- referenced stops
    ref = list(dict.fromkeys(re.findall(r"vic:[a-z]+:[A-Z0-9_]+|(?<=stop )\d{4,6}\b", qc)))
    ref = [s for s in ref if s in stops]
    # name-based resolution: '<Station>'s <Name> entrance', 'platform N', '<Station> <child name>'
    stations = {}
    for w0 in re.findall(r"\b([A-Z][a-z]{3,}(?: [A-Z][a-z]{3,})?)(?:’s|'s)?\b", q):
        for w in dict.fromkeys([w0, w0.split()[0]]):
            for s, r in stops.items():
                if r.get("location_type") == "1" and r["stop_name"].split(" Railway")[0].split(" Station")[0] == w:
                    stations[s] = w
    named_children = []
    for st in stations:
        kids = {s: r for s, r in stops.items() if r.get("parent_station") == st}
        for s, r in kids.items():
            nm = r["stop_name"]
            if nm and len(nm) >= 4 and re.search(r"(?<![\w])" + re.escape(nm) + r"(?![\w])", q) and nm not in stops[st]["stop_name"]:
                if re.search(re.escape(nm) + r" entrance", q) and r.get("location_type") != "2":
                    continue
                if any(len(stops[o]["stop_name"]) > len(nm) and nm in stops[o]["stop_name"] and stops[o]["stop_name"] in q for o in kids):
                    continue  # a longer child name (e.g. 'Lift 1' vs 'Lift') is named
                named_children.append(s)
        for mp in re.finditer(r"platform (\d+)", q):
            named_children += [s for s, r in kids.items() if r.get("platform_code") == mp.group(1) and r.get("location_type", "") in ("", "0")]
    for s in named_children:
        if s not in ref:
            ref.append(s)
    plat = next((s for s in ref if stops[s].get("location_type", "") in ("", "0") and "lift" not in stops[s]["stop_name"].lower()), None)
    ents = [s for s in ref if stops[s].get("location_type") == "2"]
    # entrance named in the question by street text (e.g. 'La Trobe St', 'Station St')
    for mm in re.finditer(r"([A-Z][\w']+(?: [A-Z][\w']+)* St)\b", q):
        nm = mm.group(1)
        for s in ref:
            pass
        cm = re.search(re.escape(nm) + r"(?: entrance)? (vic:[a-z]+:[A-Z0-9_]+)", ctx)
        if cm and cm.group(1) in stops and cm.group(1) not in ents[:1]:
            ents = [cm.group(1)] + [e for e in ents if e != cm.group(1)]

    # ---------- pathway routing
    if plat and ents and re.search(r"route|time|minimum|fastest|stairs|lift|return|direction|budget|walking|bidirectional|leg", ql):
        a = ents[0]
        G_all = _graph(pw)
        G_sf = _graph(pw, sf)
        G_nl = _graph(pw, sf - {lift})
        r1 = _dijkstra(G_all, a, plat)
        r2 = _dijkstra(G_sf, a, plat)
        r3 = _dijkstra(G_nl, a, plat)
        b1 = _dijkstra(G_sf, plat, a)
        txt = f"ANSWER: modelled pathway times {a} ({stops[a]['stop_name']}) -> platform stop {plat}: "
        if r2[0] is None and re.search(r"without stairs|step-free|accessible", ql):
            txt = (f"ANSWER: NO - under the stated rule (modes {sorted(sf)}) the supplied graph has NO route without stairs from {a} ({stops[a]['stop_name']}) "
                   f"to platform stop {plat}; an 'accessible' flag on the entrance does not create a modelled path. This is a model result, not proof the "
                   f"real station is inaccessible. Times: ")
        txt += f"unrestricted (all modes) = {r1[0]:g} s" if r1[0] is not None else "unrestricted: NO route"
        txt += f"; without stairs (modes {sorted(sf)}) = {r2[0]:g} s" if r2[0] is not None else f"; without stairs (modes {sorted(sf)}): NO route"
        txt += f"; without stairs AND without lifts (mode 5 removed) = {r3[0]:g} s" if r3[0] is not None else \
            "; without stairs AND without lifts: NO route in the supplied graph (a model result, not proof the real station is closed or inaccessible)"
        add(txt + ".")
        if r2[0] is not None:
            add(f"Step-free route legs {a} -> {plat}: {_legs_txt(r2[1], stops)} (total {r2[0]:g} s).")
        if r1[0] is not None and r2[0] is not None and r1[0] != r2[0]:
            add(f"Unrestricted route legs {a} -> {plat}: {_legs_txt(r1[1], stops)} (total {r1[0]:g} s).")
        if re.search(r"return|back|each direction|both direction|coming back|bidirectional|walking-only|leg", ql):
            Gb = _graph(pw, sf, all_bidir=True)
            bb = _dijkstra(Gb, plat, a)
            txt = (f"ANSWER: directions differ - outbound platform {plat} -> {a}: " +
                   (f"{b1[0]:g} s" if b1[0] is not None else "NO route") + f" (legs: {_legs_txt(b1[1], stops) if b1[0] is not None else '-'})")
            rr = _dijkstra(G_sf, a, plat)
            txt += f"; return {a} -> {plat}: " + (f"{rr[0]:g} s" if rr[0] is not None else "NO route") + \
                   (f" (legs: {_legs_txt(rr[1], stops)})" if rr[0] is not None else "")
            if bb[0] is not None:
                txt += f". If EVERY pathway were made bidirectional the {plat} -> {a} time would be {bb[0]:g} s"
                for x, lab in ((b1[0], "outbound"), (rr[0], "return")):
                    if x is not None and bb[0] is not None and x != bb[0]:
                        txt += f"; that understates the correct {lab} ({x:g} s) by {x - bb[0]:g} s"
            if bb[0] is not None and rr[0] is not None and "bidirectional" in ql and rr[0] != bb[0]:
                add(f"ANSWER: making every pathway bidirectional gives a {bb[0]:g} s return, but the correct directed model return {a} -> {plat} is "
                    f"{rr[0]:g} s, so the shortcut understates it by {rr[0] - bb[0]:g} s ({rr[0]:g} - {bb[0]:g}).")
            add(txt + ".")
            lifts = [(u, v, t, pid) for u, v, mo, t, pid in (rr[1] if rr[0] is not None else []) + (b1[1] if b1[0] is not None else []) if mo == lift]
            if lifts:
                add("ANSWER: lift (mode 5) legs on these routes: " + "; ".join(f"{pid}: {u} -> {v}, traversal_time {t:g} s" for u, v, t, pid in lifts) +
                    " - a lift leg means the route is not walking-only.")
        mb = re.search(r"(\d{1,2}:\d{2}(?::\d{2})?)\s*departure", q)
        mbuf = re.search(r"(\d+)-second", q)
        if mb and r2[0] is not None:
            dep = _secs(mb.group(1) if mb.group(1).count(":") == 2 else mb.group(1) + ":00")
            buf = int(mbuf.group(1)) if mbuf else 0
            tot = r2[0] + buf
            add(f"ANSWER: time budget = step-free route {r2[0]:g} s + {buf} s buffer = {tot:g} s; latest start at {a} = {mb.group(1)} - {tot:g} s = "
                f"{_fmt(int(dep - tot))}.")
    # ---------- entrances of the platform's parent station: nearest and fastest
    if plat and re.search(r"entrance", ql) and re.search(r"closest|nearest|fastest|wins|straight line", ql):
        par = stops[plat].get("parent_station")
        cands = [s for s, r in stops.items() if r.get("parent_station") == par and r.get("location_type") == "2"]
        if cands:
            dd = sorted((_dist(stops[c], stops[plat]), c) for c in cands)
            near_t = (f"nearest entrance/exit of {par} to platform {plat} in a straight line (WGS84 geodesic): {dd[0][1]} ({stops[dd[0][1]]['stop_name']}) at {dd[0][0]:.2f} m; "
                      "all: " + "; ".join(f"{c} ({stops[c]['stop_name']}) {d:.2f} m" for d, c in dd[:8]) + ".")
            G_sf = _graph(pw, sf)
            tt = []
            for c in cands:
                t, legs = _dijkstra(G_sf, c, plat)
                tt.append((t if t is not None else 1e18, c))
            tt.sort()
            fast_t = (f"fastest modelled step-free route to platform {plat}: {tt[0][1]} ({stops[tt[0][1]]['stop_name']}) = {tt[0][0]:g} s; next fastest: " +
                      "; ".join(f"{c} {('NO route' if t >= 1e18 else f'{t:g} s')}" for t, c in tt[1:4]) + ".")
            if re.search(r"fastest|wins|route|time", ql):
                add("ANSWER: " + fast_t)
                tnear = next((t for t, c in tt if c == dd[0][1]), None)
                if dd[0][1] != tt[0][1] and tnear is not None:
                    add(f"For contrast: the straight-line nearest entrance {dd[0][1]} ({stops[dd[0][1]]['stop_name']}, {dd[0][0]:.2f} m) needs "
                        f"{('NO route' if tnear >= 1e18 else f'{tnear:g} s')} on the step-free model, so it does not win.")
            else:
                add("ANSWER: " + near_t)
    # ---------- radius around a stop
    mr = re.search(r"within (\d+(?:\.\d+)?)\s*(?:metres|m)\b", q, re.I)
    if mr and plat:
        R = float(mr.group(1))
        near = [s for s, r in stops.items() if _dist(r, stops[plat]) <= R + 1e-9]
        sp = [s for s in near if stops[s].get("location_type", "") in ("", "0")]
        keys = {stops[s].get("parent_station") or s for s in sp}
        add(f"ANSWER: within {R:g} m of stop {plat} (WGS84 geodesic, boundary included): {len(near)} location records in total "
            f"({dict(Counter(LOC.get(stops[s].get('location_type') or '0') for s in near))}); {len(sp)} are stop/platform-coded; collapsing those by "
            f"parent_station (parentless -> own stop_id) leaves {len(keys)} station keys: {sorted(keys)}.")
    # ---------- levels
    if re.search(r"level index|index", ql) and "levels" in T:
        lv = {r["level_id"]: r for r in _load(T["levels"])}
        lref = ref
        if "entrance" in ql and plat:
            lref = [s for s in ref if stops[s].get("location_type") == "2" or s == plat] or ref
        pairs = [(s, stops[s].get("level_id"), lv.get(stops[s].get("level_id"), {}).get("level_index")) for s in lref]
        if pairs:
            idx = [float(i) for _, _, i in pairs if i not in (None, "")]
            add("ANSWER: level indices - " + "; ".join(f"{s} level_id {l!r} index {i}" for s, l, i in pairs) +
                (f"; absolute difference = {abs(max(idx) - min(idx)):g} index steps" if len(idx) >= 2 else "") +
                ". Level indices only ORDER levels; they do not measure height, so it is not a three-metre (or any metric) drop.")
    # ---------- stops breakdown
    if re.search(r"stops\.txt|break down stops", ql) and re.search(r"break|platform|station|entrance|node", ql) and not mr:
        c = Counter(r.get("location_type") or "0" for r in stops_l)
        add(f"ANSWER: stops.txt has {len(stops_l):,} rows: " + ", ".join(f"{LOC.get(k, k)} (location_type {k}{'/blank' if k == '0' else ''}) = {v:,}" for k, v in sorted(c.items())) +
            ". The row count mixes stations, entrances and nodes, so it is not a count of boarding platforms.")
    # ---------- wheelchair inheritance
    if re.search(r"wheelchair_boarding|access|accessible|inaccessible|station-level flag", ql) and not re.search(r"route|stairs", ql):
        names = [n for n in {r["stop_name"] for r in stops_l} if n and re.search(r"(?<![\w])" + re.escape(n) + r"(?![\w])", q)]
        words = re.findall(r"\b([A-Z][a-z]{4,})(?:’s|'s)?\b", q)
        for w in words:
            names += [r["stop_name"] for r in stops_l if r.get("location_type") == "1" and r["stop_name"].startswith(w)]
        if stations:
            cand = [x for x in named_children if stops[x].get("location_type") != "2"] or list(stations)
        else:
            cand = [s for n in dict.fromkeys(names) for s, r in stops.items() if r["stop_name"] == n]
        for s in dict.fromkeys(cand):
            r = stops[s]
            n = r["stop_name"]
            if True:
                par = r.get("parent_station")
                txt = f"{s} '{n}' (location_type {r.get('location_type') or '0'}): wheelchair_boarding = {r.get('wheelchair_boarding')!r}"
                if par and par in stops:
                    txt += f"; parent {par} '{stops[par]['stop_name']}' wheelchair_boarding = {stops[par].get('wheelchair_boarding')!r} (a blank/0 child inherits the parent)"
                    pw_ = stops[par].get("wheelchair_boarding")
                    if r.get("wheelchair_boarding", "") in ("", "0") and pw_ in ("1", "2"):
                        txt = (f"ANSWER: do NOT label {s} '{n}' inaccessible from its blank value: a blank/0 wheelchair_boarding on a child inherits the parent, "
                               f"and the parent {par} '{stops[par]['stop_name']}' says wheelchair_boarding = '{pw_}' "
                               f"({'1 = some accessible path' if pw_ == '1' else '2 = not accessible'}). Detail: " + txt)
                if r.get("location_type") == "1" and r.get("wheelchair_boarding", "") in ("", "0") and re.search(r"settle|all its stops|platforms", ql):
                    kd = [k for k, kr in stops.items() if kr.get("parent_station") == s and kr.get("location_type", "") in ("", "0")]
                    add(f"ANSWER: NO - station {s} wheelchair_boarding = {r.get('wheelchair_boarding')!r} means NO INFORMATION at station level; each stop "
                        f"has its own value: " + "; ".join(f"{k} '{stops[k]['stop_name']}' (platform_code {stops[k].get('platform_code')!r}) = "
                                                         f"{stops[k].get('wheelchair_boarding')!r}{WB.get(stops[k].get('wheelchair_boarding') or '', '')}" for k in kd) + ".")
                if r.get("location_type") == "1":
                    kids = [k for k, kr in stops.items() if kr.get("parent_station") == s]
                    txt += "; child records: " + "; ".join(f"{k} '{stops[k]['stop_name']}' type {stops[k].get('location_type') or '0'} platform_code "
                                                           f"{stops[k].get('platform_code')!r} wheelchair_boarding {stops[k].get('wheelchair_boarding')!r}{WB.get(stops[k].get('wheelchair_boarding') or '', '')}" for k in kids[:12])
                    base = n.split(" Station")[0]
                    other = [k for k, kr in stops.items() if kr["stop_name"].startswith(base) and not kr.get("parent_station") and k != s]
                    if other:
                        txt += "; same-name parentless stops: " + "; ".join(f"{k} '{stops[k]['stop_name']}' wheelchair_boarding {stops[k].get('wheelchair_boarding')!r}" for k in other[:6])
                add(txt + ".")
    # ---------- trips / calendar
    if "trips" in T and "calendar" in T:
        trips = _load(T["trips"])
        cal = _load(T["calendar"])
        cd = _load(T.get("calendar_dates")) if T.get("calendar_dates") else []
        ds = _dates_in(q, year) or ([] if not re.search(r"active|on the|day", ql) else _dates_in(ctx, year))
        if re.search(r"active|trips|service|bicycle|bike", ql) and ds and not re.search(r"trip 0|selected", ql):
            for lab, d in ds[:1]:
                on = _services(cal, cd, d)
                on_plain = _services(cal, cd, d, exceptions=False)
                act = [t for t in trips if t["service_id"] in on]
                txt = (f"ANSWER: {lab} = {d.strftime('%A %d %B %Y')}: active services after exceptions {sorted(on)} -> {len(act):,} active trip IDs; "
                       f"using only the weekday flags/windows (ignoring calendar_dates) {sorted(on_plain)} -> {sum(1 for t in trips if t['service_id'] in on_plain):,} trips; "
                       f"the whole trips.txt has {len(trips):,} trip IDs")
                if re.search(r"bicycle|bike", ql):
                    txt += (f"; bikes_allowed = 2 (prohibited) among active trips = {sum(1 for t in act if t.get('bikes_allowed') == '2'):,} vs "
                            f"{sum(1 for t in trips if t.get('bikes_allowed') == '2'):,} in the whole table (all dates)")
                exc = [r for r in cd if r["date"] == d.strftime("%Y%m%d")]
                if exc:
                    txt += "; calendar_dates on that day: " + ", ".join(f"{r['service_id']} {'added' if r['exception_type'] == '1' else 'removed'}" for r in exc)
                add(txt + ".")
        if re.search(r"end date|calendar\.txt", ql):
            last = max(cal, key=lambda r: r["end_date"])
            add(f"ANSWER: latest end_date in calendar.txt = {last['end_date']} (service {last['service_id']}); services have different windows and weekday flags: " +
                "; ".join(f"{r['service_id']} {r['start_date']}-{r['end_date']} days {''.join(k[:2] for k in ['monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday'] if r[k] == '1')}"
                          for r in cal[:24]) + ". So not every route runs on every date up to then.")
        # trips named in the context
        tids = [t for t in re.findall(r"\b0\d-[A-Z]{2,4}-[\w-]+", qc)]
        byt = {t["trip_id"]: t for t in trips}
        rts = {r["route_id"]: r for r in _load(T["routes"])} if "routes" in T else {}
        st_needed = [t for t in tids if t in byt]
        rep_m = re.search(r"[Rr]eplacement trip:\s*(0\d-[A-Z]{2,4}-[\w-]+)", ctx)
        pair_m = re.search(r"[Tt]hrough pair:\s*(0\d-[A-Z]{2,4}-[\w-]+)\W+(0\d-[A-Z]{2,4}-[\w-]+)", ctx)
        pair_mode = bool(pair_m and re.search(r"through|pair|transfer|remain on board", ql))
        if pair_mode:
            st_needed = [x for x in pair_m.groups() if x in byt]
        elif rep_m and re.search(r"replacement", ql) and rep_m.group(1) in byt:
            st_needed = [rep_m.group(1)]
        sts = defaultdict(list)
        if st_needed and "stop_times" in T:
            want = set(st_needed)
            for r in _load(T["stop_times"]):
                if r["trip_id"] in want:
                    sts[r["trip_id"]].append(r)
            for v in sts.values():
                v.sort(key=lambda r: int(r["stop_sequence"]))
        dctx = _dates_in(ctx, year)
        sday = dctx[0][1] if dctx else None
        for t in ([] if pair_mode else st_needed):
            tr = byt[t]
            rt = rts.get(tr["route_id"], {})
            txt = (f"trip {t}: route {tr['route_id']} ({rt.get('route_short_name')} / {rt.get('route_long_name')}, route_type {rt.get('route_type')}), "
                   f"service_id {tr['service_id']}, bikes_allowed = {tr.get('bikes_allowed')!r} ({'2 = bikes PROHIBITED' if tr.get('bikes_allowed') == '2' else '1 = allowed' if tr.get('bikes_allowed') == '1' else 'no information'}), "
                   f"wheelchair_accessible = {tr.get('wheelchair_accessible')!r} ({'1 = vehicle can accommodate a wheelchair' if tr.get('wheelchair_accessible') == '1' else '2 = not accommodated' if tr.get('wheelchair_accessible') == '2' else 'no information'})")
            if sday:
                on = _services(cal, cd, sday)
                txt += f"; active on service day {sday.strftime('%A %d %B %Y')}: {'YES' if tr['service_id'] in on else 'NO'}"
                nxt = sday + timedelta(days=1)
                txt += f"; active on {nxt.strftime('%A %d %B')}: {'YES' if tr['service_id'] in _services(cal, cd, nxt) else 'NO'}"
            rows = sts.get(t, [])
            lead = []
            if rows:
                f0, l0 = rows[0], rows[-1]
                a0, a1 = _secs(f0["departure_time"]), _secs(l0["arrival_time"])
                txt += (f"; first stop_sequence {f0['stop_sequence']} stop {f0['stop_id']} departs {f0['departure_time']}, last stop_sequence {l0['stop_sequence']} "
                        f"stop {l0['stop_id']} arrives {l0['arrival_time']}; end-to-end = {a1 - a0} s")
                if sday:
                    import zoneinfo
                    tz = zoneinfo.ZoneInfo(next((r["agency_timezone"] for r in _load(T["agency"])), "UTC")) if "agency" in T else zoneinfo.ZoneInfo("UTC")
                    dest = next((r for r in rows if r["stop_id"] in ref), l0)
                    s = _secs(dest["arrival_time"])
                    base = datetime(sday.year, sday.month, sday.day, 12, tzinfo=tz) - timedelta(hours=12)  # GTFS: noon minus 12h
                    loc = base + timedelta(seconds=s)
                    utc = loc.astimezone(zoneinfo.ZoneInfo("UTC"))
                    txt += (f"; destination row stop {dest['stop_id']} arrival_time {dest['arrival_time']} = local {loc.strftime('%A %d %B %Y %H:%M:%S')} "
                            f"({tz.key}, UTC offset {loc.strftime('%z')}) = UTC {utc.strftime('%A %d %B %Y %H:%M:%S')}; "
                            f"{'falls on the FOLLOWING calendar date' if loc.date() > sday else 'same calendar date as the service day'}")
                    if re.search(r"utc", ql):
                        lead.append(f"ANSWER: arrival_time {dest['arrival_time']} on service day {sday.strftime('%A %d %B %Y')} = local {loc.strftime('%A %d %B %Y %H:%M:%S')} "
                                    f"({tz.key}, UTC{loc.strftime('%z')}) = UTC {utc.strftime('%A %d %B %Y %H:%M:%S')} (UTC is {loc.strftime('%z')[1:3]} hours behind local).")
                    elif re.search(r"calendar date|clock|meeting|local", ql):
                        lead.append(f"ANSWER: tell them {loc.strftime('%A %d %B %Y')} at {loc.strftime('%H:%M')} local time ({tz.key}). "
                                    f"Reason: arrival_time {dest['arrival_time']} is counted from the service day {sday.strftime('%A %d %B %Y')}, and times past 24:00 "
                                    f"run into the next calendar date.")
                if re.search(r"end-to-end|how long|duration|seconds", ql):
                    lead.append(f"ANSWER: trip {t} departs first stop_sequence {f0['stop_sequence']} at {f0['departure_time']} and arrives last stop_sequence {l0['stop_sequence']} "
                                f"at {l0['arrival_time']}: end-to-end = {a1 - a0} s" + (f"; arrival {'falls on the FOLLOWING calendar date' if a1 >= 86400 else 'stays on the service date'} "
                                f"({'past 24:00:00' if a1 >= 86400 else 'before 24:00:00'})." if True else "."))
            for x in lead:
                add(x)
            add("ANSWER: " + txt + ".")
        # through pair transfer
        if len(st_needed) >= 2 and "transfers" in T and re.search(r"through|remain on board|transfer|separates", ql + ctx.lower()):
            a, b = st_needed[0], st_needed[1]
            tf = [r for r in _load(T["transfers"]) if r.get("from_trip_id") == a and r.get("to_trip_id") == b]
            if tf:
                r = tf[0]
                arr = next((x for x in sts.get(a, []) if x["stop_id"] == r["from_stop_id"]), None)
                dep = next((x for x in sts.get(b, []) if x["stop_id"] == r["to_stop_id"]), None)
                lead = ("YES - the rider may remain on board. " if r["transfer_type"] == "4" else "NO in-seat continuation. ")
                if re.search(r"min_transfer_time|every connection", ql):
                    lead = ""
                elif arr and dep:
                    lead += f"Scheduled gap = {_secs(dep['departure_time']) - _secs(arr['arrival_time'])} s (arrival {arr['arrival_time']}, departure {dep['departure_time']}). "
                txt = (f"ANSWER: {lead}transfers.txt row {a} -> {b} at stop {r['from_stop_id']} ({stops.get(r['from_stop_id'], {}).get('stop_name')}): transfer_type "
                       f"{r['transfer_type']} ({'4 = in-seat continuation: the rider may REMAIN ON BOARD' if r['transfer_type'] == '4' else 'not an in-seat continuation'}), "
                       f"min_transfer_time {r.get('min_transfer_time')!r}")
                if arr and dep:
                    txt += f"; incoming arrival {arr['arrival_time']}, onward departure {dep['departure_time']} -> {_secs(dep['departure_time']) - _secs(arr['arrival_time'])} s apart"
                add(txt + ".")
                if re.search(r"min_transfer_time|empty|every connection", ql):
                    allr = [x for x in _load(T["transfers"]) if x.get("from_stop_id") == r["from_stop_id"]]
                    add(f"ANSWER: NO - this row is a trip-specific type {r['transfer_type']} rule for one trip pair; an empty min_transfer_time is not zero "
                        f"(empty numeric fields are not zero). At stop {r['from_stop_id']} transfers.txt has {len(allr):,} rows, transfer_type counts "
                        f"{dict(Counter(x['transfer_type'] for x in allr))}, empty min_transfer_time in {sum(1 for x in allr if not x.get('min_transfer_time'))}.")
    # ---------- routes
    if "routes" in T and re.search(r"route_type|replacement", ql) and not re.search(r"selected|trip 0|settle|wheelchair", ql):
        rl = _load(T["routes"])
        rep = [r for r in rl if re.search(r"replacement", r.get("route_short_name", "") + " " + r.get("route_long_name", ""), re.I)]
        mt = re.search(r"route_type\s*=\s*(\d+)", q)
        txt = f"routes.txt: {len(rl)} routes; route_type counts {dict(Counter(r['route_type'] for r in rl))}; replacement-bus routes = {len(rep)}"
        if mt:
            keep = [r for r in rep if r["route_type"] == mt.group(1)]
            txt = (f"ANSWER: NO - keeping only route_type={mt.group(1)} does not remove replacement buses: {len(keep)} of the {len(rep)} 'Replacement Bus' "
                   f"route records also have route_type {mt.group(1)} and would slip through. " + txt)
        add(txt + ".")
    # ---------- pathways with zero time
    if re.search(r"traversal_time|zero", ql) and re.search(r"pathway|link", ql):
        z = [r for r in pw if r.get("traversal_time") == "0"]
        add(f"ANSWER: {len(z)} of {len(pw):,} pathway records have traversal_time = 0 (modes {dict(Counter(MODE.get(r['pathway_mode']) for r in z))}); "
            f"the study rule uses native traversal times INCLUDING 0, so the loader should NOT drop them; a 0 is a recorded value, not proof of "
            f"physically instantaneous travel.")
    # ---------- shapes / agency
    if "shapes" in T and re.search(r"shapes", ql):
        sh = _load(T["shapes"])
        add(f"ANSWER: shapes.txt has {len(sh):,} coordinate records (shape points) and {len({r['shape_id'] for r in sh}):,} distinct shape_id values; "
            f"they describe vehicle alignments, NOT additional station locations.")
    if "agency" in T and re.search(r"publish|time zone|timezone|fare|ticket|price", ql):
        ag = _load(T["agency"])
        files = sorted(k for k in T if not k.startswith("_"))
        add("ANSWER: agency.txt: " + "; ".join(f"agency_name {a['agency_name']!r}, agency_timezone {a['agency_timezone']!r}, agency_fare_url {a.get('agency_fare_url', '')[:60]!r}"
                                                for a in ag) + f". Supplied files: {files}; no fare_attributes/fare_rules/fare_products tables, so the fare URL is a link "
                                                               "to a web page, not a fare amount or pricing table.")
    if re.search(r"actually arrive|real-time|running then|lifts are running", ql):
        add("ANSWER: NO - a GTFS Schedule snapshot gives planned times and static facilities only; it contains no real-time arrival or lift-status data.")
    return out
