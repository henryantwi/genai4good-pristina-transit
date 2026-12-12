"""Exact facts from building-register API extracts: JSON arrays of native building objects (an ``*_id`` key, a WGS84
``point``, a ``shape`` geometry, and lists of address links, external references and cadastral plot intersections),
optionally a GeoJSON view of the same records and a collection/acquisition JSON.  Facts are chosen by the question:
record counts and repeated IDs, geometry types, footprint areas (holes excluded) in a projected CRS, hole areas,
best pair under an area cap, marker distances (radius, nearest, pairwise), geometry gaps/overlaps, address/reference/plot
look-ups and counts, cleanup queues, cost/PV arithmetic from rates stated in the question, and acquisition scope."""
import json
import math
import re
from collections import Counter
from functools import lru_cache
from itertools import combinations


@lru_cache(maxsize=8)
def _load(path):
    try:
        d = json.load(open(path, encoding="utf-8"))
    except Exception:
        return None
    if isinstance(d, dict) and isinstance(d.get("results"), list):
        d = d["results"]
    if not isinstance(d, list) or not d or not all(isinstance(r, dict) for r in d[:20]):
        return None
    r = d[0]
    idk = next((k for k in r if k.endswith("_id") and isinstance(r[k], str)), None)
    if not idk or not isinstance(r.get("point"), dict) or "shape" not in r:
        return None
    return d


def _name(path):
    b = path.replace("\\", "/").split("/")[-1]
    return re.sub(r"\.[^.]+$", "", re.sub(r"^SRC_[0-9a-f]+__", "", b))


def find(paths):
    sets, coll, guide = {}, None, ""
    for _, p in paths:
        low = p.lower()
        if low.endswith(".json"):
            d = _load(p)
            if d is not None:
                sets[_name(p)] = p
                continue
            try:
                c = json.load(open(p, encoding="utf-8"))
                if isinstance(c, dict) and any(k in c for k in ("city_complete", "selection_method", "acquired_date")):
                    coll = c
            except Exception:
                pass
        elif low.endswith(".txt") or low.endswith(".md"):
            try:
                guide += open(p, encoding="utf-8", errors="replace").read()
            except Exception:
                pass
    if not sets:
        return None
    return {"sets": sets, "collection": coll, "guide": guide}


def _merged(F):
    """one object per id: union of keys over the arrays (detail objects add e.g. plots)"""
    by = {}
    order = []
    for n in sorted(F["sets"], key=lambda n: -len(json.dumps(_load(F["sets"][n])[0]))):
        recs = _load(F["sets"][n])
        idk = next(k for k in recs[0] if k.endswith("_id") and isinstance(recs[0][k], str))
        for r in recs:
            i = r[idk]
            if i not in by:
                by[i] = dict(r)
                order.append(i)
            else:
                for k, v in r.items():
                    by[i].setdefault(k, v)
    return idk, [by[i] for i in order]


def _role_lists(rec):
    roles = {}
    for k, v in rec.items():
        if isinstance(v, list) and v and isinstance(v[0], dict):
            ks = set(v[0])
            if {"street", "street_number"} & ks or "ban_id" in ks:
                roles["addr"] = k
            elif "source_version" in ks or ("source" in ks and "created_at" in ks):
                roles["ext"] = k
            elif any("ratio" in x for x in ks):
                roles["plot"] = k
    return roles


@lru_cache(maxsize=4)
def _tr(epsg):
    from pyproj import Transformer
    return Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)


def _epsg(q, guide, lon, lat):
    m = re.search(r"EPSG:?\s*(\d{4,5})", q) or re.search(r"EPSG:?\s*(\d{4,5})", guide)
    if m and m.group(1) != "4326":
        return int(m.group(1))
    if -5.5 <= lon <= 10 and 41 <= lat <= 51.6:
        return 2154
    return 32600 + int((lon + 180) // 6) + 1 if lat >= 0 else 32700 + int((lon + 180) // 6) + 1


def _proj(geom, epsg):
    from shapely.geometry import shape
    from shapely.ops import transform
    g = shape(geom)
    t = _tr(epsg)
    return transform(lambda x, y, z=None: t.transform(x, y), g)


def _f(x, n=2):
    return f"{x:,.{n}f}"


def _nums_rates(q):
    rates = {}
    m = re.search(r"[€$£]\s?(\d+(?:\.\d+)?)\s*per\s+(\w+)", q)
    if m:
        rates["per_" + m.group(2)] = float(m.group(1))
    m = re.search(r"[€$£]\s?(\d+(?:\.\d+)?)\s*for each", q)
    if m:
        rates["per_link"] = float(m.group(1))
    m = re.search(r"[€$£]\s?(\d+(?:\.\d+)?)\s*per letter|at\s*[€$£]\s?(\d+(?:\.\d+)?)", q)
    if m:
        rates["letter"] = float(m.group(1) or m.group(2))
    return rates


def facts(paths, question, context=""):
    F = find(paths)
    if not F:
        return []
    q, ql = question, question.lower()
    idk, recs = _merged(F)
    roles = {}
    for r in recs:
        for k, v in _role_lists(r).items():
            roles.setdefault(k, v)
    A, E, P = roles.get("addr"), roles.get("ext"), roles.get("plot")
    lon0, lat0 = recs[0]["point"]["coordinates"][:2]
    epsg = _epsg(q, F["guide"], lon0, lat0)
    out = []
    lab = next(iter(F["sets"]))

    def add(t):
        if t and t not in [o[0] for o in out]:
            out.append((t, lab))

    byid = {r[idk]: r for r in recs}
    ids = [i for i in re.findall(r"\b[A-Z0-9]{8,16}\b", q) if i in byid]
    poly = {r[idk]: _proj(r["shape"], epsg) for r in recs if r.get("shape") and r["shape"]["type"] in ("Polygon", "MultiPolygon")}
    pts = {r[idk]: _tr(epsg).transform(*r["point"]["coordinates"][:2]) for r in recs if r.get("point")}

    def dist(a, b):
        return math.hypot(pts[a][0] - pts[b][0], pts[a][1] - pts[b][1])

    # ---------- inventory / repeats / geometry types
    if re.search(r"how many building records|repeat|duplicate|records are there", ql):
        all_ids = []
        for n, p in F["sets"].items():
            rr = _load(p)
            c = Counter(r[idk] for r in rr)
            all_ids.append(f"{n}: {len(rr)} records, {len(c)} distinct {idk}, repeated = {sum(1 for v in c.values() if v > 1)}")
        add("ANSWER: " + "; ".join(all_ids) + ". The arrays describe the same buildings (join by " + idk + "), so do not add them together.")
    gtypes = Counter(r["shape"]["type"] if r.get("shape") else None for r in recs)
    pointonly = [r[idk] for r in recs if not r.get("shape") or r["shape"]["type"] == "Point"]
    if re.search(r"need an outline|only a point|still need", ql) and not ids:
        add(f"ANSWER: {len(pointonly)} buildings still need an outline (their shape is only a Point): {', '.join(pointonly)}. "
            f"The other {len(poly)} of {len(recs)} already have polygon footprints.")
    elif re.search(r"outline|only a point|polygon|footprint total|include|left out|measurable|average footprint|denominator|percentage of the supplied", ql) and not ids and not re.search(r"pair|two supplied", ql):
        if re.search(r"percent|share|%", ql):
            add(f"ANSWER: {100.0 * len(poly) / len(recs):.2f}% of the supplied buildings ({len(poly)} of {len(recs)}) can be included in a polygon-footprint "
                f"total; {len(pointonly)} ({100.0 * len(pointonly) / len(recs):.2f}%) are point-only and would be left out: {pointonly}.")
        add(f"ANSWER: {len(recs)} buildings; shape types {dict(gtypes)}; {len(poly)} have a polygon footprint = {100.0 * len(poly) / len(recs):.2f}% "
            f"(included), {len(pointonly)} are point-only and would be left out: {pointonly}.")
    if poly and not ids and re.search(r"largest|average|mean|total|add up|hectare|sum", ql) and re.search(r"footprint|area", ql) and not re.search(r"need an outline|only a point", ql):
        areas = sorted(((g.area, i) for i, g in poly.items()), reverse=True)
        tot = sum(a for a, _ in areas)
        add(f"ANSWER: footprint areas in EPSG:{epsg} (holes excluded) over the {len(areas)} polygon buildings: total = {_f(tot)} m2 = {tot / 10000:.4f} ha; "
            f"mean = {_f(tot / len(areas))} m2 (denominator {len(areas)} polygon buildings; {len(pointonly)} point-only excluded, NOT counted as zero); "
            f"LARGEST = {areas[0][1]} at {_f(areas[0][0])} m2; next {areas[1][1]} {_f(areas[1][0])} m2.")
    # pair under a cap
    m = re.search(r"(?:capped at|cap of|within|at most|no more than)\s*([\d,]+(?:\.\d+)?)\s*m", q)
    if poly and m and re.search(r"pair|two", ql):
        cap = float(m.group(1).replace(",", ""))
        best = max(((poly[a].area + poly[b].area, a, b) for a, b in combinations(poly, 2) if poly[a].area + poly[b].area <= cap), default=None)
        if best:
            add(f"ANSWER: best pair under the {_f(cap, 0)} m2 cap: {best[1]} ({_f(poly[best[1]].area)} m2) + {best[2]} ({_f(poly[best[2]].area)} m2) = "
                f"{_f(best[0])} m2 combined (EPSG:{epsg}, holes excluded).")
    # shortlist filter: area > X, >= n addresses, >= n plots
    m = re.search(r"area over\s*([\d,]+)|over\s*([\d,]+)\s*m", q)
    if m and re.search(r"at least", ql) and (A or P):
        thr = float((m.group(1) or m.group(2)).replace(",", ""))
        na = re.search(r"at least (\w+) address", ql)
        npl = re.search(r"at least (\w+) parcel", ql)
        w = {"one": 1, "two": 2, "three": 3, "four": 4}

        def n_(x):
            return int(x) if x.isdigit() else w.get(x, 1)
        sel = [i for i, g in poly.items() if g.area > thr and (not na or len(byid[i].get(A) or []) >= n_(na.group(1)))
               and (not npl or len(byid[i].get(P) or []) >= n_(npl.group(1)))]
        add(f"ANSWER: {len(sel)} buildings satisfy area > {_f(thr, 0)} m2" + (f", >= {na.group(1)} address links" if na else "") +
            (f", >= {npl.group(1)} parcel links" if npl else "") + ": " +
            "; ".join(f"{i} (area {_f(poly[i].area)} m2, {len(byid[i].get(A) or [])} addresses, {len(byid[i].get(P) or [])} plots)" for i in sel) + ".")

    # ---------- per-ID facts
    for i in ids:
        r = byid[i]
        if re.search(r"hole|filled", ql) and i in poly:
            g = poly[i]
            from shapely.geometry import Polygon, MultiPolygon
            parts = list(getattr(g, "geoms", [g]))
            filled = sum(Polygon(p.exterior).area for p in parts)
            add(f"ANSWER: {i}: footprint with holes excluded = {_f(g.area)} m2; with holes filled = {_f(filled)} m2; filling the hole(s) would OVERSTATE "
                f"the footprint by {_f(filled - g.area)} m2 ({sum(len(p.interiors) for p in parts)} interior ring(s), EPSG:{epsg}).")
        if re.search(r"longitude|latitude|web map|marker", ql) and not re.search(r"distance|closest|nearest|metres|far apart", ql):
            lo, la = r["point"]["coordinates"][:2]
            add(f"ANSWER: {i} marker (point, WGS84): longitude {lo:.6f}, latitude {la:.6f}. Use the 'shape' field ({r['shape']['type']}) for the building outline; "
                f"the point is only a representative marker.")
        if E and re.search(r"ext|external|bd ?topo|bdnb|reference|created_at|construction date|timestamp", ql):
            ex = r.get(E) or []
            named = [x for x in ex if re.search(r"bd ?topo", ql) and "topo" in str(x.get("source", "")).lower()
                     or re.search(r"\bbdnb\b", ql) and "bdnb" in str(x.get("source", "")).lower()]
            ex = named or ex  # the link the question names; never mix fields of different links
            add(f"ANSWER: {i} {E}: " + "; ".join(f"source {x.get('source')}: id {x.get('id')}, source_version {x.get('source_version')}, created_at {x.get('created_at')}"
                                                 for x in ex) + ". created_at is when the RNB link was created, NOT a construction date.")
        if A and re.search(r"address|ban|bdnb|flatten|links", ql):
            ad = r.get(A) or []
            src = Counter(x.get("source") for x in ad)
            add(f"ANSWER: {i} has {len(ad)} address links: by source " + ", ".join(f"{a} = {b}" for a, b in src.items()) +
                f"; links with no ban_id = {sum(1 for x in ad if not x.get('ban_id'))}; address ids: " + ", ".join(str(x.get("id")) for x in ad) + ".")
            if E and re.search(r"flatten|join", ql):
                ne = len(r.get(E) or [])
                add(f"ANSWER: independently flattening {len(ad)} addresses and {ne} {E} for {i} and joining on {idk} gives {len(ad)} x {ne} = {len(ad) * ne} rows "
                    f"(a cross product), but they still represent ONE building.")
        if P and re.search(r"parcel|plot|cover|owner|built on", ql):
            pl = r.get(P) or []
            rk = next((k for k in (pl[0] if pl else {}) if "ratio" in k), None)
            if pl and rk:
                top = max(pl, key=lambda x: x[rk])
                s = sum(x[rk] for x in pl)
                txt = (f"ANSWER: {i} has {len(pl)} parcel ({P}) links: " + "; ".join(f"{x['id']} {rk} = {x[rk]:.6f} ({100 * x[rk]:.2f}%)" for x in pl) +
                       f". Largest share: {top['id']} = {100 * top[rk]:.2f}% of the BUILDING geometry (not the share of the parcel that is built on). "
                       f"Sum of ratios = {s:.6f} = {100 * s:.2f}%")
                if i in poly:
                    a = poly[i].area
                    txt += f"; projected footprint {_f(a)} m2, left outside the parcels = {_f(a * (1 - s))} m2 (EPSG:{epsg})"
                add(txt + ". Parcel intersections are NOT ownership records.")
        # PV screen
        m1 = re.search(r"(\d+(?:\.\d+)?)\s*%\s*of its (?:projected )?footprint", q)
        m2 = re.search(r"(\d+(?:\.\d+)?)\s*kWp per usable square metre|(\d+(?:\.\d+)?)\s*kWp per", q)
        m3 = re.search(r"(\d+(?:\.\d+)?)\s*kWh per kWp", q)
        if m1 and m2 and i in poly:
            a = poly[i].area
            use = a * float(m1.group(1)) / 100
            cap = use * float(m2.group(1) or m2.group(2))
            txt = f"ANSWER: {i} projected footprint (EPSG:{epsg}) = {_f(a)} m2; usable = {m1.group(1)}% = {_f(use)} m2; capacity = {_f(cap)} kWp"
            if m3:
                txt += f"; annual generation = {_f(cap)} x {m3.group(1)} = {_f(cap * float(m3.group(1)))} kWh/yr (illustrative rule, not a forecast)"
            add(txt + ".")
    # ---------- distances
    if ids and re.search(r"distance|closest|nearest|metres from|inside or on|far apart|gap", ql):
        a = ids[0]
        mR = re.search(r"(\d+(?:\.\d+)?)\s*(?:metres|m)\b", q)
        if re.search(r"inside|within|limit|zone", ql) and mR:
            R = float(mR.group(1))
            sel = sorted((dist(a, b), b) for b in pts if b != a and dist(a, b) <= R + 1e-9)
            add(f"ANSWER: {len(sel)} other markers lie within {R:g} m of {a} (EPSG:{epsg} straight line, boundary included): " +
                "; ".join(f"{b} {_f(d)} m" for d, b in sel) + ".")
        if re.search(r"closest|nearest", ql):
            d, b = min((dist(a, b), b) for b in pts if b != a)
            add(f"ANSWER: the closest other marker to {a} is {b} at {_f(d)} m (EPSG:{epsg} straight line, not a walking distance).")
        if len(ids) >= 2:
            b = ids[1]
            txt = f"ANSWER: {a} to {b}: marker-to-marker distance = {_f(dist(a, b))} m (EPSG:{epsg})"
            if a in poly and b in poly:
                txt += f"; shortest gap between the building geometries = {_f(poly[a].distance(poly[b]))} m; overlap area = {_f(poly[a].intersection(poly[b]).area)} m2"
            add(txt + ".")
    # ---------- address search by street text
    m = re.search(r"\b(\d+)\s*(?:and\s+(\d+)\s+(BIS|TER|bis|ter)\s+)?([A-Z][\w'’\- ]+?(?:Rue|Avenue|All[ée]e|Boulevard|Place|Chemin|Quai)?[\w'’\- ]*?)(?:\.|,|\?| linked| Which| are)", q)
    if A:
        streets = {}
        for r in recs:
            for x in r.get(A) or []:
                st = (x.get("street") or "").strip()
                if st and re.search(re.escape(st), q, re.I):
                    streets.setdefault(st.lower(), []).append((r[idk], x))
        for st, lst in streets.items():
            nums = set(re.findall(r"\b(\d+)\b", q))
            hit = [(b, x) for b, x in lst if str(x.get("street_number")) in nums]
            if hit:
                add(f"ANSWER: address links on '{lst[0][1].get('street')}' matching number(s) {sorted(nums & {str(x.get('street_number')) for _, x in hit})}: " +
                    "; ".join(f"{b}: id {x.get('id')} ({x.get('street_number')}{(' ' + x['street_rep']) if x.get('street_rep') else ''}, source {x.get('source')})" for b, x in hit) +
                    f". Distinct buildings: {sorted({b for b, _ in hit})}. A shared address alone does not make two RNB IDs one building.")
                hb = sorted({b for b, _ in hit})
                if len(hb) == 2 and re.search(r"far|distance|overlap", ql):
                    a, b = hb
                    txt = f"ANSWER: {a} to {b}: marker distance = {_f(dist(a, b))} m (EPSG:{epsg})"
                    if a in poly and b in poly:
                        txt += f"; footprint overlap = {_f(poly[a].intersection(poly[b]).area)} m2; gap = {_f(poly[a].distance(poly[b]))} m"
                    add(txt + ".")
    # ---------- dataset-wide link counts
    if A and not ids:
        no_addr = [r[idk] for r in recs if not r.get(A)]
        miss_ban = [r[idk] for r in recs if r.get(A) and any(not x.get("ban_id") for x in r[A])]
        if re.search(r"no address|ban_id|cleanup|queue", ql):
            add(f"ANSWER: buildings with NO address link = {len(no_addr)}: {no_addr}; buildings with >= 1 address but at least one link missing ban_id = {len(miss_ban)}.")
        if re.search(r"more than one address|per building", ql):
            multi = [r for r in recs if len(r.get(A) or []) > 1]
            links = sum(len(r[A]) for r in multi)
            rates = _nums_rates(q)
            pb = rates.get("per_building")
            pl_ = rates.get("per_link")
            txt = f"ANSWER: {len(multi)} buildings have more than one address link, with {links} links in total"
            if pb is not None and pl_ is not None:
                txt += f"; budget = {len(multi)} x {pb:g} + {links} x {pl_:g} = {_f(len(multi) * pb + links * pl_)}"
            add(txt + ".")
        if re.search(r"distinct address|letter|postage|dedup", ql):
            rows = [x.get("id") for r in recs for x in (r.get(A) or [])]
            rates = _nums_rates(q)
            c = rates.get("letter")
            txt = f"ANSWER: address rows = {len(rows)}; distinct address IDs = {len(set(rows))}"
            if c:
                txt += (f"; postage = {len(set(rows))} x {c:g} = {_f(len(set(rows)) * c)}; one letter per row would be {_f(len(rows) * c)}; "
                        f"deduplicating saves {_f((len(rows) - len(set(rows))) * c)}")
            add(txt + ".")
        if re.search(r"postal|zip|insee", ql):
            zc = Counter((x.get("city_zipcode") or "").strip() for r in recs for x in (r.get(A) or []))
            ins = Counter(x.get("city_insee_code") for r in recs for x in (r.get(A) or []))
            add(f"ANSWER: nonblank postal codes in the address links: " + ", ".join(f"{a} ({b} links)" for a, b in sorted(zc.items()) if a) +
                f" (blank: {zc.get('', 0)}); commune INSEE code(s): " + ", ".join(f"{a} ({b})" for a, b in ins.items()) + ".")
    if E and not ids and re.search(r"external reference|bdnb|bd topo|bdtopo", ql):
        srcs = lambda r: {x.get("source") for x in (r.get(E) or [])}
        mm = re.findall(r"(BDNB|BD ?Topo|bdnb|bdtopo)", q)
        if len(mm) >= 2:
            norm = lambda s: s.lower().replace(" ", "")
            a, b = norm(mm[0]), norm(mm[1])
            sel = [r[idk] for r in recs if a in srcs(r) and b not in srcs(r)]
            add(f"ANSWER: {len(sel)} buildings have a {a} external reference but no {b} reference: {sel}.")
    if re.search(r"is_active|status", ql):
        add(f"is_active values: {dict(Counter(r.get('is_active') for r in recs))}; status values: {dict(Counter(r.get('status') for r in recs))}. "
            "is_active concerns the RNB identifier (still in use), status the physical state; neither records occupancy.")
    if F["collection"] and re.search(r"all buildings|whole city|complete|collection|dashboard|lille", ql) and not ids:
        c = F["collection"]
        add("Collection record: " + "; ".join(f"{k} = {c.get(k)!r}" for k in ("city_filter", "selection_method", "continuation_available", "random_sample",
                                                                             "city_complete", "acquired_date") if k in c) +
            f"; records supplied = {len(recs)}.")
    return out
