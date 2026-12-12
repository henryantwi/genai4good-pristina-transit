"""Exact facts from a labelled property-graph projection stored in SQLite: nodes(node_id, original_id, labels_json,
properties_json) and edges(edge_id, start_node_id, end_node_id, relationship_type, properties_json).  Facts are chosen
by the question and its context: exact-label record counts with OSM type breakdowns, tag counts, a records-vs-objects
counterexample, ID-normalisation counts, link (edge) statistics with distinct endpoints, property means with missing
counts, dataset envelope checks, object look-ups (properties, parsed tags, linked objects and their in-degree,
projected centre -> WGS84), centre distances, bounding-rectangle areas and roof-plane areas / tilts from ring
coordinates (Newell normals)."""
import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from functools import lru_cache


def find(paths):
    for _, p in paths:
        if p.lower().endswith((".sqlite", ".db", ".gpkg")):
            try:
                con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
                t = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}
                if {"nodes", "edges"} <= t:
                    cols = {r[1] for r in con.execute("pragma table_info(nodes)")}
                    if {"labels_json", "properties_json"} <= cols:
                        return p
            except Exception:
                continue
    return None


@lru_cache(maxsize=2)
def _graph(path):
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    nodes = {}
    for nid, oid, lj, pj in con.execute("select node_id, original_id, labels_json, properties_json from nodes"):
        nodes[nid] = (oid, tuple(json.loads(lj)), pj)
    out = defaultdict(list)
    inn = defaultdict(list)
    for eid, s, e, t, pj in con.execute("select edge_id, start_node_id, end_node_id, relationship_type, properties_json from edges"):
        out[s].append((t, e, pj))
        inn[e].append((t, s, pj))
    meta = {k: v for k, v in con.execute("select key, value_json from projection_metadata")} if \
        con.execute("select count(*) from sqlite_master where name='projection_metadata'").fetchone()[0] else {}
    return nodes, out, inn, meta


@lru_cache(maxsize=200000)
def _p(pj):
    return json.loads(pj)


def _props(nodes, nid):
    return _p(nodes[nid][2])


def _tags(pr):
    t = pr.get("other_tags")
    if isinstance(t, str):
        try:
            return json.loads(t)
        except Exception:
            return {}
    return t or {}


@lru_cache(maxsize=2)
def _to_wgs(epsg):
    from pyproj import Transformer
    return Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)


def _epsg(text):
    m = re.search(r"EPSG:+(\d{4,5})", text)
    return int(m.group(1)) if m else None


def _num(v):
    try:
        return float(v)
    except Exception:
        return None


def _newell(pts):
    nx = ny = nz = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1, z1 = pts[i]
        x2, y2, z2 = pts[(i + 1) % n]
        nx += (y1 - y2) * (z1 + z2)
        ny += (z1 - z2) * (x1 + x2)
        nz += (x1 - x2) * (y1 + y2)
    return nx / 2, ny / 2, nz / 2


def _ring(pos):
    v = [float(x) for x in pos.split()]
    pts = [tuple(v[i:i + 3]) for i in range(0, len(v) - 2, 3)]
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts = pts[:-1]
    return pts


def facts(paths, question, context=""):
    path = find(paths)
    if not path:
        return []
    nodes, out, inn, meta = _graph(path)
    q, ctx = question, context
    qc = q + " " + ctx
    ql = q.lower()
    res = []

    def add(t):
        if t and t not in res:
            res.append(t)

    labels = Counter(l for _, ls, _ in nodes.values() for l in ls)
    named = [l for l in labels if re.search(r"(?<![\w])" + re.escape(l) + r"(?![\w])", qc)]
    # vegetation inventory etc. described in words
    by_label = defaultdict(list)
    for nid, (_, ls, _) in nodes.items():
        for l in ls:
            by_label[l].append(nid)

    # ---------- exact-label counts and OSM type breakdown
    count_q = re.search(r"how many|count|records|inventory|break .* down|number of", ql) and not re.search(r"BID_|osm:", q)
    for l in named:
        ids = by_label[l]
        if l in ("Entity", "Dataset") or not count_q or re.search(r"enrich|join|links?\b", ql):
            continue
        if l not in q and l not in ctx:
            continue
        txt = f"ANSWER: {len(ids):,} nodes carry the exact label {l}"
        ot = Counter(_props(nodes, n).get("osm_type") for n in ids)
        if any(ot):
            txt += " - by OSM type: " + ", ".join(f"{a} = {b:,}" for a, b in ot.most_common() if a) + (f", none = {ot[None]}" if ot.get(None) else "")
        if re.search(r"tree|individual|vegetation", ql) and l.lower().endswith("vegetation"):
            txt += ". These are OSM vegetation features (areas/lines/points), NOT a count of individual trees"
        add(txt + ".")
        m = re.search(r"tagged\s+([\w:]+)", q)
        if m:
            val = m.group(1)
            hit = [n for n in ids if val in [str(v) for v in _props(nodes, n).values()] or val in [str(v) for v in _tags(_props(nodes, n)).values()]]
            ot2 = Counter(_props(nodes, n).get("osm_type") for n in hit)
            add(f"ANSWER: {len(hit)} {l} records have a tag value '{val}' - by OSM type: " + ", ".join(f"{a} = {b}" for a, b in ot2.items()) +
                ". A snapshot record count, not a census of working objects.")
        if l in q and re.search(r"counterexample|separate roads|number of .*roads", ql):
            nm = Counter()
            ex = defaultdict(list)
            for n in ids:
                pr = _props(nodes, n)
                name = pr.get("osm_name") or pr.get("name")
                if name and not str(name).startswith(("osm:", "BID_")):
                    nm[name] += 1
                    ex[name].append(f"{pr.get('id')}")
            if nm:
                a, b = nm.most_common(1)[0]
                add(f"ANSWER (counterexample): the name '{a}' appears on {b} separate {l} records, e.g. {ex[a][:4]}; one real road is split into many OSM "
                    f"ways/nodes/relations, and many records are point features (crossings, signals), so the record count is not a road count.")

    # ---------- building inventory / normalised IDs
    m = re.search(r"convention is (\w+) when present, otherwise (\w+)", ctx)
    bl = next((l for l in named if l == "Building"), None)
    if bl and re.search(r"how many|headline|inventory|count", ql) and re.search(r"original|normalis|normaliz|headline|distinct id", ql) and m:
        a, b = m.group(1), m.group(2)
        ids = by_label[bl]
        vals = [(_props(nodes, n).get(a) or _props(nodes, n).get(b)) for n in ids]
        add(f"ANSWER: {len(ids):,} {bl} records; normalised original CityGML IDs ({a} when present, else {b}) = {len(set(vals)):,} distinct "
            f"= {len(ids) - len(set(vals)):,} fewer IDs than records, because several Building records share one original ID "
            f"(for information: {a} is filled on {sum(1 for n in ids if _props(nodes, n).get(a))} records).")
    # ---------- links
    if re.search(r"link|enrich|join", ql):
        for rt in {t for lst in out.values() for t, _, _ in lst}:
            if not re.search(re.sub(r"_?BY$|_", "", rt).lower()[:6], ql.replace(" ", "")) and not (rt == "ENRICHED_BY" and "enrich" in ql):
                continue
            starts, ends, n = set(), set(), 0
            for s, lst in out.items():
                for t, e, _ in lst:
                    if t == rt:
                        n += 1
                        starts.add(s)
                        ends.add(e)
            sl = Counter(l for s in starts for l in nodes[s][1] if l != "Entity")
            el = Counter(l for e in ends for l in nodes[e][1] if l not in ("Entity", "OsmFeature"))
            txt = (f"ANSWER: {n:,} {rt} links (rows); {len(starts):,} distinct linked {'/'.join(sl)} records; {len(ends):,} distinct OSM objects. Detail: "
                   f"{rt}: {n:,} links (rows); distinct start objects = {len(starts):,} ({dict(sl)}); distinct end (OSM) objects = {len(ends):,} ({dict(el)})")
            if bl:
                tot = len(by_label[bl])
                bs = sum(1 for s in starts if bl in nodes[s][1])
                txt += f"; {bs:,} of {tot:,} {bl} records have >= 1 link = {100.0 * bs / tot:.2f}%"
            add(txt + ".")
    # ---------- property mean with missing count
    if bl and re.search(r"average|mean", ql) and re.search(r"height", ql):
        ids = by_label[bl]
        hv = [_num(_props(nodes, n).get("measured_height")) for n in ids]
        known = [v for v in hv if v is not None]
        add(f"ANSWER: mean measured_height over {len(known):,} {bl} records with a value = {sum(known) / len(known):.2f} m; "
            f"{len(hv) - len(known)} records have no measured_height (left out, not zero).")
    # ---------- dataset envelope vs records
    if re.search(r"bounding box|bbox|fit every", ql) and "Dataset" in labels:
        d = _props(nodes, by_label["Dataset"][0])
        ids = by_label[bl or "Building"]
        xs = [(_props(nodes, n).get("bbox_min_x"), _props(nodes, n).get("bbox_max_x"), _props(nodes, n).get("bbox_min_y"), _props(nodes, n).get("bbox_max_y")) for n in ids]
        xs = [x for x in xs if None not in x]
        dx = (d.get("bbox_min_x") or _num(str(d.get("bbox_lower_corner", "")).split()[0]), d.get("bbox_max_x"),
              d.get("bbox_min_y") or _num(str(d.get("bbox_lower_corner", " 0")).split()[1]), d.get("bbox_max_y"))
        outside = sum(1 for a, b, c, e in xs if a < dx[0] or b > dx[1] or c < dx[2] or e > dx[3])
        add(f"ANSWER: Dataset node envelope x {dx[0]}..{dx[1]}, y {dx[2]}..{dx[3]} (lower {d.get('bbox_lower_corner')}, upper {d.get('bbox_upper_corner')}); "
            f"the {len(xs):,} Building envelopes span x {min(a for a, *_ in xs):.3f}..{max(b for _, b, *_ in xs):.3f}, y {min(c for *_, c, _ in xs):.3f}..{max(e for *_, e in xs):.3f}; "
            f"{outside:,} Building records fall outside the Dataset box, so it can NOT be used to fit every building.")

    # ---------- focused objects from question/context
    oids = re.findall(r"BID_[0-9a-f-]{36}|osm:(?:node|way|relation)/\d+", qc)
    for m2 in re.finditer(r"relations?\s+(\d+)(?:\s+and\s+(\d+))?", qc):
        oids += [f"osm:relation/{x}" for x in m2.groups() if x]
    by_oid = {}
    for nid, (oid, ls, _) in nodes.items():
        if oid in oids and "Entity" in ls and nid not in by_oid.values():
            by_oid.setdefault(oid, nid)
    epsg = _epsg(qc) or 3879
    for oid in dict.fromkeys(oids):
        nid = by_oid.get(oid)
        if not nid:
            continue
        pr = _props(nodes, nid)
        ls = [l for l in nodes[nid][1] if l != "Entity"]
        if oid.startswith("BID_"):
            keys = ["katuosoite", "measured_height", "highestroof", "lowestroof", "groundlevel", "brec_buildingheightnn", "bbox_max_z", "bbox_min_z",
                    "kerroksia", "osm_building_levels", "valmistunut", "creation_date", "integration_date", "description", "osm_name", "roof_type_code"]
            txt = f"{oid} ({'/'.join(ls)}): " + "; ".join(f"{k} = {pr[k]!r}" for k in keys if k in pr)
            hr, gl = _num(pr.get("highestroof")), _num(pr.get("groundlevel"))
            if hr is not None and gl is not None:
                txt += (f"; highestroof - groundlevel = {hr:.2f} - {gl:.2f} = {hr - gl:.2f} m (so {hr:.2f} is a roof ELEVATION, not the height above ground; "
                        f"recorded measured_height = {pr.get('measured_height')})")
            if "center_x" in pr:
                lo, la = _to_wgs(epsg).transform(pr["center_x"], pr["center_y"])
                txt += f"; stored centre EPSG:{epsg} ({pr['center_x']}, {pr['center_y']}) = WGS84 lon {lo:.6f}, lat {la:.6f} (location srid {((pr.get('location') or {}) if isinstance(pr.get('location'), dict) else {}).get('crs', {}).get('srid', 'cartesian 7203')} is only a cartesian label)"
            add(txt + ".")
            links = [(e, json.loads(pj)) for t, e, pj in out.get(nid, []) if t == "ENRICHED_BY"]
            for e, ep in links:
                ep2 = _props(nodes, e)
                deg = {s for t, s, _ in inn.get(e, []) if t == "ENRICHED_BY"}
                add(f"ANSWER: {oid} ENRICHED_BY {ep2.get('id')} ({ep2.get('name') or ep2.get('osm_name')}, osm_building_levels {ep2.get('osm_building_levels')}); "
                    f"edge match_type {ep.get('match_type')}, is_primary {ep.get('is_primary')}, jaccard {ep.get('jaccard'):.4f}; "
                    f"{len(deg)} CityGML Building records point to this OSM object, so it is SHARED, not an exclusive match.")
                if re.search(r"storey|stories|floors|levels", ql) and pr.get("kerroksia") is not None and ep2.get("osm_building_levels") is not None:
                    add(f"ANSWER: the two sources disagree: the CityGML building record says kerroksia (storeys) = {_num(pr.get('kerroksia')):g}; the linked OSM "
                        f"object {ep2.get('id')} says osm_building_levels = {ep2.get('osm_building_levels')}, but that OSM object is shared by {len(deg)} "
                        f"CityGML Building records (match_type {ep.get('match_type')}, not primary), so its level count need not describe this building. "
                        f"Describe it as {_num(pr.get('kerroksia')):g}-storey from the building's own record and note the OSM figure as a conflicting source.")
            # roof geometry
            if re.search(r"roof|tilt|surface|panel|kwp|from above|plan area", ql):
                roofs = []
                for t, e, _ in out.get(nid, []):
                    if t != "HAS_BOUNDARY":
                        continue
                    sp = _props(nodes, e)
                    if "roof" not in str(sp.get("surface_type", "")).lower():
                        continue
                    rings = []
                    stack, seen = [(e, 0)], set()
                    while stack:
                        x, dpt = stack.pop()
                        if x in seen or dpt > 8:
                            continue
                        seen.add(x)
                        if "GeometryRing" in nodes[x][1]:
                            rp = _props(nodes, x)
                            rings.append((rp.get("ring_type"), _ring(rp.get("pos_list", ""))))
                        for t2, y, _ in out.get(x, []):
                            stack.append((y, dpt + 1))
                    s3 = sp2 = 0.0
                    tilts = []
                    for kind, pts in rings:
                        if len(pts) < 3:
                            continue
                        nx, ny, nz = _newell(pts)
                        a3 = math.sqrt(nx * nx + ny * ny + nz * nz)
                        sign = -1 if kind == "interior" else 1
                        s3 += sign * a3
                        sp2 += sign * abs(nz)
                        if kind != "interior" and a3 > 0:
                            tilts.append(math.degrees(math.acos(min(1.0, abs(nz) / a3))))
                    roofs.append((sp.get("id"), sp.get("lod"), sp.get("area"), s3, sp2, tilts, sp.get("roofpitch") or pr.get("roofpitch")))
                if roofs:
                    tot3 = sum(r[3] for r in roofs)
                    totp = sum(r[4] for r in roofs)
                    txt = (f"ANSWER: {oid} has {len(roofs)} RoofSurface boundary surface(s); from the 3D ring coordinates (holes excluded): " +
                           "; ".join(f"surface {i + 1}: sloped area {r[3]:.1f} m2, plan (from above) {r[4]:.1f} m2, tilt {', '.join(f'{t:.2f} deg' for t in r[5])} "
                                     f"(stored area field {r[2]})" for i, r in enumerate(roofs)) +
                           f". TOTAL sloped roof surface = {tot3:.1f} m2; plan area = {totp:.1f} m2; plan understates the sloped area by "
                           f"{tot3 - totp:.1f} m2 = {100.0 * (tot3 - totp) / tot3:.2f}% of the sloped area")
                    rp = [r[6] for r in roofs if r[6]]
                    if rp or pr.get("roofpitch"):
                        txt += f"; stored roofpitch = {rp[0] if rp else pr.get('roofpitch')!r} (a stored value, not the computed tilt)"
                    mm = re.search(r"(\d+(?:\.\d+)?)\s*%.*?(\d+(?:\.\d+)?)\s*Wp per square metre", q)
                    if mm:
                        kwp = tot3 * float(mm.group(1)) / 100 * float(mm.group(2)) / 1000
                        txt += f"; PV screen: {tot3:.1f} x {mm.group(1)}% x {mm.group(2)} Wp/m2 = {kwp:.2f} kWp (hypothetical peak capacity, not a forecast)"
                    add(txt + ".")
        else:
            tg = _tags(pr)
            osm = {k: v for k, v in pr.items() if k.startswith("osm_") or k in ("matched", "unmatched_reason", "name")}
            txt = f"{oid} ({'/'.join(ls)}): " + "; ".join(f"{k} = {v!r}" for k, v in osm.items()) + f"; other_tags = {tg}"
            for key in ("access", "fee", "covered", "capacity", "leisure", "protect_class", "protected"):
                if key in ql or key in tg:
                    txt += f"; {key}: {tg.get(key, pr.get('osm_' + key, 'NOT TAGGED'))!r}"
            b = pr.get("bbox")
            if b and len(b) == 4:
                ar = (b[2] - b[0]) * (b[3] - b[1])
                txt += f"; bounding rectangle (EPSG:{epsg}) {b[2] - b[0]:.2f} m x {b[3] - b[1]:.2f} m = {ar:.2f} m2 = {ar / 10000:.2f} ha (an envelope, NOT the green-space area)"
            # brief check: free of charge / covered / capacity for N people
            if re.search(r"free of charge|covered|people", ql) and any(k in tg for k in ("fee", "covered", "capacity")):
                chk = []
                if "fee" in tg and re.search(r"free", ql):
                    chk.append(f"free of charge: {'MEETS' if tg['fee'] == 'no' else 'FAILS' if tg['fee'] == 'yes' else 'UNCLEAR'} (fee = {tg['fee']!r}; fee = no means no charge)")
                if "covered" in tg and "covered" in ql:
                    chk.append(f"covered: {'MEETS' if tg['covered'] == 'yes' else 'FAILS' if tg['covered'] == 'no' else 'UNCLEAR'} (covered = {tg['covered']!r})")
                mp = re.search(r"(\d+)\s+(?:people|cyclists|bikes|bicycles)", q)
                if "capacity" in tg and mp:
                    try:
                        cap = int(tg["capacity"])
                        chk.append(f"capacity for {mp.group(1)}: {'MEETS' if cap >= int(mp.group(1)) else 'FAILS'} (capacity = {cap} recorded spaces)")
                    except ValueError:
                        pass
                if chk:
                    txt = "ANSWER: brief check - " + "; ".join(chk) + ". Based only on the recorded tags. Detail: " + txt
            add(txt + ".")
    # distance between a focused OSM object and the building named by address in the context
    if re.search(r"how far|distance|straight line", ql):
        addr = re.search(r"to the ([A-Z]\w+ \d+\w?) office|([A-Z]\w+katu \d+)", qc)
        a_txt = (addr.group(1) or addr.group(2)) if addr else None
        b_nid = None
        if a_txt:
            for nid in by_label.get("Building", []):
                if _props(nodes, nid).get("katuosoite") == a_txt:
                    b_nid = nid
                    break
        o_nid = next((by_oid[o] for o in oids if o.startswith("osm:") and o in by_oid), None)
        if b_nid and o_nid:
            p1, p2 = _props(nodes, b_nid), _props(nodes, o_nid)
            d = math.hypot(p1["center_x"] - p2["center_x"], p1["center_y"] - p2["center_y"])
            add(f"ANSWER: 2D straight-line distance between stored centres of {a_txt} ({p1['center_x']}, {p1['center_y']}) and {p2.get('id')} "
                f"({p2['center_x']}, {p2['center_y']}) = {d:.1f} m (EPSG:{epsg}); this is NOT a walking distance.")
    return res
