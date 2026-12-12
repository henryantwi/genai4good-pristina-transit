"""Exact facts from a tree/asset register delivered as GeoJSON FeatureCollections: complete point files (register,
derived inventory) plus bounded polygon 'views' (2D CAD drawings, 3D part models), a WFS hits-count XML and CKAN
metadata.  Facts are chosen by the question: file totals, exact-value counts and group statistics, null counts,
ID namespaces and prefix-stripped key comparisons, anchor look-ups with radius counts / nearest neighbour in a
projected CRS (the CRS named in the reading guide, default EPSG:2056), polygon areas and validity, 3D Z extents,
symbol radii, view scope (feature count vs bbox vs service hits) and input years from metadata."""
import json
import math
import re
from collections import Counter
from functools import lru_cache

FIELD_WORDS = [(r"planting year|planted|pflanzjahr", r"pflanzjahr"), (r"genus|gattung", r"gattung"),
               (r"\bstreet\b|strasse", r"^strasse$"), (r"crown diameter|kronendurchmesser", r"kronendurchmesser"),
               (r"categor|kategorie", r"^kategorie$"), (r"\bstatus\b", r"^status$"), (r"accuracy|genauigkeit|quality|qualit", r"^genauigkeit$"),
               (r"district|quartier", r"^quartier$"), (r"part|baumteil", r"^baumteil$")]
ID_RX = re.compile(r"(?<![\w-])((?:[A-Z0-9]+_)?[A-Za-z]{2,5}-\d+)(?![\w-])")


@lru_cache(maxsize=12)
def _fc(path):
    try:
        d = json.load(open(path, encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(d, dict) or d.get("type") != "FeatureCollection" or not d.get("features"):
        return None
    return d


def _name(path):
    b = path.replace("\\", "/").split("/")[-1]
    return re.sub(r"\.[^.]+$", "", re.sub(r"^SRC_[0-9a-f]+__", "", b))


def find(paths):
    pts, polys, xml, meta, guide = {}, {}, {}, {}, ""
    for _, p in paths:
        low = p.lower()
        if low.endswith(".geojson") or low.endswith(".json"):
            d = _fc(p) if low.endswith(".geojson") else None
            if d:
                t = (d["features"][0].get("geometry") or {}).get("type")
                (pts if t == "Point" else polys)[_name(p)] = p
                continue
            if low.endswith(".json"):
                try:
                    m = json.load(open(p, encoding="utf-8"))
                    if isinstance(m, dict) and isinstance(m.get("result"), dict):
                        meta[_name(p)] = m["result"]
                except Exception:
                    pass
        elif low.endswith(".xml"):
            try:
                s = open(p, encoding="utf-8", errors="replace").read(4000)
            except Exception:
                continue
            m = re.search(r'numberOfFeatures="(\d+)"', s) or re.search(r'numberMatched="(\d+)"', s)
            if m:
                xml[_name(p)] = (int(m.group(1)), (re.search(r'timeStamp="([^"]+)"', s) or [None, None])[1],
                                 (re.search(r"TYPENAME=([\w:]+)", s) or [None, None])[1])
        elif low.endswith(".txt") or low.endswith(".md"):
            try:
                guide += open(p, encoding="utf-8", errors="replace").read()
            except Exception:
                pass
    big = {n: p for n, p in pts.items() if len(_fc(p)["features"]) >= 1000}
    if not big:
        return None
    return {"points": big, "views": polys, "xml": xml, "meta": meta, "guide": guide}


@lru_cache(maxsize=4)
def _tr(epsg):
    from pyproj import Transformer
    return Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)


def _epsg(guide):
    m = re.search(r"to EPSG:(\d{4,5})", guide)
    return int(m.group(1)) if m else 2056


@lru_cache(maxsize=6)
def _xy(path, epsg):
    import numpy as np
    fs = _fc(path)["features"]
    lon = np.array([f["geometry"]["coordinates"][0] for f in fs], dtype=float)
    lat = np.array([f["geometry"]["coordinates"][1] for f in fs], dtype=float)
    x, y = _tr(epsg).transform(lon, lat)
    return np.asarray(x), np.asarray(y)


def _props(path):
    return [f.get("properties") or {} for f in _fc(path)["features"]]


def _key(props):
    for k in ("baumnummer", "poi_id", "id", "objid"):
        if k in props[0]:
            return k
    return None


def _shape(geom, epsg):
    from shapely.geometry import shape
    from shapely.ops import transform
    g = shape({"type": geom["type"], "coordinates": geom["coordinates"]})
    tr = _tr(epsg)
    return transform(lambda x, y, z=None: tr.transform(x, y), g)


def _fieldmatch(q, props):
    keys = list(props[0])
    out = []
    for k in keys:
        if re.search(r"(?<![\w])" + re.escape(k) + r"(?![\w])", q):
            out.append(k)
    for words, pat in FIELD_WORDS:
        if re.search(words, q, re.I):
            out += [k for k in keys if re.search(pat, k) and k not in out]
    return out


def _f2(x):
    return f"{x:,.2f}"


def _years_from_meta(md):
    t = "\n".join(v for v in md.values() if isinstance(v, str))
    out = []
    for m in re.finditer(r"Datenstand\s+(\d{4})", t):
        line = t[:m.start()].split("\n")[-1]
        line = re.sub(r"\(https?://[^)]*\)|https?://\S+|\[|\]|\*", "", line).strip(" -;:,")
        out.append(f"{line[:90]} -> Datenstand {m.group(1)}")
    return out


def facts(paths, question, context=""):
    F = find(paths)
    if not F:
        return []
    q, ql = question, question.lower()
    epsg = _epsg(F["guide"])
    out = []

    def add(t, lab):
        if t and (t, lab) not in out:
            out.append((t, lab))

    pts = F["points"]
    P = {n: _props(p) for n, p in pts.items()}
    order = sorted(pts, key=lambda n: (0 if "regist" in n.lower() else 1, n))

    # which file does the question mean?
    def target():
        named = [n for n in order if re.search(re.escape(n.split("-")[0]), ql)]
        return named or order

    ids = [m.group(1) for m in ID_RX.finditer(q)]
    rad = re.search(r"within\s+(\d+(?:\.\d+)?)\s*m\b|(\d+(?:\.\d+)?)\s*m\s+(?:circle|radius)", q)
    R = float(rad.group(1) or rad.group(2)) if rad else (float(re.search(r"(\d+)\s*m circle", q).group(1)) if re.search(r"(\d+)\s*m circle", q) else None)
    yr = re.search(r"\b(1[89]\d\d|20\d\d)\s+or\s+later\b", q)

    # -------- anchor-based spatial facts on point files
    for aid in ids:
        for n in order:
            props = P[n]
            k = _key(props)
            idx = [i for i, p in enumerate(props) if p.get(k) == aid] if k else []
            if not idx:
                continue
            x, y = _xy(pts[n], epsg)
            i0 = idx[0]
            import numpy as np
            d = np.hypot(x - x[i0], y - y[i0])
            if R is not None:
                sel = np.where(d <= R + 1e-9)[0]
                txt = f"ANSWER: {len(sel)} {n} records lie within {R:g} m of {aid} (EPSG:{epsg} Euclidean, boundary included, anchor included)"
                if yr and next((f for f in props[0] if "pflanzjahr" in f), None):
                    fy0 = next(f for f in props[0] if "pflanzjahr" in f)
                    late0 = sum(1 for j in sel if props[j].get(fy0) is not None and props[j].get(fy0) >= int(yr.group(1)))
                    txt = (f"ANSWER: {late0} of the {len(sel)} entries in the {R:g} m circle around {aid} have a planting year of {yr.group(1)} or later: "
                           f"{late0}/{len(sel)} = {100.0 * late0 / len(sel):.2f}%. Detail: " + txt[len("ANSWER: "):])
                if yr:
                    fy = next((f for f in props[0] if "pflanzjahr" in f), None)
                    if fy:
                        Y = int(yr.group(1))
                        known = [props[j].get(fy) for j in sel if props[j].get(fy) is not None]
                        late = sum(1 for v in known if v >= Y)
                        txt += (f"; of these {late} have {fy} >= {Y} = {100.0 * late / len(sel):.2f}% of all {len(sel)} selected entries "
                                f"({len(sel) - len(known)} have no {fy}; {late}/{len(known)} = {100.0 * late / len(known):.2f}% of those with a known year)")
                add(txt + ".", n)
            if re.search(r"nearest|closest", ql):
                d2 = d.copy()
                d2[i0] = np.inf
                j = int(np.argmin(d2))
                add(f"ANSWER: the nearest other {n} entry to {aid} is {props[j].get(k)} at {_f2(d2[j])} m (EPSG:{epsg} planar Euclidean; "
                    f"{props[j].get('baumnamedeu') or props[j].get('baumgattunglat') or ''}, strasse {props[j].get('strasse')!r}).", n)
            if not R and not re.search(r"nearest|closest|area|footprint|vertical|stamm|3d|crown", ql):
                p = props[i0]
                add(f"{n} record {aid}: " + "; ".join(f"{a} = {b!r}" for a, b in p.items()) + ".", n)
            break

    # -------- polygon views: areas, validity, Z extents, scope
    views = F["views"]
    named_v = [vn for vn in views if any(re.search(r"\b" + re.escape(w) + r"\b", ql) for w in re.split(r"[-_ ]", vn.lower())
                                         if len(w) >= 5 and w not in ("count", "trees", "drawing"))]
    if re.search(r"\b3d\b", ql):
        named_v += [vn for vn, vp in views.items() if vn not in named_v and _fc(vp)["features"][0]["geometry"]["type"] == "MultiPolygon"
                    and len(_fc(vp)["features"][0]["geometry"]["coordinates"][0][0][0]) == 3]
    for vn, vp in views.items():
        fs = _fc(vp)["features"]
        vprops = [f.get("properties") or {} for f in fs]
        vk = _key(vprops)
        vid = [a for a in ids if vk and any(p.get(vk) == a for p in vprops)]
        # BK_ prefixed request
        if vk:
            vid += [a for a in ids if a not in vid and any(p.get(vk) == a.split("_", 1)[-1] for p in vprops)]
        is3d = len(fs[0]["geometry"]["coordinates"][0][0][0]) == 3 if fs[0]["geometry"]["type"] == "MultiPolygon" else False
        if vid and not is3d and re.search(r"area|footprint|larger|largest|compare", ql):
            areas = []
            for a in vid:
                for f, p in zip(fs, vprops):
                    if p.get(vk) == a:
                        areas.append((a, _shape(f["geometry"], epsg).area))
            if areas:
                big = max(areas, key=lambda t: t[1])
                txt = "ANSWER: planar crown-footprint areas (EPSG:%d): " % epsg + "; ".join(f"{a} = {_f2(s)} m2" for a, s in areas) + \
                      f". LARGEST: {big[0]} = {_f2(big[1])} m2"
                if len(areas) >= 2:
                    txt += "; differences (unrounded): " + "; ".join(f"{areas[i][0]} - {areas[j][0]} = {_f2(areas[i][1] - areas[j][1])} m2"
                                                                    for i in range(len(areas)) for j in range(len(areas)) if i != j and areas[i][1] > areas[j][1])
                add(txt + ".", vn)
        if vid and is3d:
            for a in vid:
                for f, p in zip(fs, vprops):
                    if p.get(vk) in (a, a.split("_", 1)[-1]) or ("BK_" + str(p.get(vk))) == a:
                        zs = [c[2] for poly in f["geometry"]["coordinates"] for ring in poly for c in ring]
                        hf = next((h for h in p if "hoehe" in h), None)
                        add(f"ANSWER: {vn} feature {p.get(vk)} ({p.get('baumteil')}): vertical extent max(Z) - min(Z) = {max(zs):.2f} - {min(zs):.2f} = "
                            f"{max(zs) - min(zs):.2f} m; whole-tree attribute {hf} = {p.get(hf)} m. The part extent is NOT the whole-tree height.", vn)
        if re.search(r"valid|union|fails", ql) and re.search(r"geometr|polygon|union", ql) and not is3d and (not named_v or vn in named_v):
            from shapely.validation import explain_validity
            bad = []
            for f, p in zip(fs, vprops):
                g = _shape(f["geometry"], epsg)
                if not g.is_valid:
                    bad.append((p.get(vk), p.get("objectid"), explain_validity(g)))
            add(f"ANSWER: {len(bad)} of {len(fs)} {vn} geometries are INVALID in EPSG:{epsg}: " +
                "; ".join(f"{a} (objectid {o}): {e}" for a, o, e in bad[:5]) +
                ". Do not silently drop or repair the row: report it and state that any area computed without it is incomplete.", vn)
        if re.search(r"radius|circle", ql) and "position" in vn.lower() and not ids:
            from shapely.geometry import shape as _sh
            rs = []
            for f in fs[:200]:
                g = _shape(f["geometry"], epsg)
                c = g.centroid
                coords = [pt for poly in getattr(g, "geoms", [g]) for pt in poly.exterior.coords]
                rs.append(sum(math.hypot(px - c.x, py - c.y) for px, py in coords) / len(coords))
            rs.sort()
            add(f"ANSWER: the {vn} circles have a drawn radius of about {rs[len(rs) // 2]:.2f} m (median over {len(rs)} symbols; range "
                f"{rs[0]:.2f}-{rs[-1]:.2f} m, EPSG:{epsg}); it is a fixed CAD drawing symbol, NOT a measured trunk radius.", vn)
        # scope of a view
        if re.search(r"bbox|summed|total canopy|only see|full service|whole service|3d features|twice|crown models|only contain", ql) and (not named_v or vn in named_v):
            bb = _fc(vp).get("bbox")
            part = Counter(p.get("baumteil") for p in vprops if "baumteil" in p)
            hits = next(((v, ts, tn) for xn, (v, ts, tn) in F["xml"].items()), None)
            txt = f"{vn}: {len(fs)} features in the supplied bounded view (bbox {bb} is the service-wide extent, not proof of city-wide coverage)"
            if part:
                txt += "; baumteil counts: " + ", ".join(f"{a} = {b}" for a, b in part.items())
                if len(part) == 1 and re.search(r"only|contain|baumteil|" + re.escape(str(next(iter(part))).lower()), ql):
                    only = next(iter(part))
                    txt = (f"ANSWER: all {len(fs)} supplied {vn} features have baumteil = '{only}'. This is a bounded native request (first features "
                           f"only), so it does NOT show that the full service lacks other parts such as crown models. " + txt)
            if not is3d and re.search(r"sum|total|canopy", ql):
                tot = sum(_shape(f["geometry"], epsg).area for f in fs)
                txt += f"; summed planar area of the {len(fs)} supplied polygons = {_f2(tot)} m2 (a bounded subset, NOT city canopy cover)"
            if is3d and hits and re.search(r"twice|trees in 3d|" + f"{hits[0]:,}".replace(",", ",?"), ql):
                npts = max(len(P[n]) for n in order)
                add(f"ANSWER: NO - the service's numberOfFeatures = {hits[0]:,} counts 3D PART features (each tree is modelled as several parts, e.g. "
                    f"trunk/Stamm and crown), not trees: {hits[0]:,} / {npts:,} inventory points = {hits[0] / npts:.2f} parts per point. "
                    f"It does not mean twice as many trees.", vn)
            if is3d and hits:
                txt += (f"; publisher hits response: numberOfFeatures = {hits[0]:,} for {hits[2]} (timeStamp {hits[1]}) - a count of 3D PART features "
                        f"(several parts per tree), not a tree census")
            add(txt + ".", vn)

    # -------- objectid look-up across files
    m = re.search(r"objectid\s+(\d+)", q)
    if m:
        o = int(m.group(1))
        parts = []
        for n, p in list(pts.items()) + list(views.items()):
            for pr in _props(p):
                if pr.get("objectid") == o:
                    parts.append(f"{n}: objectid {o} -> " + ", ".join(f"{a} = {pr.get(a)!r}" for a in ("baumnummer", "poi_id", "objid", "baumnamedeu", "baumteil") if a in pr))
                    break
        nm_parts = [x for x in parts if " ".join(x.split(":")[0].split("-")[:2]).lower() in ql]
        if len(nm_parts) >= 2:
            parts = nm_parts
        ids = {re.sub(r"^[A-Z0-9]+_", "", str(x.split("baumnummer = ")[1].split(",")[0]).strip("'")) for x in parts if "baumnummer = " in x}
        verdict = ("NO - not a valid match: the same objectid points to DIFFERENT trees" if len(ids) > 1 else
                   "the objectid rows happen to agree here, but objectid is still not a key")
        add(f"ANSWER: {verdict}. objectid is a per-file row number, not a shared tree key - " + "; ".join(parts) +
            ". Join on the tree identifier (baumnummer / poi_id) instead.", "")

    # -------- ID namespaces and prefix-stripped comparison
    if re.search(r"namespace|prefix|strip|leading", q, re.I):
        for n in ([] if re.search(r"strip|remove exactly|occur only|occur in both", ql) else order):
            k = _key(P[n])
            pre = Counter(str(p.get(k)).split("_", 1)[0] + "_" for p in P[n] if "_" in str(p.get(k)))
            if pre:
                add(f"ANSWER: {n} {k} namespaces: " + ", ".join(f"{a} = {b:,}" for a, b in pre.most_common()) +
                    f" (of {len(P[n]):,} records). They come from different input sources, so they are NOT interchangeable labels.", n)
        mm = re.search(r"\b([A-Z0-9]+_)", q)
        if mm and len(order) >= 2 and re.search(r"strip|remove|compare|both|only", ql):
            pfx = mm.group(1)
            src = next((n for n in order if any(str(p.get(_key(P[n]))).startswith(pfx) for p in P[n][:200000])), None)
            oth = next((n for n in order if n != src), None)
            if src and oth:
                a = {str(p.get(_key(P[src])))[len(pfx):] for p in P[src] if str(p.get(_key(P[src]))).startswith(pfx)}
                b = {str(p.get(_key(P[oth]))) for p in P[oth] if p.get(_key(P[oth])) is not None}
                if re.search(r"only in", ql):
                    add(f"ANSWER: two DIFFERENT counts: {len(b - a):,} keys occur ONLY in the {oth}, and {len(a - b):,} keys occur ONLY in the {src} {pfx} group "
                        f"(after stripping the leading {pfx}); {len(a & b):,} keys are in both. NO - they cannot be labelled planted/felled trees: a string "
                        f"mismatch between two snapshots with different dates and editing rules does not prove planting or felling.", src)
                add(f"ANSWER: stripping only the leading {pfx} from {src} IDs gives {len(a):,} keys; {oth} has {len(b):,} distinct {_key(P[oth])} values. "
                    f"Keys in BOTH = {len(a & b):,}; ONLY in {oth} = {len(b - a):,}; ONLY in the {src} {pfx} group = {len(a - b):,}. "
                    "A string mismatch does not prove planting or felling (different snapshot dates and editing rules).", src)

    # -------- exact value filters / group stats on point files
    for n in target():
        props = P[n]
        fq = _fieldmatch(q, props)
        vals = []
        for k in props[0]:
            if k in ("baumnummer", "poi_id", "objectid", "uuid_tlm3d", "x", "y", "datenstand"):
                continue
            c = Counter(p.get(k) for p in props)
            if len(c) > 60000:
                continue
            for v, cnt in c.items():
                if isinstance(v, str) and len(v) >= 4 and re.search(r"(?<![\w])" + re.escape(v) + r"(?![\w])", q):
                    vals.append((k, v, cnt))
        # most specific per value text
        vals = [t for t in vals if not any(t[1] != u[1] and t[1] in u[1] for u in vals)]
        for k, v, cnt in vals:
            grp = [p for p in props if p.get(k) == v]
            txt = f"ANSWER: {cnt:,} {n} records have {k} exactly '{v}' (of {len(props):,})"
            if re.search(r"exclude|remain|left", ql):
                txt += f"; excluding them leaves {len(props) - cnt:,} records (a label filter, NOT a boundary overlay)"
            for f in fq:
                if f == k or f not in props[0]:
                    continue
                gv = [p.get(f) for p in grp]
                nn = sum(1 for z in gv if z is None)
                if "pflanzjahr" in f:
                    known = [z for z in gv if z is not None]
                    txt += f"; {f}: {nn} have no {f} (null), {len(known)} known"
                    if yr:
                        Y = int(yr.group(1))
                        late = sum(1 for z in known if z >= Y)
                        txt += f", of which {late} are >= {Y} = {late}/{len(known)} = {100.0 * late / len(known):.2f}%"
                else:
                    top = Counter(z for z in gv if z is not None).most_common(3)
                    txt += f"; most common {f}: " + ", ".join(f"'{a}' = {b}" for a, b in top) + (f" ({nn} null)" if nn else "")
            add(txt + ".", n)
        # null counts for named fields without a value filter
        if not vals:
            for f in fq:
                if f not in props[0]:
                    continue
                nn = sum(1 for p in props if p.get(f) is None or (isinstance(p.get(f), str) and not p.get(f).strip()))
                top = Counter(p.get(f) for p in props if p.get(f) is not None).most_common(4)
                txt = (f"{n} field {f}: null/empty in {nn:,} of {len(props):,} records ({100.0 * nn / len(props):.2f}%); non-null {len(props) - nn:,}; top values: " +
                       ", ".join(f"'{a}' {b:,}" for a, b in top))
                k = _key(props)
                if 0 < nn and k and k != f:
                    byp = Counter(str(p.get(k)).split("_", 1)[0] + "_" for p in props if "_" in str(p.get(k)) and
                                  (p.get(f) is None or (isinstance(p.get(f), str) and not p.get(f).strip())))
                    if byp:
                        txt += f"; the null rows by {k} namespace: " + ", ".join(f"{a} {b:,}" for a, b in byp.most_common())
                        allp = Counter(str(p.get(k)).split("_", 1)[0] + "_" for p in props if "_" in str(p.get(k)))
                        if len(byp) == 1:
                            ns, c = next(iter(byp.items()))
                            if c == allp.get(ns):
                                txt = (f"ANSWER: NO - the {nn:,} empty {f} values are exactly the {c:,} {ns} records (every {ns} record lacks it, every other "
                                       f"namespace has it): the field only applies to the other input source, so empty {f} is expected, not a sign of invalid "
                                       f"trees; do not remove them. " + txt)
                # publisher notes about this field (metadata descriptions mentioning it)
                notes = []
                for mn, md in F["meta"].items():
                    blob = json.dumps(md, ensure_ascii=False).replace("\\n", "\n")
                    for mm in re.finditer(r"\*+[A-Z_]*" + re.escape(f.upper()) + r"[A-Z_]*\*+:?\s*\n+([^\n*][^\n]{20,600})", blob):
                        notes.append(f"{mn}: {mm.group(1).strip()}")
                if notes:
                    top1 = top[0] if top else None
                    txt += ("; PUBLISHER NOTE on this field - " + " | ".join(notes[:2]) +
                            (f" (the most common value {top1[0]!r} = {top1[1]:,} records)" if top1 else ""))
                    if re.search(r"measur|safely|accurate|exact", ql) and re.search(r"gesch[aä]tzt|estimat|default|verwendet", " ".join(notes), re.I):
                        txt = (f"ANSWER: NO - the publisher says {f} values are estimates/incomplete and a default value is used where none exists, "
                               f"so a stored value is not proof of a measurement. " + txt)
                if nn == len(props) and re.search(r"geom|geo_|shape|coord", f, re.I):
                    fs_ = _fc(pts[n])["features"]
                    ng = sum(1 for g in fs_ if g.get("geometry") and g["geometry"].get("coordinates"))
                    gt = Counter((g.get("geometry") or {}).get("type") for g in fs_).most_common(1)[0][0]
                    txt = (f"ANSWER: NO - the locations are not lost: the attribute {f} is empty in all {nn:,} {n} records, but {ng:,} of {len(fs_):,} "
                           f"features carry their position in the GeoJSON geometry member ({gt}, e.g. {fs_[0]['geometry']['coordinates']}). " + txt)
                add(txt + ".", n)
        # projected x/y attributes vs GeoJSON lon/lat
        if "x" in props[0] and "y" in props[0] and re.search(r"\bx\b.*\by\b|x/y", ql) and re.search(r"coordinat|lon|lat|mix|distance", ql):
            import numpy as np
            X, Y = _xy(pts[n], epsg)
            ax = np.array([p.get("x") if p.get("x") is not None else np.nan for p in props], dtype=float)
            ay = np.array([p.get("y") if p.get("y") is not None else np.nan for p in props], dtype=float)
            d = np.hypot(X - ax, Y - ay)
            g0 = _fc(pts[n])["features"][0]["geometry"]["coordinates"]
            add(f"ANSWER: NO - do not mix them. {n} x/y are projected EPSG:{epsg} metres (e.g. x {props[0]['x']}, y {props[0]['y']}); the GeoJSON "
                f"coordinates are EPSG:4326 longitude/latitude in DEGREES (e.g. {g0[0]}, {g0[1]}). Transforming lon/lat to EPSG:{epsg} reproduces x/y "
                f"(median difference {np.nanmedian(d):.2f} m, max {np.nanmax(d):.2f} m over {int(np.sum(~np.isnan(d))):,} records). For a 75 m test use one "
                f"system: transform lon/lat to EPSG:{epsg} (x/y order) and measure Euclidean metres.", n)
        # street-tree style comparison of two fields that share a label stem
        if re.search(r"kategorie|category", ql) and re.search(r"status", ql) and "kategorie" in props[0] and "status" in props[0]:
            ck = Counter(p.get("kategorie") for p in props)
            cs = Counter(p.get("status") for p in props)
            stem = re.search(r"([a-z]+)[- ]tree", ql)
            stem = {"street": "strass", "park": "park"}.get(stem.group(1), stem.group(1)) if stem else "strass"
            kv = [v for v in ck if v and stem in v.lower()]
            sv = [v for v in cs if v and stem in v.lower()]
            both = sum(1 for p in props if p.get("kategorie") in kv and p.get("status") in sv)
            add(f"ANSWER: exact counts - kategorie " + ", ".join(f"'{v}' = {ck[v]:,}" for v in kv) + "; status " +
                ", ".join(f"'{v}' = {cs[v]:,}" for v in sv) + f" (rows with kategorie {kv} AND status {sv} = {both:,}). "
                f"An exact status match on one label misses the variant label(s), so the two fields give different counts; "
                f"they are different fields (kategorie = location category, status = management status). "
                f"kategorie values: {dict(ck.most_common(6))}; status values: {dict(cs.most_common(6))}.", n)

    # -------- totals of the point files and input years
    if (re.search(r"total|two point files|bigger|newer|older|planted since|downloaded|input years?\b|data years?\b|3d features", ql) or not out
            or (re.search(r"how many .*(?:records|entries|points)", ql) and not any(t[0].startswith("ANSWER") for t in out))):
        parts = []
        for n in order:
            props = P[n]
            ds = Counter(str(p.get("datenstand"))[:4] for p in props if p.get("datenstand"))
            parts.append(f"{n} = {len(props):,} records" + (f" (datenstand years {dict(ds)})" if ds else ""))
        txt = "Point-file totals: " + "; ".join(parts)
        if len(order) >= 2:
            a, b = len(P[order[0]]), len(P[order[1]])
            txt += f"; difference = {abs(b - a):,} records (different scope/sources, NOT trees planted since)"
        for mn, md in F["meta"].items():
            y = _years_from_meta(md)
            txt += f"; {mn}: title {md.get('title')!r}, dateLastUpdated {md.get('dateLastUpdated')}" + (f", inputs: {y}" if y else "")
        from datetime import datetime as _dt

        def _d(s):
            try:
                return _dt.strptime(s, "%d.%m.%Y")
            except Exception:
                return None
        dates = sorted(((_d(md.get("dateLastUpdated") or ""), mn, md) for mn, md in F["meta"].items() if _d(md.get("dateLastUpdated") or "")),
                       key=lambda t: t[0])
        if re.search(r"download|today|observations? from|input years", ql) and dates:
            ins = [(mn, _years_from_meta(md)) for _, mn, md in dates]
            txt = ("ANSWER: NO - a download date is not an observation date. Input years: " +
                   "; ".join(f"{mn}: {', '.join(y) or 'n/a'} (dateLastUpdated {md.get('dateLastUpdated')})" for (_, mn, md), (_, y) in zip(dates, ins)) +
                   ". " + txt)
        if re.search(r"newer|recent|older", ql) and len(dates) >= 2:
            new, old = dates[-1], dates[0]
            txt = (f"ANSWER: the more recently updated source is {new[1]} (dateLastUpdated {new[2].get('dateLastUpdated')}, timeRange "
                   f"{new[2].get('timeRange')!r}); {old[1]} was last updated {old[2].get('dateLastUpdated')}. A bigger record count does NOT make a source newer. " + txt)
        add(txt + ".", order[0])
    if any(t[0].startswith("ANSWER") for t in out) and not re.search(r"null|empty|missing|blank|unknown", ql):
        out = [t for t in out if not re.match(r"[\w-]+ field [\w-]+: null/empty in", t[0])]
    return sorted(out, key=lambda t: 0 if t[0].startswith("ANSWER") else 1)
