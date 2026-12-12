"""CityJSON / 3DBAG tool: reads CityJSON files and API pages of CityJSONFeatures, decodes vertices with each file's own
transform, and computes facts from the coordinates: distinct buildings across pages, page counters, attributes (missing
values reported as missing, not zero), surface areas by semantic type, top-down (projected) roof area, closed-solid
volumes, and roof-face screens on recorded face attributes (e.g. slope/azimuth ranges written in the CONTEXT)."""
import json
import re

import numpy as np

# plain-English meaning of common 3DBAG / BAG attributes (used to label facts; any other attribute is shown by name)
GLOSS = {
    "oorspronkelijkbouwjaar": "original construction year",
    "documentdatum": "date of the BAG source document",
    "begingeldigheid": "start date of this record version's validity",
    "eindgeldigheid": "end date of validity",
    "tijdstipregistratie": "timestamp the record version was registered",
    "voorkomenidentificatie": "record version number",
    "status": "status",
    "b3_h_nok": "ridge height (m, NAP)",
    "b3_h_dak_max": "max roof height (m)",
    "b3_h_dak_min": "min roof height (m)",
    "b3_h_dak_50p": "median roof height (m)",
    "b3_h_dak_70p": "70th percentile roof height (m)",
    "b3_h_maaiveld": "ground level (m)",
    "b3_opp_dak_plat": "published flat roof area (m2)",
    "b3_opp_dak_schuin": "published sloping roof area (m2)",
    "b3_opp_grond": "published ground area (m2)",
    "b3_opp_buitenmuur": "published outer wall area (m2)",
    "b3_volume_lod12": "precomputed LoD 1.2 volume (m3)",
    "b3_volume_lod13": "precomputed LoD 1.3 volume (m3)",
    "b3_volume_lod22": "precomputed LoD 2.2 volume (m3)",
    "b3_dak_type": "roof type",
    "b3_bouwlagen": "storeys",
    "b3_hellingshoek": "roof face slope (degrees)",
    "b3_azimut": "roof face azimuth (degrees from north)",
}
KEY_ATTRS = ["oorspronkelijkbouwjaar", "status", "documentdatum", "begingeldigheid", "tijdstipregistratie", "voorkomenidentificatie",
             "b3_dak_type", "b3_h_nok", "b3_h_dak_max", "b3_h_maaiveld", "b3_opp_dak_plat", "b3_opp_dak_schuin", "b3_opp_grond",
             "b3_volume_lod12", "b3_volume_lod22"]


def is_cityjson(d) -> bool:
    if not isinstance(d, dict):
        return False
    if d.get("type") == "CityJSON" and "CityObjects" in d:
        return True
    feats = d.get("features")
    return isinstance(feats, list) and any(isinstance(f, dict) and f.get("type") == "CityJSONFeature" for f in feats)


def _transform(d):
    t = d.get("transform") or (d.get("metadata") or {}).get("transform") or {}
    return np.array(t.get("scale", [1, 1, 1]), float), np.array(t.get("translate", [0, 0, 0]), float)


def _units(d):
    """(label, vertices, CityObjects) per feature (API page) or for the whole file (plain CityJSON)."""
    scale, trans = _transform(d)
    if d.get("type") == "CityJSON":
        yield "file", np.array(d.get("vertices") or [[0, 0, 0]], float) * scale + trans, d["CityObjects"]
    for f in d.get("features") or []:
        if isinstance(f, dict) and f.get("type") == "CityJSONFeature":
            yield f.get("id", ""), np.array(f.get("vertices") or [[0, 0, 0]], float) * scale + trans, f.get("CityObjects", {})


def _ring_vec(P):
    """Vector area of a (possibly slightly nonplanar) ring (Newell): its length is the area, z part the top-down area."""
    Q = np.roll(P, -1, axis=0)
    return 0.5 * np.cross(P, Q).sum(axis=0)


def _surfaces(geom):
    """(semantic index, [ring arrays of vertex indices]) for each surface of a Solid/MultiSolid/(Composite|Multi)Surface."""
    b, t = geom["boundaries"], geom["type"]
    vals = (geom.get("semantics") or {}).get("values")
    if t in ("MultiSurface", "CompositeSurface"):
        shells, vals = [b], [vals] if vals is not None else None
    elif t == "Solid":
        shells = b
    elif t in ("MultiSolid", "CompositeSolid"):
        shells = [sh for solid in b for sh in solid]
        vals = [v for solid in vals for v in solid] if vals is not None else None
    else:
        return
    for i, shell in enumerate(shells):
        for j, surf in enumerate(shell):
            v = vals[i][j] if vals is not None and vals[i] is not None else None
            yield v, surf


def measure(geom, V):
    """Areas by semantic type, per-roof-face details, top-down roof area and enclosed volume of one geometry."""
    sems = (geom.get("semantics") or {}).get("surfaces") or []
    c = V.mean(axis=0)
    out = {"area": {}, "faces": {}, "volume": 0.0, "closure": np.zeros(3)}
    vol = 0.0
    for si, surf in _surfaces(geom):
        typ = sems[si].get("type", "Surface") if si is not None and si < len(sems) else "Surface"
        ext = _ring_vec(V[surf[0]] - c)
        holes = [_ring_vec(V[r] - c) for r in surf[1:]]
        area = np.linalg.norm(ext) - sum(np.linalg.norm(h) for h in holes)
        proj = abs(ext[2]) - sum(abs(h[2]) for h in holes)
        out["area"][typ] = out["area"].get(typ, 0.0) + area
        out["area"][typ + "_topdown"] = out["area"].get(typ + "_topdown", 0.0) + proj
        out["closure"] += ext + sum(holes, np.zeros(3))
        for r in surf:  # divergence theorem; hole rings are oriented opposite to the exterior ring, so they subtract
            P = V[r] - c
            for k in range(1, len(P) - 1):
                vol += np.dot(P[0], np.cross(P[k], P[k + 1])) / 6.0
        if typ == "RoofSurface" and si is not None:
            f = out["faces"].setdefault(si, {"area": 0.0, "topdown": 0.0, "attrs": {k: v for k, v in sems[si].items() if k != "type"}})
            f["area"] += area
            f["topdown"] += proj
    out["volume"] = abs(vol)
    return out


def load(paths_labels):
    """paths_labels: [(label, path)]. Returns pages info and distinct buildings (first occurrence kept)."""
    pages, buildings = [], {}
    for label, path in paths_labels:
        d = json.load(open(path, encoding="utf-8"))
        if not is_cityjson(d):
            continue
        objs = 0
        ids = []
        for unit, V, cos in _units(d):
            objs += len(cos)
            for oid, o in cos.items():
                if o.get("type") != "Building":
                    continue
                ids.append(oid)
                if oid in buildings:
                    buildings[oid]["pages"].append(label)
                    continue
                geoms = {}
                for part in [o] + [cos[ch] for ch in o.get("children", []) if ch in cos]:
                    for g in part.get("geometry") or []:
                        m = measure(g, V)
                        lod = str(g.get("lod"))
                        if lod in geoms:  # several parts: add them up
                            for k, v in m["area"].items():
                                geoms[lod]["area"][k] = geoms[lod]["area"].get(k, 0.0) + v
                            geoms[lod]["volume"] += m["volume"]
                            geoms[lod]["faces"].update({(len(geoms[lod]["faces"]), k): f for k, f in m["faces"].items()})
                        else:
                            geoms[lod] = m
                        geoms[lod]["type"] = g.get("type")
                buildings[oid] = {"attrs": o.get("attributes") or {}, "geoms": geoms, "pages": [label]}
        links = d.get("links") or []
        pages.append({"label": label, "matched": d.get("numberMatched"), "returned": d.get("numberReturned"),
                      "features": len(d.get("features") or []), "buildings": ids, "objects": objs,
                      "next": any(isinstance(l, dict) and l.get("rel") == "next" for l in links)})
    return pages, buildings


def _f(x, nd=2):
    return f"{x:,.{nd}f}"


def _ranges(context: str, names):
    """Attribute ranges written in the CONTEXT, e.g. 'b3_hellingshoek 15°–50°' -> {name: (15, 50)}."""
    out = {}
    for n in names:
        m = re.search(re.escape(n) + r"\D{0,15}?(-?\d+(?:\.\d+)?)\s*°?\s*(?:–|-|to|and)\s*(-?\d+(?:\.\d+)?)", context, re.I)
        if m:
            out[n] = (float(m[1]), float(m[2]))
    return out


def facts(pages, buildings, question: str, context: str):
    """Fact lines (text, label) computed from the pages; focus buildings named in the question/CONTEXT come first."""
    text = f"{question} {context}"
    out = []
    for p in pages:
        out.append((f"page {p['label']}: feature array holds {p['features']} feature(s) with Building ids {', '.join(p['buildings'])}; "
                    f"page counters say numberReturned={p['returned']}, numberMatched={p['matched']}; {p['objects']} CityObjects "
                    f"(Buildings + BuildingParts); {'a next-page link is present (more results exist)' if p['next'] else 'no next-page link'}",
                    p["label"]))
    multi = [b for b, v in buildings.items() if len(v["pages"]) > 1]
    total = sum(len(p["buildings"]) for p in pages)
    matched = [p["matched"] for p in pages if isinstance(p["matched"], int)]
    out.append((f"distinct Building identifiers across all pages: {len(buildings)} ({', '.join(buildings)}); {total} Building entries in the arrays"
                + (f"; on more than one page (count once): {', '.join(multi)}" if multi else "")
                + (f"; the API reports numberMatched up to {max(matched)}, so these pages are a partial extract" if matched and max(matched) > len(buildings) else ""),
                pages[0]["label"] if pages else ""))
    focus = [b for b in buildings if re.search(re.escape(b.rsplit(".", 1)[-1]), text)]
    # a named building gets full detail; otherwise every building gets its roof faces only (attributes when few buildings)
    order = focus or list(buildings)
    for b in order:
        v = buildings[b]
        a = v["attrs"]
        bits = []
        for k in KEY_ATTRS:
            if k not in a or a[k] is None:
                bits.append(f"{k} ({GLOSS.get(k, k)}) has no value (null): missing data, not 0")
            else:
                bits.append(f"{k} ({GLOSS.get(k, k)}) = {a[k]}")
        missing = sorted(k for k, x in a.items() if x is None and k.startswith("b3_"))
        if focus:
            out.append((f"building {b} attributes: " + "; ".join(bits)
                        + (f"; other attributes with no value: {', '.join(missing)}" if missing else ""), v["pages"][0]))
        elif missing:
            out.append((f"building {b}: attributes with no value recorded (missing, not zero): {', '.join(missing)}", v["pages"][0]))
        if not focus:
            g = v["geoms"].get("2.2")
            if g and g["faces"]:
                out.append((f"building {b} LoD 2.2 roof faces: " + "; ".join(
                    f"slope {f['attrs']['b3_hellingshoek']:.2f}°/azimuth {f['attrs']['b3_azimut']:.2f}°: {_f(f['area'])} m2"
                    if isinstance(f["attrs"].get("b3_hellingshoek"), (int, float)) and isinstance(f["attrs"].get("b3_azimut"), (int, float))
                    else f"{_f(f['area'])} m2" for f in g["faces"].values()), v["pages"][0]))
            continue
        geo = []
        for lod, m in sorted(v["geoms"].items()):
            ar = m["area"]
            if m.get("type") in ("Solid", "MultiSolid", "CompositeSolid"):
                geo.append(f"LoD {lod} closed solid from decoded coordinates: volume {_f(m['volume'])} m3; roof {_f(ar.get('RoofSurface', 0))} m2 "
                           f"(top-down {_f(ar.get('RoofSurface_topdown', 0))} m2), walls {_f(ar.get('WallSurface', 0))} m2, ground {_f(ar.get('GroundSurface', 0))} m2")
        if geo:
            out.append((f"building {b} geometry: " + "; ".join(geo), v["pages"][0]))
        g22, g12 = v["geoms"].get("2.2"), v["geoms"].get("1.2")
        if b in focus and g22:
            roof, top = g22["area"].get("RoofSurface", 0), g22["area"].get("RoofSurface_topdown", 0)
            pre = lambda k: f" (precomputed {k} field: {_f(a[k], 3)} m3)" if isinstance(a.get(k), (int, float)) else ""
            out.append((f"building {b}: LoD 2.2 closed-solid volume from the decoded coordinates = {_f(g22['volume'], 3)} m3{pre('b3_volume_lod22')}", v["pages"][0]))
            if g12 and g12["volume"]:
                out.append((f"building {b}: volume reduction from LoD 1.2 to LoD 2.2 = {_f(100 * (g12['volume'] - g22['volume']) / g12['volume'], 3)}% "
                            f"of the LoD 1.2 volume (LoD 1.2 solid {_f(g12['volume'], 3)} m3{pre('b3_volume_lod12')}, LoD 2.2 solid "
                            f"{_f(g22['volume'], 3)} m3, {_f(g12['volume'] - g22['volume'], 3)} m3 less)", v["pages"][0]))
            if roof:
                out.append((f"building {b}: LoD 2.2 roof surface (3D ring area of its roof faces) = {_f(roof, 3)} m2; its top-down (projected) area = "
                            f"{_f(top, 3)} m2; using the top-down area misses {_f(100 * (roof - top) / roof, 3)}% of the roof surface "
                            f"({_f(roof - top, 3)} m2)", v["pages"][0]))
            if roof and isinstance(a.get("b3_opp_dak_plat"), (int, float)) and isinstance(a.get("b3_opp_dak_schuin"), (int, float)):
                s = a["b3_opp_dak_plat"] + a["b3_opp_dak_schuin"]
                agree = abs(roof - s) <= 0.005 * s
                out.append((f"building {b}: mesh roof surface {_f(roof, 3)} m2 vs published b3_opp_dak_plat + b3_opp_dak_schuin = "
                            f"{a['b3_opp_dak_plat']} + {a['b3_opp_dak_schuin']} = {_f(s, 2)} m2: they {'agree' if agree else 'do NOT agree'} "
                            f"(mesh is {_f(abs(roof - s), 3)} m2 {'larger' if roof > s else 'smaller'}, {_f(100 * abs(roof - s) / s, 2)}% of the published sum)",
                            v["pages"][0]))
        if g22 and g22["faces"]:
            faces = []
            for f in g22["faces"].values():
                fa = f["attrs"]
                faces.append(f"slope {fa.get('b3_hellingshoek', 'n/a'):.2f}°/azimuth {fa.get('b3_azimut', 'n/a'):.2f}°: {_f(f['area'])} m2"
                             if isinstance(fa.get("b3_hellingshoek"), (int, float)) and isinstance(fa.get("b3_azimut"), (int, float))
                             else f"{_f(f['area'])} m2 (no slope/azimuth recorded)")
            out.append((f"building {b} LoD 2.2 roof faces ({len(faces)}): " + "; ".join(faces), v["pages"][0]))
    # screen on recorded roof-face attributes given as ranges in the CONTEXT
    names = sorted({k for v in buildings.values() for g in v["geoms"].values() for f in g["faces"].values() for k in f["attrs"]})
    rng = _ranges(context + " " + question, names)
    if rng:
        tot, n, per = 0.0, 0, []
        for b, v in buildings.items():
            g = v["geoms"].get("2.2")
            if not g:
                continue
            sub = 0.0
            for f in g["faces"].values():
                ok = all(isinstance(f["attrs"].get(k), (int, float)) and lo <= f["attrs"][k] <= hi for k, (lo, hi) in rng.items())
                if ok:
                    sub += f["area"]
                    n += 1
            tot += sub
            per.append(f"{b.rsplit('.', 1)[-1]}: {_f(sub)} m2")
        cond = " and ".join(f"{k} {lo:g}–{hi:g} inclusive" for k, (lo, hi) in rng.items())
        line = (f"ROOF AREA PASSING THE SCREEN ({cond}) = {_f(tot, 2)} m2 (3D ring surface area of the {n} LoD 2.2 roof faces that pass, "
                f"over the {len(buildings)} distinct buildings counted once: {'; '.join(per)})")
        cov = re.search(r"coverage[^.%]{0,30}?(\d+(?:\.\d+)?)\s*%|(\d+(?:\.\d+)?)\s*%\s*(?:panel\s+)?coverage", text, re.I)
        rate = re.search(r"(\d+(?:\.\d+)?)\s*W[pP]\s*/\s*m", text)
        if cov and rate:
            c = float(cov[1] or cov[2]) / 100
            r = float(rate[1])
            line += (f"; panel area = {_f(tot, 3)} x {c:g} = {_f(tot * c, 3)} m2; nameplate capacity = {_f(tot * c, 3)} m2 x {r:g} Wp/m2 = "
                     f"{_f(tot * c * r, 1)} Wp = {_f(tot * c * r / 1000, 2)} kWp")
        out.insert(0, (line, pages[0]["label"] if pages else ""))
    keys = {k.lower() for v in buildings.values() for k in v["attrs"]}
    if re.search(r"generation|kwh|yield|irradiance|annual|per year|electricity", question, re.I):
        hit = sorted(k for k in keys if re.search(r"irrad|instral|yield|kwh|opbrengst|zon|solar|shad|schaduw", k))
        out.append(("attributes about irradiance, solar yield, shading or kWh in the building files: "
                    + (", ".join(hit) if hit else "none (the files hold geometry, roof heights, slopes and azimuths only)"),
                    pages[0]["label"] if pages else ""))
    return out
