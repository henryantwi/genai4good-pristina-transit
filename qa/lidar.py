"""LAS/LAZ public header and VLR reader (pure Python; the header is never compressed).
Gives record counts, counts by return, extents, scales, creation date, point format and the embedded CRS records."""
import datetime as dt
import re
import struct


def read_header(path):
    with open(path, "rb") as f:
        b = f.read(65536)
    if b[:4] != b"LASF":
        return None
    h = {"version": f"{b[24]}.{b[25]}"}
    h["system"] = b[26:58].split(b"\x00")[0].decode("latin-1").strip()
    h["software"] = b[58:90].split(b"\x00")[0].decode("latin-1").strip()
    h["doy"], h["year"], h["header_size"], h["offset"], h["n_vlr"] = struct.unpack("<HHHIL", b[90:104])
    h["global_encoding"] = struct.unpack("<H", b[6:8])[0]
    pf = b[104]
    h["compressed"] = bool(pf & 0x80) or bool(pf & 0x40)
    h["format"] = pf & 0x3F
    h["record_length"] = struct.unpack("<H", b[105:107])[0]
    legacy = struct.unpack("<I", b[107:111])[0]
    legacy_ret = struct.unpack("<5I", b[111:131])
    sx, sy, sz, ox, oy, oz, maxx, minx, maxy, miny, maxz, minz = struct.unpack("<12d", b[131:227])
    h.update(scale=(sx, sy, sz), offset_xyz=(ox, oy, oz), x=(minx, maxx), y=(miny, maxy), z=(minz, maxz))
    if b[24] == 1 and b[25] >= 4 and len(b) >= 375:
        h["n"] = struct.unpack("<Q", b[247:255])[0]
        h["by_return"] = list(struct.unpack("<15Q", b[255:375]))
    else:
        h["n"], h["by_return"] = legacy, list(legacy_ret)
    vlrs, p = [], h["header_size"]
    for _ in range(h["n_vlr"]):
        if p + 54 > len(b):
            break
        _, uid, rid, ln, desc = struct.unpack("<H16sHH32s", b[p:p + 54])
        data = b[p + 54:p + 54 + ln]
        vlrs.append({"user": uid.split(b"\x00")[0].decode("latin-1"), "record": rid, "length": ln,
                     "description": desc.split(b"\x00")[0].decode("latin-1").strip(), "data": data})
        p += 54 + ln
    h["vlrs"] = vlrs
    return h


def _units(text):
    t = text.lower()
    if "us survey foot" in t or "ftus" in t or "foot_us" in t or "us_survey" in t:
        return "US survey feet", 1200 / 3937
    if "foot" in t or "feet" in t:
        return "feet", 0.3048
    if "metre" in t or "meter" in t:
        return "metres", 1.0
    return "", None


_POINTS = {}


def points(path):
    """Decoded point arrays (laspy + lazrs), cached per process."""
    if path not in _POINTS:
        import laspy
        import numpy as np
        las = laspy.read(path)
        d = {k: np.asarray(getattr(las, k)) for k in ("x", "y", "z", "classification", "return_number", "number_of_returns")}
        for k in ("withheld", "synthetic", "key_point", "overlap"):
            try:
                d[k] = np.asarray(getattr(las, k)).astype(bool)
            except Exception:
                pass
        _POINTS.clear()
        _POINTS[path] = d
    return _POINTS[path]


def asked_codes(question):
    out = []
    for m in re.finditer(r"\b(?:class(?:es|ification)?|codes?|labell?ed)\s*-?\s*((?:\d{1,3})(?:\s*(?:,|and|or|&|/)\s*\d{1,3})*)", question, re.I):
        out += [int(x) for x in re.findall(r"\d{1,3}", m.group(1))]
    return list(dict.fromkeys(out))


ASPRS = {0: "created, never classified", 1: "unassigned (unclassified)", 2: "ground", 3: "low vegetation", 4: "medium vegetation",
         5: "high vegetation", 6: "building", 7: "low point (noise)", 9: "water", 10: "rail", 11: "road surface", 13: "wire - guard",
         14: "wire - conductor", 15: "transmission tower", 16: "wire - structure connector", 17: "bridge deck", 18: "high noise"}
# the question asks what a Z / elevation MEANS: a height above ground, a building / tree / object height
MEANING_Q = re.compile(r"above (?:the )?(?:ground|terrain)|height above|heights? of (?:the |a |an )?(?:tallest |highest )?(?:building|tree|"
                       r"structure|object|roof|canopy)|(?:building|tree|object|canopy|structure) heights?|measures? of (?:object )?height|"
                       r"\b(?:both|all) (?:\w+ ){0,3}heights?\b", re.I)
# a yes/no clause anywhere in the question ('..., and may I describe it as ...?', 'Are those both ...?'): only then an ANSWER: NO line
YESNO_Q = re.compile(r"(?:^|[.?!,;:]\s*|\b(?:and|but|so)\s+)(?:can|may|could|should|is|are|does|do|would|will)\s+"
                     r"(?:i|we|it|this|that|these|those|they|both|the|one|z|its?)\b", re.I)


def _pct(a, b, nd=2):
    """exact share 100 * a / b of two counts, HALF_UP to nd decimals (binary floats round some ties down)."""
    from decimal import Decimal, ROUND_HALF_UP
    return str((Decimal(100 * int(a)) / Decimal(max(int(b), 1))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def _cls(k):
    return f"classification code {k}" + (f" (ASPRS standard meaning: {ASPRS[k]})" if k in ASPRS else "")


def point_facts(label, path, question, polys=(), to_m=None, unit="", datum=""):
    import numpy as np
    d = points(path)
    # None: the files say Z is already height-normalised; the ANSWER line only for a yes/no question about that meaning
    meaning_q = bool(MEANING_Q.search(question)) and bool(YESNO_Q.search(question)) and datum is not None
    not_both = " - not both" if re.search(r"\bboth\b", question, re.I) else ""
    vdat = f"the vertical datum {datum}" if datum else "the file's vertical datum"
    zmean = (f"point Z is an ELEVATION above {vdat}, not a height above ground and not an object (building/tree) height; "
             f"a height above ground needs a ground surface subtracted (surface minus terrain, e.g. DSM - DTM)")
    answers = []
    n = len(d["z"])
    c = d["classification"]
    codes, counts = np.unique(c, return_counts=True)
    asked = asked_codes(question)
    zf = (lambda v: f"{v:.2f} {unit}".strip() + (f" ({v * to_m:.2f} m)" if to_m and to_m != 1 else "")) if True else None
    out = []
    lead = []
    for k in asked:
        sel = c == k
        cnt = int(sel.sum())
        line = f"{label}: classification code {k} = {cnt:,} point records = {_pct(cnt, n, 4)}% of all {n:,} records"
        if cnt:
            z = d["z"][sel]
            line += f"; elevations of THESE code-{k} records only: Z min {zf(z.min())}, max {zf(z.max())}"
        lead.append(line)
    if len(asked) >= 2:
        sel = np.isin(c, asked)
        lead.append(f"{label}: classification codes {' or '.join(map(str, asked))} together = {int(sel.sum()):,} records "
                    f"({_pct(sel.sum(), n, 4)}%)")
    out.append(f"{label} POINT RECORDS DECODED: {n:,} records; counts by classification code: "
               + ", ".join(f"{int(k)}: {int(v):,} ({_pct(v, n)}%)" for k, v in zip(codes, counts)))
    flags = {k: int(d[k].sum()) for k in ("withheld", "synthetic", "key_point", "overlap") if k in d}
    rn, nr = d["return_number"], d["number_of_returns"]
    first, last = rn == 1, rn == nr
    out.append(f"{label} FLAGS AND RETURNS: " + ", ".join(f"{k} flag set on {v:,} records" for k, v in flags.items())
               + f"; first returns (return number 1) {int(first.sum()):,} = {_pct(first.sum(), n)}%; last returns "
               f"(return number = number of returns) {int(last.sum()):,}; first OR last (each record once) {int((first | last).sum()):,}; "
               f"both first and last (single returns) {int((first & last).sum()):,}; first + last added naively {int(first.sum() + last.sum()):,}")
    if "withheld" in d and asked and re.search(r"withheld", question, re.I):
        w = d["withheld"]
        cl = np.isin(c, asked)
        rem = w | cl
        lead.insert(0, f"{label} SCREENING (drop withheld OR classification {' or '.join(map(str, asked))}): removed {int(rem.sum()):,} records "
                       f"(each record counted once), remaining {n - int(rem.sum()):,}. Adding the withheld count ({int(w.sum()):,}) and the "
                       f"class {' or '.join(map(str, asked))} count ({int(cl.sum()):,}) gives {int(w.sum()) + int(cl.sum()):,}, which is WRONG: the two "
                       f"groups OVERLAP (they are not mutually exclusive) - {int((w & cl).sum()):,} records are both withheld and in those classes "
                       f"and the sum counts them twice; {int(w.sum()) + int(cl.sum()):,} - {int((w & cl).sum()):,} = {int(rem.sum()):,}")
    zmin, zmax = int(np.argmin(d["z"])), int(np.argmax(d["z"]))
    fl = lambda i: [k for k in ("withheld", "synthetic", "key_point", "overlap") if k in d and bool(d[k][i])]
    nz = lambda i: int((d["z"] == d["z"][i]).sum())
    rec = lambda i: ((f"ONE point record in " if nz(i) == 1 else f"held by {nz(i):,} point records; one of them is in ") + f"{_cls(int(c[i]))}, "
                     + (f"{' and '.join(fl(i))} flag set{' (withheld = flagged for exclusion, an outlier/noise candidate)' if 'withheld' in fl(i) else ''}"
                        if fl(i) else "no withheld/synthetic/key-point/overlap flag set"))
    if not asked or re.search(r"\b(?:whole|entire|all|complete|any)\b|extreme|highest|lowest", question, re.I):
        out.append(f"{label} Z EXTREMES OF THE WHOLE FILE (all classes): minimum Z {zf(d['z'][zmin])} is {rec(zmin)}; maximum Z "
                   f"{zf(d['z'][zmax])} is {rec(zmax)}" + (f"; {zmean}" if datum is not None else ""))
        if meaning_q:
            hi = re.search(r"highest|maximum|\bmax\b|tallest|largest|top", question, re.I)
            i = zmax if hi or not re.search(r"lowest|minimum|\bmin\b", question, re.I) else zmin
            answers.append(f"ANSWER: NO - the {'maximum' if i == zmax else 'minimum'} Z {zf(d['z'][i])} of {label} is the elevation of "
                           f"{rec(i)}, measured above {vdat}; it is not a height above ground and cannot be described as the height of "
                           f"the tallest building or any object above ground")
    q = question.lower()
    named = [p for p in polys if any(w and w in q for w in [re.sub(r"\s*study$", "", p[0].lower())])]
    if named:
        import shapely
        per_poly = {}
        for name, pid, geom, epsg in named:
            minx, miny, maxx, maxy = geom.bounds
            box = (d["x"] >= minx) & (d["x"] <= maxx) & (d["y"] >= miny) & (d["y"] <= maxy)
            idx = np.nonzero(box)[0]
            shapely.prepare(geom)
            inside = idx[shapely.intersects_xy(geom, d["x"][idx], d["y"][idx])]
            ci = c[inside]
            per_poly[name] = {k: int((ci == k).sum()) for k in (asked or [2])}
            line = f"{name}: {len(inside):,} point records inside (boundary included, holes excluded)"
            for k in asked or [2]:
                sel = ci == k
                line += f"; code {k}: {int(sel.sum()):,} = {_pct(sel.sum(), len(inside))}% of them"
                if sel.any():
                    p95 = np.percentile(d['z'][inside][sel], 95)
                    line += f", code {k} Z p95 (95th percentile of point Z = elevation in the vertical datum, not height above ground) {p95:.4f}"
                    if meaning_q:
                        answers.append(f"ANSWER: NO{not_both}: the {name} "
                                       f"code {k} point Z p95 {p95:.4f} is a statistic of point Z, and "
                                       f"{zmean}. Only a surface-minus-terrain raster height difference is a height above ground")
            lead.append(line)
        if len(per_poly) >= 2:
            for k in asked or [2]:
                ranked = sorted(per_poly.items(), key=lambda kv: -kv[1][k])
                lead.insert(0, f"COMPARISON of code {k} point record COUNTS: " + "; ".join(f"{n} {v[k]:,}" for n, v in ranked)
                            + f" -> {ranked[0][0]} selects MORE code-{k} records ({ranked[0][1][k]:,}) than {ranked[1][0]} ({ranked[1][1][k]:,}); "
                            f"these are record counts, not areas")
    return answers[:2] + lead + out


def facts(label, path, extra_text="", question="", polys=()):
    """[(text, label)] for one LAS/LAZ file."""
    h = read_header(path)
    if not h:
        return []
    out = []
    try:
        date = (dt.date(h["year"], 1, 1) + dt.timedelta(days=h["doy"] - 1)).isoformat() if h["year"] else "not set"
    except ValueError:
        date = f"day {h['doy']} of {h['year']}"
    crs = [v for v in h["vlrs"] if v["user"] == "LASF_Projection"]
    wkt = next((v["data"].split(b"\x00")[0].decode("latin-1", "replace") for v in crs if v["record"] == 2112), "")
    unit, to_m = _units(wkt) if wkt else _units(extra_text)
    rets = ", ".join(f"return {i + 1}: {n:,}" for i, n in enumerate(h["by_return"]) if n)
    out.append((f"{label} HEADER: point records = {h['n']:,} (LAS {h['version']}, point format {h['format']}"
                f"{', LASzip-compressed' if h['compressed'] else ''}, {h['record_length']} bytes per record); records by return number: {rets or 'not given'}",
                label))
    (x0, x1), (y0, y1), (z0, z1) = h["x"], h["y"], h["z"]
    rect = (x1 - x0) * (y1 - y0)
    line = (f"{label} HEADER EXTREMA: x {x0:.2f} to {x1:.2f}, y {y0:.2f} to {y1:.2f}, z (elevation) min {z0:.2f}, max {z1:.2f}"
            f"{' ' + unit if unit else ' (native units)'}; scale factors {h['scale']}; rectangle between x/y extrema = {rect:,.2f} square native units")
    if to_m:
        rm = rect * to_m * to_m
        line += (f" = {rm:,.2f} m2 ({rm / 1e6:.6f} km2); mean density = {h['n']:,} / {rm:,.2f} m2 = {h['n'] / rm:.4f} records per m2"
                 f"; z in metres: min {z0 * to_m:.2f}, max {z1 * to_m:.2f}")
    else:
        line += f"; mean density = {h['n'] / rect:.4f} records per square native unit" if rect else ""
    out.append((line, label))
    out.append((f"{label} HEADER DATES/SOFTWARE: file creation date in the header = {date} (day {h['doy']} of {h['year']}; this is when the file was "
                f"written, not necessarily the flight date); generating software '{h['software']}', system '{h['system']}'", label))
    if crs:
        names = "; ".join(f"record {v['record']} {v['description'] or ''} ({v['length']} bytes)" for v in crs)
        m = re.findall(r'(?:PROJCS|PROJCRS|VERT_CS|VERTCRS|GEOGCS|COMPD_CS|COMPOUNDCRS)\["([^"]+)"', wkt)
        out.append((f"{label} EMBEDDED CRS: yes, {len(crs)} LASF_Projection record(s): {names}" + (f"; WKT names: {m[:4]}" if m else "")
                    + (f"; units {unit}" if unit else "")
                    + ("; 1 US survey foot = 1200/3937 m = 0.3048006 m (not the international foot of exactly 0.3048 m)" if unit == "US survey feet" else ""), label))
    else:
        out.append((f"{label} EMBEDDED CRS: none - the header has {h['n_vlr']} VLR(s) "
                    f"({', '.join(v['user'] + ' ' + str(v['record']) for v in h['vlrs']) or 'none'}) and no LASF_Projection record", label))
    vert = re.findall(r'(?:VERT_CS|VERTCRS)\["([^"]+)"', wkt)
    datum = None if re.search(r"normali[sz]ed (?:point|height|z|cloud)|height[- ]normali[sz]ed", extra_text, re.I) else (vert[0] if vert else "")
    try:
        pts = point_facts(label, path, question, polys, to_m, unit, datum)
        out = [(t, label) for t in pts[:len(pts)]] + out
    except Exception as e:
        out.append((f"{label}: individual point records could not be decoded ({type(e).__name__})", label))
    return out
