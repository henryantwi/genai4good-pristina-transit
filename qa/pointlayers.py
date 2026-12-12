"""Exact facts from WFS point-feature layers delivered in several formats (GeoJSON FeatureCollection + GML + GeoPackage
+ XSD schema per layer).  The GeoJSON of each layer is the record source; GML/GPKG copies are the same records in another
format (counted once).  Field meanings/units come from the XSD annotations.  Facts are chosen by the question: layer counts,
per-layer and pooled shares of a label, null counts, distinct labels, record look-ups with derived measures, circles around
points (area, overlap, gap), radius counts, coordinate-box filters, group rankings, timestamps, CRS and lon/lat."""
import json
import math
import re
import sqlite3
from collections import Counter
from datetime import datetime
from functools import lru_cache

PARK = re.compile(r"anlagen|park|green", re.I)
STREET = re.compile(r"strassen|straßen|street|road", re.I)
FIELD_WORDS = [  # question phrase -> field-name pattern (native names in the question always win)
    (r"german genus", r"gattung_deutsch"), (r"latin genus|genus", r"^gattung$"), (r"botanical|species|art_bot", r"^art_bot$"),
    (r"planting year|planting date|planted", r"pflanzjahr"), (r"stored age|\bage\b", r"standalter"),
    (r"crown diameter|crowns?\b", r"kronedurch"), (r"circumference|trunk|stammumfg", r"stammumfg"),
    (r"height", r"baumhoehe"), (r"owner", r"eigentuemer"), (r"street", r"strname"), (r"district", r"bezirk")]


def _layer_name(path):
    m = re.search(r"__(.+?)\.(?:geojson|gml|gpkg|schema\.xsd)$", path.replace("\\", "/").split("/")[-1], re.I)
    return m.group(1) if m else re.sub(r"\..*$", "", path.replace("\\", "/").split("/")[-1])


@lru_cache(maxsize=8)
def _geojson(path):
    d = json.load(open(path, encoding="utf-8"))
    if d.get("type") != "FeatureCollection" or not d.get("features"):
        return None
    if not all((f.get("geometry") or {}).get("type") == "Point" for f in d["features"][:50]):
        return None
    return d


def find(paths):
    """{layer: {'geojson','gml','gpkg','xsd': path}} for point layers that have a GeoJSON FeatureCollection."""
    layers = {}
    for _, p in paths:
        low = p.lower()
        kind = next((k for k, ext in (("xsd", ".xsd"), ("geojson", ".geojson"), ("gml", ".gml"), ("gpkg", ".gpkg")) if low.endswith(ext)), None)
        if kind:
            layers.setdefault(_layer_name(p), {})[kind] = p
    out = {}
    for name, d in layers.items():
        if "geojson" in d and ("gml" in d or "gpkg" in d):
            try:
                if _geojson(d["geojson"]):
                    out[name] = d
            except Exception:
                continue
    return out


def _docs(xsd):
    try:
        s = open(xsd, encoding="utf-8", errors="replace").read()
    except Exception:
        return {}
    return {m.group(1): re.sub(r"\s+", " ", m.group(2)).strip()
            for m in re.finditer(r'name="(\w+)"[^>]*>\s*<xsd:annotation>\s*<xsd:documentation>([^<]*)', s)}


def _recs(layer):
    d = _geojson(layer["geojson"])
    return [dict(f["properties"], _x=f["geometry"]["coordinates"][0], _y=f["geometry"]["coordinates"][1], _id=f.get("id")) for f in d["features"]]


def _role(name):
    return "park" if PARK.search(name) else "street" if STREET.search(name) else name


def _g(v, n=2):
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return f"{v:,.{n}f}" if isinstance(v, float) else (f"{v:,}" if isinstance(v, int) else str(v))


def _c(v):
    return f"{v:.3f}".rstrip("0").rstrip(".")


def _blank(v):
    return v is None or (isinstance(v, str) and not v.strip())


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _fields_in(q, fields):
    out = [f for f in fields if re.search(r"(?<![\w])" + re.escape(f) + r"(?![\w])", q)]
    ql = q.lower()
    for words, pat in FIELD_WORDS:
        if re.search(words, ql):
            out += [f for f in fields if re.search(pat, f) and f not in out]
            ql = re.sub(words, " ", ql)
    return list(dict.fromkeys(out))


def _lens(r1, r2, d):
    """Intersection area of two circles with radii r1, r2 and centre distance d."""
    if d >= r1 + r2:
        return 0.0
    if d <= abs(r1 - r2):
        return math.pi * min(r1, r2) ** 2
    a = r1 * r1 * math.acos((d * d + r1 * r1 - r2 * r2) / (2 * d * r1))
    b = r2 * r2 * math.acos((d * d + r2 * r2 - r1 * r1) / (2 * d * r2))
    c = 0.5 * math.sqrt((-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2))
    return a + b - c


def _ts(s):
    s = s.replace("Z", "+00:00")
    return datetime.fromisoformat(s)


def facts(paths, question: str, context: str = ""):
    layers = find(paths)
    if not layers:
        return []
    q = question
    names = sorted(layers, key=lambda n: (_role(n) != "park", n))
    recs = {n: _recs(layers[n]) for n in names}
    docs = {}
    for n in names:
        docs.update(_docs(layers[n].get("xsd", "")))
    fields = list(dict.fromkeys(k for n in names for r in recs[n][:1] for k in r if not k.startswith("_")))
    for n in names:
        for r in recs[n]:
            for k in r:
                if not k.startswith("_") and k not in fields:
                    fields.append(k)
    allr = [(n, r) for n in names for r in recs[n]]
    total = len(allr)
    key = next((f for f, d in docs.items() if re.search(r"technisch|technical|primary key", d, re.I)), "gisid" if "gisid" in fields else None)
    lab = {n: f"{_role(n)} layer {n}" for n in names}
    byid = {str(r.get(key)): (n, r) for n, r in allr} if key else {}
    out = []

    def unit(f):
        return f" ({docs[f]})" if f in docs else ""

    # ---- inventory -------------------------------------------------------------------------------------------------
    fmts = {n: ", ".join(k for k in ("gml", "geojson", "gpkg") if k in layers[n]) for n in names}
    inv = (f"DISTINCT RECORDS: " + " + ".join(f"{len(recs[n]):,} ({lab[n]})" for n in names) + f" = {total:,} records"
           + (f"; {key} values: {len({str(r.get(key)) for _, r in allr}):,} distinct" if key else "")
           + "; the " + "/".join(sorted({k for n in names for k in ('GML', 'GeoJSON', 'GeoPackage') if k.lower().replace('geopackage', 'gpkg') in fmts[n]}))
           + " files are the same records in different formats (count each layer once, not once per format)")
    if re.search(r"how many (?:registered )?trees|distinct registered|count the same|three times|split between", q, re.I):
        out.append(inv)

    # ---- label shares (a label value named in the question, e.g. a genus) ----------------------------------------------
    named_vals = []
    for f in fields:
        vals = Counter(str(r.get(f)) for _, r in allr if not _blank(r.get(f)))
        if len(vals) > 200:
            continue
        for v in vals:
            if len(v) >= 4 and not re.fullmatch(r"[\d.\s]+", v) and re.search(r"(?<![\w])" + re.escape(v) + r"(?![\w])", q):
                named_vals.append((f, v))
    named_vals = [x for x in named_vals if x[0] in ("gattung",)] or named_vals
    street_f = next((f for f in fields if re.search(r"strname|street", f, re.I)), None)
    survey = re.search(r"at least (\w+) (?:returned )?street-tree records", q, re.I)
    for f, v in named_vals[:1]:
        if survey or "_" in v:
            break
        per = {n: (sum(1 for r in recs[n] if str(r.get(f)) == v), len(recs[n])) for n in names}
        pooled = sum(a for a, _ in per.values())
        pc = {n: 100 * a / b for n, (a, b) in per.items()}
        avg = sum(pc.values()) / len(pc)
        out.append((f"{f} = '{v}' SHARE BY LAYER: " + "; ".join(f"{lab[n]}: {a:,} of {b:,} = {pc[n]:.2f}%" for n, (a, b) in per.items())
                    + (f". POOLED over all {total:,} returned records: {pooled:,} / {total:,} = {100 * pooled / total:.2f}% "
                       f"(weights each layer by its record count). The simple average of the layer percentages "
                       f"({' and '.join(f'{pc[n]:.2f}%' for n in names)}) = {avg:.2f}% is NOT the overall share, because the layers "
                       f"have different sizes ({' vs '.join(f'{len(recs[n]):,}' for n in names)})" if len(names) > 1 else "")
                    + (f". NOT EQUALLY COMMON: the layer percentages differ by {abs(pc[names[0]] - pc[names[-1]]):.2f} percentage points"
                       if len(names) > 1 and re.search(r"equally", q, re.I) else "")))

    # ---- most common value of a field -------------------------------------------------------------------------------
    fq = _fields_in(q, fields)
    if re.search(r"most common|most frequent|which .* has the most|most .*records", q, re.I):
        for f in fq[:1]:
            pool = recs[next((n for n in names if _role(n) == "street"), names[0])] if f == street_f else [r for _, r in allr]
            c = Counter(str(r.get(f)) for r in pool if not _blank(r.get(f)))
            if c:
                top = c.most_common(4)
                scope = (f"{lab[next((n for n in names if _role(n) == 'street'), names[0])]}" if f == street_f
                         else f"all {total:,} records of both layers (" + " + ".join(f"{len(recs[n]):,} {_role(n)}" for n in names) + ")")
                out.append(f"MOST COMMON {f}{unit(f)} over {scope} ({len(pool):,} records): '{top[0][0]}' = {top[0][1]:,} records = "
                           f"{100 * top[0][1] / len(pool):.2f}% of {len(pool):,}; next: " + "; ".join(f"'{a}' {b:,}" for a, b in top[1:])
                           + ("; these are counts inside this supplied extract window only, NOT a whole-street Berlin inventory total"
                              if f == street_f else ""))

    # ---- owner / single-label fields ---------------------------------------------------------------------------------
    if re.search(r"owner", q, re.I):
        for f in [x for x in fields if re.search(r"eigentuemer|owner", x, re.I)][:1]:
            c = Counter(str(r.get(f)) if not _blank(r.get(f)) else "(null)" for _, r in allr)
            out.append(f"FIELD {f}{unit(f)} over all {total:,} records: " + "; ".join(f"'{a}' = {b:,}" for a, b in c.most_common(5))
                       + "; per layer: " + "; ".join(f"{lab[n]} " + ", ".join(f"'{a}' {b:,}" for a, b in Counter(
                           str(r.get(f)) for r in recs[n]).most_common(3)) for n in names) + " (a register field, not a legal ownership finding)")

    # ---- distinct labels -------------------------------------------------------------------------------------------
    if re.search(r"distinct|how many .*labels", q, re.I) and not re.search(r"distinct registered", q, re.I):
        seg = []
        for f in fq:
            vals = {str(r.get(f)) for _, r in allr if not _blank(r.get(f))}
            seg.append(f"{f}{unit(f)}: {len(vals):,} distinct non-null labels across both layers ("
                       + "; ".join(f"{lab[n]} {len({str(r.get(f)) for r in recs[n] if not _blank(r.get(f))}):,}" for n in names) + ")")
            if f == "art_bot":
                odd = sorted(v for v in vals if len(v.split()) != 2 or re.search(r"['\"]|\bx\b|×|spec\.|sp\.|\bvar\b|'", v))
                seg.append(f"art_bot labels that are not plain two-word species names ({len(odd)}): " + "; ".join(odd[:12])
                           + " - cultivars, hybrids and genus-only entries, so the label count is not a count of biological species")
        if seg:
            out.append("DISTINCT LABELS: " + "; ".join(seg))

    # ---- nulls --------------------------------------------------------------------------------------------------------
    if re.search(r"\bnull|missing|blank|no planting|no stored|unknown", q, re.I):
        seg = []
        for f in fq:
            nn = sum(1 for _, r in allr if r.get(f) is None)
            es = sum(1 for _, r in allr if isinstance(r.get(f), str) and not r.get(f).strip())
            seg.append(f"{f}{unit(f)}: NULL in {nn:,} of {total:,} records IN TOTAL (= " + " + ".join(
                f"{sum(1 for r in recs[n] if r.get(f) is None):,} {_role(n)}" for n in names) + ")"
                       + (f"; empty strings {es:,}" if es else ""))
        pj = next((f for f in fields if "pflanzjahr" in f), None)
        sa = next((f for f in fields if "standalter" in f), None)
        if pj and sa and re.search(r"planting", q, re.I) and re.search(r"\bage\b", q, re.I):
            both = sum(1 for _, r in allr if _blank(r.get(pj)) and not _blank(r.get(sa)))
            none2 = sum(1 for _, r in allr if _blank(r.get(pj)) and _blank(r.get(sa)))
            if re.search(r"still have|like that|but (?:a |an )?(?:stored )?age", q, re.I):
                seg.insert(0, f"ANSWER: {both:,} records have {pj} NULL but a stored {sa} value; their planting year stays unknown (null)")
            seg.append(f"records with {pj} NULL but {sa} present: {both:,} (a stored age does NOT make the native planting-year field known;"
                       f" it stays null); records with BOTH null: {none2:,} (so the two null counts overlap and must not be added)")
        if seg:
            if not re.search(r"\b\d{8}_[0-9a-f]{8}\b", q):  # a question about one record gets that record instead
                out.insert(0, "NULL COUNTS over the complete returned records: " + "; ".join(seg))

    # ---- planting-year range share ------------------------------------------------------------------------------------
    rng = re.search(r"from ((?:19|20)\d\d) (?:through|to) ((?:19|20)\d\d)", q, re.I)
    pj = next((f for f in fields if "pflanzjahr" in f), None)
    if rng and pj:
        a, b = int(rng.group(1)), int(rng.group(2))
        known = [int(_num(r.get(pj))) for _, r in allr if _num(r.get(pj)) is not None]
        k = sum(1 for y in known if a <= y <= b)
        out.insert(0, f"{pj} {a}-{b} INCLUSIVE: {k:,} of {len(known):,} records with a known planting year = {100 * k / len(known):.2f}% "
                      f"(numerator {k:,}, denominator {len(known):,}; {total - len(known):,} records have no planting year)")

    # ---- stored age vs reference year minus planting year ---------------------------------------------------------------
    ref = re.search(r"\b(20\d\d) minus planting year", q, re.I)
    sa = next((f for f in fields if "standalter" in f), None)
    if ref and pj and sa:
        y = int(ref.group(1))
        pairs = [(n, r) for n, r in allr if _num(r.get(pj)) is not None and _num(r.get(sa)) is not None]
        dis = [(n, r) for n, r in pairs if abs(_num(r.get(sa)) - (y - _num(r.get(pj)))) > 1e-9]
        out.insert(0, f"{sa} vs {y} - {pj}: both present in {len(pairs):,} records; DISAGREE in {len(dis):,}; agree in {len(pairs) - len(dis):,}"
                      + (" (e.g. " + "; ".join(f"{r.get(key)} age {_g(_num(r.get(sa)))} vs {y}-{r.get(pj)}" for n, r in dis[:3]) + ")" if dis else "")
                      + f". Agreement only shows {sa} was derived as {y} minus the planting year; it does not give the date each tree was measured")

    # ---- zero measurements -------------------------------------------------------------------------------------------
    if re.search(r"stored as zero|both .* zero|zero", q, re.I) and re.search(r"crown|height", q, re.I):
        z = [(n, r) for n, r in allr if _num(r.get("kronedurch")) == 0 and _num(r.get("baumhoehe")) == 0]
        out.insert(0, f"RECORDS WITH kronedurch = 0 AND baumhoehe = 0: {len(z)}: " + "; ".join(
            f"{key} {r.get(key)} ({lab[n]}, {r.get('art_bot')}, stammumfg {r.get('stammumfg')}, pflanzjahr {r.get('pflanzjahr')})" for n, r in z[:5])
                      + ". Zero values alone do NOT establish removal: the register has no removal flag, and the guide says not to reinterpret "
                        "zero measurements as a removal event")

    # ---- technical key / exact local number -------------------------------------------------------------------------------
    qv = re.findall(r"[\"“]([^\"”]{1,20})[\"”]", q)
    if re.search(r"standortnr|identify a record|technical key", q, re.I):
        f = next((x for x in fields if "standortnr" in x), None)
        seg = []
        for v in qv:
            seg.append(f"{f} exactly '{v}': " + "; ".join(f"{lab[n]} {sum(1 for r in recs[n] if str(r.get(f)) == v):,} records" for n in names))
        if f:
            c = Counter(str(r.get(f)) for _, r in allr if not _blank(r.get(f)))
            dup = sum(1 for v, k in c.items() if k > 1)
            seg.append(f"{f} values shared by more than one record: {dup:,} values")
        if key:
            seg.append(f"documented technical key: {key} ('{docs.get(key, '')}' in the XSD), {len({str(r.get(key)) for _, r in allr}):,} distinct "
                       f"values for {total:,} records; {f} is documented as '{docs.get(f, '')}' (a local tree number, NOT unique)")
        out.insert(0, "IDENTIFIERS: " + "; ".join(seg))

    # ---- GeoPackage fid join -------------------------------------------------------------------------------------------
    if re.search(r"\bfid\b", q, re.I):
        fids = {}
        for n in names:
            p = layers[n].get("gpkg")
            if not p:
                continue
            c = sqlite3.connect(p)
            t = [r[0] for r in c.execute("select table_name from gpkg_contents")][0]
            fids[n] = {r[0]: r[1] for r in c.execute(f'select fid, {key} from "{t}"')}
            c.close()
        if len(fids) >= 2:
            a, b = list(fids)[:2]
            common = set(fids[a]) & set(fids[b])
            same = sum(1 for k in common if fids[a][k] == fids[b][k])
            out.insert(0, f"GEOPACKAGE fid JOIN: fid runs 1-{max(fids[a]):,} in {a} and 1-{max(fids[b]):,} in {b}; {len(common):,} fid values occur "
                          f"in both files; of those pairs, {same:,} have the same {key} - so the fid matches do NOT identify the same trees "
                          f"(fid is a per-file row number, not a cross-file key; join on {key})")

    # ---- timestamps ----------------------------------------------------------------------------------------------------
    if re.search(r"timestamp", q, re.I):
        seg = []
        for n in names:
            ts = {}
            if "gml" in layers[n]:
                m = re.search(r'timeStamp="([^"]+)"', open(layers[n]["gml"], encoding="utf-8", errors="replace").read(3000))
                if m:
                    ts["GML"] = m.group(1)
            t = _geojson(layers[n]["geojson"]).get("timeStamp")
            if t:
                ts["GeoJSON"] = t
            if len(ts) == 2:
                d = (_ts(ts["GeoJSON"]) - _ts(ts["GML"])).total_seconds()
                seg.append(f"{lab[n]}: GML {ts['GML']} = {_ts(ts['GML']).astimezone(_ts(ts['GeoJSON']).tzinfo).isoformat()} in UTC; GeoJSON "
                           f"{ts['GeoJSON']}; actual separation = {abs(d):.3f} seconds (NOT an hour apart: +01:00 vs Z is the same instant "
                           f"written in two time zones)")
        if seg:
            out.insert(0, "TIMESTAMPS: " + "; ".join(seg))

    # ---- CRS / lon-lat ---------------------------------------------------------------------------------------------------
    ids = [i for i in re.findall(r"\b\d{8}_[0-9a-f]{8}\b", q) if i in byid]
    crs = (_geojson(layers[names[0]]["geojson"]).get("crs") or {}).get("properties", {}).get("name", "")
    epsg = re.search(r"(\d{4,5})$", crs)
    if re.search(r"crs|longitude|latitude|lon\b|lat\b", q, re.I) and epsg:
        txt = f"NATIVE GeoJSON CRS: {crs} (EPSG:{epsg.group(1)}, projected metres: easting, northing)"
        try:
            from pyproj import Transformer
            tr = Transformer.from_crs(f"EPSG:{epsg.group(1)}", "EPSG:4326", always_xy=True)
            for i in ids:
                n, r = byid[i]
                lon, lat = tr.transform(r["_x"], r["_y"])
                txt += f"; {key} {i}: native easting {r['_x']:.3f}, northing {r['_y']:.3f} -> WGS84 longitude {lon:.6f}, latitude {lat:.6f}"
        except Exception as e:  # noqa: BLE001
            txt += f" (conversion unavailable: {type(e).__name__})"
        out.insert(0, txt)

    # ---- record look-ups with derived measures -----------------------------------------------------------------------------
    circ = re.search(r"circle|crown|disc|overlap|cover", q, re.I)
    for i in ids:
        n, r = byid[i]
        props = "; ".join(f"{k} = {r.get(k)!r}{unit(k)}" for k in fields if k in r)
        extra = []
        d = _num(r.get("kronedurch"))
        if d is not None and circ:
            extra.append(f"crown circle radius = {d / 2:g} m; disc area = pi x {d / 2:g}^2 = {math.pi * (d / 2) ** 2:.2f} m²")
        u = _num(r.get("stammumfg"))
        if u is not None and re.search(r"trunk|circumference|stammumfg|diameter", q, re.I):
            extra.append(f"stammumfg = {u:g} cm is the trunk CIRCUMFERENCE, NOT a diameter ({docs.get('stammumfg', 'Stamm Umfang in cm')}); "
                         f"in metres the circumference is {u / 100:.2f} m; a perfect circle with that circumference has diameter "
                         f"{u:g} / pi = {u / math.pi:.2f} cm")
        nulls = [k for k in fields if k in r and r.get(k) is None]
        out.append(f"RECORD {key} {i} ({lab[n]}, easting {r['_x']:.3f}, northing {r['_y']:.3f}): "
                   + (f"NULL fields in this record: {', '.join(nulls)} (the other fields are filled, e.g. "
                      + ", ".join(f"{k} = '{r.get(k)}'" for k in ("gattung", "art_bot", "art_dtsch") if r.get(k) is not None)
                      + "). " if nulls else "")
                   + ("; ".join(extra) + ". " if extra else "") + props)
    if len(ids) >= 2 and circ:
        (na, a), (nb, b) = byid[ids[0]], byid[ids[1]]
        dist = math.hypot(a["_x"] - b["_x"], a["_y"] - b["_y"])
        ra, rb = (_num(a.get("kronedurch")) or 0) / 2, (_num(b.get("kronedurch")) or 0) / 2
        inter = _lens(ra, rb, dist)
        A, B = math.pi * ra * ra, math.pi * rb * rb
        gap = dist - ra - rb
        out.insert(0, f"TWO CROWN CIRCLES {ids[0]} (diameter {2 * ra:g} m, radius {ra:g}) and {ids[1]} (diameter {2 * rb:g} m, radius {rb:g}): "
                      f"centre distance = {dist:.2f} m; "
                      + (f"they OVERLAP; area covered by BOTH (intersection) = {inter:.2f} m²; area covered by AT LEAST ONE (union) = "
                         f"{A:.2f} + {B:.2f} - {inter:.2f} = {A + B - inter:.2f} m²" if inter > 0 else
                         f"they do NOT overlap; gap between nearest edges = {dist:.2f} - {ra:g} - {rb:g} = {gap:.2f} m; intersection 0 m²; union "
                         f"{A + B:.2f} m²"))

    # ---- radius count ----------------------------------------------------------------------------------------------------
    rad = re.search(r"within (\d+(?:\.\d+)?) ?(?:m\b|metres|meters)", q, re.I)
    if rad and ids:
        R = float(rad.group(1))
        n0, c0 = byid[ids[0]]
        inside = [(n, r) for n, r in allr if math.hypot(r["_x"] - c0["_x"], r["_y"] - c0["_y"]) <= R + 1e-9]
        out.insert(0, f"POINTS WITHIN {R:g} m OF {ids[0]} (inclusive, centre included, both layers): {len(inside):,} ("
                      + "; ".join(f"{lab[n]} {sum(1 for m, _ in inside if m == n):,}" for n in names) + "); distances: "
                      + "; ".join(f"{r.get(key)} {math.hypot(r['_x'] - c0['_x'], r['_y'] - c0['_y']):.2f} m" for n, r in sorted(
                          inside, key=lambda x: math.hypot(x[1]['_x'] - c0['_x'], x[1]['_y'] - c0['_y']))[:12]))

    # ---- coordinate box ----------------------------------------------------------------------------------------------
    box = re.search(r"(\d+(?:\.\d+)?)\s*(?:≤|<=)\s*easting\s*(?:≤|<=)\s*(\d+(?:\.\d+)?)\D+?(\d+(?:\.\d+)?)\s*(?:≤|<=)\s*northing\s*(?:≤|<=)\s*(\d+(?:\.\d+)?)", q)
    if box:
        x0, x1, y0, y1 = map(float, box.groups())
        def edge(r):
            e = []
            if r["_x"] < x0: e.append(f"west edge easting {_c(x0)} by {x0 - r['_x']:.3f} m")
            if r["_x"] > x1: e.append(f"east edge easting {_c(x1)} by {r['_x'] - x1:.3f} m")
            if r["_y"] < y0: e.append(f"south edge northing {_c(y0)} by {y0 - r['_y']:.3f} m")
            if r["_y"] > y1: e.append(f"north edge northing {_c(y1)} by {r['_y'] - y1:.3f} m")
            return e
        outside = [(n, r, edge(r)) for n, r in allr if edge(r)]
        keep = {n: sum(1 for r in recs[n] if not edge(r)) for n in names}
        out.insert(0, "ANSWER: remain " + ", ".join(f"{keep[n]:,} {_role(n)} records" for n in names) + f"; removed {len(outside):,}"
                      + ("".join(f"; outside: {key} {r.get(key)} ({_role(n)} record), crosses the {', '.join(e)}" for n, r, e in outside[:3]))
                      + f". INCLUSIVE BOX {_c(x0)} <= easting <= {_c(x1)}, {_c(y0)} <= northing <= {_c(y1)}: REMAIN " + "; ".join(
            f"{lab[n]} {keep[n]:,} of {len(recs[n]):,}" for n in names) + f"; total remain {sum(keep.values()):,}; REMOVED {len(outside):,}"
                      + (": " + "; ".join(f"{r.get(key)} ({lab[n]}, easting {r['_x']:.3f}, northing {r['_y']:.3f}) outside the {', '.join(e)}"
                                          for n, r, e in outside[:6]) if outside else ""))

    # ---- nearest park-street pair -------------------------------------------------------------------------------------------
    if re.search(r"smallest .*distance|closest", q, re.I) and len(names) >= 2 and not rad:
        pos = lambda rs: [r for r in rs if (_num(r.get("kronedurch")) or 0) > 0] if re.search(r"positive crown", q, re.I) else rs
        A, B = pos(recs[names[0]]), pos(recs[names[1]])
        best = min(((math.hypot(a["_x"] - b["_x"], a["_y"] - b["_y"]), a, b) for a in A for b in B), key=lambda t: t[0])
        out.insert(0, f"SMALLEST CENTRE-TO-CENTRE DISTANCE between {lab[names[0]]} ({len(A):,} records"
                      + (" with kronedurch > 0" if re.search(r"positive crown", q, re.I) else "") + f") and {lab[names[1]]} ({len(B):,}): "
                      f"{best[1].get(key)} and {best[2].get(key)} = {best[0]:.2f} m")

    # ---- street survey: groups with >= k records ranked by a label share ---------------------------------------------------
    if survey and street_f and named_vals:
        words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "twenty": 20}
        k = words.get(survey.group(1).lower()) or int(survey.group(1))
        f, v = named_vals[0]
        cap = re.search(r"no higher than (\d+(?:\.\d+)?)\s*%|at most (\d+(?:\.\d+)?)\s*%", q, re.I)
        cmax = float(cap.group(1) or cap.group(2)) if cap else 100.0
        sl = next(n for n in names if _role(n) == "street")
        g = Counter(str(r.get(street_f)) for r in recs[sl] if not _blank(r.get(street_f)))
        rows = []
        for s, cnt in g.items():
            if cnt >= k:
                t = sum(1 for r in recs[sl] if str(r.get(street_f)) == s and str(r.get(f)) == v)
                rows.append((s, t, cnt, 100 * t / cnt))
        elig = [x for x in rows if x[3] <= cmax + 1e-9]
        if elig:
            top = max(x[3] for x in elig)
            win = [x for x in elig if abs(x[3] - top) < 1e-9]
            out.insert(0, f"ANSWER: " + "; ".join(f"{s} {t}/{c} = {p:.2f}%" for s, t, c, p in win)
                          + f" ({'tie' if len(win) > 1 else 'no tie'}). SURVEY ({lab[sl]}, streets with >= {k} records AND {v} share <= {cmax:g}%): "
                          f"{len(rows)} streets have >= {k} records; {len(elig)} are ELIGIBLE: " + "; ".join(
                              f"{s} {t}/{c} = {p:.2f}%" for s, t, c, p in sorted(elig, key=lambda x: -x[3]))
                          + f". EXCLUDED because the {v} share is above {cmax:g}%: " + (", ".join(
                              s for s, t, c, p in sorted(rows, key=lambda x: -x[3]) if p > cmax + 1e-9) or "none"))

    if not out and re.search(r"coverage|complete count|every tree|represent|geometr", q, re.I):
        out.append(inv + "; geometries are single POINTS (tree locations), not crown or canopy polygons")
    elif out and re.search(r"geometr|represent", q, re.I):
        out.append("the supplied geometries are single POINTS (one tree location each), not crown, canopy or shade polygons")
    return out
