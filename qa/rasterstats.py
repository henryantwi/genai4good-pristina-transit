"""Exact raster facts for a question: categorical land-cover maps (class counts and geodesic areas inside a boundary,
changes between two editions) and pairs of elevation grids (surface minus terrain inside study polygons).
Cells are selected by their centres on or inside the polygon (holes excluded), nodata excluded."""
import hashlib
import json
import os
import re
from itertools import combinations

import numpy as np

from geotiff import GeoTiff

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cache", "rasters")


# ----------------------------------------------------------------------------------------
# polygons
def load_polygons(path):
    """[(name, feature id, shapely geometry, epsg)] from a GeoJSON file (legacy 'crs' member honoured)."""
    from shapely.geometry import shape
    gj = json.load(open(path, encoding="utf-8"))
    epsg = 4326
    crs = ((gj.get("crs") or {}).get("properties") or {}).get("name", "")
    m = re.search(r"(\d{4,6})\s*$", crs)
    if m:
        epsg = int(m.group(1))
    out = []
    for i, f in enumerate(gj.get("features") or []):
        g = f.get("geometry")
        if not g or g.get("type") not in ("Polygon", "MultiPolygon"):
            continue
        p = f.get("properties") or {}
        name = next((str(p[k]) for k in ("name", "Name", "NAME", "shapeName", "label", "title") if p.get(k)), f"feature {i}")
        out.append((name, f.get("id", p.get("id", i)), shape(g), epsg))
    return out


def to_crs(geom, src, dst):
    if src == dst:
        return geom
    from pyproj import Transformer
    from shapely.ops import transform
    t = Transformer.from_crs(src, dst, always_xy=True)
    return transform(lambda x, y, z=None: t.transform(x, y), geom)


def geodesic_area(geom):
    from pyproj import Geod
    return abs(Geod(ellps="WGS84").geometry_area_perimeter(geom)[0])


# ----------------------------------------------------------------------------------------
# cell selection
def select(g: GeoTiff, poly, tag: str):
    """(row0, col0, boolean mask) of cells whose centres are on or inside poly (in the raster CRS). Cached."""
    import shapely
    key = hashlib.sha1(f"{os.path.basename(g.path)}|{tag}|{poly.wkb_hex[:4000]}|{len(poly.wkb)}".encode()).hexdigest()[:16]
    cpath = os.path.join(CACHE, f"mask_{key}.npz")
    if os.path.exists(cpath):
        z = np.load(cpath)
        return int(z["r0"]), int(z["c0"]), np.unpackbits(z["bits"], count=int(z["n"])).reshape(z["shape"]).astype(bool)
    minx, miny, maxx, maxy = poly.bounds
    (ox, oy), (rx, ry) = g.origin, g.res
    c0 = max(0, int(np.floor((minx - ox) / rx)))
    c1 = min(g.width, int(np.ceil((maxx - ox) / rx)) + 1)
    r0 = max(0, int(np.floor((oy - maxy) / ry)))
    r1 = min(g.height, int(np.ceil((oy - miny) / ry)) + 1)
    if c1 <= c0 or r1 <= r0:
        return 0, 0, np.zeros((0, 0), bool)
    shapely.prepare(poly)
    xs = ox + (np.arange(c0, c1) + 0.5) * rx
    mask = np.zeros((r1 - r0, c1 - c0), bool)
    step = max(1, 3_000_000 // len(xs))
    for a in range(r0, r1, step):
        b = min(r1, a + step)
        ys = oy - (np.arange(a, b) + 0.5) * ry
        X, Y = np.meshgrid(xs, ys)
        mask[a - r0:b - r0] = shapely.intersects_xy(poly, X, Y)
    try:
        os.makedirs(CACHE, exist_ok=True)
        np.savez(cpath, r0=r0, c0=c0, shape=mask.shape, n=mask.size, bits=np.packbits(mask.ravel()))
    except OSError:
        pass
    return r0, c0, mask


def row_cell_areas(g: GeoTiff, r0, nrows):
    """Geodesic area (m2) of one cell in each row (geographic grids), or the constant planar cell area."""
    if not g.geographic:
        return np.full(nrows, abs(g.res[0] * g.res[1]))
    from pyproj import Geod
    geod = Geod(ellps="WGS84")
    out = np.empty(nrows)
    x0, dx = g.origin[0], g.res[0]
    for i in range(nrows):
        top = g.origin[1] - (r0 + i) * g.res[1]
        bot = top - g.res[1]
        out[i] = abs(geod.polygon_area_perimeter([x0, x0 + dx, x0 + dx, x0], [top, top, bot, bot])[0])
    return out


# ----------------------------------------------------------------------------------------
# class legends from the supplied notes ("codes 10 Tree cover, 20 Shrubland, ...")
def legend(texts):
    best = {}
    for t in texts:
        for sent in re.split(r"(?<=[a-z])\.\s", re.sub(r"\s+", " ", t)):
            if len(re.findall(r"\b\d{1,3} [A-Z]", sent)) < 3:
                continue
            d = {}
            for piece in re.split(r"[,;]\s*", sent.rstrip(". ")):
                m = re.search(r"\b(\d{1,3}) ([A-Z][A-Za-z/ -]{1,40})$", re.sub(r"^and\s+", "", piece.strip()))
                if m:
                    d[int(m.group(1))] = m.group(2).strip()
            if len(d) > len(best):
                best = d
    return best


def _year(name, g):
    m = re.search(r"(19|20)\d{2}", os.path.basename(name))
    return m.group(0) if m else ""


def _meta(g: GeoTiff):
    md = g.tags.get(42112) if isinstance(g.tags.get(42112), str) else ""
    items = dict(re.findall(r'<Item name="([^"]+)"[^>]*>([^<]*)</Item>', md or ""))
    dt = g.tags.get(306)
    if isinstance(dt, str):
        items["TIFF DateTime (file creation)"] = dt.strip("\x00 ")
    return items


# ----------------------------------------------------------------------------------------
def _named(name, q):
    words = [w for w in re.findall(r"[a-z0-9-]+", name.lower()) if w not in ("city", "of", "the", "study", "area", "municipality")]
    return bool(words) and " ".join(words) in q.lower()


def _f(x, d=2):
    return f"{x:,.{d}f}"


def _hu(x, d=2):
    """HALF_UP to d decimals (the value as written, not its binary float: 2.345 -> 2.35)."""
    from decimal import Decimal, ROUND_HALF_UP
    v = Decimal(repr(float(x)))
    if v and len(v.as_tuple().digits) >= 16:  # binary noise of a sum/product (2.3449999999999998): 15 significant digits first
        v = v.quantize(Decimal(1).scaleb(v.adjusted() - 14))
    return f"{v.quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP):,}"


def _pc(a, b, d=2):
    """exact share 100 * a / b of two counts, HALF_UP to d decimals."""
    from decimal import Decimal, ROUND_HALF_UP
    return f"{(Decimal(100 * int(a)) / Decimal(max(int(b), 1))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)}"


def _tiles(poly, win, step=3):
    """3-degree source tiles (named by their south-west corner) that hold the part of the boundary outside the window."""
    import math
    out = poly.difference(win)
    if out.is_empty:
        return ""
    minx, miny, maxx, maxy = out.bounds
    names = []
    from shapely.geometry import box
    for la in range(math.floor(miny / step) * step, math.ceil(maxy / step) * step, step):
        for lo in range(math.floor(minx / step) * step, math.ceil(maxx / step) * step, step):
            if out.intersects(box(lo, la, lo + step, la + step)) and out.intersection(box(lo, la, lo + step, la + step)).area > 0:
                names.append(f"{'S' if la < 0 else 'N'}{abs(la):02d}{'E' if lo >= 0 else 'W'}{abs(lo):03d}")
    wl, wb = math.floor(win.bounds[0] / step) * step, math.floor(win.bounds[1] / step) * step
    own = f"{'S' if wb < 0 else 'N'}{abs(wb):02d}{'E' if wl >= 0 else 'W'}{abs(wl):03d}"
    return (f"; MISSING PART: the boundary area outside the window lies in the {step}x{step}-degree source tile(s) {names} "
            f"(tile names give the south-west corner; the supplied window belongs to tile {own}), so the additional tile needed is "
            f"{' and '.join(n for n in names if n != own) or names}")


CHANGE_Q = re.compile(r"larger|smaller|increase|decrease|change|differ|gain|loss|\blost\b|grow|shr[iu]nk|compare|between|from .* to|"
                      r"relabel|transition|convert|became|become|\bremain(?:s|ed)?\b|stay|switch|shift|persist|unchanged|\bnet\b|"
                      r"editions|\b(?:19|20)\d{2}\b.*\b(?:19|20)\d{2}\b", re.I)
# a year that names the map edition to use: '2021 classification', 'the 2020 land-cover map', 'classification for 2021'
EDITION_YEAR = re.compile(r"\b((?:19|20)\d{2})\s+(?:[\w-]+\s+){0,2}?(?:classification|map|edition|raster|product|version|land[- ]?cover|"
                          r"layer|grid|tif)\b|\b(?:classification|map|edition|raster|product|land[- ]?cover|layer)\s+(?:of|for|from|dated)\s+"
                          r"((?:19|20)\d{2})\b", re.I)


# [v25] question wording that asks for more than the class figures
LABEL_Q = re.compile(r"(?<!map-)(?<!map )\blabel\b|\bcall (?:it|this|them|that)\b|\bcaption|defensib|\bwording\b|\bcanopy\b|"
                     r"\bsurvey\b|\broofs?\b|\broads?\b|\blength\b|\bmeasures?\b", re.I)
LABEL_ASK = re.compile(r"(?<!map-)(?<!map )\blabel\b|\bcall (?:it|this|them|that)\b|\bcaption|defensib|\bwording\b", re.I)
ALIGN_Q = re.compile(r"resampl|cell[- ]by[- ]cell|pixel[- ]by[- ]pixel|\bbe aligned\b|\balign(?:ment)?\b|co-?regist|same grid", re.I)
RECT_Q = re.compile(r"rectangle|every cell|all (?:the )?cells|(?:whole|entire|full) (?:window|crop|file|raster|tile|image|extent)|"
                    r"count every|already cropped", re.I)
MOVE_Q = re.compile(r"\bmov(?:e|ed|es|ing)\b|transition|convert|\bbec[oa]me\b|turn(?:ed|s)? into|switch|replaced|"
                    r"\bfrom\b.+\bto\b|->|→", re.I)
CLAIM_Q = re.compile(r"\bfair\b|\bactual(?:ly)?\b|\breal(?:ly)?\b|genuine|\btruly\b|\bclaim|convinc|\bproves?\b|\bproof\b|"
                     r"map[- ]label|label level|algorithm|\bmethod|on the ground|\bmeasured\b|honest", re.I)
DATE_Q = re.compile(r"\bcreat|\bproduc(?:ed|tion)\b|\bdate\b|\bdated\b|timestamp", re.I)
PCT_Q = re.compile(r"percent", re.I)


def _ctx_dec(context, default=(3, 2)):
    """(area decimals, share decimals) the Context asks for ('Round areas to 0.1 km² and shares to 0.01 percentage points')."""
    dec = lambda s: len(s.split(".")[1]) if "." in s else 0
    a = re.search(r"\bareas?\s+to\s+(?:the\s+nearest\s+)?(\d+(?:\.\d+)?)\s*(?:km|square k)", context, re.I)
    s = re.search(r"\b(?:shares?|percentages?|percents?)\s+to\s+(?:the\s+nearest\s+)?(\d+(?:\.\d+)?)\s*(?:percentage|%|pp|per)",
                  context, re.I)
    return (dec(a.group(1)) if a else default[0]), (dec(s.group(1)) if s else default[1])


def _sentences(texts):
    for t in texts:
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", re.sub(r"\s+", " ", t)):
            yield s.strip()


def _class_def(name, texts):
    """The notes' sentence defining a class ('Tree cover includes areas dominated by trees ...')."""
    for s in _sentences(texts):
        if re.match(re.escape(name) + r"\b", s) and re.search(r"\b(?:includes?|describes?|has|means|covers|consists?)\b", s):
            return s
    return ""


def _product(year, texts):
    """Product/edition name the notes give for a map year ('ESA WorldCover 10 m 2021 v200'), longest form."""
    best = ""
    for s in _sentences(texts):
        for m in re.finditer(r"((?:[A-Z][\w-]*\s){1,3}(?:\d+\s?m\s)?" + re.escape(year) + r"\s(v\d{3}))\b", s):
            if len(m.group(1)) > len(best):
                best = m.group(1)
    return best


def _edition(label, g, texts):
    """'2021 v200, algorithm V2.0.0' from the file year, the notes and the native tags."""
    y = _year(label, g)
    meta = _meta(g)
    ver = meta.get("algorithm_version") or meta.get("product_version") or ""
    tag = ""
    for s in _sentences(texts):
        m = re.search(re.escape(y) + r"\s*\(?(v\d{3})\)?", s) if y else None
        if m:
            tag = m.group(1)
            break
    return " ".join(x for x in (y, tag) if x) + (f", algorithm {ver}" if ver else ""), ver


def _rect_area(g: GeoTiff):
    return float(row_cell_areas(g, 0, g.height).sum() * g.width)


def categorical_facts(rasters, polys, question, notes_texts, context=""):
    """rasters: [(label, GeoTiff)] uint8 class maps; polys: [(name, id, geom, epsg)]."""
    leg = legend(notes_texts)
    q = question.lower()
    pat = lambda c: r"\b" + re.escape(leg[c].lower().split("/")[0].split(" ")[0])
    asked = [c for c, n in leg.items() if re.search(pat(c), q)]
    # [v25] the classes the question asks about: those of the first question sentence naming a class; a class named only
    # elsewhere is a reference ('Built-up? Keep water in the total so it matches the tree-cover calculation')
    sents = [s for s in re.split(r"(?<=[.?!])\s+", q) if s]
    hits = lambda s: [c for c in asked if re.search(pat(c), s)]
    primary = next((hits(s) for s in sents if s.rstrip().endswith("?") and hits(s)), None) or next((hits(s) for s in sents if hits(s)), [])
    if primary and len(primary) < len(asked):
        asked = primary + [c for c in asked if c not in primary]
    nm = lambda c: f"{leg.get(c, 'class')} ({c})"
    ad, sd = _ctx_dec(context)
    top = []  # [v25] facts that answer the question directly: placed first, in this order
    change_q = bool(CHANGE_Q.search(question))
    # [v22] 'differ' also matches 'different': when the Context binds exactly one edition year and the question names no
    # second year or edition/comparison word, it is a single-edition question, not a change question
    ctx_years = {y for m in EDITION_YEAR.finditer(context) for y in m.groups() if y}
    if change_q and len(ctx_years) == 1 and not re.search(r"\b(?:19|20)\d{2}\b.*\b(?:19|20)\d{2}\b|edition|v100|v200|older|newer|previous|earlier|\byears\b|(?<!same )\byear\b", question, re.I):
        change_q = False
    # [v25] two years that are not both map editions ('a 2023 build date ... 2023 district boundaries') compare nothing
    if change_q and not CHANGE_Q.search(re.sub(r"\b(?:19|20)\d{2}\b", " ", question)):
        if len(set(re.findall(r"\b(?:19|20)\d{2}\b", question)) & {_year(lab, g) for lab, g in rasters}) < 2:
            change_q = False
    # the boundary: named in the question, else named in the context, else every supplied polygon
    named_polys = [p for p in polys if _named(p[0], q)] or [p for p in polys if _named(p[0], context)]
    # the edition: a year the question/context ties to the classification picks that raster (unless the question compares editions)
    if not change_q:
        yrs = {y for m in EDITION_YEAR.finditer(question + " " + context) for y in m.groups() if y}
        # else the one year the question itself names ('tree cover in 2021'), when it is the year of an edition
        yrs = yrs or set(re.findall(r"\b(?:19|20)\d{2}\b", question))
        pick = [(lab, g) for lab, g in rasters if _year(lab, g) in yrs]
        if pick:
            rasters = pick
    facts = []
    sel = {}  # (label, poly name) -> (r0, c0, mask, values, rowarea)
    label_facts = []  # (pname, year, text) class definition / label facts
    water_codes = [c for c, n in leg.items() if re.search(r"\bwater\b", n, re.I)] or [80]
    for label, g in rasters:
        meta = _meta(g)
        keep = {k: v for k, v in meta.items() if re.search(r"time|date|version|period|year|reference", k, re.I)}
        from shapely.geometry import box
        win = box(g.origin[0], g.origin[1] - g.height * g.res[1], g.origin[0] + g.width * g.res[0], g.origin[1])
        q_polys = named_polys or polys
        q_polys = [p for p in q_polys if to_crs(p[2], p[3], g.epsg or 4326).intersects(win)]
        if not q_polys:
            continue
        facts.append((f"{label}: {g.width} x {g.height} cells of {g.res[0]:.10g} degrees, EPSG {g.epsg}, nodata {g.nodata:g}; "
                      f"window lon {g.origin[0]:.6f} to {g.origin[0] + g.width * g.res[0]:.6f}, lat {g.origin[1] - g.height * g.res[1]:.6f} to {g.origin[1]:.6f}; "
                      f"tags: {json.dumps(keep, ensure_ascii=False)[:400]}", label))
        arr = g.read()
        for pname, pid, geom, epsg in q_polys:
            p4326 = to_crs(geom, epsg, g.epsg or 4326)
            va, inside = geodesic_area(p4326), geodesic_area(p4326.intersection(win))
            minx, miny, maxx, maxy = p4326.bounds
            sides = [s for s, cond in (("south", miny < win.bounds[1]), ("north", maxy > win.bounds[3]),
                                         ("west", minx < win.bounds[0]), ("east", maxx > win.bounds[2])) if cond]
            facts.append((f"BOUNDARY {pname} vector area (WGS84 geodesic) = {_f(va / 1e6)} km2; the part inside the {label} window = "
                          f"{_f(inside / 1e6)} km2 = {inside / va * 100:.2f}% of the boundary"
                          + (f"; the boundary extends beyond the window to the {', '.join(sides)} (boundary lat {miny:.4f} to {maxy:.4f}, "
                             f"lon {minx:.4f} to {maxx:.4f})" if sides else "; the boundary lies wholly inside the window")
                          + (_tiles(p4326, win) if sides and re.search(r"\btiles?\b", q) else ""), label))
            r0, c0, mask = select(g, p4326, "centre")
            sub = arr[r0:r0 + mask.shape[0], c0:c0 + mask.shape[1]]
            rowarea = row_cell_areas(g, r0, mask.shape[0])
            valid = mask & (sub != (g.nodata if g.nodata is not None else -1))
            n_valid, a_valid = int(valid.sum()), float(valid.sum(axis=1) @ rowarea)
            classes = [int(c) for c in np.unique(sub[valid])]
            per = {c: (int(((sub == c) & valid).sum()), float(((sub == c) & valid).sum(axis=1) @ rowarea)) for c in classes}
            water = per.get(80, (0, 0.0))
            sel[(label, pname)] = (r0, c0, mask, sub, rowarea, valid)
            facts.append((f"{label} within {pname} (cell centres inside the boundary, nodata excluded): {n_valid:,} valid cells, "
                          f"valid area {_f(a_valid / 1e6, 3)} km2 (geodesic); the whole rectangle has {g.width * g.height:,} cells, "
                          + (f"{int(mask.sum()) - n_valid:,} selected cells are nodata (excluded)" if int(mask.sum()) > n_valid else "every selected cell holds data"), label))
            if RECT_Q.search(question):  # [v25] the crop rectangle is not the municipal total
                nod = g.nodata if g.nodata is not None else -1
                n_all, n_nod = g.width * g.height, int((arr == nod).sum())
                ra = _rect_area(g)
                wat_in = sum(per.get(c, (0, 0.0))[0] for c in water_codes)
                wat_out = int(np.isin(arr, water_codes).sum()) - wat_in
                top.append((f"ANSWER: RECTANGLE vs BOUNDARY in {label}: the whole rectangle has {n_all:,} cells = {_hu(ra / 1e6, ad)} km2 "
                            f"geodesic ({'none of them nodata' if not n_nod else format(n_nod, ',') + ' of them nodata'}) and reaches beyond "
                            f"the {pname} boundary ({n_all - int(mask.sum()):,} cells have their centres outside it"
                            + (f", {wat_out:,} of those mapped as water" if wat_out > 0 else "") + "); "
                            f"the {pname} total uses only the {n_valid:,} valid cells with centres inside the boundary = {_hu(a_valid / 1e6, ad)} km2 "
                            f"({_pc(n_valid, n_all)}% of the rectangle's cells); counting every rectangle cell would overstate it by "
                            f"{n_all - n_valid:,} cells = {_hu((ra - a_valid) / 1e6, ad)} km2", label))
            nominal = re.search(r"\b100\s*(?:m²|m2|square met)", question, re.I)
            for c in asked:
                n, a = per.get(c, (0, 0.0))
                if nominal and n:
                    qn = [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*\.?\d*", question)]
                    nom = n * 100 / 1e6
                    close = min((abs(nom - x) / max(x, 1e-9) for x in qn if x > 0), default=1)
                    facts.append(((f"AREA CHECK: the correct {nm(c)} area in {label} within {pname} is {a / 1e6:,.2f} km2 (geodesic), "
                                   f"NOT {nom:,.2f} km2. Reason: {n:,} cells x 100 m2 = {nom:,.2f} km2 assumes 100 m2 cells, but each "
                                   f"{g.res[0]:.10g}-degree cell covers only about {a / n:.1f} m2 on the ground at this latitude; the shortcut "
                                   f"overstates the area by {nom - a / 1e6:,.2f} km2 = {(nom * 1e6 - a) / a * 100:.1f}%"),
                                  label, close))
                facts.append((f"{nm(c)} in {label} within {pname} {'= NOT PRESENT: 0 cells' if n == 0 else ': YES, PRESENT = ' + format(n, ',') + ' cells (not zero)'} = {_f(a / 1e6, 3)} km2 geodesic (= {_hu(a / 1e6)} km2 to two decimals; {a:,.0f} m2)"
                              f" = {a / a_valid * 100:.2f}% of " + (f"the {_f(a_valid / 1e6, 3)} km2 " if PCT_Q.search(question) and not change_q else "") + "valid area incl. water"
                              + (f" ({a / (a_valid - water[1]) * 100:.2f}% excl. water class 80)" if c != 80 and water[1] else "")
                              + f"; a nominal 100 m2 per cell would give {n * 100 / 1e6:,.3f} km2", label))
                # [v25] share with and without mapped water in the denominator, when the question asks for both
                wa = sum(per.get(w, (0, 0.0))[1] for w in water_codes)
                if (c not in water_codes and re.search(r"\bwater\b", q)
                        and re.search(r"exclud|without|\bboth\b|two versions|versus|\bvs\b|differen|compar", q)):
                    p1, p2 = a / a_valid * 100, a / (a_valid - wa) * 100 if a_valid > wa else 0.0
                    top.append((f"ANSWER: {nm(c)} share in {label} within {pname}: INCLUDING mapped water in the total = {_hu(a / 1e6, ad)} km2 / "
                                f"{_hu(a_valid / 1e6, ad)} km2 = {_hu(p1, sd)}%; EXCLUDING water ({', '.join(nm(w) for w in water_codes)} = "
                                f"{_hu(wa / 1e6, ad)} km2) = {_hu(a / 1e6, ad)} km2 / {_hu((a_valid - wa) / 1e6, ad)} km2 = {_hu(p2, sd)}%; "
                                f"difference {_hu(p2 - p1, sd)} percentage points, so the two versions "
                                + ("ARE different (only the denominator changes)" if _hu(p1, sd) != _hu(p2, sd) else "are the same at this precision"),
                                label))
                if LABEL_Q.search(question):  # [v25] what the class figure is (and is not), with the notes' definition
                    yr = _year(label, g)
                    prod = _product(yr, notes_texts) or label
                    defn = _class_def(leg.get(c, ""), notes_texts)
                    cname = leg.get(c, "class")
                    label_facts.append((pname, yr, label, f"{cname} ({c}) in {label} within {pname} = {_hu(a / 1e6, ad)} km2 = {a / a_valid * 100:.2f}% "
                                        f"of valid area incl. water ({n:,} cells): a MAPPED LAND-COVER CLASS AREA, i.e. the area of "
                                        f"{g.res[0]:.10g}-degree map cells classified as '{cname}' (code {c}) in {prod}, not a field survey, "
                                        f"a direct measurement of the features or a count of objects"
                                        + (f"; class definition in the notes: '{defn}'" if defn else "")
                                        + (f"; a defensible label: 'Mapped {cname} (land-cover class), {prod}, within the {pname} boundary'"
                                           if LABEL_ASK.search(question) else "")))
            facts.append((f"ALL CLASSES in {label} within {pname} (cells; km2 geodesic; % of valid area incl. water): "
                          + "; ".join(f"{nm(c)} {per[c][0]:,}; {_f(per[c][1] / 1e6, 3)}; {per[c][1] / a_valid * 100:.2f}%" for c in classes)
                          + (f"; classes with no cells: {', '.join(nm(c) for c in leg if c not in per)}" if leg else ""), label))
            if re.search(r"\bgreen|vegetat", q):
                veg = [c for c in per if re.search(r"tree|shrub|grass|wetland|mangrove|moss", leg.get(c, ""), re.I)]
                crop = [c for c in per if re.search(r"crop", leg.get(c, ""), re.I)]
                av = sum(per[c][1] for c in veg)
                ac = sum(per[c][1] for c in crop)
                if re.search(r"\bgreen\b", q) and not any(re.search(r"\bgreen", n, re.I) for n in leg.values()):
                    # [v25] 'green' is a user's term, not a map class: say so and which definition gives which figure
                    absent = [c for c in leg if c not in per and re.search(r"tree|shrub|grass|wetland|mangrove|moss", leg[c], re.I)]
                    facts.append((f"GREEN is not a class of the map legend, so it must be defined: vegetated classes only ("
                                  f"{', '.join(nm(c) for c in veg)}" + (f"; {', '.join(nm(c) for c in absent)} have no cells here" if absent else "")
                                  + f") in {label} within {pname} = {_hu(av / 1e6, ad)} km2 = {_hu(av / a_valid * 100, sd)}% of valid area, WITHOUT "
                                  f"farmland; adding Cropland ({', '.join(nm(c) for c in crop) or 'none'}, {_hu(ac / 1e6, ad)} km2) gives "
                                  f"{_hu((av + ac) / 1e6, ad)} km2 = {_hu((av + ac) / a_valid * 100, sd)}% INCLUDING farms", label))
                else:
                    facts.append((f"GREEN (vegetated classes {', '.join(nm(c) for c in veg)}) in {label} within {pname} = {_f(av / 1e6, 3)} km2 = "
                                  f"{av / a_valid * 100:.2f}% of valid area, WITHOUT farmland; Cropland/farms ({', '.join(nm(c) for c in crop) or 'none'}) "
                                  f"= {_f(ac / 1e6, 3)} km2 = {ac / a_valid * 100:.2f}%; green INCLUDING cropland = {_f((av + ac) / 1e6, 3)} km2 = "
                                  f"{(av + ac) / a_valid * 100:.2f}%", label))
            grp = primary or asked  # [v25] only the classes the question asks about, not ones named for reference
            if len(grp) >= 2:
                n = sum(per.get(c, (0, 0))[0] for c in grp)
                a = sum(per.get(c, (0, 0.0))[1] for c in grp)
                facts.append((f"CLASSES NAMED IN THE QUESTION together ({', '.join(nm(c) for c in grp)}) in {label} within {pname} = "
                              f"{n:,} cells = {_f(a / 1e6, 3)} km2 = {a / a_valid * 100:.2f}% of valid area", label))
    # two editions on the same grid and boundary: label changes
    labs = [lab for lab, _ in rasters]
    for (la, ga), (lb, gb) in (combinations(rasters, 2) if change_q else ()):
        if _year(la, ga) > _year(lb, gb):
            (la, ga), (lb, gb) = (lb, gb), (la, ga)
        # [v25] editions made with different algorithms: a label difference is a map-edition difference
        (ed_a, va), (ed_b, vb) = _edition(la, ga, notes_texts), _edition(lb, gb, notes_texts)
        caveat = (f"the two editions were made with different classification algorithms ({la}: {ed_a}; {lb}: {ed_b}), so a label "
                  f"difference between them can reflect the landscape or the method: it is a difference between map editions (map labels), "
                  f"not a measured change on the ground" if va and vb and va != vb else
                  "it is a difference between the map labels of two editions, not a measured change on the ground")
        same = (ga.width, ga.height, ga.origin, ga.res, ga.epsg) == (gb.width, gb.height, gb.origin, gb.res, gb.epsg)
        shared = any((la, p[0]) in sel and (lb, p[0]) in sel for p in polys)  # maps of the same boundary
        if ALIGN_Q.search(question) and shared:
            if same:
                (ox, oy), (rx, ry) = ga.origin, ga.res
                where = ""
                if ga.geographic:
                    import math
                    m = re.search(r"tiles? spans?\s+(\w+)\s+degrees?", " ".join(notes_texts), re.I)
                    words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "ten": 10}
                    step = (int(m.group(1)) if m.group(1).isdigit() else words.get(m.group(1).lower(), 3)) if m else 3
                    tl, tt = math.floor(ox / step + 1e-9) * step, math.ceil(oy / step - 1e-9) * step
                    sw = tt - step
                    tname = f"{'S' if sw < 0 else 'N'}{abs(sw):02d}{'E' if tl >= 0 else 'W'}{abs(tl):03d}"
                    where = (f"; both windows start at column {round((ox - tl) / rx):,}, row {round((tt - oy) / ry):,} of the "
                             f"{step}x{step}-degree source tile {tname}")
                top.append((f"ANSWER: GRID ALIGNMENT {la} vs {lb}: identical grids, so NO resampling is needed and cells compare one-to-one: "
                            f"both {ga.width} x {ga.height} cells of {rx:.10g} " + ("degrees" if ga.geographic else "units")
                            + (f" (1/{round(1 / rx):,} degree)" if ga.geographic and abs(round(1 / rx) * rx - 1) < 1e-6 else "")
                            + f", EPSG {ga.epsg}, same origin ({ox:.6f}, {oy:.6f}){where}; the algorithm change does not prevent alignment, "
                            f"but {caveat}", la))
            else:
                top.append((f"ANSWER: GRID ALIGNMENT {la} vs {lb}: the grids are NOT identical ({ga.width} x {ga.height} cells of {ga.res[0]:.10g} "
                            f"at origin {ga.origin[0]:.6f}, {ga.origin[1]:.6f} vs {gb.width} x {gb.height} cells of {gb.res[0]:.10g} at origin "
                            f"{gb.origin[0]:.6f}, {gb.origin[1]:.6f}), so one map must be resampled before a cell-by-cell comparison", la))
        if not same:
            continue
        cav_s = f"; EDITIONS: {caveat}" if CLAIM_Q.search(question) else ""
        for pname, *_ in polys:
            if (la, pname) not in sel or (lb, pname) not in sel:
                continue
            r0, c0, mask, sa, rowarea, va_ = sel[(la, pname)]
            _, _, _, sb, _, vb_ = sel[(lb, pname)]
            joint = va_ & vb_
            nj = int(joint.sum())
            diff = joint & (sa != sb)
            facts.insert(0, (f"CHANGE {la} -> {lb} within {pname} (same grid, no resampling needed): jointly valid cells {nj:,}; "
                             f"cells with a different label {int(diff.sum()):,} = {_pc(diff.sum(), nj)}% of jointly valid cells "
                             f"(area {_f(float(diff.sum(axis=1) @ rowarea) / 1e6, 3)} km2)" + (cav_s if not asked else ""), la))
            if MOVE_Q.search(question) and len(primary) >= 2:  # [v25] the transition the question names, in its direction
                c1, d1 = sorted(primary, key=lambda c: re.search(pat(c), q).start())[:2]
                t = joint & (sa == c1) & (sb == d1)
                at = float(t.sum(axis=1) @ rowarea)
                top.append((f"ANSWER: {int(t.sum()):,} cells move from {nm(c1)} to {nm(d1)} within {pname} = {_hu(at / 1e6, ad)} km2 geodesic "
                            f"({_f(at / 1e6, 4)} km2): cells labelled {leg.get(c1)} in {la} and {leg.get(d1)} in {lb}; this is a transition of "
                            f"map labels: {caveat}", la))
            for c in asked:
                gain, loss = joint & (sa != c) & (sb == c), joint & (sa == c) & (sb != c)
                na_, nb_ = int((va_ & (sa == c)).sum()), int((vb_ & (sb == c)).sum())
                facts.insert(1, (f"{nm(c)} {la} -> {lb} within {pname}: cells newly labelled {int(gain.sum()):,} "
                                 f"({_f(float(gain.sum(axis=1) @ rowarea) / 1e6, 3)} km2), cells no longer labelled {int(loss.sum()):,} "
                                 f"({_f(float(loss.sum(axis=1) @ rowarea) / 1e6, 3)} km2), gains minus losses {int(gain.sum() - loss.sum()):,}; "
                                 f"labelled cells {na_:,} -> {nb_:,} (net {nb_ - na_:,}; counts over each map's own valid cells)", la))
                aa = float((va_ & (sa == c)).sum(axis=1) @ rowarea)
                ab = float((vb_ & (sb == c)).sum(axis=1) @ rowarea)
                if aa:
                    facts.insert(0, (f"{nm(c)} AREA {la} -> {lb} within {pname}: {_f(aa / 1e6, 3)} km2 -> {_f(ab / 1e6, 3)} km2 (geodesic); "
                                     f"{lb} minus {la} = {ab / 1e6 - aa / 1e6:+,.3f} km2 = {(ab - aa) / aa * 100:+.2f}% of the older {la} figure "
                                     f"({lb} is {ab / aa:.4f} times {la}); cells {na_:,} -> {nb_:,} ({(nb_ - na_) / na_ * 100 if na_ else 0:+.2f}%)" + cav_s, la))
                for d in asked:
                    if d != c:
                        t = joint & (sa == c) & (sb == d)
                        facts.insert(1, (f"{nm(c)} -> {nm(d)} from {la} to {lb} within {pname} = {int(t.sum()):,} cells = "
                                         f"{_f(float(t.sum(axis=1) @ rowarea) / 1e6, 4)} km2 geodesic", la))
    # the figures the question asks about first
    # one edition within one boundary: the combined figure for the classes the question names is the direct answer
    if len(sel) == 1 and not change_q:
        facts = [("ANSWER: " + x[0],) + tuple(x[1:]) if x[0].startswith("CLASSES NAMED IN THE QUESTION together") else x for x in facts]
        # [v25] one class asked, other classes named only for reference: that class's figure is the direct answer
        if len(primary) == 1 and len(asked) > 1:
            facts = [("ANSWER: " + x[0],) + tuple(x[1:]) if x[0].startswith(nm(primary[0]) + " in ") else x for x in facts]
    lead = tuple(leg.get(c, "?") + " (" for c in asked) + ("CHANGE", "CLASSES NAMED", "GREEN")
    facts.sort(key=lambda x: (-1, 0) if x[0].startswith("ANSWER") else (0, x[2]) if len(x) > 2 else (1, 0)
               if x[0].startswith(lead) or " -> " in x[0][:60] else (2, 0))
    if any(len(x) > 2 and x[2] < 0.02 for x in facts):
        facts = [x for x in facts if len(x) < 3 or x[2] < 0.02]
        if not re.search(r"larger|smaller|increase|decrease|change|differ|gain|loss|grow|shr[iu]nk|compare|between|from .* to", q):
            facts = [x for x in facts if not (" -> " in x[0][:120] and len(x) < 3)]
    facts = [x[:2] for x in facts]
    # [v25] class label/definition facts: the newest edition per boundary
    newest = {}
    for pname, yr, lab, t in label_facts:
        newest[pname] = max(newest.get(pname, ""), yr)
    lab_top = [(t, lab) for pname, yr, lab, t in label_facts if yr == newest[pname]]
    lab_top = [(("ANSWER: " if i == 0 and not top else "") + t, lab) for i, (t, lab) in enumerate(lab_top)]
    # [v25] dates: the reference period the map represents vs the file's creation time
    date_top = []
    if DATE_Q.search(question):
        qy = set(re.findall(r"\b(?:19|20)\d{2}\b", question))
        sent = next((s for s in _sentences(notes_texts) if re.search(r"creation", s, re.I) and re.search(r"year|date|period", s, re.I)), "")
        for lab, g in rasters:
            m = _meta(g)
            ts, te = m.get("time_start", ""), m.get("time_end", "")
            ct = m.get("creation_time") or m.get("TIFF DateTime (file creation)", "")
            if not (ts and ct):
                continue
            ed, _v = _edition(lab, g, notes_texts)
            prod = _product(_year(lab, g), notes_texts)
            date_top.append((ct[:4] in qy, f"DATES {lab}: the map's reference period (tags time_start/time_end) is {ts[:10]} to {te[:10]}, so the "
                             f"map represents the year {ts[:4]} ({prod or ed}" + (f", algorithm {_v}" if prod and _v else "") + ")"
                             + f"; creation_time {ct[:10]} is when the file was produced, not the year the map represents"
                             + (f"; notes: '{sent}'" if sent else ""), lab))
        date_top = [(t, lab) for _k, t, lab in sorted(date_top, key=lambda z: not z[0])]
    facts = top + lab_top + date_top + facts
    _ = labs
    return facts


def notes_facts(question, named_texts):
    """[v25] [(text, file name)]: the supplied notes' own words for a product/term the question names (an identifier such as
    'InputQuality') and, when the question asks about confidence/probability, the notes' sentences on probabilities."""
    # CamelCase product/field names ('InputQuality'), not place names such as 'eThekwini'
    idents = {w for w in re.findall(r"\b[A-Z][a-z]+[A-Z]\w*\b|\b[A-Za-z]+_\w+\b", question) if len(w) >= 5}
    prob = bool(re.search(r"confiden|probabilit|certaint", question, re.I))
    out = []
    for name, t in named_texts:
        got = []
        if idents:
            for para in re.split(r"\n\s*\n", t):
                lines = [ln for ln in para.strip().splitlines() if not re.match(r"^\s*(?:\d+\.|#+)\s*\S.{0,60}$", ln) or len(ln) > 70]
                flat = re.sub(r"\s+", " ", " ".join(lines)).strip()
                if flat and any(re.search(r"\b" + re.escape(w) + r"\b", flat) for w in idents):
                    got.append(flat[:700])
        if prob:
            got += [x for x in _sentences([t]) if re.search(r"probabilit", x, re.I) and not any(x in g_ for g_ in got)]
        if got:
            out.append((f"SOURCE NOTES {name}: " + " ".join(f"'{x}'" for x in dict.fromkeys(got)), name))
    return out


# ----------------------------------------------------------------------------------------
def admissible_range(texts):
    for t in texts:
        m = re.search(r"retain\s+(-?\d+(?:\.\d+)?)\s*<=?\s*DSM\s*[-−]\s*DTM\s*<=?\s*(-?\d+(?:\.\d+)?)", t, re.I)
        if m:
            return float(m.group(1)), float(m.group(2))
    return None


def thresholds(question, context):
    vals = re.findall(r"(?:>=|≥|at least|at or above|above|over|reach(?:es)?(?: at least)?)\s*(\d+(?:\.\d+)?)\s*(?:m\b|metres|meters|(?:US )?(?:survey )?f(?:ee|oo)?t\b)", question + " " + context, re.I)
    return sorted({float(v) for v in vals})


def elevation_facts(surface, terrain, polys, question, context, texts):
    """surface, terrain: (label, GeoTiff) on the identical grid; polys in any CRS."""
    (ls, gs), (lt, gt) = surface, terrain
    s, t = gs.read().astype(np.float64), gt.read().astype(np.float64)
    nod = lambda a, g: (a == g.nodata) if g.nodata is not None and not np.isnan(g.nodata) else np.isnan(a)
    valid = ~nod(s, gs) & ~nod(t, gt) & np.isfinite(s) & np.isfinite(t)
    diff = s - t
    cell = abs(gs.res[0] * gs.res[1])
    th = thresholds(question, context)
    adm = admissible_range(texts)
    q = question.lower()
    named = [p for p in polys if _named(p[0], q)]
    facts = [(f"GRID: {ls} minus {lt} (raw difference DSM-DTM, float64), identical {gs.width} x {gs.height} grid of {gs.res[0]:g} x {gs.res[1]:g} "
              f"units (EPSG {gs.epsg}), one pixel = {cell:g} m2; pixels valid in both = {int(valid.sum()):,}", ls)]
    stats = {}
    for name, pid, geom, epsg in polys:
        g2 = to_crs(geom, epsg, gs.epsg or epsg)
        r0, c0, mask = select(gs, g2, "centre")
        d = diff[r0:r0 + mask.shape[0], c0:c0 + mask.shape[1]]
        v = valid[r0:r0 + mask.shape[0], c0:c0 + mask.shape[1]] & mask
        x = d[v]
        holes = sum(__import__("shapely").geometry.Polygon(r).area for p in getattr(g2, "geoms", [g2]) for r in p.interiors)
        filled = __import__("shapely").geometry.MultiPolygon([__import__("shapely").geometry.Polygon(p.exterior) for p in getattr(g2, "geoms", [g2])])
        st = {"area": g2.area, "holes": holes, "n": int(x.size), "support": x.size * cell, "x": x, "geom": g2, "filled": filled, "r0": r0, "c0": c0,
              "mask": v}
        stats[name] = st
    focus = named or [p for p in polys]
    compare_q = bool(re.search(r"\bwhich\b|highest|lowest|largest|smallest|rank|pair|budget|either|union|compare|between|six|all (?:the )?stud", question, re.I))
    for name, pid, geom, epsg in named + ([p for p in polys if p not in named] if compare_q or not named else []):
        st = stats[name]
        x = st["x"]
        if not x.size:
            continue
        detail = (name in [p[0] for p in focus])
        line = (f"{name} (id {pid}): polygon geometric area {_f(st['area'])} m2" + (f" (holes excluded; hole area {_f(st['holes'])} m2)" if st["holes"] else "")
                + f"; selected pixels (centre on/inside, valid) {st['n']:,} = support area {_f(st['support'])} m2"
                + f" (support minus polygon area = {_f(st['support'] - st['area'])} m2)")
        for T in th:
            k = int((x >= T).sum())
            line = (f"{name}: raw difference >= {T:g} m: {k:,} pixels = {_f(k * cell)} m2 = {_pc(k, x.size)}% of the selected support; " + line)
        facts.append((line, ls))
        if detail:
            stat = (f"{name} STATISTICS of the {x.size:,} selected pixels: RAW difference mean {x.mean():.6f} m, min {x.min():.4f}, "
                    f"max {x.max():.4f}, p95 {np.percentile(x, 95):.4f} m")
            if adm:
                a = x[(x >= adm[0]) & (x <= adm[1])]
                stat += (f"; ADMISSIBLE ({adm[0]:g} <= diff <= {adm[1]:g}): {a.size:,} pixels kept, {x.size - a.size:,} pixels fail the rule"
                         + (f", ADMISSIBLE mean {a.mean():.6f} m, ADMISSIBLE p95 (95th percentile of the admissible raster height difference, a height above terrain) {np.percentile(a, 95):.4f} m; "
                            f"raw mean minus admissible mean = {x.mean() - a.mean():.6f} m" if a.size else ""))
            facts.append((stat, ls))
        if detail and st["holes"] and th and re.search(r"\bfill", question, re.I):
            r0f, c0f, mf = select(gs, st["filled"], "centre")
            df_ = diff[r0f:r0f + mf.shape[0], c0f:c0f + mf.shape[1]][valid[r0f:r0f + mf.shape[0], c0f:c0f + mf.shape[1]] & mf]
            for T in th:
                kf, k = int((df_ >= T).sum()), int((x >= T).sum())
                facts.append((f"{name} IF THE HOLE WERE WRONGLY FILLED: hole geometric area {_f(st['holes'])} m2; >= {T:g} m area would become "
                              f"{_f(kf * cell)} m2 instead of the correct {_f(k * cell)} m2, overstating it by {_f((kf - k) * cell)} m2", ls))
    if th and len(polys) > 1 and (compare_q or not named):
        T = th[0]
        rank = sorted(((((st["x"] >= T).sum() / st["x"].size * 100) if st["x"].size else 0, n, int((st["x"] >= T).sum()) * cell)
                       for n, st in stats.items()), reverse=True)
        facts.insert(1, (f"RANKING by share of raw difference >= {T:g} m: " + "; ".join(f"{n} {sh:.2f}% ({_f(a)} m2)" for sh, n, a in rank), ls))
        # pairs: naive sum, union and double counting of >= T pixels (pixels counted once)
        def keyset(st):
            rr, cc = np.nonzero(st["mask"])
            vals = diff[rr + st["r0"], cc + st["c0"]]
            k = vals >= T
            return set(zip((rr[k] + st["r0"]).tolist(), (cc[k] + st["c0"]).tolist()))
        pairs = [tuple(p[0] for p in named[:2])] if len(named) >= 2 else []
        cost = re.search(r"([\d,]+(?:\.\d+)?)\s*\+\s*([\d.]+)\s*per geometric m", context)
        budget = re.search(r"budget:?\s*([\d,]+(?:\.\d+)?)", context, re.I)
        if cost or len(named) >= 2:
            sets = {n: keyset(st) for n, st in stats.items()}
            if cost:
                base, rate = float(cost.group(1).replace(",", "")), float(cost.group(2))
                costs = {n: round(base + rate * st["area"] + 1e-9, 2) for n, st in stats.items()}
                facts.insert(1, ("AUDIT COST per study (" + f"{base:g} + {rate:g} per geometric m2, rounded to cents): "
                                 + "; ".join(f"{n} {c:,.2f}" for n, c in costs.items()), ls))
                if budget:
                    cap = float(budget.group(1).replace(",", ""))
                    ok = sorted(((len(sets[a] | sets[b]) * cell, a, b, costs[a] + costs[b]) for a, b in combinations(stats, 2)
                                 if costs[a] + costs[b] <= cap), key=lambda z: (-z[0], z[3]))
                    if ok:
                        facts.insert(1, (f"BEST PAIR (the one pair to choose) within budget {cap:,.0f}: {ok[0][1]} + {ok[0][2]}; total cost "
                                         f"{ok[0][3]:,.2f}; distinct >= {T:g} m area covered (pixels counted once) {_f(ok[0][0])} m2", ls))
                        facts.append(("Other pairs within budget, for comparison only (smaller covered area): " +
                                      "; ".join(f"{a} + {b}: area {u:,.2f} m2, cost {c:,.2f}" for u, a, b, c in ok[1:4]), ls))
                    for a, b in pairs:
                        c = costs[a] + costs[b]
                        facts.insert(1, (f"PAIR {a} + {b}: total cost {c:,.2f} vs budget {cap:,.0f} -> "
                                         + (f"under by {cap - c:,.2f}" if c <= cap else f"OVER by {c - cap:,.2f}"), ls))
            for a, b in pairs:
                na, nb, nu = len(sets[a]), len(sets[b]), len(sets[a] | sets[b])
                facts.insert(1, (f"UNION {a} + {b} of raw >= {T:g} m pixels: naive sum {_f((na + nb) * cell)} m2, correct union "
                                 f"{_f(nu * cell)} m2, double counting {_f((na + nb - nu) * cell)} m2", ls))
    return facts


def is_geotiff(path):
    try:
        with open(path, "rb") as f:
            return f.read(4) in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")
    except OSError:
        return False


def facts(tifs, polys, question, context, texts):
    """tifs: [(label, path)]; polys: [(name, id, geom, epsg)]; texts: supplied notes. Returns [(text, label)]."""
    gs = [(lab, GeoTiff(p)) for lab, p in tifs]
    cats = [(lab, g) for lab, g in gs if g.dtype.kind == "u" and g.bits <= 16]
    conts = [(lab, g) for lab, g in gs if g.dtype.kind == "f"]
    out = []
    if cats and polys:
        out += categorical_facts(cats, polys, question, texts, context)
    for a, b in combinations(conts, 2):
        ga, gb = a[1], b[1]
        if (ga.width, ga.height, ga.origin, ga.res) != (gb.width, gb.height, gb.origin, gb.res):
            continue
        if not polys:
            out += grid_pair_facts(a, b, question, context)
            continue
        sa, sb = ga.read(), gb.read()
        ma = np.nanmean(np.where(sa == ga.nodata, np.nan, sa)) if ga.nodata is not None else np.nanmean(sa)
        mb = np.nanmean(np.where(sb == gb.nodata, np.nan, sb)) if gb.nodata is not None else np.nanmean(sb)
        surface, terrain = (a, b) if ma >= mb else (b, a)
        out += elevation_facts(surface, terrain, polys, question, context, texts)
    return out


def _unit(g: GeoTiff):
    t = str(g.tags.get(34737, "")) + str(g.tags.get(42112, ""))
    if re.search(r"ftUS|US survey f", t, re.I):
        return "US survey feet", 1200 / 3937
    if re.search(r"\bfeet\b|\bft\b|foot", t, re.I):
        return "feet", 0.3048
    return "metres", 1.0


def grid_pair_facts(a, b, question, context):
    """Two float grids on the identical grid, no polygons: whole-grid difference (higher-mean grid minus the other)."""
    (la, ga), (lb, gb) = a, b
    A, B = ga.read().astype(np.float64), gb.read().astype(np.float64)

    def nod(x, g):
        bad = ~np.isfinite(x)
        if g.nodata is not None and not np.isnan(g.nodata):
            bad |= x == g.nodata
        return bad
    va, vb = ~nod(A, ga), ~nod(B, gb)
    hi = re.compile(r"max|surface|dsm|top|first", re.I)
    lo = re.compile(r"min|terrain|dtm|ground|bare|class2", re.I)
    if hi.search(lb) and lo.search(la) and not (hi.search(la) and lo.search(lb)):
        swap = True
    elif hi.search(la) and lo.search(lb):
        swap = False
    else:
        j = va & vb
        swap = bool(j.any()) and A[j].mean() < B[j].mean()
    if swap:
        (la, ga, A, va), (lb, gb, B, vb) = (lb, gb, B, vb), (la, ga, A, va)
    unit, to_m = _unit(ga)
    cell = abs(ga.res[0] * ga.res[1])
    cell_m2 = cell * to_m * to_m
    both = va & vb
    d = (A - B)[both]
    n = int(both.sum())
    only_a = int((va & ~vb).sum())
    out = [(f"GRIDS {la} and {lb}: identical {ga.width} x {ga.height} grid, cell {ga.res[0]:g} x {ga.res[1]:g} {unit} = {cell:g} square {unit}"
            f" = {cell_m2:.6f} m2 per cell (EPSG {ga.epsg}); cells with a value in both = {n:,}; value in {la} but blank in {lb} = "
            f"{only_a:,} cells = {only_a * cell_m2:,.2f} m2 = {only_a * cell_m2 / 1e4:.4f} ha; "
            f"value in {lb} but blank in {la} = {int((vb & ~va).sum()):,}; blank in both = {int((~va & ~vb).sum()):,}", la)]
    if n:
        out.append((f"DIFFERENCE {la} minus {lb} over the {n:,} jointly valid cells ({unit}): mean {d.mean():.4f}, min {d.min():.4f}, max {d.max():.4f}; "
                    f"negative differences {int((d < 0).sum()):,} = {_pc((d < 0).sum(), n)}% of jointly valid cells; zero {int((d == 0).sum()):,}", la))
        for T in thresholds(question, context):
            k, kr = int((d >= T).sum()), int((np.round(d, 2) >= T - 1e-9).sum())
            out.insert(0, (f"DIFFERENCE >= {T:g} {unit}: {k:,} of {n:,} jointly valid cells ({_pc(k, n)}%)"
                           + (f"; comparing at 0.01 precision (difference rounded to 2 decimals): {kr:,} cells" if kr != k else ""), la))
    for lab, g, X, v in ((la, ga, A, va), (lb, gb, B, vb)):
        x = X[v]
        if x.size:
            out.append((f"{lab}: {x.size:,} cells with values, min {x.min():.2f}, max {x.max():.2f}, mean {x.mean():.4f} {unit}"
                        + (f" (= {x.min() * to_m:.2f} to {x.max() * to_m:.2f} m)" if to_m != 1 else ""), lab))
    return out
