"""Minimal IFC (STEP physical file) reader: entities, spatial structure, property sets, quantities and
Body geometry of spaces (XY footprint, bounding rectangle, Z range). Pure Python + numpy + shapely."""
import re
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np


class Ref(int):
    pass


class Typed:
    def __init__(self, t, v):
        self.t, self.v = t, v


def _decode(s: str) -> str:
    s = re.sub(r"\\X2\\((?:[0-9A-F]{4})+)\\X0\\", lambda m: "".join(chr(int(m.group(1)[i:i + 4], 16)) for i in range(0, len(m.group(1)), 4)), s)
    s = re.sub(r"\\X\\([0-9A-F]{2})", lambda m: bytes([int(m.group(1), 16)]).decode("latin-1"), s)
    s = re.sub(r"\\S\\(.)", lambda m: chr(ord(m.group(1)) + 128), s)
    return s.replace("''", "'")


def parse_args(s: str):
    i, n = 0, len(s)

    def val():
        nonlocal i
        while i < n and s[i] in " \r\n\t":
            i += 1
        c = s[i]
        if c == "(":
            i += 1
            out = []
            while True:
                while i < n and s[i] in " \r\n\t,":
                    i += 1
                if s[i] == ")":
                    i += 1
                    return out
                out.append(val())
        if c == "'":
            j = i + 1
            while True:
                k = s.index("'", j)
                if k + 1 < n and s[k + 1] == "'":
                    j = k + 2
                    continue
                break
            v = _decode(s[i + 1:k])
            i = k + 1
            return v
        if c == "#":
            m = re.compile(r"#(\d+)").match(s, i)
            i = m.end()
            return Ref(int(m.group(1)))
        if c in "$*":
            i += 1
            return None
        if c == ".":
            k = s.index(".", i + 1)
            v = s[i + 1:k]
            i = k + 1
            return {"T": True, "F": False, "U": None}.get(v, "." + v + ".")
        m = re.compile(r"[A-Z][A-Z0-9_]*").match(s, i)
        if m:
            i = m.end()
            while s[i] == " ":
                i += 1
            i += 1  # '('
            inner = val()
            while s[i] in " )":
                if s[i] == ")":
                    i += 1
                    break
                i += 1
            return Typed(m.group(0), inner)
        m = re.compile(r"[-+0-9.Ee]+").match(s, i)
        i = m.end()
        t = m.group(0)
        try:
            return int(t) if re.fullmatch(r"[-+]?\d+", t) else float(t)
        except ValueError:
            return float(t.rstrip("."))
    out = []
    while i < n:
        while i < n and s[i] in " \r\n\t,":
            i += 1
        if i >= n:
            break
        out.append(val())
    return out


class IFC:
    def __init__(self, path):
        text = open(path, encoding="latin-1").read()
        self.header = text[:text.find("DATA;")] if "DATA;" in text else text[:3000]
        self.raw, self.types = {}, defaultdict(list)
        for m in re.finditer(r"^#(\d+)\s*=\s*([A-Z0-9_]+)\s*\((.*?)\);\s*$", text, re.M | re.S):
            k = int(m.group(1))
            self.raw[k] = (m.group(2), m.group(3))
            self.types[m.group(2)].append(k)
        self._args = {}
        self.scale = 1.0
        for k in self.project_units():
            if self.type(k) != "IFCSIUNIT":
                continue
            a = self.args(k)
            if a[1] == ".LENGTHUNIT." and a[3] == ".METRE.":
                self.scale = {".MILLI.": 1e-3, ".CENTI.": 1e-2, ".DECI.": 1e-1, None: 1.0}.get(a[2], 1.0)

    def args(self, k):
        if k not in self._args:
            self._args[k] = parse_args(self.raw[k][1])
        return self._args[k]

    def type(self, k):
        return self.raw[k][0]

    # ------------------------------------------------------------------ structure
    def schema(self):
        m = re.search(r"FILE_SCHEMA\s*\(\s*\(\s*'([^']+)'", self.header)
        return m.group(1) if m else "?"

    def project_units(self):
        proj = self.types.get("IFCPROJECT", [])
        if proj:
            ua = self.args(proj[0])[8] if len(self.args(proj[0])) > 8 else None
            if ua is not None:
                return [u for u in self.args(ua)[0] if isinstance(u, int)]
        return self.types.get("IFCSIUNIT", [])

    def units(self):
        out = []
        for k in self.project_units():
            if self.type(k) != "IFCSIUNIT":
                continue
            a = self.args(k)
            out.append(f"{a[1].strip('.')} = {(a[2] or '').strip('.') + ' ' if a[2] else ''}{a[3].strip('.')}")
        return out

    def props_of(self):
        """{object id: {"Pset.Prop": value}}, {object id: {"Qto.Quantity": value}}"""
        props, qtos = defaultdict(dict), defaultdict(dict)
        for r in self.types.get("IFCRELDEFINESBYPROPERTIES", []):
            a = self.args(r)
            objs, pdef = a[4], a[5]
            if pdef is None or pdef not in self.raw:
                continue
            t, pa = self.type(pdef), self.args(pdef)
            if t == "IFCPROPERTYSET":
                for pid in pa[4] or []:
                    for name, v in self._prop(pid):
                        for o in objs:
                            props[o][f"{pa[2]}.{name}"] = v
            elif t == "IFCELEMENTQUANTITY":
                for qid in pa[5] or []:
                    qa = self.args(qid)
                    if self.type(qid).startswith("IFCQUANTITY") and len(qa) >= 4:
                        for o in objs:
                            qtos[o][f"{pa[2]}.{qa[0]}"] = (self.type(qid)[11:].lower(), qa[3])
        return props, qtos

    def _prop(self, pid):
        t, a = self.type(pid), self.args(pid)
        if t == "IFCPROPERTYSINGLEVALUE":
            v = a[2]
            return [(a[0], v.v if isinstance(v, Typed) else v)]
        if t == "IFCCOMPLEXPROPERTY":
            out = []
            for sub in a[3] or []:
                out += [(f"{a[0]}.{n}", v) for n, v in self._prop(sub)]
            return out
        if t == "IFCPROPERTYENUMERATEDVALUE":
            return [(a[0], ", ".join(str(x.v if isinstance(x, Typed) else x) for x in (a[2] or [])))]
        return []

    def aggregates(self):
        """{parent: [children]} from IfcRelAggregates; {structure: [elements]} from IfcRelContainedInSpatialStructure."""
        agg, cont = defaultdict(list), defaultdict(list)
        for r in self.types.get("IFCRELAGGREGATES", []):
            a = self.args(r)
            agg[a[4]] += list(a[5] or [])
        for r in self.types.get("IFCRELCONTAINEDINSPATIALSTRUCTURE", []):
            a = self.args(r)
            cont[a[5]] += list(a[4] or [])
        return agg, cont

    # ------------------------------------------------------------------ geometry
    def _pt(self, k):
        return np.array(self.args(k)[0], float)

    def _dir(self, k, default):
        if k is None:
            return np.array(default, float)
        d = np.array(self.args(k)[0], float)
        return d / (np.linalg.norm(d) or 1)

    def axis3(self, k):
        if k is None:
            return np.eye(4)
        a = self.args(k)
        if self.type(k) == "IFCAXIS2PLACEMENT2D":
            loc = np.append(self._pt(a[0])[:2], 0.0)
            x = np.append(self._dir(a[1], (1, 0))[:2], 0.0)
            z = np.array([0, 0, 1.0])
        else:
            loc = self._pt(a[0])
            z = self._dir(a[1] if len(a) > 1 else None, (0, 0, 1))
            x = self._dir(a[2] if len(a) > 2 else None, (1, 0, 0))
        if len(loc) == 2:
            loc = np.append(loc, 0.0)
        if len(x) == 2:
            x = np.append(x, 0.0)
        x = x - np.dot(x, z) * z
        x /= np.linalg.norm(x) or 1
        y = np.cross(z, x)
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, z, loc
        return m

    @lru_cache(maxsize=None)
    def placement(self, k):
        if k is None:
            return np.eye(4)
        a = self.args(k)
        return self.placement(a[0]) @ self.axis3(a[1])

    def _poly(self, k):
        t, a = self.type(k), self.args(k)
        if t == "IFCPOLYLINE":
            return [np.array(self.args(p)[0], float) for p in a[0]]
        if t == "IFCPOLYLOOP":
            return [np.array(self.args(p)[0], float) for p in a[0]]
        return []

    def _profile(self, k):
        """[(outer 2D pts, [inner 2D pts])] of a profile, in profile coordinates."""
        t, a = self.type(k), self.args(k)
        if t == "IFCRECTANGLEPROFILEDEF":
            m = self.axis3(a[2])
            hx, hy = a[3] / 2, a[4] / 2
            pts = [m @ np.array([x, y, 0, 1]) for x, y in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))]
            return [([p[:2] for p in pts], [])]
        if t in ("IFCARBITRARYCLOSEDPROFILEDEF", "IFCARBITRARYPROFILEDEFWITHVOIDS"):
            outer = [p[:2] for p in self._poly(a[2])]
            inner = [[p[:2] for p in self._poly(c)] for c in (a[3] if t == "IFCARBITRARYPROFILEDEFWITHVOIDS" else [])]
            return [(outer, inner)]
        return []

    def _faces(self, item, m):
        """World-coordinate faces [(outer pts3, [inner pts3])] of one representation item."""
        t, a = self.type(item), self.args(item)
        tr = lambda pts: [(m @ np.append(p if len(p) == 3 else np.append(p, 0.0), 1.0))[:3] for p in pts]
        out = []
        if t in ("IFCFACETEDBREP", "IFCFACETEDBREPWITHVOIDS"):
            shells = [a[0]] + (list(a[1]) if t.endswith("VOIDS") else [])
            for sh in shells[:1]:
                for f in self.args(sh)[0]:
                    outer, inner = None, []
                    for b in self.args(f)[0]:
                        loop = tr(self._poly(self.args(b)[0]))
                        if self.type(b) == "IFCFACEOUTERBOUND" and outer is None:
                            outer = loop
                        else:
                            inner.append(loop)
                    if outer is None and inner:
                        outer, inner = inner[0], inner[1:]
                    if outer:
                        out.append((outer, inner))
        elif t in ("IFCSHELLBASEDSURFACEMODEL",):
            for sh in a[0]:
                for f in self.args(sh)[0]:
                    bs = self.args(f)[0]
                    if bs:
                        out.append((tr(self._poly(self.args(bs[0])[0])), [tr(self._poly(self.args(b)[0])) for b in bs[1:]]))
        elif t == "IFCEXTRUDEDAREASOLID":
            pm = m @ self.axis3(a[1])
            d = self._dir(a[2], (0, 0, 1)) * a[3]
            for outer, inner in self._profile(a[0]):
                base = [(pm @ np.array([p[0], p[1], 0, 1]))[:3] for p in outer]
                top = [(pm @ np.array([p[0] + 0, p[1], 0, 1]) + np.append(pm[:3, :3] @ d, 0))[:3] for p in outer]
                hb = [[(pm @ np.array([p[0], p[1], 0, 1]))[:3] for p in r] for r in inner]
                out.append((base, hb))
                out.append((top, [[q + pm[:3, :3] @ d for q in r] for r in hb]))
        elif t == "IFCMAPPEDITEM":
            src, target = a[0], a[1]
            sa = self.args(src)
            mm = m @ self._cto(target) @ self.axis3(sa[0])
            for it in self.args(sa[1])[3]:
                out += self._faces(it, mm)
        elif t in ("IFCBOOLEANCLIPPINGRESULT", "IFCBOOLEANRESULT"):
            out += self._faces(a[1], m)
        return out

    def _cto(self, k):
        a = self.args(k)
        x = self._dir(a[0], (1, 0, 0))
        y = self._dir(a[1], (0, 1, 0))
        o = self._pt(a[2])
        s = a[3] if a[3] is not None else 1.0
        z = self._dir(a[4], (0, 0, 1)) if len(a) > 4 and a[4] is not None else np.cross(x, y)
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x * s, y * s, z * s, o
        return m

    def body(self, product):
        """World faces of a product's 'Body' representation, in metres."""
        a = self.args(product)
        m = self.placement(a[5])
        faces = []
        if a[6] is None:
            return faces
        for rep in self.args(a[6])[2]:
            ra = self.args(rep)
            if ra[1] == "Body":
                for it in ra[3]:
                    faces += self._faces(it, m)
        return [([p * self.scale for p in o], [[p * self.scale for p in r] for r in inn]) for o, inn in faces]


def footprint(faces):
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    polys = []
    for outer, inner in faces:
        if len(outer) < 3:
            continue
        p = Polygon([(x, y) for x, y, _ in outer], [[(x, y) for x, y, _ in r] for r in inner if len(r) >= 3]).buffer(0)
        if p.area > 1e-9:
            polys.append(p)
    return unary_union(polys) if polys else None


def _num_comma(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    if isinstance(v, str) and re.fullmatch(r"\s*-?\d+(?:[.,]\d+)?\s*", v):
        return float(v.replace(",", "."))
    return None


@lru_cache(maxsize=4)
def load(path):
    return IFC(path)


def _norm(x):
    return re.sub(r"[\W_]+", "", str(x).lower())


def workbook_matches(workbooks, prop_names):
    """For each model property, the workbook cells naming the same thing (equal after dropping case, punctuation and
    the pset prefix) and whether the raw strings are identical."""
    import pandas as pd
    found = {}
    shorts = {p: p.split(".", 1)[-1] for p in prop_names}
    want = {_norm(v): k for k, v in shorts.items()}
    for wb in workbooks:
        try:
            sheets = pd.read_excel(wb, sheet_name=None, header=None, dtype=str)
        except Exception:
            continue
        for sh, df in sheets.items():
            for row in df.itertuples(index=False):
                cells = [str(c) for c in row if isinstance(c, str) and c.strip()]
                for c in cells:
                    k = want.get(_norm(c))
                    if k and (k not in found or found[k][0] != _norm(k.split(".", 1)[0]) == _norm(sh)):
                        found[k] = (sh, c.strip(), " | ".join(x.strip() for x in cells if x.strip() != c.strip() and _norm(x))[:160])
    lines = []
    for k, (sh, c, rest) in found.items():
        exact = c == shorts[k] or c == k
        diffs = []
        if not exact:
            if "." in k:
                diffs.append(f"the model name carries the property-set prefix '{k.split('.', 1)[0]}.'")
            if c.replace("-", "_") == shorts[k] or c.replace("_", "-") == shorts[k]:
                diffs.append("hyphen in the workbook vs underscore in the model")
            elif c.lower() == shorts[k].lower():
                diffs.append("letter case differs")
        lines.append(f"workbook sheet '{sh}' requirement '{c}' ({rest}) vs model property '{k}': exact string match "
                     + ("YES" if exact else "NO (" + "; ".join(diffs or ["spelling differs"]) + "); they match only after normalising case, "
                        "hyphens/underscores and dropping the property-set prefix (e.g. join on the numeric code)"))
    return lines


def facts(path, label, question, context, workbooks=()):
    """[(text, label)] about the spaces and storeys of an IFC model, focused on what the question names."""
    f = load(path)
    out = []
    proj = f.types.get("IFCPROJECT", [])
    pa = f.args(proj[0]) if proj else []
    desc = re.search(r"FILE_DESCRIPTION\s*\(\s*\((.*?)\)\s*,", f.header, re.S)
    vdef = (re.findall(r"ViewDefinition \[([^]]+)\]", desc.group(1)) if desc else ["?"])[:1]
    out.append((f"IFC FILE {label}: schema {f.schema()}; project name '{pa[2] if pa else '?'}', project phase (IfcProject.Phase) "
                f"'{pa[6] if len(pa) > 6 else '?'}'; declared units: {'; '.join(f.units())}; length unit scale to metres = {f.scale:g} "
                f"(coordinates and storey elevations are in that length unit; area values use the AREAUNIT); "
                f"view definition: {vdef}", label))
    props, qtos = f.props_of()
    agg, cont = f.aggregates()
    spaces = f.types.get("IFCSPACE", [])
    name = {k: f.args(k)[2] for k in spaces}
    storey_of = {}
    lines = []
    for s in f.types.get("IFCBUILDINGSTOREY", []):
        a = f.args(s)
        kids = [k for k in agg.get(s, []) if k in name]
        for k in kids:
            storey_of[k] = a[2]
        elev = a[9] if len(a) > 9 else None
        lines.append(f"{a[2]} elevation {elev} raw = {elev * f.scale if isinstance(elev, (int, float)) else '?'} m, "
                     f"{len(kids)} IfcSpace children (aggregation), {len(cont.get(s, []))} contained building elements (a count, not an area)")
    st = f.types.get("IFCBUILDINGSTOREY", [])
    out.append((f"STOREYS ({len(st)} IfcBuildingStorey entities, {sum(1 for s in st if any(k in name for k in agg.get(s, [])))} with IfcSpace children "
                f"through IfcRelAggregates): " + "; ".join(lines), label))
    # [v22] which storeys aggregate spaces, what each storey contains, and the placement chain behind world Z (narrow triggers)
    if re.search(r"IfcSpace children|storey entities|\bstoreys\b[^.?]*aggregat|aggregat[^.?]*\bstoreys\b", question, re.I):
        w = [f"{f.args(s)[2]} ({sum(1 for k in agg.get(s, []) if k in name)})" for s in st if any(k in name for k in agg.get(s, []))]
        wo = [f.args(s)[2] for s in st if not any(k in name for k in agg.get(s, []))]
        out.append((f"STOREYS WITH IfcSpace CHILDREN (IfcRelAggregates): {len(w)} of {len(st)}: {', '.join(w)} "
                    f"(total {sum(1 for k in name if k in storey_of)} spaces); storeys WITHOUT IfcSpace children: {', '.join(wo) or 'none'}", label))
    if re.search(r"\broofs?\b|\bempty\b", question, re.I):
        parts = []
        named = lambda s: 0 if re.search(r"(?<!\w)" + re.escape(str(f.args(s)[2])) + r"(?!\w)", question, re.I) else 1
        for s in sorted(st, key=named):  # storeys the question names come first (the writer reads the line head)
            tc = Counter(f.type(e) for e in cont.get(s, []))
            parts.append(f"{f.args(s)[2]}: {len(cont.get(s, []))} elements (" + ", ".join(f"{t} {n}" for t, n in tc.most_common(8)) + ")")
        out.append(("ELEMENTS CONTAINED PER STOREY (IfcRelContainedInSpatialStructure; a storey with no IfcSpace can still contain elements): "
                    + "; ".join(parts), label))
    if re.search(r"\belevation", question, re.I) and re.search(r"\bZ\b|world|unit error|placement", question, re.I):
        chain = []
        for T in ("IFCSITE", "IFCBUILDING", "IFCBUILDINGSTOREY"):
            for k in f.types.get(T, []):
                a = f.args(k)
                z = f.placement(a[5])[2, 3] * f.scale
                ref = f", RefElevation {a[11]} raw = {a[11] * f.scale:g} m" if T == "IFCSITE" and len(a) > 11 and isinstance(a[11], (int, float)) else ""
                elev = f", Elevation {a[9]} raw" if T == "IFCBUILDINGSTOREY" and len(a) > 9 else ""
                chain.append(f"{T[3:].title()} '{a[2]}'{elev}{ref}: local placement origin at world Z = {z:.4f} m")
        out.append(("PLACEMENT CHAIN (IfcLocalPlacement, world Z in metres; a storey's Elevation is relative to the building/site frame, "
                    "so world Z adds the site placement offset): " + "; ".join(chain), label))
    # space properties
    sprops = {k: props.get(k, {}) for k in spaces}
    keys = Counter(p for d in sprops.values() for p in d)
    q = (question + " " + context).lower()
    qn_ = re.sub(r"[-_]", " ", question.lower())
    # aliases defined in the context, e.g. "flat labels to AR_Ruum.722_Eluruumi_number"
    alias = {}
    for part in re.split(r";\s*|\.\s+", context):
        m = re.match(r"\s*([A-Za-z][\w\s-]*?)\s+(?:refers?\s+to|to|=|means?)\s+([\w.]+?)\.?\s*$", part)
        if m:
            for pk in keys:
                if m.group(2).lower() in (pk.lower(), pk.split(".", 1)[-1].lower()):
                    alias[pk] = m.group(1).strip().lower()
    plead, pctx = [], []
    out.insert(0, (f"IFCSPACE COUNT = {len(spaces)} IfcSpace entities (rooms such as kitchens, WCs, corridors). This is NOT the number of apartments: "
                   f"one apartment contains several spaces and the model has no apartment entity, so counting spaces does not give apartments", label))
    vc_lines = []
    for p, cnt in keys.most_common():
        vals = Counter(str(d.get(p)) if d.get(p) not in (None, "") else "(no value)" for d in sprops.values())
        short = p.split(".", 1)[-1]
        if len(vals) <= 12:
            vc_lines.append(f"{p}: " + ", ".join(f"{v} {n}" for v, n in vals.most_common()))
        else:
            vc_lines.append(f"{p}: {len(vals)} distinct values")
        al = alias.get(p, "")
        stem = re.sub(r"s$", "", re.sub(r"[-_]", " ", al))
        in_q = short.lower() in question.lower() or p.lower() in question.lower() or (stem and stem in qn_)
        if in_q or short.lower() in q or p.lower() in q:
            nonblank = {v for v in vals if v not in ("(no value)", "-")}
            line = ((f"{al.upper()} ({p})" if al else f"PROPERTY {p}")
                    + f": number of distinct non-blank values = {len(nonblank)} (the '-' placeholder excluded; this {len(nonblank)} is a separate figure from the {len(spaces)} IfcSpace entities)"
                    + (f" ({', '.join(sorted(nonblank)[:30])})" if len(nonblank) <= 30 else "")
                    + f"; of the {len(spaces)} spaces, {vals.get('-', 0)} carry '-' and {vals.get('(no value)', 0)} have no value (not counted)")
            if in_q:
                plead.append((line, label))
                vc_lines.pop()
            else:
                pctx.append((line, label))
    out[1:1] = plead
    if not plead and re.search(r"distinct|how many|count|values|labels?\b", question, re.I):
        out.extend(pctx)
    cat = next((p for p in keys if p.endswith("Pset_SpaceCommon.Category") or p == "Pset_SpaceCommon.Category"), None)
    if cat:
        vals = Counter(str(sprops[k].get(cat)) for k in spaces)
        out.append((f"SPACES BY {cat}: " + "; ".join(f"{v}: {n}" for v, n in vals.most_common()) + f" (total {len(spaces)})", label))
    out.append(("SPACE PROPERTY VALUES (value count): " + " | ".join(vc_lines), label))
    # area-label sums: a property named in the context whose values are numbers written with a decimal comma
    sents = [x.lower() for x in re.split(r"(?<=[.;])\s+", question + " " + context)]
    area_p = [p for p in keys if any(p.split(".", 1)[-1].lower() in x and re.search(r"m²|m2|\barea", x) for x in sents)
              and sum(_num_comma(d.get(p)) is not None for d in sprops.values()) > len(spaces) / 3]
    label_p = [p for p in keys if p.split(".", 1)[-1].lower() in q and p not in area_p]
    asks_area = bool(re.search(r"\bsum|total|area|m²|m2|schedule|pindala|invalid|valid", question, re.I))
    for ap in area_p:
        valid = {k: _num_comma(sprops[k].get(ap)) for k in spaces}
        bad = [(name[k], sprops[k].get(ap)) for k in spaces if valid[k] is None]
        (out.append if asks_area else (lambda x: None))((f"WHOLE MODEL {ap} (decimal-comma labels read as m2): {sum(v is not None for v in valid.values())} valid values, sum "
                    f"{sum(v for v in valid.values() if v is not None):.2f}; invalid or blank: {len(bad)} "
                    + str([f"{n}: {v!r}" for n, v in bad][:15]), label))
        for s in sorted(set(storey_of.values())):
            ks = [k for k in spaces if storey_of.get(k) == s]
            bad_s = [(name[k], sprops[k].get(ap)) for k in ks if valid[k] is None]
            if s.lower() in q:
                out.insert(0, (f"{s} VALID-ENTRY SUBTOTAL (sum of valid {ap} values of the spaces aggregated by {s}) = {sum(valid[k] for k in ks if valid[k] is not None):.2f} m2 "
                               f"over {len(ks) - len(bad_s)} valid of {len(ks)} spaces; invalid entries: "
                               + (str([f"{n}: {v!r}" for n, v in bad_s]) if bad_s else "none"), label))
        for lp in label_p:
            for m in re.finditer(r"\b(?:label|number|value|labelled|labeled)\s+[\"“']?([\w-]+)", question, re.I):
                val = m.group(1)
                sel = [k for k in spaces if str(sprops[k].get(lp, "")).strip() == val]
                if not sel:
                    continue
                cats = Counter(str(sprops[k].get(cat)) for k in sel) if cat else Counter()
                miss = [name[k] for k in sel if not str(name[k]).startswith(f"{val}-")]
                out.insert(1, (f"SELECTION {lp} == '{val}': all {len(sel)} spaces belong to it: {[name[k] for k in sel]}"
                               + (f" (this includes {miss}, which a room-name-prefix filter '{val}-' would MISS; that filter would catch only "
                                  f"{[name[k] for k in sel if name[k] not in miss]})" if miss else "")
                               + (f"; sum of valid {ap} over these {len(sel)} spaces = "
                                  f"{sum(valid[k] for k in sel if valid[k] is not None):.2f} m2 (invalid: {[name[k] for k in sel if valid[k] is None]})" if asks_area else "")
                               + (f"; by {cat}: " + ", ".join(f"{c} {n}" for c, n in cats.items()) if cats else ""), label))
                for c in cats:
                    if c.lower() in question.lower():
                        sc = [k for k in sel if str(sprops[k].get(cat)) == c]
                        out.insert(1, (f"SELECTION {lp} == '{val}' AND {cat} == '{c}': {len(sc)} spaces {[name[k] for k in sc]}, sum of valid {ap} = "
                                       f"{sum(valid[k] for k in sc if valid[k] is not None):.2f} m2", label))
    # requirement-workbook names vs model names
    if workbooks and re.search(r"\bmatch|\bjoin|\bname|requirement|workbook|mismatch", question, re.I):
        wl = workbook_matches(workbooks, list(keys))
        qn_nums = set(re.findall(r"(?<![\w.,])\d+(?:[.,]\d+)?(?![\w.,])", question))
        wl.sort(key=lambda x: (0 if any(re.search(r"\|\s*" + re.escape(n) + r"\s*\|", x) for n in qn_nums) else 1,
                               0 if "exact string match NO" in x else 1))  # [v22] a row holding a figure the question quotes first
        if wl:
            out.insert(1, ("REQUIREMENT WORKBOOK vs MODEL PROPERTY NAMES: " + " || ".join(wl[:14]), label))
    # quantities attached to spaces
    qn = Counter(n for k in spaces for n in qtos.get(k, {}))
    out.append((f"QUANTITIES (IfcElementQuantity) on spaces: " + (", ".join(f"{n} on {c} spaces" for n, c in qn.most_common(12)) if qn else "none")
                + f"; any quantity named NetFloorArea: {'yes' if any('netfloorarea' in n.lower() for n in qn) else 'no'}", label))
    # spaces named in the question
    focus = [k for k in spaces if (len(str(name[k])) >= 2 or "-" in str(name[k]))
             and re.search(r"(?<![\w.-])" + re.escape(str(name[k])) + r"(?![\w-]|\.\d)", question)]
    shapes = {}
    for k in focus[:4]:
        a = f.args(k)
        faces = f.body(k)
        line = (f"SPACE {name[k]} (IfcSpace #{k}, LongName '{a[7]}', storey {storey_of.get(k, '?')}): "
                + "; ".join(f"{p} = {v}" for p, v in sprops[k].items()))
        if qtos.get(k):
            line += "; quantities: " + "; ".join(f"{p} ({t}) = {v}" for p, (t, v) in qtos[k].items())
        out.insert(1, (line, label))
        if faces:
            fp = footprint(faces)
            zs = [p[2] for o, inn in faces for p in o]
            xs = [p[0] for o, inn in faces for p in o]
            ys = [p[1] for o, inn in faces for p in o]
            w, h = max(xs) - min(xs), max(ys) - min(ys)
            shapes[name[k]] = fp
            fa = fp.area if fp is not None else 0
            out.insert(1, (f"SPACE {name[k]} BODY GEOMETRY (world coordinates, metres): horizontal footprint (union of XY-projected Body faces, holes "
                           f"excluded) = {fa:.4f} m2; axis-aligned bounding rectangle {w:.4f} x {h:.4f} m = {w * h:.4f} m2, which exceeds the "
                           f"footprint by {w * h - fa:.4f} m2 = {(w * h - fa) / fa * 100 if fa else 0:.2f}% of the footprint; body Z from "
                           f"{min(zs):.4f} to {max(zs):.4f} m (vertical span {max(zs) - min(zs):.4f} m)", label))
    names = list(shapes)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = shapes[names[i]], shapes[names[j]]
            if a is not None and b is not None:
                out.insert(1, (f"FOOTPRINTS {names[i]} and {names[j]}: shortest planar separation {a.distance(b):.4f} m; "
                               f"{'they touch or overlap' if a.distance(b) < 1e-6 else 'they do not touch'}", label))
    if any(t.startswith("SELECTION ") for t, _ in out) and not re.search(r"distinct|how many|count", question, re.I):
        out = [x for x in out if x not in plead]
    return out


def is_ifc(path):
    try:
        with open(path, "rb") as fh:
            return fh.read(64).lstrip().startswith(b"ISO-10303-21")
    except OSError:
        return False
