"""Load any tabular source as a pandas table and run exact queries on it.

Formats: CSV, comma/tab-separated .txt (e.g. GTFS), JSON (records, nested lists of records,
GeoJSON features), GeoJSON/GPKG/GML layers (with metric area/length), XLSX/ODS sheets
(heading row detected; _row = sheet row number), SQLite tables.

Every table carries a locator column (_line, _row, _index or _feature) so results can be cited.
"""
from __future__ import annotations

import csv
import difflib
import io
import json
import re
import unicodedata
import sqlite3
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from readers import _is_header

GEO = (".geojson", ".gpkg", ".gml")
MAX_TABLES = 40


class QueryError(Exception):
    pass


# ----------------------------------------------------------------------------------------
# loading
def _sniff_delim(path: Path):
    """Delimiter of a table-like text file, or None for prose (guides, notes)."""
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        head = f.readline().strip()
        second = f.readline().strip()
    return _sniff_lines(head, second)


def _sniff_lines(head: str, second: str):
    """The delimiter that splits the heading line into short column names and recurs on the next line (most fields wins)."""
    head, second = head.lstrip("﻿"), second.lstrip("﻿")
    best = None
    for d in (",", "\t", ";", "|"):
        fields = head.split(d)
        if len(fields) >= 2 and all(0 < len(x.strip().strip('"')) <= 60 and x.count(" ") <= 6 and ". " not in x for x in fields) \
                and second.count(d) >= len(fields) - 1 and (best is None or len(fields) > best[1]):
            best = (d, len(fields))
    return best[0] if best else None


def _json_tables(obj, prefix=""):
    """Find lists of dicts inside a JSON document: {path: DataFrame}."""
    out = {}
    if isinstance(obj, list) and obj and all(isinstance(x, dict) for x in obj[:50]):
        if all("properties" in x for x in obj[:20]) and any("geometry" in x for x in obj[:20]):
            rows = [{**(x.get("properties") or {}), **({"id": x["id"]} if "id" in x else {})} for x in obj]
        else:
            rows = obj
        df = pd.json_normalize(rows, max_level=1)
        for c in df.columns:  # nested lists stay as JSON text (count them with list_len)
            if df[c].map(lambda v: isinstance(v, (list, dict))).any():
                df[c + "__n"] = df[c].map(lambda v: len(v) if isinstance(v, (list, dict)) else (0 if v is None else 1))
                df[c] = df[c].map(lambda v: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v)
        df.insert(0, "_index", range(len(df)))
        out[prefix or "records"] = df
        # one level down: lists of dicts inside each record (e.g. addresses, ext_ids)
        for key in {k for x in obj[:200] for k, v in x.items() if isinstance(v, list) and v and isinstance(v[0], dict)}:
            sub = []
            for i, x in enumerate(obj):
                parent = {k: v for k, v in x.items() if not isinstance(v, (list, dict))}
                for j, y in enumerate(x.get(key) or []):
                    if isinstance(y, dict):
                        sub.append({**{f"parent.{k}": v for k, v in parent.items()}, **y, "_parent_index": i})
            if sub:
                sdf = pd.json_normalize(sub, max_level=1)
                sdf.insert(0, "_index", range(len(sdf)))
                out[(prefix + "." if prefix else "") + key] = sdf
    elif isinstance(obj, dict):
        if obj.get("type") == "FeatureCollection" and isinstance(obj.get("features"), list):
            return _json_tables(obj["features"], prefix or "features")
        for k, v in obj.items():
            if len(out) >= MAX_TABLES:
                break
            out.update(_json_tables(v, (prefix + "." if prefix else "") + str(k)))
    return out


def _sheet_table(df: pd.DataFrame) -> pd.DataFrame:
    """Turn a raw sheet (header=None) into a table using its first heading row."""
    rows = df.values.tolist()
    hi = next((i for i, r in enumerate(rows[:60]) if _is_header(r)), None)
    if hi is None:
        hi = 0
    names, seen = [], {}
    for j, v in enumerate(rows[hi]):
        n = str(v).strip() if v is not None and str(v).strip() and str(v) != "nan" else f"col{j + 1}"
        if n in seen:
            seen[n] += 1
            n = f"{n}_{seen[n]}"
        seen.setdefault(n, 0)
        names.append(n)
    body = df.iloc[hi + 1:].copy()
    body.columns = names
    body.insert(0, "_row", range(hi + 2, hi + 2 + len(body)))
    body = body.dropna(how="all", subset=names)
    return body


def expand_json_cols(df: pd.DataFrame, max_keys=60) -> pd.DataFrame:
    """Text columns holding JSON objects/lists (e.g. properties_json) become searchable 'col.key' columns and 'col__n' lengths."""
    add = {}
    for c in list(df.columns):
        if df[c].dtype != object:
            continue
        vals = df[c].dropna().astype(str).str.strip()
        if not len(vals) or not vals.head(50).str.match(r"^[\[{]").mean() > 0.8:
            continue
        parsed = df[c].map(lambda v: _try_json(v))
        if parsed.map(lambda v: isinstance(v, dict)).sum() >= len(vals) * 0.8:
            keys = list(dict.fromkeys(k for d in parsed if isinstance(d, dict) for k in d))[:max_keys]
            for k in keys:
                add[f"{c}.{k}"] = parsed.map(lambda d, k=k: (json.dumps(d.get(k), ensure_ascii=False) if isinstance(d.get(k), (dict, list))
                                                           else d.get(k)) if isinstance(d, dict) else None)
        if parsed.map(lambda v: isinstance(v, (list, dict))).sum() >= len(vals) * 0.8:
            add[f"{c}__n"] = parsed.map(lambda v: len(v) if isinstance(v, (list, dict)) else None)
    if add:
        df = pd.concat([df, pd.DataFrame(add, index=df.index)], axis=1)
    return df


def _try_json(v):
    if not isinstance(v, str) or not v.strip()[:1] in ("{", "["):
        return None
    try:
        return json.loads(v)
    except ValueError:
        return None


def _delim_frame(src, d: str) -> pd.DataFrame:
    df = pd.read_csv(src, sep=d, low_memory=False, encoding="utf-8-sig", encoding_errors="replace", dtype=str, keep_default_na=False)
    df = df.replace({"": None})
    for c in df.columns:  # numbers back to numbers, but keep IDs with leading zeros as text
        s = df[c].dropna()
        if len(s) and not s.str.match(r"^0\d").any():
            conv = pd.to_numeric(s, errors="coerce")
            if conv.notna().all():
                df[c] = pd.to_numeric(df[c], errors="coerce")
            elif d != "," and s.str.fullmatch(r"-?\d+(,\d+)?").all() and s.str.contains(",").any():
                df[c] = pd.to_numeric(df[c].str.replace(",", ".", regex=False), errors="coerce")  # decimal commas
    df.insert(0, "_line", range(2, len(df) + 2))
    return expand_json_cols(df)


@lru_cache(maxsize=24)
def tables(path_str: str) -> dict:
    """{part_name: DataFrame} for one file. part_name is '' for single-table files."""
    path = Path(path_str)
    ext = path.suffix.lower()
    if ext == ".csv" or (ext == ".txt" and _sniff_delim(path)):
        return {"": _delim_frame(path, _sniff_delim(path) or ",")}
    if ext == ".zip":  # e.g. a GTFS feed: one part per table-like member (stops, trips, stop_times ...)
        import zipfile
        out = {}
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                if n.endswith("/") or not n.lower().endswith((".txt", ".csv")) or len(out) >= MAX_TABLES:
                    continue
                data = z.read(n)
                lines = data[:8192].decode("utf-8-sig", errors="replace").splitlines()
                d = _sniff_lines(lines[0].strip(), lines[1].strip() if len(lines) > 1 else "") if lines else None
                if d:
                    out[Path(n).stem] = _delim_frame(io.BytesIO(data), d)
        return out
    if ext in GEO:
        import geopandas as gpd
        import pyogrio
        out = {}
        for layer, _ in pyogrio.list_layers(path):
            g = gpd.read_file(path, layer=layer)
            df = pd.DataFrame(g.drop(columns="geometry"))
            df.insert(0, "_feature", range(1, len(df) + 1))
            df["_geometry"] = g.geometry.values
            df.attrs["crs"] = g.crs
            out[layer] = df
        return out
    if ext == ".json":
        try:
            obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        except json.JSONDecodeError:
            return {}
        return _json_tables(obj)
    if ext in (".xlsx", ".ods"):
        raw = pd.read_excel(path, sheet_name=None, header=None, engine="odf" if ext == ".ods" else None)
        return {name: _sheet_table(df) for name, df in raw.items() if df.shape[0] > 1 and df.shape[1] > 1}
    if ext == ".sqlite":
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        names = [r[0] for r in con.execute("select name from sqlite_master where type in ('table','view')")]
        out = {}
        for n in names[:MAX_TABLES]:
            df = pd.read_sql(f'select * from "{n}"', con)
            df.insert(0, "_index", range(len(df)))
            out[n] = expand_json_cols(df)
        con.close()
        return out
    return {}


def summary(path: Path, max_chars=900) -> str:
    try:
        ts = tables(str(path))
    except Exception as e:
        return f"(unreadable: {e})"
    if not ts:
        return ""
    parts = []
    for name, df in list(ts.items())[:8]:
        cols = [c for c in df.columns if not c.startswith("_")]
        extra = ""
        if "_geometry" in df.columns:
            crs = df.attrs.get("crs")
            extra = f" CRS {crs.to_string() if crs else '?'};"
        parts.append(f"{'part ' + repr(name) + ': ' if name else ''}{len(df)} rows;{extra} columns {cols[:45]}")
    return " | ".join(parts)[:max_chars]


# ----------------------------------------------------------------------------------------
# querying
def pick_part(ts: dict, part: str):
    if not ts:
        raise QueryError("this file has no tables")
    if part in ts:
        return part
    if re.sub(r"\.(txt|csv)$", "", part, flags=re.I) in ts:  # "stops.txt" names the GTFS part "stops"
        return re.sub(r"\.(txt|csv)$", "", part, flags=re.I)
    if len(ts) == 1 or not part:
        return next(iter(ts))
    m = difflib.get_close_matches(part, list(ts), n=1, cutoff=0.3)
    if m:
        return m[0]
    raise QueryError(f"no part {part!r}; parts are {list(ts)[:20]}")


def pick_col(df: pd.DataFrame, col: str) -> str:
    if col in df.columns:
        return col
    low = {str(c).lower(): c for c in df.columns}
    if str(col).lower() in low:
        return low[str(col).lower()]
    m = difflib.get_close_matches(str(col), [str(c) for c in df.columns], n=1, cutoff=0.6)
    if m:
        return m[0]
    raise QueryError(f"no column {col!r}; columns are {[c for c in df.columns if not str(c).startswith('_')][:50]}")


def _num(v):
    t = str(v).strip()
    if re.fullmatch(r"-?\d+,(\d{1,2}|\d{4,})", t):  # a decimal comma (158,0063), not a thousands separator (1,234)
        t = t.replace(",", ".")
    try:
        return float(t.replace(",", ""))
    except (TypeError, ValueError):
        return None


def fold(x) -> str:
    """Case- and accent-insensitive form of a value ('Résidentiel' == 'residentiel')."""
    t = unicodedata.normalize("NFKD", str(x).strip())
    return "".join(ch for ch in t if not unicodedata.combining(ch)).casefold()


FUNCS = {"max": np.maximum, "min": np.minimum, "abs": np.abs, "round": np.round}


def derive(df: pd.DataFrame, expr: str):
    """A computed column from an arithmetic expression over columns, e.g. 'MT_125 + MT_162 - 1250' or 'max(a - b, 0)'."""
    import ast
    import operator as op
    text, names = str(expr), {}
    for c in sorted((str(c) for c in df.columns), key=len, reverse=True):  # literal column names (may contain spaces)
        if len(c) > 1 and c in text and not re.fullmatch(r"[\d.]+", c):
            key = f"__c{len(names)}"
            text = text.replace(c, key)
            names[key] = c
    text = re.sub(r"`([^`]+)`", lambda m: m.group(1), text)
    ops = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv, ast.Pow: op.pow, ast.USub: op.neg}

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.Name):
            col = names.get(n.id) or pick_col(df, n.id)
            if pd.api.types.is_numeric_dtype(df[col]):
                return pd.to_numeric(df[col], errors="coerce")
            return df[col].map(_num).astype(float)
        if isinstance(n, ast.BinOp) and type(n.op) in ops:
            return ops[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in ops:
            return ops[type(n.op)](ev(n.operand))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in FUNCS:
            args = [ev(a) for a in n.args]
            return FUNCS[n.func.id](*args)
        raise QueryError(f"unsupported expression {expr!r}")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        raise QueryError(f"cannot read expression {expr!r}")
    out = ev(tree)
    return out if isinstance(out, pd.Series) else pd.Series(out, index=df.index)


def resolve_col(df: pd.DataFrame, col: str):
    """(column name, df): a real column, or a computed one added to a copy of df."""
    try:
        return pick_col(df, col), df
    except QueryError:
        if re.search(r"[-+*/()]", str(col)) and re.search(r"[A-Za-z_]", str(col)):
            df = df.copy()
            df[str(col)] = derive(df, col)
            return str(col), df
        raise


def _list(val):
    if isinstance(val, (list, tuple, set)):
        return [str(x) for x in val]
    parts = re.split(r"\s*[|;]\s*", str(val)) if re.search(r"[|;]", str(val)) else re.split(r"\s*,\s*", str(val))
    return [x.strip().strip("'\"") for x in parts if x.strip()]


def _isblank(x):
    return x is None or (isinstance(x, float) and np.isnan(x))


def apply_filters(df, filters, refs=None):
    desc = []
    for f in filters or []:
        col, op, val = f.get("column", ""), f.get("op", "=="), f.get("value")
        col, df = resolve_col(df, col)
        s = df[col]
        numeric = pd.api.types.is_numeric_dtype(s)
        v = _num(val) if numeric and _num(val) is not None else val
        if op in (">", ">=", "<", "<="):
            s, v = (pd.to_numeric(s, errors="coerce") if numeric else s.map(_num).astype(float)), _num(val)
        if op in ("in", "not_in"):
            ref = str(val).strip()
            if ref.startswith("@"):
                if not refs or ref[1:] not in refs:
                    raise QueryError(f"no earlier step named {ref[1:]!r} to take {col} values from")
                other = refs[ref[1:]]
                oc = pick_col(other, col)
                keys = {fold(x) for x in other[oc] if not _isblank(x)}
                shown = f"the {oc} values of the rows selected by step {ref[1:]} ({len(keys)} distinct)"
            else:
                keys = {fold(x) for x in _list(val)}
                shown = str(sorted(keys)[:12])
            m = s.map(lambda x: (not _isblank(x)) and fold(x) in keys)
            if numeric and not ref.startswith("@"):
                nums = {_num(x) for x in _list(val)} - {None}
                m = m | s.isin(nums)
            if op == "not_in":
                m = ~m
            df = df[m.fillna(False).astype(bool)]
            desc.append(f"{col} {'in' if op == 'in' else 'not in'} {shown}")
            continue
        if op == "==":
            m = (s == v) if numeric else (s.map(fold) == fold(v))
        elif op == "!=":
            m = (s != v) if numeric else (s.map(fold) != fold(v))
        elif op == ">":
            m = s > v
        elif op == ">=":
            m = s >= v
        elif op == "<":
            m = s < v
        elif op == "<=":
            m = s <= v
        elif op == "contains":
            m = s.map(lambda x: (not _isblank(x)) and fold(val) in fold(x))
        elif op == "startswith":
            m = s.map(lambda x: (not _isblank(x)) and fold(x).startswith(fold(val)))
        elif op == "isnull":
            m = s.isna() | (s.astype(str).str.strip() == "")
        elif op == "notnull":
            m = s.notna() & (s.astype(str).str.strip() != "")
        else:
            raise QueryError(f"unknown op {op!r}")
        df = df[m.fillna(False)]
        desc.append(f"{col} {op} {'' if op in ('isnull', 'notnull') else val}".strip())
    return df, " and ".join(desc)


def with_measures(df: pd.DataFrame, epsg: str = "") -> pd.DataFrame:
    """Add _area_m2 / _length_m (and _valid) for map tables, in the requested EPSG or a metric default."""
    if "_geometry" not in df.columns or "_area_m2" in df.columns:
        return df
    import geopandas as gpd
    g = gpd.GeoSeries(df["_geometry"].values, crs=df.attrs.get("crs"), index=df.index)
    code = re.sub(r"\D", "", str(epsg or ""))
    if code:
        m = g.to_crs(int(code))
    elif g.crs is not None and not g.crs.is_projected and len(g):
        minx, miny, maxx, maxy = g.total_bounds
        uk = -8.7 < minx and maxx < 2.0 and 49.8 < miny and maxy < 60.9
        m = g.to_crs(27700 if uk else g.estimate_utm_crs())
    else:
        m = g
    df = df.copy()
    df["_area_m2"] = m.area.values
    df["_length_m"] = m.length.values
    df["_valid"] = g.is_valid.values
    df.attrs["metric_crs"] = m.crs.to_string() if m.crs else "?"
    return df


def locator_col(df):
    return next((c for c in ("_line", "_row", "_feature", "_index") if c in df.columns), None)


def clean(v):
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, str) and len(v) > 200:
        return v[:150] + f"...[{len(v)} chars]"
    if isinstance(v, (int, float, str, bool)):
        return v
    return str(v)[:150]


OPERATIONS = ["count", "count_distinct", "sum", "mean", "median", "min", "max", "list", "group_count",
              "group_sum", "group_mean", "duplicates", "value_counts", "row_lookup"]


def run_query(path: Path, step: dict, extra_paths=(), refs=None) -> dict:
    """step: part, filters, operation, column, group_by, epsg. Returns {value, text, loc, rows}.
    extra_paths: more files whose (single or same-named) table is stacked under this one ("combine both layers")."""
    ts = tables(str(path))
    part = pick_part(ts, step.get("part", "") or "")
    df = ts[part]
    if extra_paths:
        frames = [df.assign(_file=path.name)]
        for ep in extra_paths:
            ets = tables(str(ep))
            ep_part = part if part in ets else next(iter(ets))
            frames.append(ets[ep_part].assign(_file=ep.name))
        crs = df.attrs.get("crs")
        df = pd.concat(frames, ignore_index=True, sort=False)
        df.attrs["crs"] = crs
        part = " + ".join([path.name] + [ep.name for ep in extra_paths])
    measure_cols = ("_area_m2", "_length_m", "_valid", "area", "length")
    col_req = step.get("column", "") or ""
    if "_geometry" in df.columns and (step.get("epsg") or any(k in col_req.lower() for k in measure_cols) or
                                      any(any(k in str(f.get("column", "")).lower() for k in measure_cols) for f in step.get("filters") or [])):
        df = with_measures(df, step.get("epsg", ""))
        if col_req.lower() in ("area", "area_m2", "area_ha"):
            col_req = "_area_m2"
        elif col_req.lower() in ("length", "length_m"):
            col_req = "_length_m"
    sub, desc = apply_filters(df, step.get("filters"), refs)
    op = step.get("operation") or "count"
    loc = locator_col(sub)
    where = f" where {desc}" if desc else ""
    scope = f"{('part ' + part + ', ') if part else ''}rows{where}"
    res = {"part": part, "scope": scope, "n": int(len(sub)), "total_rows": int(len(df))}
    if col_req:
        col, sub = resolve_col(sub, col_req)
    else:
        col = None
    if op == "count":
        res.update(value=int(len(sub)), text=f"count of {scope} = {len(sub)} (table has {len(df)} rows)")
    elif op == "count_distinct":
        if not col:
            raise QueryError("count_distinct needs a column")
        s = sub[col].dropna().astype(str).str.strip()
        s = s[s != ""]
        res.update(value=int(s.nunique()), text=f"distinct non-blank values of {col} in {scope} = {s.nunique()} "
                                                 f"(non-blank values: {len(s)}, blank: {len(sub) - len(s)})")
    elif op in ("sum", "mean", "median", "min", "max"):
        if not col:
            raise QueryError(f"{op} needs a column")
        s = pd.to_numeric(sub[col], errors="coerce")
        if s.notna().sum() < sub[col].notna().sum():  # text numbers such as '158,006' or '1 234'
            s = s.where(s.notna(), sub[col].map(_num).astype(float))
        v = getattr(s, op)()
        text = f"{op} of {col} over {scope} = {v:.10g} (numeric values used: {int(s.notna().sum())} of {len(sub)})"
        if op in ("min", "max") and s.notna().any():
            idx = s.idxmax() if op == "max" else s.idxmin()
            ties = sub[s == v]
            text += f"; {len(ties)} row(s) have this value"
            res["rows"] = [{k: clean(x) for k, x in r.items() if k != "_geometry"} for r in ties.head(5).to_dict("records")]
            if loc:
                text += f", at {loc[1:]} {', '.join(str(x) for x in ties[loc].head(5))}"
        if col == "_area_m2":
            text += f" (= {v / 10000:.6g} ha, CRS {df.attrs.get('metric_crs', '?')})"
        res.update(value=None if pd.isna(v) else float(v), text=text)
    elif op in ("group_count", "group_sum", "group_mean", "value_counts"):
        gb = pick_col(sub, step.get("group_by") or col_req)
        if op in ("group_count", "value_counts"):
            vc = sub[gb].fillna("(blank)").astype(str).value_counts()
        else:
            if not col:
                raise QueryError(f"{op} needs a column")
            g = pd.to_numeric(sub[col], errors="coerce").groupby(sub[gb].fillna("(blank)").astype(str))
            vc = (g.sum() if op == "group_sum" else g.mean()).sort_values(ascending=False)
        top = ", ".join(f"{k}: {v:.10g}" if isinstance(v, float) else f"{k}: {v}" for k, v in vc.head(25).items())
        res.update(value=float(vc.iloc[0]) if len(vc) else None,
                   text=f"{op} by {gb} over {scope} ({len(vc)} groups, {len(sub)} rows): {top}" + (" ..." if len(vc) > 25 else ""))
    elif op == "duplicates":
        if not col:
            raise QueryError("duplicates needs a column")
        s = sub[col].dropna().astype(str).str.strip()
        dup = s[s.duplicated(keep=False)]
        res.update(value=int(dup.nunique()), text=f"{col} in {scope}: {len(s)} non-blank values, {s.nunique()} distinct, "
                                                   f"{dup.nunique()} values occur more than once ({len(dup)} rows)"
                                                   + (f", e.g. {sorted(set(dup))[:6]}" if len(dup) else ""))
    elif op in ("list", "row_lookup"):
        cols = [c for c in sub.columns if c != "_geometry"]
        if "_geometry" in sub.columns:
            sub = with_measures(sub, step.get("epsg", ""))
            cols = [c for c in sub.columns if c != "_geometry"]
        rows = [{k: clean(v) for k, v in r.items() if clean(v) not in (None, "")} for r in sub[cols].head(8).to_dict("records")]
        res.update(value=int(len(sub)), rows=rows,
                   text=f"{len(sub)} row(s) {scope}: " + json.dumps(rows, ensure_ascii=False, default=str)[:1800])
    else:
        raise QueryError(f"unknown operation {op!r}; use one of {OPERATIONS}")
    if loc and len(sub) and op not in ("list", "row_lookup") and len(sub) <= 6:
        res["text"] += f" [{loc[1:]}s: {', '.join(str(x) for x in sub[loc].tolist())}]"
    res["_sub"] = sub
    return res
