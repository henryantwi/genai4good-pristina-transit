"""Host functions the model's sandboxed (Monty) code can call.

They run in the real Python process with pandas/geopandas and return plain
lists/dicts/numbers, which Monty can receive. Each instance is bound to the
sources of ONE question, so the model's code can only read those files.
Every function also records what it touched, so evidence can be filled in.
"""
from __future__ import annotations

import datetime
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

from readers import ROOT, _fmt, chunks_for, col_letter

MAX_ROWS = 300  # rows returned to the sandbox per call (counts are always exact)
OPS = {"==", "!=", ">", ">=", "<", "<=", "contains", "startswith", "in", "isnull", "notnull"}


def _clean(v):
    """Convert pandas/numpy values to plain Python values Monty can accept."""
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, str) and len(v) > 300:  # WKT geometries etc. would flood the model's context
        return v[:120] + f"...[{len(v)} chars truncated]"
    if isinstance(v, (int, float, str, bool)):
        return v
    if isinstance(v, pd.Timestamp):
        return v.to_pydatetime()
    return str(v)


@lru_cache(maxsize=8)
def _csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False, encoding_errors="replace")
    df.insert(0, "_line", range(2, len(df) + 2))  # CSV line number (line 1 = header)
    return df


@lru_cache(maxsize=16)
def _sheets(path: str) -> dict:
    engine = "odf" if path.lower().endswith(".ods") else None
    return pd.read_excel(path, sheet_name=None, header=None, engine=engine)


@lru_cache(maxsize=8)
def _geo(path: str, layer: str | None):
    import geopandas as gpd
    return gpd.read_file(path, layer=layer) if layer else gpd.read_file(path)


def _apply(df: pd.DataFrame, conditions) -> pd.DataFrame:
    for cond in conditions or []:
        col, op, *rest = list(cond) + [None]
        val = rest[0]
        if col not in df.columns:
            raise KeyError(f"unknown column {col!r}; columns are {list(df.columns)[:60]}")
        if op not in OPS:
            raise ValueError(f"op must be one of {sorted(OPS)}")
        s = df[col]
        if op in (">", ">=", "<", "<=") or (op in ("==", "!=") and isinstance(val, (int, float))):
            s = pd.to_numeric(s, errors="coerce")
        if op == "==":
            m = s == val
        elif op == "!=":
            m = s != val
        elif op == ">":
            m = s > val
        elif op == ">=":
            m = s >= val
        elif op == "<":
            m = s < val
        elif op == "<=":
            m = s <= val
        elif op == "contains":
            m = s.astype(str).str.contains(str(val), case=False, regex=False, na=False)
        elif op == "startswith":
            m = s.astype(str).str.startswith(str(val), na=False)
        elif op == "in":
            m = s.isin(list(val))
        elif op == "isnull":
            m = s.isna()
        else:
            m = s.notna()
        df = df[m]
    return df


class Tools:
    def __init__(self, source_ids: list[str], manifest: dict):
        self.manifest = {s: manifest[s] for s in source_ids if s in manifest}
        self.touched: list[tuple[str, str]] = []  # (source_id, locator)

    # -- helpers -----------------------------------------------------------
    def _path(self, sid: str) -> Path:
        if sid not in self.manifest:
            raise KeyError(f"{sid!r} is not a source of this question; use list_files()")
        return ROOT / self.manifest[sid]["File"]

    def _note(self, sid, loc):
        if (sid, loc) not in self.touched:
            self.touched.append((sid, loc))

    # -- functions exposed to the sandbox ---------------------------------
    def list_files(self) -> list:
        """[{source_id, file, type}] for this question's sources."""
        return [{"source_id": s, "file": m["Original_File"], "type": Path(m["Original_File"]).suffix.lstrip(".")}
                for s, m in self.manifest.items()]

    def describe(self, source_id: str) -> str:
        """Structure of one file: sheets, columns, layers/CRS, row counts, a few sample rows."""
        p = self._path(source_id)
        ext = p.suffix.lower()
        if ext in (".xlsx", ".ods"):
            out = []
            for name, df in _sheets(str(p)).items():
                out.append(f"sheet {name!r}: {df.shape[0]} rows x {df.shape[1]} cols")
                for i in range(min(10, len(df))):
                    cells = [f"{col_letter(j)}{i + 1}={_fmt(v)}" for j, v in enumerate(df.iloc[i]) if _fmt(v)]
                    if cells:
                        out.append("  " + "; ".join(cells)[:300])
            return "\n".join(out)[:6000]
        if ext == ".csv":
            df = _csv(str(p))
            head = df.head(3).to_dict("records")
            return f"CSV {len(df)} data rows; columns: {list(df.columns)}\nsample: {head}"[:4000]
        if ext in (".geojson", ".gpkg", ".gml"):
            import pyogrio
            out = []
            for layer, _ in pyogrio.list_layers(p):
                g = _geo(str(p), layer)
                out.append(f"layer {layer!r}: {len(g)} features, CRS {g.crs}, columns {list(g.columns)}; "
                           f"sample {g.drop(columns='geometry').head(2).to_dict('records')}")
            return "\n".join(out)[:4000]
        ch = chunks_for(source_id, self.manifest[source_id]["File"])
        return f"{ext} file with {len(ch)} text chunks; start: {ch[0]['text'][:600] if ch else ''}"

    def read_sheet(self, source_id: str, sheet: str, first_row: int = 1, last_row: int = 200) -> list:
        """Spreadsheet rows as [{"row": n, "cells": {"A": v, "B": v, ...}}] (1-based rows, Excel letters)."""
        p = self._path(source_id)
        sheets = _sheets(str(p))
        if sheet not in sheets:
            raise KeyError(f"no sheet {sheet!r}; sheets are {list(sheets)}")
        df = sheets[sheet]
        rows = []
        for i in range(max(0, first_row - 1), min(len(df), last_row)):
            cells = {col_letter(j): _clean(v) for j, v in enumerate(df.iloc[i]) if _clean(v) is not None}
            if cells:
                rows.append({"row": i + 1, "cells": cells})
        self._note(source_id, f"sheet {sheet}, rows {first_row}-{min(len(df), last_row)}")
        return rows

    def cell(self, source_id: str, sheet: str, ref: str):
        """One cell value, e.g. cell(sid, "Tulokset", "AA9")."""
        m = re.fullmatch(r"([A-Z]+)(\d+)", ref.upper())
        if not m:
            raise ValueError("ref must look like AA9")
        col = 0
        for ch in m.group(1):
            col = col * 26 + ord(ch) - 64
        df = _sheets(str(self._path(source_id)))[sheet]
        self._note(source_id, f"sheet {sheet}, cell {ref.upper()}")
        return _clean(df.iat[int(m.group(2)) - 1, col - 1])

    def find_cells(self, source_id: str, text: str, sheet: str | None = None) -> list:
        """Cells whose text contains `text` (case-insensitive): [{"sheet","ref","value"}]."""
        out = []
        for name, df in _sheets(str(self._path(source_id))).items():
            if sheet and name != sheet:
                continue
            for i in range(len(df)):
                for j, v in enumerate(df.iloc[i]):
                    if v is not None and text.lower() in str(v).lower():
                        out.append({"sheet": name, "ref": f"{col_letter(j)}{i + 1}", "value": _clean(v)})
        return out[:100]

    def query_rows(self, source_id: str, conditions: list | None = None, columns: list | None = None,
                   layer: str | None = None, limit: int = 50) -> dict:
        """Filter a CSV or map layer. conditions: [[column, op, value], ...] with op in
        == != > >= < <= contains startswith in isnull notnull. Returns {"count": exact, "rows": first `limit`}.
        CSV rows carry _line (file line number). Map rows carry _area_m2, _length_m, _valid, _geom_type
        computed in metres (native CRS if projected, else British National Grid for UK data or local UTM)."""
        p = self._path(source_id)
        ext = p.suffix.lower()
        if ext == ".csv":
            df = _csv(str(p))
            loc_name = "line"
        elif ext in (".geojson", ".gpkg", ".gml"):
            df = self._geo_frame(source_id, layer)
            loc_name = "feature"
        else:
            raise ValueError("query_rows works on CSV and map files; use read_sheet for spreadsheets")
        sub = _apply(df, conditions)
        cols = ["_line"] + list(columns) if (columns and "_line" in df.columns) else columns
        view = sub[cols] if cols else sub
        rows = [{k: _clean(v) for k, v in r.items()} for r in view.head(min(limit, MAX_ROWS)).to_dict("records")]
        cond_txt = ", ".join(f"{c[0]} {c[1]} {c[2] if len(c) > 2 else ''}".strip() for c in (conditions or []))
        self._note(source_id, f"{loc_name}s where {cond_txt}" if cond_txt else f"all {loc_name}s")
        return {"count": int(len(sub)), "rows": rows}

    def column_values(self, source_id: str, column: str, layer: str | None = None) -> list:
        """All values of one column (CSV or map layer), in file order."""
        p = self._path(source_id)
        df = _csv(str(p)) if p.suffix.lower() == ".csv" else self._geo_frame(source_id, layer)
        self._note(source_id, f"column {column}")
        return [_clean(v) for v in df[column].tolist()]

    def _geo_frame(self, source_id, layer):
        p = self._path(source_id)
        g = _geo(str(p), layer)
        key = (source_id, layer)
        if not hasattr(self, "_geo_cache"):
            self._geo_cache = {}
        if key not in self._geo_cache:
            metric = g.geometry
            if g.crs is not None and not g.crs.is_projected and len(g):
                minx, miny, maxx, maxy = g.total_bounds
                uk = -8.7 < minx and maxx < 2.0 and 49.8 < miny and maxy < 60.9
                metric = g.geometry.to_crs(27700 if uk else g.estimate_utm_crs())
            df = pd.DataFrame(g.drop(columns="geometry"))
            df["_area_m2"] = metric.area.values
            df["_length_m"] = metric.length.values
            df["_valid"] = g.geometry.is_valid.values
            df["_geom_type"] = g.geometry.geom_type.values
            self._geo_cache[key] = df
        return self._geo_cache[key]

    def search(self, query: str, source_id: str | None = None, k: int = 5) -> list:
        """Keyword search over text chunks (PDF pages, docs, guides): [{"source_id","locator","text"}]."""
        from rank_bm25 import BM25Okapi
        from pipeline import tokens
        sids = [source_id] if source_id else list(self.manifest)
        chunks = []
        for s in sids:
            chunks += chunks_for(s, self.manifest[s]["File"])
        if not chunks:
            return []
        bm = BM25Okapi([tokens(c["loc"] + " " + c["text"]) for c in chunks])
        sc = bm.get_scores(tokens(query))
        top = sorted(range(len(chunks)), key=lambda i: -sc[i])[:k]
        return [{"source_id": chunks[i]["sid"], "locator": chunks[i]["loc"], "text": chunks[i]["text"][:1200]} for i in top]

    # --- exact calculators, so the model never does arithmetic in its head ---
    @staticmethod
    def _date(v):
        if isinstance(v, datetime.datetime):
            return v.date()
        if isinstance(v, datetime.date):
            return v
        s = str(v).strip()
        if re.match(r"\d{4}-\d\d-\d\d[T ]", s):
            s = s[:10]
        for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d %B %Y", "%d %b %Y", "%B %d, %Y", "%Y/%m/%d"):
            try:
                return datetime.datetime.strptime(s, fmt).date()
            except ValueError:
                continue
        try:
            return pd.to_datetime(s, dayfirst=True).date()
        except Exception:
            raise ValueError(f"cannot read date {v!r}")

    def days_between(self, start, end) -> int:
        """Calendar days from start to end, excluding the starting day (end - start)."""
        return (self._date(end) - self._date(start)).days

    @staticmethod
    def pct_change(old, new, digits: int = 2) -> dict:
        old, new = float(old), float(new)
        return {"change": round(new - old, digits), "percent": round((new - old) / old * 100, digits)}

    @staticmethod
    def share(part, whole, digits: int = 2) -> float:
        """part as a percentage of whole."""
        return round(float(part) / float(whole) * 100, digits)

    def functions(self) -> dict:
        return {name: getattr(self, name) for name in
                ("list_files", "describe", "read_sheet", "cell", "find_cells", "query_rows", "column_values", "search",
                 "days_between", "pct_change", "share")}


TOOL_DOC = """Functions available inside run_python (call them directly; no imports needed for them):
- list_files() -> [{"source_id","file","type"}]
- describe(source_id) -> str: sheets/columns/layers/CRS/row counts and sample rows
- read_sheet(source_id, sheet, first_row=1, last_row=200) -> [{"row": 9, "cells": {"A": "Total", "AA": 20759.3}}]
- cell(source_id, sheet, "AA9") -> value
- find_cells(source_id, text, sheet=None) -> [{"sheet","ref","value"}]  (find row/column labels)
- query_rows(source_id, conditions=[["col", ">=", 3.5], ...], columns=None, layer=None, limit=50) -> {"count": exact_count, "rows": [...]}
    ops: == != > >= < <= contains startswith in isnull notnull. CSV rows have _line; map rows have _area_m2, _length_m, _valid, _geom_type (metres).
- column_values(source_id, column, layer=None) -> list of all values
- search(query, source_id=None, k=5) -> [{"source_id","locator","text"}]  (text/PDF passages)
- days_between(start, end) -> int calendar days, excluding the starting day (accepts "2018-04-20", "20/04/2018", "20 April 2018")
- pct_change(old, new, digits=2) -> {"change": new-old, "percent": % change}
- share(part, whole, digits=2) -> part as % of whole
ALWAYS use these three for date gaps, changes and percentages instead of computing by hand.
Standard modules available: datetime, math, statistics, re, json, collections, itertools. No pandas/numpy/files.
Use print() to show results; the last expression is also returned."""
