"""Turn each source file into small text chunks, each tagged with a citable locator.

A chunk is {"sid", "loc", "text"}. Locators follow the style of the Train evidence:
"sheet Tulokset, row 9", "page 4", "line 120", "feature reference=TPO453".
Chunks are cached under cache/chunks/<SRC_ID>.json so each file is parsed only once.
"""
from __future__ import annotations

import csv
import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache" / "chunks"
MAX_CHUNKS = 4000          # per source; large tables are sampled, not fully indexed
MAX_CELL = 80              # characters kept per cell
ROWS_PER_CHUNK = 1         # spreadsheet rows per chunk (rows carry the cell refs)


def col_letter(i: int) -> str:
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def _cell(v) -> str:
    if v is None:
        return ""
    s = str(v).strip()
    if s.lower() == "nan":
        return ""
    return s[:MAX_CELL]


def _num(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return v
    try:
        return float(str(v).replace(",", ""))
    except ValueError:
        return None


def _fmt(v) -> str:
    """Cell value as text; floats shortened to 10 significant digits."""
    n = _num(v)
    if n is not None and isinstance(v, float):
        if n != n:  # NaN = empty cell
            return ""
        return format(n, ".10g")
    return _cell(v)


def _is_header(row) -> bool:
    """A heading row: several cells, mostly text labels or year numbers."""
    vals = [v for v in row if _cell(v)]
    if len(vals) < 3:
        return False
    labelish = 0
    for v in vals:
        n = _num(v)
        if n is None or (float(n).is_integer() and 1900 <= n <= 2100):
            labelish += 1
    return labelish / len(vals) >= 0.8


def _table_chunks(sid, prefix, rows, start_line=1):
    """rows: list of lists. One chunk per row; each cell is written as
    REF[column heading]=value, using the most recent heading row above it."""
    out = []
    header = None
    for ri, row in enumerate(rows):
        n = ri + start_line
        cells = [(ci, _fmt(v)) for ci, v in enumerate(row)]
        cells = [(ci, v) for ci, v in cells if v]
        if not cells:
            continue
        if _is_header(row):
            header = row
            body = "HEADINGS: " + "; ".join(f"{col_letter(ci)}{n}={v}" for ci, v in cells)
        else:
            parts = []
            for ci, v in cells:
                h = _fmt(header[ci]) if header is not None and ci < len(header) else ""
                h = f"[{h[:40]}]" if h and ci > 0 else ""
                parts.append(f"{col_letter(ci)}{n}{h}={v}")
            body = "; ".join(parts)
        out.append({"sid": sid, "loc": f"{prefix}row {n}", "text": body})
        if len(out) >= MAX_CHUNKS:
            break
    return out


def read_xlsx(sid, path):
    import openpyxl
    out = []
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    for ws in wb.worksheets:
        rows = [list(r) for r in ws.iter_rows(values_only=True)]
        out += _table_chunks(sid, f"sheet {ws.title}, ", rows)
    return out


def read_ods(sid, path):
    import pandas as pd
    out = []
    sheets = pd.read_excel(path, sheet_name=None, header=None, engine="odf")
    for name, df in sheets.items():
        out += _table_chunks(sid, f"sheet {name}, ", df.values.tolist())
    return out


def _csv_delim(path) -> str:
    """The file's delimiter (';', tab, '|' or ','): a ';' CSV read with ',' splits at decimal commas or coordinates
    ("50.95, 1.85") instead of at its columns, and the later columns (IDs) never reach the index."""
    try:
        from dataengine import _sniff_delim  # imported here: dataengine imports this module
        return _sniff_delim(path) or ","
    except Exception:
        try:
            with open(path, encoding="utf-8-sig", errors="replace") as f:
                return csv.Sniffer().sniff(f.read(20000), delimiters=",;\t|").delimiter
        except Exception:
            return ","


def read_csv(sid, path):
    out = []
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
        reader = csv.reader(f, delimiter=_csv_delim(path))
        header = next(reader, [])
        out.append({"sid": sid, "loc": "line 1 (header)", "text": "COLUMNS: " + ", ".join(header)})
        for i, row in enumerate(reader, start=2):
            pairs = "; ".join(f"{h}={_cell(v)}" for h, v in zip(header, row) if _cell(v))
            out.append({"sid": sid, "loc": f"line {i}", "text": pairs})
            if len(out) >= MAX_CHUNKS:
                out.append({"sid": sid, "loc": "note", "text": f"File truncated in index after line {i}; use code for full-table questions."})
                break
    return out


def _page_number_offsets(texts: list[str]) -> set[int]:
    """Running page labels: a lone 1-3 digit number at the start or end of a page whose value is the physical page
    index minus the same offset on several pages (printed page 6 on physical page 8) is a label, not content."""
    from collections import Counter
    cand = Counter()
    for i, t in enumerate(texts, start=1):
        for m in (re.match(r"(\d{1,3})\s", t), re.search(r"\s(\d{1,3})$", t)):
            if m:
                cand[i - int(m.group(1))] += 1
    return {o for o, n in cand.items() if n >= 3 and n >= len(texts) // 5}


def _strip_page_number(t: str, i: int, offsets: set[int]) -> str:
    m = re.match(r"(\d{1,3})\s", t)
    if m and i - int(m.group(1)) in offsets:
        t = t[m.end():]
    m = re.search(r"\s(\d{1,3})$", t)
    if m and i - int(m.group(1)) in offsets:
        t = t[:m.start()]
    return t


TABLE_CAPTION = re.compile(r"^\s*(Table\s+[A-Z]?\d+(?:\.\d+)?[a-z]?)\b[.:]?\s*(.*)$")
TABLE_END = re.compile(r"^\s*(?:Source|Sources|Note|Notes|https?://|PLOS|Fig(?:ure)?\.?\s+\d|Table\s+[A-Z]?\d)", re.I)


def _cells(line: str) -> list[tuple[int, int, str]]:
    """Cells of a layout-mode text line: runs of text separated by 3 or more spaces, with their start/end columns."""
    return [(m.start(), m.end(), m.group(0)) for m in re.finditer(r"\S+(?: {1,2}\S+)*", line)]


def _assign(cells, heads) -> list[int]:
    """Column index for each cell, in order and one cell per column, minimising the distance between the cell and the
    heading (left edge, right edge or centre: headings and values may be left-, right- or centre-aligned)."""
    n, m = len(cells), len(heads)
    if n > m:
        return []
    def cost(c, h):
        return min(abs(c[0] - h[0]), abs(c[1] - h[1]), abs((c[0] + c[1]) / 2 - (h[0] + h[1]) / 2))
    INF = float("inf")
    best = [[INF] * (m + 1) for _ in range(n + 1)]
    back = [[-1] * (m + 1) for _ in range(n + 1)]
    for j in range(m + 1):
        best[0][j] = 0
    for i in range(1, n + 1):
        for j in range(i, m + 1):
            # cell i-1 placed in column j-1, or column j-1 left empty
            a = best[i - 1][j - 1] + cost(cells[i - 1], heads[j - 1])
            b = best[i][j - 1]
            best[i][j], back[i][j] = (a, 1) if a <= b else (b, 0)
    out, i, j = [], n, m
    while i > 0:
        if back[i][j] == 1:
            out.append(j - 1)
            i -= 1
        j -= 1
    return out[::-1]


def _open(cell: str) -> bool:
    return cell.count("[") > cell.count("]") or cell.count("(") > cell.count(")")


def _resolve_unchanged(row: list[str]) -> list[str]:
    """In an old-vs-new comparison table, 'Spatial resolution: unchanged' means the earlier column's value still
    applies: write it out ("unchanged (= 5 km)") so the two columns cannot be confused."""
    out = list(row)
    for j, v in enumerate(row):
        m = re.fullmatch(r"(?:(.{2,60}?):\s*)?(unchanged|same|idem|no change)\.?", v.strip(), re.I)
        if not m or j == 0:
            continue
        key = m.group(1)
        for prev in reversed(row[1:j]):
            if key:
                pm = re.fullmatch(re.escape(key) + r":\s*(.+)", prev.strip(), re.I)
                if pm and not re.fullmatch(r"(unchanged|same|idem|no change)\.?", pm.group(1).strip(), re.I):
                    out[j] = f"{v.strip()} (= {pm.group(1).strip()})"
                    break
            elif prev.strip():
                out[j] = f"{v.strip()} (= {prev.strip()})"
                break
    return out


def _layout_tables(layout: str) -> list[tuple[str, list[str], list[list[str]]]]:
    """Tables on a page read in pypdf's layout mode (columns kept apart by spaces): (caption, headings, rows). Plain
    extraction runs every cell of a row together, so a value cannot be told from its neighbour's column."""
    lines = layout.splitlines()
    tables = []
    i = 0
    while i < len(lines):
        cap = TABLE_CAPTION.match(lines[i])
        if not cap:
            i += 1
            continue
        caption = (cap.group(1) + ". " + cap.group(2).strip()).strip()
        # the heading line: the first line after the (possibly wrapped) caption with 3+ cells, mostly words
        j, head = i + 1, None
        while j < len(lines) and j <= i + 6:
            cs = _cells(lines[j])
            if len(cs) >= 3 and sum(bool(re.fullmatch(r"[\d.,%\[\]()–\-]+", c[2])) for c in cs) <= len(cs) // 3:
                head = cs
                break
            if cs and len(cs) <= 2:
                caption += " " + " ".join(c[2] for c in cs)
            j += 1
        if head is None:
            i += 1
            continue
        heads = [c[2] for c in head]
        rows, line_of, blank = [], [], 0
        k = j + 1
        while k < len(lines):
            line = lines[k]
            if not line.strip():
                blank += 1
                if blank >= 3 and rows:
                    break
                k += 1
                continue
            blank = 0
            if TABLE_END.match(line) or TABLE_CAPTION.match(line):
                break
            cs = _cells(line)
            cols = _assign(cs, head)
            if not cols:
                k += 1
                continue
            cells = [""] * len(heads)
            for c, col in zip(cs, cols):
                cells[col] = c[2]
            prev = rows[-1] if rows else None
            # a wrapped value ("35.35[30.32–" / "37.52]") continues the row above
            closing = [v for v in cells if v and v.count("]") > v.count("[")]
            if prev and any(_open(v) for v in prev) and len(closing) >= max(1, len([v for v in cells if v]) // 2):
                for col, v in enumerate(cells):
                    if v:
                        prev[col] = (prev[col] + ("" if prev[col].endswith(("–", "-", "[")) else " ") + v).strip()
                k += 1
                continue
            rows.append(cells)
            line_of.append(k)
            k += 1
        # a group label written on several lines of the first column ("Solar radiation" / "(satellite)") is one label
        if rows and sum(1 for r in rows if not r[0]) >= 0.3 * len(rows):
            r = 0
            while r < len(rows):
                s = r
                while r + 1 < len(rows) and rows[r + 1][0] and rows[s][0] and line_of[r + 1] == line_of[r] + 1:
                    r += 1
                if r > s:
                    label = " ".join(rows[x][0] for x in range(s, r + 1))
                    for x in range(s, r + 1):
                        rows[x][0] = label
                r += 1
        rows = [_resolve_unchanged(r) for r in rows if any(r)]
        if sum(1 for r in rows if sum(1 for v in r if v) >= 2) >= 2:
            tables.append((caption[:600], heads, rows))
        i = k
    return tables


def _table_chunks_pdf(sid: str, page: int, layout: str) -> list[dict]:
    """Table rows with every cell labelled by its column heading, e.g. "County Name=Wajir | Scenario 7=24.21[21.47–27.23]",
    in chunks of about 1,300 characters that each repeat the caption."""
    out = []
    for caption, heads, rows in _layout_tables(layout):
        head = f"TABLE ROWS ({caption}):"
        buf = []
        for r in rows:
            line = " | ".join(f"{h}={v}" for h, v in zip(heads, r) if v)
            if buf and len(head) + sum(len(x) + 1 for x in buf) + len(line) > 1300:
                out.append({"sid": sid, "loc": f"page {page}", "text": head + "\n" + "\n".join(buf)})
                buf = []
            buf.append(line)
        if buf:
            out.append({"sid": sid, "loc": f"page {page}", "text": head + "\n" + "\n".join(buf)})
    return out


def read_pdf(sid, path):
    from pypdf import PdfReader
    out = []
    pages = PdfReader(path).pages
    texts = [re.sub(r"\s+", " ", p.extract_text() or "").strip() for p in pages]
    offsets = _page_number_offsets(texts)
    texts = [_strip_page_number(t, i, offsets) for i, t in enumerate(texts, start=1)]
    for i, (p, text) in enumerate(zip(pages, texts), start=1):
        page_chunks = [{"sid": sid, "loc": f"page {i}", "text": text[j:j + 1400]} for j in range(0, len(text), 1200)]
        # a sentence that runs over the page break ("870,000 tweets, of which" / "45,000 were reports ...") is kept
        # whole: the page's last chunk also carries the next page's text up to its first sentence end
        nxt = texts[i] if i < len(texts) else ""
        if page_chunks and nxt and not re.search(r"[.!?:;\"”’)]$", text):
            m = re.search(r"[.!?](?=\s|$)", nxt[:300])
            if m:
                page_chunks[-1]["text"] += f" [page {i + 1}] " + nxt[:m.end()]
        out += page_chunks
        if re.search(r"\bTable\s+[A-Z]?\d", text):
            try:
                out += _table_chunks_pdf(sid, i, p.extract_text(extraction_mode="layout") or "")
            except Exception:
                pass
    return out


def read_docx(sid, path):
    import docx
    d = docx.Document(path)
    out = []
    for i, para in enumerate(d.paragraphs, start=1):
        if para.text.strip():
            out.append({"sid": sid, "loc": f"paragraph {i}", "text": para.text.strip()})
    for ti, t in enumerate(d.tables, start=1):
        for ri, row in enumerate(t.rows, start=1):
            out.append({"sid": sid, "loc": f"table {ti}, row {ri}",
                        "text": " | ".join(c.text.strip() for c in row.cells)})
    return out


def read_text(sid, path):
    raw = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix.lower() in (".xml", ".gml"):
        # keep each element's own identifier (<StopPlace id="FR:...:LOC">, <QuayRef ref="...">): record IDs are
        # what matching/coverage questions are about, and stripping the tag would drop them
        raw = re.sub(r"<([A-Za-z][\w:.-]*)[^>]*?\s(id|ref)=\"([^\"]*)\"[^>]*>", r" \1 \2=\3 ", raw)
    if path.suffix.lower() in (".html", ".xml", ".gml", ".xsd"):
        raw = re.sub(r"<[^>]+>", " ", raw)
    lines = raw.splitlines()
    out, buf, start = [], [], 1
    for i, line in enumerate(lines, start=1):
        if not buf:
            start = i
        buf.append(line)
        if sum(len(x) for x in buf) > 900 or i == len(lines):
            text = re.sub(r"[ \t]+", " ", "\n".join(buf)).strip()
            if text:
                out.append({"sid": sid, "loc": f"lines {start}-{i}", "text": text})
            buf = []
            if len(out) >= MAX_CHUNKS:
                break
    return out


def read_geo(sid, path):
    import geopandas as gpd
    import pyogrio
    out = []
    layers = [l[0] for l in pyogrio.list_layers(path)]
    for layer in layers:
        gdf = gpd.read_file(path, layer=layer, max_features=MAX_CHUNKS)
        crs = gdf.crs.to_string() if gdf.crs else "unknown"
        metric = None  # geometry in metres, for area/length when the native CRS is geographic
        if gdf.crs is not None and not gdf.crs.is_projected and len(gdf):
            try:
                minx, miny, maxx, maxy = gdf.total_bounds
                uk = -8.7 < minx and maxx < 2.0 and 49.8 < miny and maxy < 60.9
                metric = gdf.geometry.to_crs(27700 if uk else gdf.estimate_utm_crs())
            except Exception:
                metric = None
        out.append({"sid": sid, "loc": f"layer {layer}",
                    "text": f"Layer {layer}: CRS {crs}; columns {list(gdf.columns)}; features indexed {len(gdf)}"})
        for i, row in gdf.iterrows():
            props = {k: _cell(v) for k, v in row.items() if k != "geometry" and _cell(v)}
            geom = row.geometry
            gdesc = ""
            if geom is not None:
                gdesc = f"; geometry {geom.geom_type}"
                g = geom if (gdf.crs is not None and gdf.crs.is_projected) else (metric.loc[i] if metric is not None else None)
                if g is not None and g.area:
                    gdesc += f"; area {g.area:.2f} m2 = {g.area / 10000:.4f} ha; valid={geom.is_valid}"
                elif g is not None and g.length:
                    gdesc += f"; length {g.length:.2f} m"
            key = next((f"{k}={props[k]}" for k in ("reference", "id", "ID", "fid", "name") if k in props), f"#{i}")
            out.append({"sid": sid, "loc": f"layer {layer}, feature {key}",
                        "text": "; ".join(f"{k}={v}" for k, v in props.items()) + gdesc})
    return out


def read_zip(sid, path):
    out = []
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        out.append({"sid": sid, "loc": "archive listing", "text": "Archive members: " + ", ".join(names[:200])})
        for n in names[:40]:  # table-like members: their columns, size and first rows (e.g. a GTFS feed)
            if not n.lower().endswith((".txt", ".csv")):
                continue
            lines = z.read(n).decode("utf-8-sig", errors="replace").splitlines()
            out.append({"sid": sid, "loc": f"member {n}",
                        "text": f"{n}: {max(len(lines) - 1, 0)} rows; columns {lines[0] if lines else ''}; first rows: "
                                + " / ".join(lines[1:4])})
    return out


def read_meta(sid, path):
    return [{"sid": sid, "loc": "file", "text": f"Binary file {path.name} ({path.stat().st_size} bytes); not text-indexed."}]


READERS = {
    ".xlsx": read_xlsx, ".ods": read_ods, ".csv": read_csv, ".pdf": read_pdf, ".docx": read_docx,
    ".txt": read_text, ".md": read_text, ".html": read_text, ".xml": read_text, ".xsd": read_text,
    ".json": read_text, ".ifc": read_text,
    ".geojson": read_geo, ".gpkg": read_geo, ".gml": read_geo,
    ".zip": read_zip,
}


# bump a reader's version when its output changes: the chunk cache file name carries it, so stale chunks are not reused
READER_VERSION = {".pdf": 2, ".csv": 2, ".xml": 2, ".gml": 2}  # .gml: its read_text fallback keeps ids now


def chunks_for(sid: str, file: str) -> list[dict]:
    CACHE.mkdir(parents=True, exist_ok=True)
    v = READER_VERSION.get(Path(file).suffix.lower(), 1)
    cache = CACHE / (f"{sid}.json" if v == 1 else f"{sid}.v{v}.json")
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    path = ROOT / file
    reader = READERS.get(path.suffix.lower(), read_meta)
    try:
        chunks = reader(sid, path)
    except Exception as e:  # fall back to plain text so one bad file never stops the run
        try:
            chunks = read_text(sid, path)
        except Exception:
            chunks = [{"sid": sid, "loc": "file", "text": f"Could not parse {path.name}: {e}"}]
    cache.write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    return chunks
