"""Plan-and-execute mode: the model fills in a form, Python does the work.

Per question:
  1. PLAN (1 call, up to 2 on a retry): the model picks one task from a fixed menu and
     fills in its arguments. Ollama's `format` forces the reply to match a JSON schema,
     so the model cannot call open(), import pandas, or invent functions.
  2. EXECUTE (no model): Python reads the exact cells/rows, does every calculation,
     and records where each value came from (those locators become the evidence).
  3. WRITE (1 call): the model turns the computed facts into 1-4 sentences.
The "text" task (or any failure) falls back to the retrieval pipeline in pipeline.ask.

Budget: at most 4 model calls and ~2,500 generated tokens per question (limit 15 / 12,000).
"""
from __future__ import annotations

import difflib
import json
import os
import re
import unicodedata

import dataengine
import vote
from pipeline import MODEL, NUM, SEED, answer_text, api, ask, format_evidence, retrieve, salvage_answer, tokens
from readers import _fmt, _is_header, chunks_for, col_letter
from tools import Tools, _clean, _csv, _geo, _sheets

NUM_CTX = int(os.getenv("QA_PLAN_CTX", "8192"))
THINK_WRITE = os.getenv("QA_THINK", "off") != "off"
WRITE_V2 = os.getenv("QA_WRITE_V2", "on") != "off"
SHEET_MAP_CHARS = 2600
EXCERPT_CHARS = 2500
REPAIR = os.getenv("QA_REPAIR", "on") != "off"  # re-plan once when some plan steps failed (review finding F1)
FIELDDEFS = os.getenv("QA_FIELDDEFS", "off") != "off"  # REJECTED 13 Dec (judged 0 better / 6 worse / 1 tie); documentation definitions of fields the question names (qa/fielddefs.py)
DATA_EXT = (".csv", ".xlsx", ".ods", ".geojson", ".gpkg", ".gml", ".json", ".sqlite", ".zip", ".txt")
OPS = ["==", "!=", ">", ">=", "<", "<=", "contains", "startswith", "isnull", "notnull", "in", "not_in"]
CALC_OPS = ["change", "pct_change", "percent_of", "ratio", "sum", "expr"]
THINK_PLAN = os.getenv("QA_THINK_PLAN", "off") != "off"
ID_RE = re.compile(r"[A-Za-z]*\d[\w/.-]*|[A-Z]{2,}\w*")
DATE_COL = re.compile(r"date|dated|made|confirmed|start|end|served|issued|valid", re.I)


# ----------------------------------------------------------------------------------------
# helpers
def norm(s) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def num(v):
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return None if v != v else float(v)
    try:
        return float(str(v).replace(",", "").strip())
    except ValueError:
        return None


def r2(x):
    return None if x is None else round(x, 2)


def label_match(want: str, have: str) -> float:
    """1.0 exact (normalised), 0.9 whole-word containment, else fuzzy ratio."""
    w, h = norm(want), norm(have)
    if not w or not h:
        return 0.0
    if w == h:
        return 1.0
    if re.search(rf"(^| ){re.escape(w)}( |$)", h) or re.search(rf"(^| ){re.escape(h)}( |$)", w):
        return 0.9 - 0.001 * abs(len(h) - len(w))
    return difflib.SequenceMatcher(None, w, h).ratio() * 0.85


# ----------------------------------------------------------------------------------------
# spreadsheet map shown to the planner
def sheet_layout(df):
    """Heading rows and row labels of one sheet: [(row_no, kind, first_cell, cells)]."""
    out = []
    for i in range(len(df)):
        vals = list(df.iloc[i])
        cells = [(col_letter(j), _fmt(v)) for j, v in enumerate(vals) if _fmt(v)]
        if not cells:
            continue
        out.append((i + 1, "head" if _is_header(vals) else "row", cells[0][1], cells))
    return out


def _compress_cells(cells):
    """'B=1990, C=2000, D=2001 ... AA=2024' -> 'B=1990, C=2000, D..AA=2001..2024' (runs of consecutive integers)."""
    out, i = [], 0
    while i < len(cells):
        c, v = cells[i]
        j = i
        while (j + 1 < len(cells) and re.fullmatch(r"\d{1,4}", cells[j][1]) and re.fullmatch(r"\d{1,4}", cells[j + 1][1])
               and int(cells[j + 1][1]) == int(cells[j][1]) + 1 and _col_no(cells[j + 1][0]) == _col_no(cells[j][0]) + 1):
            j += 1
        if j - i >= 2:
            out.append(f"{c}..{cells[j][0]}={v}..{cells[j][1]}")
        else:
            out += [f"{cc}={vv[:35]}" for cc, vv in cells[i:j + 1]]
        i = j + 1
    return out


def _col_no(col):
    j = 0
    for ch in col:
        j = j * 26 + ord(ch) - 64
    return j


def sheet_map(sid, path, sheet, df) -> str:
    """Compact layout: each heading row (column letters = column headings), its section name and its row labels.
    Heading rows identical to an earlier one are shown as 'same columns as row N'."""
    lay = sheet_layout(df)
    title = [c[2] for c in lay[:6] if c[1] == "row" and len(c[3]) == 1][:2]
    lines = [f"[{sid}] sheet {sheet!r} ({df.shape[0]}x{df.shape[1]})" + (f" title: {' / '.join(t[:90] for t in title)}" if title else "")]
    seen, labels = {}, []

    def flush():
        if labels:
            shown = labels if len(labels) <= 30 else labels[:16] + ["..."] + labels[-12:]
            lines.append("    row labels: " + ", ".join(shown))
            labels.clear()
    for n, kind, first, cells in lay:
        if kind == "head":
            flush()
            key = tuple(v for _, v in cells[1:])
            if key in seen:
                lines.append(f"  section {first!r} (heading row {n}): same columns as row {seen[key]}")
            else:
                seen[key] = n
                lines.append(f"  section {first!r} (heading row {n}) columns: " + ", ".join(_compress_cells(cells[1:])[:40]))
        elif len(cells) > 1:
            labels.append(first[:40])
    flush()
    return "\n".join(lines)[:SHEET_MAP_CHARS]


def relevant_sheets(question, context, tools: Tools, k=3):
    terms = {t for t in tokens(question + " " + context) if len(t) > 2}
    scored = []
    for sid, m in tools.manifest.items():
        if not m["Original_File"].lower().endswith((".xlsx", ".ods")):
            continue
        for name, df in _sheets(str(tools._path(sid))).items():
            if df.shape[1] < 2 or re.search(r"cover|contents|notes", name, re.I):
                continue
            text = " ".join(_fmt(v) for row in df.head(40).values.tolist() for v in row[:40])
            text += " " + " ".join(_fmt(v) for v in df.iloc[:, 0].tolist())
            words = set(tokens(text + " " + name))
            score = len(terms & words) + (5 if name.lower() in question.lower() else 0)
            scored.append((score, sid, name, df))
    scored.sort(key=lambda x: -x[0])
    return scored[:k]


def value_hints(df, max_cols=6, max_vals=12, max_chars=420) -> str:
    """The few values a text column takes (so filters copy them exactly), and how many cells are blank."""
    out = []
    for c in df.columns:
        if str(c).startswith("_") or len(out) >= max_cols:
            continue
        s = df[c]
        if pd_is_numeric(s):
            continue
        vals = s.dropna().astype(str).str.strip()
        vals = vals[vals != ""]
        if not len(vals):
            continue
        vc = vals.value_counts()
        if 1 < len(vc) <= max_vals and vc.index.map(len).max() <= 40:
            blank = len(s) - len(vals)
            out.append(f"{c}: {', '.join(map(str, vc.index[:max_vals]))}" + (f" ({blank} blank)" if blank else ""))
    return ("; values: " + " | ".join(out))[:max_chars] if out else ""


def pd_is_numeric(s) -> bool:
    import pandas as pd
    return pd.api.types.is_numeric_dtype(s)


def file_summary(sid, tools: Tools) -> str:
    f = tools.manifest[sid]["Original_File"]
    p = tools._path(sid)
    ext = p.suffix.lower()
    if ext == ".zip":
        try:
            import gtfs
            ts = dataengine.tables(str(p))
            if gtfs.is_feed(ts):
                parts = ", ".join(f"{n} ({len(df)} rows)" for n, df in ts.items())
                cols = "; ".join(f"{n}: {[c for c in ts[n].columns if not c.startswith('_')]}" for n in ("routes", "stops", "trips", "stop_times") if n in ts)
                routes = ""
                if "routes" in ts:
                    r = ts["routes"]
                    name_col = "route_long_name" if "route_long_name" in r.columns else ("route_short_name" if "route_short_name" in r.columns else None)
                    routes = "; routes: " + ", ".join(f"{a} {b if name_col else ''}".strip() for a, b in
                                                      zip(r["route_id"], r[name_col] if name_col else r["route_id"]))[:900]
                return f"- {sid}: {f} (GTFS timetable feed: use task 'timetable' for departures/journeys) parts {parts}; columns {cols}{routes}"
        except Exception:
            pass
    if ext in (".xlsx", ".ods") or ext in dataengine.GEO or ext in (".csv", ".json", ".sqlite", ".zip", ".txt"):
        s = dataengine.summary(p, 700)
        if s:
            first = ""
            try:
                ts = dataengine.tables(str(p))
                if len(ts) == 1:
                    df = next(iter(ts.values()))
                    if len(df):
                        row = {k: dataengine.clean(v) for k, v in df.iloc[0].items() if not str(k).startswith("_")}
                        first = "; first row: " + json.dumps(row, ensure_ascii=False, default=str)[:260]
                        first += value_hints(df)
            except Exception:
                pass
            return f"- {sid}: {f} (data) {s}{first}"
    return f"- {sid}: {f} (document)"


def plan_schema(sids):
    sid_enum = {"type": "string", "enum": list(sids)}
    s = {"type": "string"}
    step = {"type": "object", "properties": {
        "task": {"type": "string", "enum": ["query", "table", "records", "key_check", "timetable"]},
        "name": s,
        "source_id": sid_enum,
        "part": s,
        "filters": {"type": "array", "items": {"type": "object", "properties": {
            "column": s, "op": {"type": "string", "enum": OPS}, "value": s}, "required": ["column", "op"]}},
        "operation": {"type": "string", "enum": dataengine.OPERATIONS},
        "column": s,
        "group_by": s,
        "epsg": s,
        "sheet": s,
        "cells": {"type": "array", "items": {"type": "object", "properties": {
            "name": s, "section": s, "row": s, "column": s}, "required": ["name", "row", "column"]}},
        "reference": s,
        "key_column": s,
        "other_source_id": {"type": "string", "enum": list(sids) + [""]},
        "mode": {"type": "string", "enum": ["departures", "journey"]},
        "from_stop": s, "to_stop": s, "via_stop": s, "route": s, "date": s, "after": s, "before": s, "min_transfer": s,
    }, "required": ["task", "name", "source_id"]}
    return {
        "type": "object",
        "properties": {
            "steps": {"type": "array", "items": step, "maxItems": 6},
            "calculations": {"type": "array", "items": {"type": "object", "properties": {
                "name": s, "op": {"type": "string", "enum": CALC_OPS}, "a": s, "b": s, "expr": s}, "required": ["name", "op"]}},
        },
        "required": ["steps"],
    }


PLAN_SYSTEM = """You plan how to answer a city-planning question from data files. You do NOT answer it.
Write 1-6 steps; Python runs each step on the real data and does all arithmetic exactly.
If the answer is only in documents (PDF, HTML, guides, papers), return {"steps": []}.

Step tasks:
- "query": one exact query on a data table (CSV, GTFS .txt, JSON records, map layer, sheet table, SQLite table).
  Fields: source_id, part (sheet/layer/table name from FILES; "" if the file has one table), filters
  [{column, op, value}], operation, column, group_by, epsg.
  operations: count (rows), count_distinct (column), sum/mean/median/min/max (column), group_count (group_by),
  group_sum/group_mean (column by group_by), value_counts (column), duplicates (column), list / row_lookup (show matching rows).
  Filter ops: == != > >= < <= contains startswith (e.g. a date prefix "2012-01-16") isnull notnull, in / not_in (value
  "a|b|c", or "@step_name" = the values of the same column in the rows an earlier step selected, to filter one file by
  the rows of another, e.g. casualties whose collision_index is in the collisions of one police force).
  Put EVERY condition the question or CONTEXT states into filters (a year, a place, a type, a shortlist of IDs).
  column may be an arithmetic expression over columns, e.g. "MT_125 + MT_162 + MT_200" or "max(load - 1250, 0)".
  Map layers: column "area" or "length" gives metres (use epsg if the CONTEXT names a CRS, e.g. "2056").
- "table": read spreadsheet cells by labels. Fields: source_id, sheet, cells [{name, section, row, column}]:
  row = a label copied from that section's "row labels" (never a column letter), column = a column heading (e.g. "2024")
  or its letter, section = the section name (needed when the same row labels repeat in several sections, e.g. one per city).
  Read EVERY cell you need: both years for a change, the part and the total for a share, each city/group named.
- "records": all fields of the row/feature with one identifier (e.g. TPO453, 1912/A1), with day gaps and area. Field: reference.
  To combine two files with the same columns (e.g. both tree layers), add other_source_id to a query step.
- "key_check": compare an ID column between two files (only-in-one, duplicates). Fields: source_id, other_source_id, key_column.
  For a GTFS zip, set part to the table (e.g. "routes" with key_column "route_id", "stops" with "stop_id").
- "timetable": GTFS bus/train timetables (zip feeds or stops/trips/stop_times tables); Python joins the tables, the calendar and
  boarding rules, across every feed supplied. Fields: mode, from_stop, to_stop (stop names as written in the CONTEXT/question;
  alternatives separated by "/"), route (optional route id, e.g. "N57" or "N50/N52"), date (YYYY-MM-DD), after / before (HH:MM).
  mode "departures": trips leaving from_stop in the time window (only those that later reach to_stop, if given).
  mode "journey": earliest arrivals at to_stop leaving after "after", direct or with one transfer at via_stop, waiting at
  least min_transfer minutes.
  Stop names must be real names from the CONTEXT, the question or the route names in FILES (a route "TOWN HALL - SKYPORT 2"
  ends at the stop SKYPORT 2), never a description such as "airport". Give both after and before for a time window.
Every step has a short unique name. Each step's numeric result is stored under its name.
calculations combine names: change (b-a: an increase is b=later minus a=earlier; a percentage-point gap is b-a),
pct_change ((b-a)/a*100), percent_of (a/b*100, e.g. a part as a share of a total), ratio (a/b), sum (a+b),
expr (any arithmetic in "expr" over step names and the question's numbers, e.g. "usage * 160.5 * 365 * 4.186 * 35 / 3600 / 0.8").
Cover EVERY item the question names (each city, each group, each year).
Copy column names, part names and labels exactly from FILES / SPREADSHEET LAYOUT.

Examples:
Q: Which genus is most common across both layers, and its share?
{"steps": [{"task": "query", "name": "street", "source_id": "SRC_a", "part": "strassenbaeume", "operation": "group_count", "group_by": "gattung"},
 {"task": "query", "name": "park", "source_id": "SRC_b", "part": "anlagenbaeume", "operation": "group_count", "group_by": "gattung"},
 {"task": "query", "name": "street_n", "source_id": "SRC_a", "part": "strassenbaeume", "operation": "count"},
 {"task": "query", "name": "park_n", "source_id": "SRC_b", "part": "anlagenbaeume", "operation": "count"}]}
Q: Mean Y1 for X1 = 0.98 and X7 = 0?
{"steps": [{"task": "query", "name": "mean_y1", "source_id": "SRC_c", "part": "Sheet1", "filters": [{"column": "X1", "op": "==", "value": "0.98"}, {"column": "X7", "op": "==", "value": "0"}], "operation": "mean", "column": "Y1"}]}
Q: Which is closer to its 2019 bus total in 2025, London or England outside London?
{"steps": [{"task": "table", "name": "bus", "source_id": "SRC_f", "sheet": "BUS01a", "cells": [{"name": "l19", "row": "2019", "column": "London"}, {"name": "l25", "row": "2025", "column": "London"}, {"name": "e19", "row": "2019", "column": "England outside London"}, {"name": "e25", "row": "2025", "column": "England outside London"}]}],
 "calculations": [{"name": "london_pct", "op": "percent_of", "a": "l25", "b": "l19"}, {"name": "rest_pct", "op": "percent_of", "a": "e25", "b": "e19"}]}
Q: How much did Helsinki total energy use rise from 2023 to 2024, in percent?
{"steps": [{"task": "table", "name": "h", "source_id": "SRC_d", "sheet": "Tulokset", "cells": [{"name": "h2023", "section": "Helsinki", "row": "Yhteensä", "column": "2023"}, {"name": "h2024", "section": "Helsinki", "row": "Yhteensä", "column": "2024"}]}],
 "calculations": [{"name": "rise_pct", "op": "pct_change", "a": "h2023", "b": "h2024"}]}
Q: Are any references present in only one of the two files, and does either file repeat a reference?
{"steps": [{"task": "key_check", "name": "refs", "source_id": "SRC_g", "other_source_id": "SRC_h", "key_column": "reference"}]}
Q: Leaving Town Hall at 07:10, at most two buses via Central Station (5 minutes to change), when can I reach Skyport 2?
{"steps": [{"task": "timetable", "name": "trip", "source_id": "SRC_k", "mode": "journey", "from_stop": "TOWN HALL", "to_stop": "SKYPORT 2", "via_stop": "CENTRAL STATION", "date": "2026-11-03", "after": "07:10", "min_transfer": "5"}]}
Q: How many X1 departures leave Central Station for the airport (route X1 "CENTRAL STATION - SKYPORT 2") from 06:00 to 09:00?
{"steps": [{"task": "timetable", "name": "deps", "source_id": "SRC_k", "mode": "departures", "from_stop": "CENTRAL STATION", "to_stop": "SKYPORT 2", "route": "X1", "date": "2026-11-03", "after": "06:00", "before": "09:00"}]}
Q: How many casualties were in collisions handled by police force 43, and how many vehicles were in them?
{"steps": [{"task": "query", "name": "col43", "source_id": "SRC_m", "filters": [{"column": "police_force", "op": "==", "value": "43"}], "operation": "count"},
 {"task": "query", "name": "cas43", "source_id": "SRC_n", "filters": [{"column": "collision_index", "op": "in", "value": "@col43"}], "operation": "count"},
 {"task": "query", "name": "veh43", "source_id": "SRC_p", "filters": [{"column": "collision_index", "op": "in", "value": "@col43"}], "operation": "count"}]}
Q: On 2012-01-16, how much energy (kWh) did MT_125, MT_162 and MT_200 together use above 1250 kW, with readings every 15 minutes?
{"steps": [{"task": "query", "name": "excess", "source_id": "SRC_q", "filters": [{"column": "timestamp", "op": "startswith", "value": "2012-01-16"}], "operation": "sum", "column": "max(MT_125 + MT_162 + MT_200 - 1250, 0)"}],
 "calculations": [{"name": "kwh", "op": "expr", "expr": "excess / 4"}]}
Q: How many days between the made and confirmed dates of TPO453?
{"steps": [{"task": "records", "name": "tpo", "source_id": "SRC_e", "reference": "TPO453"}]}
Reply with JSON only."""


def plan(question, context, tools: Tools, excerpts, manifest, error: str = ""):
    files = "\n".join(file_summary(s, tools) for s in tools.manifest)
    maps = [sheet_map(sid, None, name, df) for _, sid, name, df in relevant_sheets(question, context, tools, k=2)]
    ex, used = [], 0
    for c in excerpts:
        if manifest[c["sid"]]["Original_File"].lower().endswith((".md", ".txt", ".pdf", ".html")):
            line = f"- {manifest[c['sid']]['Original_File']}, {c['loc']}: {c['text'][:500]}"
            if used + len(line) <= 1500:
                ex.append(line)
                used += len(line)
    user = (f"QUESTION: {question}\n\nCONTEXT: {context}\n\nFILES:\n{files}\n\n"
            + ("SPREADSHEET LAYOUT (most relevant sheets):\n" + "\n\n".join(maps) + "\n\n" if maps else "")
            + ("GUIDE EXCERPTS:\n" + "\n".join(ex) + "\n\n" if ex else "")
            + (f"YOUR PREVIOUS PLAN FAILED: {error}\nFix the plan.\n" if error else "")
            + "Return the plan JSON.")
    r = api("/api/chat", {
        "model": MODEL, "stream": False, "think": THINK_PLAN, "format": plan_schema(list(tools.manifest)),
        "messages": [{"role": "system", "content": PLAN_SYSTEM}, {"role": "user", "content": user}],
        "options": {"temperature": 0, "seed": SEED, "num_ctx": NUM_CTX, "num_predict": 3000 if THINK_PLAN else 1400},
    })
    return repair_json(r["message"]["content"]), int(r.get("eval_count", 0))


def repair_json(text: str):
    """Parse JSON; if generation stopped mid-way, keep everything up to the last complete object and close the brackets."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    stack, in_str, esc, last = [], False, False, None
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]" and stack:
            stack.pop()
            last = (i, list(stack))
    while last:
        i, st = last
        try:
            return json.loads(text[:i + 1] + "".join("}" if c == "{" else "]" for c in reversed(st)))
        except json.JSONDecodeError:
            # step back to the previous complete value
            j = max(text.rfind("}", 0, i), text.rfind("]", 0, i))
            if j < 0:
                break
            last = None
            stack2, in_str, esc = [], False, False
            for k, ch in enumerate(text[:j + 1]):
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                    continue
                if ch == '"':
                    in_str = True
                elif ch in "{[":
                    stack2.append(ch)
                elif ch in "}]" and stack2:
                    stack2.pop()
                    last = (k, list(stack2))
    raise ValueError("plan JSON could not be repaired")


# ----------------------------------------------------------------------------------------
# executor: exact values + locators
class Fail(Exception):
    pass


def resolve_cell(df, want_row, want_col, section=""):
    """Find (row_no, col_letter, value, row_label, col_label) for a row label / column label in a sheet."""
    lay = sheet_layout(df)
    best = None
    cur_head, cur_section_score, cur_sec = None, 1.0, ""
    for n, kind, first, cells in lay:
        if kind == "head":
            cur_head, cur_sec = (n, cells), first
            cur_section_score = label_match(section, first) if section else 1.0
            continue
        if cur_head is None or len(cells) < 2:
            continue
        rs = label_match(want_row, first)
        if rs < 0.6 or (section and cur_section_score < 0.6):
            continue
        # column: a letter, else the best-matching heading cell of the heading row above
        if re.fullmatch(r"[A-Z]{1,3}", str(want_col).strip()):
            col, cl, cs = want_col.strip(), dict(cur_head[1]).get(want_col.strip(), ""), 1.0
        else:
            scored = [(label_match(want_col, v), c, v) for c, v in cur_head[1][1:]]
            if not scored:
                continue
            cs, col, cl = max(scored, key=lambda x: (x[0], -len(x[2])))
            if cs < 0.6:
                continue
        score = rs + cs + cur_section_score
        if best is None or score > best[0] + 1e-9:
            j = 0
            for ch in col:
                j = j * 26 + ord(ch) - 64
            val = _clean(df.iat[n - 1, j - 1]) if j - 1 < df.shape[1] else None
            best = (score, n, col, val, first, cl, cur_sec)
    if best is None:
        rows = list(dict.fromkeys(f for _, k, f, c in lay if k == "row" and len(c) > 1))[:25]
        heads = list(dict.fromkeys(v for _, k, _, c in lay if k == "head" for _, v in c[1:]))[:25]
        hint = ""
        if re.fullmatch(r"[A-Z]{1,3}", str(want_row).strip()):
            hint = " 'row' must be a ROW LABEL, not a column letter."
        raise Fail(f"no cell for row {want_row!r} / column {want_col!r}" + (f" in section {section!r}" if section else "")
                   + f".{hint} Row labels: {rows}. Column headings: {heads}")
    return best[1:]


def resolve_cell_loose(df, spec: dict):
    """Fallback when the labels are swapped or misplaced (row/column swapped, the row label only in the cell's name,
    the table title given as the column): match every text the plan gave against each cell's section, row label and
    column heading, in any field. Needs one text matching the row label and one matching the column heading."""
    texts = [str(spec.get(k) or "") for k in ("row", "column", "section")] + [str(spec.get("name") or "").replace("_", " ")]
    letters = [t.strip() for t in texts[:2] if re.fullmatch(r"[A-Z]{1,3}", t.strip())]
    texts = [t for t in texts if t.strip() and not re.fullmatch(r"[A-Z]{1,3}", t.strip())]
    if not texts:
        return None
    best, cur_head, cur_sec, sec_bonus = None, None, "", 0.0
    for n, kind, first, cells in sheet_layout(df):
        if kind == "head":
            cur_head, cur_sec = cells, first
            s = max(label_match(t, first) for t in texts)
            sec_bonus = s if s >= 0.75 else 0.0
            continue
        if cur_head is None or len(cells) < 2:
            continue
        rs = max(label_match(t, first) for t in texts)
        if rs < 0.75:
            continue
        cands = [(1.0 if c in letters else max(label_match(t, v) for t in texts), c, v) for c, v in cur_head[1:]]
        cands = [x for x in cands if x[0] >= 0.75 and norm(x[2]) != norm(first)]
        if not cands:
            continue
        cs, col, cl = max(cands, key=lambda x: (x[0], -len(x[2])))
        score = rs + cs + 0.5 * sec_bonus
        if best is None or score > best[0] + 1e-9:
            val = _clean(df.iat[n - 1, _col_no(col) - 1]) if _col_no(col) - 1 < df.shape[1] else None
            best = (score, n, col, val, first, cl, cur_sec)
    return None if best is None else best[1:]


USE_DISPLAY =re.compile(r"visibly formatted|as displayed|displayed values|use displayed|as they are visibly", re.I)
_DISPLAY_CACHE: dict = {}


def displayed(path: str, sheet: str, row: int, col: str):
    """The value as the spreadsheet shows it (its number format applied), as a number when possible."""
    j = 0
    for ch in col:
        j = j * 26 + ord(ch) - 64
    if path.lower().endswith(".ods"):
        if path not in _DISPLAY_CACHE:
            from odf import teletype
            from odf.opendocument import load
            from odf.table import Table, TableCell, TableRow, CoveredTableCell
            grids = {}
            for t in load(path).spreadsheet.getElementsByType(Table):
                rows = []
                for r in t.getElementsByType(TableRow):
                    cells = []
                    for c in r.childNodes:
                        if getattr(c, "qname", (None, ""))[1] not in ("table-cell", "covered-table-cell"):
                            continue
                        rep = int(c.getAttribute("numbercolumnsrepeated") or 1)
                        cells += [teletype.extractText(c)] * min(rep, 300)
                    rrep = int(r.getAttribute("numberrowsrepeated") or 1)
                    rows += [cells] * min(rrep, 50)
                grids[t.getAttribute("name")] = rows
            _DISPLAY_CACHE[path] = grids
        try:
            text = _DISPLAY_CACHE[path][sheet][row - 1][j - 1]
        except (KeyError, IndexError):
            return None
    else:
        key = (path, "xlsx")
        if key not in _DISPLAY_CACHE:
            import openpyxl
            _DISPLAY_CACHE[key] = openpyxl.load_workbook(path, data_only=True)
        c = _DISPLAY_CACHE[key][sheet][f"{col}{row}"]
        v, fmt = c.value, (c.number_format or "General").split(";")[0]
        if not isinstance(v, (int, float)) or fmt == "General":
            return v
        pct = "%" in fmt
        m = re.search(r"\.(0+)", fmt)
        d = len(m.group(1)) if m else 0
        return round(v * 100, d) if pct else round(v, d)
    n = num(str(text).replace("−", "-").replace("%", ""))
    return n if n is not None else text


def eval_expr(expr: str, values: dict):
    """Arithmetic over step names and numbers; returns (value, expression with the numbers filled in)."""
    from pipeline import safe_eval, grounded
    text = str(expr)
    for k in sorted(values, key=len, reverse=True):
        v = num(values.get(k))
        if v is not None and re.search(r"(?<![\w.])" + re.escape(k) + r"(?![\w])", text):
            text = re.sub(r"(?<![\w.])" + re.escape(k) + r"(?![\w])", repr(v), text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text).replace("×", "*").replace("÷", "/").replace("^", "**")
    if re.search(r"[A-Za-z_]{2,}", re.sub(r"\b(?:round|abs|min|max)\(", "", text)):
        raise ValueError(f"unknown name in {text!r}")
    return float(safe_eval(text)), text


def do_calcs(calcs, values):
    out, notes = [], []
    for c in calcs or []:
        name, op, a, b = (str(c.get(k, "")).strip() for k in ("name", "op", "a", "b"))
        if op == "expr" or (c.get("expr") and not (a and b)):
            try:
                v, shown = eval_expr(c.get("expr") or a, values)
            except Exception as e:
                notes.append(f"{name}: expression {c.get('expr')!r} not computed ({e})")
                continue
            values[name] = v
            out.append({"name": name, "text": f"{name} = {c.get('expr')} = {shown} = {v:.10g} -> {r2(v)}"})
            continue
        va, vb = num(values.get(a)), num(values.get(b))
        if va is None or vb is None:
            bad = a if va is None else b
            notes.append(f"{name}: not computed because {bad} = {values.get(bad)!r} is not a number")
            continue
        try:
            v = {"change": vb - va, "pct_change": (vb - va) / va * 100, "percent_of": va / vb * 100,
                 "ratio": va / vb, "difference": vb - va, "sum": va + vb}[op]
        except (KeyError, ZeroDivisionError):
            notes.append(f"{name}: cannot compute {op}")
            continue
        values[name] = v
        unit = {"pct_change": "%", "percent_of": "%"}.get(op, "")
        out.append({"name": name, "text": f"{name} = {op}({a}, {b}) = {v:.6g} -> {r2(v)}{unit}"})
    return out, notes


def exec_table(p, tools: Tools):
    sid, sheet = p["source_id"], (p.get("sheet") or "").strip()
    if not str(tools._path(sid)).lower().endswith((".xlsx", ".ods")):
        raise Fail("task 'table' works only on .xlsx/.ods spreadsheets; for this file use 'query' (e.g. operation row_lookup with a filter) or 'records'")
    sheets = _sheets(str(tools._path(sid)))
    if sheet not in sheets:
        close = difflib.get_close_matches(sheet, list(sheets), n=1, cutoff=0.4)
        if not close:
            raise Fail(f"sheet {sheet!r} not found; sheets are {list(sheets)}")
        sheet = close[0]
    df = sheets[sheet]
    use_display = bool(USE_DISPLAY.search(p.get("_context", "")))
    question = p.get("_question", "")
    facts, values, errors, seen = [], {}, [], set()

    def add(name, n, col, val, rl, cl, sec):
        if (n, col) in seen:
            return
        seen.add((n, col))
        if use_display and num(val) is not None:
            try:
                shown = displayed(str(tools._path(sid)), sheet, n, col)
                if num(shown) is not None:
                    val = num(shown)
            except Exception:
                pass
        name = re.sub(r"\W", "_", str(name or f"{col}{n}"))
        if name in values:
            name = f"{name}_{col}{n}"
        values[name] = val
        vtxt = f"{val:.10g}" if isinstance(val, float) else repr(val)
        how = "as displayed" if use_display else "stored value"
        facts.append({"name": name, "value": val, "text": f"{name} = {vtxt} (section {sec!r}, row {rl!r}, column {cl!r}; {how})",
                      "sid": sid, "loc": f"sheet {sheet}, cell {col}{n}", "claim": f"{rl}, {cl}: {vtxt}",
                      "cell": (sid, sheet, sec, str(rl), str(cl))})

    got_cells = []
    for c in p.get("cells") or []:
        if re.fullmatch(r"[A-Z]{1,3}", str(c.get("row", "")).strip()) and not re.fullmatch(r"[A-Z]{1,3}", str(c.get("column", "")).strip()):
            c = {**c, "row": c.get("column", ""), "column": c.get("row", "")}
        try:
            got = resolve_cell(df, c.get("row", ""), c.get("column", ""), c.get("section", ""))
        except Fail as e:
            got = resolve_cell_loose(df, c)
            if got is None:
                errors.append(str(e))
                continue
        add(c.get("name"), *got)
        got_cells.append(got)
    # coverage: the same row/column at every year and every section (e.g. city) the question names
    qyears = sorted({int(y) for y in re.findall(r"\b((?:19|20)\d\d)\b", question)})
    lay = sheet_layout(df)
    secs = list(dict.fromkeys(f for _, k, f, _ in lay if k == "head"))
    nq = f" {norm(question)} "
    named = [s for s in secs if norm(s) and f" {norm(s)} " in nq]
    for n, col, val, rl, cl, sec in list(got_cells):
        rows = [rl] + ([str(y) for y in qyears] if _year(rl) else [])
        cols = [cl] + ([str(y) for y in qyears] if _year(cl) else [])
        for s in dict.fromkeys([sec] + named):
            for r in dict.fromkeys(rows):
                for cc in dict.fromkeys(cols):
                    if len(facts) >= 24 or (s, r, cc) == (sec, rl, cl):
                        continue
                    try:
                        g = resolve_cell(df, r, cc, s)
                    except Fail:
                        continue
                    if norm(g[5]) == norm(s) or label_match(s, g[5]) >= 0.6:
                        add(f"{s}_{g[3]}_{g[4]}", *g)
    if not facts:
        raise Fail("; ".join(errors) or "no cells given")
    results, notes = [], []
    if errors:
        notes.append("cells not found: " + "; ".join(e[:200] for e in errors))
    codes = {f["name"]: values[f["name"]] for f in facts if num(values[f["name"]]) is None}
    if codes:
        notes.append("non-numeric cells (codes such as [z], [x], [c] are NOT zero): "
                     + ", ".join(f"{k} = {v!r}" for k, v in codes.items()))
    return facts, results, notes


def _frame(sid, tools: Tools, part: str = "", key: str = ""):
    p = tools._path(sid)
    if p.suffix.lower() == ".zip" and (part or key):  # e.g. a GTFS table: the named part, or the one with the key column
        ts = dataengine.tables(str(p))
        if part:
            try:
                return ts[dataengine.pick_part(ts, part)], "row"
            except Exception:
                pass
        for name, df in ts.items():
            if key in df.columns:
                return df, "row"
        raise Fail(f"{tools.manifest[sid]['Original_File']}: no table {part!r}; tables are {list(ts)}")
    if p.suffix.lower() == ".csv":
        return _csv(str(p)), "line"
    if p.suffix.lower() in (".geojson", ".gpkg", ".gml"):
        return tools._geo_frame(sid, None), "feature"
    if p.suffix.lower() in (".json", ".sqlite"):
        ts = dataengine.tables(str(p))
        if part and ts:
            return ts[dataengine.pick_part(ts, part)], "row"
        if ts:
            return list(ts.values()), "row"
    raise Fail(f"{tools.manifest[sid]['Original_File']} is not a CSV or map file")


def exec_records(p, tools: Tools):
    import datetime
    sid, ref = p["source_id"], str(p.get("reference") or "").strip()
    if not ref:
        raise Fail("no reference given")
    candidates = [sid] if p.get("_only") else [sid] + [s for s in tools.manifest if s != sid and tools.manifest[s]["Original_File"].lower().endswith(DATA_EXT[:1] + DATA_EXT[3:])]
    def frames():
        for s in candidates:
            try:
                got, kind = _frame(s, tools)
            except Fail:
                continue
            for d in (got if isinstance(got, list) else [got]):
                yield s, d, kind

    for s, df, kind in frames():
        if len(df) > 300000:
            continue
        txt = df.drop(columns=[c for c in df.columns if str(c).startswith("_")]).astype(str)
        low = txt.apply(lambda col: col.str.strip().str.lower())
        exact = (low == ref.lower()).any(axis=1)
        hit = df[exact]
        if hit.empty:  # TPO453 -> TPO453.G1, TPO453.G2; 64489 -> osm:relation/64489
            pref = low.apply(lambda col: col.str.startswith(ref.lower() + ".") | col.str.endswith(("/" + ref.lower(), ":" + ref.lower()))).any(axis=1)
            hit = df[pref]
        if hit.empty:
            continue
        facts, notes = [], []
        if s != sid:
            notes.append(f"found in {tools.manifest[s]['Original_File']} (not in the file named in the plan)")
        notes.append(f"{len(hit)} matching {kind}(s) for {ref!r}")
        for _, row in hit.head(6).iterrows():
            rec = {k: _clean(v) for k, v in row.items() if _clean(v) not in (None, "") and k not in ("wkt", "geometry")}
            key = rec.get("reference") or rec.get("id") or ref
            loc = f"line {rec['_line']}" if "_line" in rec else f"feature reference={key}"
            fields = {k: v for k, v in rec.items() if not k.startswith("_")}
            text = f"{key}: " + json.dumps(fields, ensure_ascii=False, default=str)[:600]
            if "_area_m2" in rec and rec["_area_m2"]:
                text += f"; area = {rec['_area_m2']:.2f} m2 = {rec['_area_m2'] / 10000:.4f} ha (rounded {rec['_area_m2'] / 10000:.2f} ha), metric CRS, geometry valid={rec.get('_valid')}"
            elif rec.get("_length_m"):
                text += f"; length = {rec['_length_m']:.2f} m"
            dates = {}
            for k, v in fields.items():
                if DATE_COL.search(k):
                    try:
                        dates[k] = Tools._date(v)
                    except Exception:
                        pass
            ks = sorted(dates, key=lambda k: dates[k])  # earliest first, so every gap is positive
            for i in range(len(ks)):
                for j in range(i + 1, len(ks)):
                    d = (dates[ks[j]] - dates[ks[i]]).days
                    if d:
                        text += f"; {ks[i]} ({dates[ks[i]]:%d %B %Y}) to {ks[j]} ({dates[ks[j]]:%d %B %Y}) = {d} days (excluding the start day)"
            facts.append({"name": str(key), "text": text, "sid": s, "loc": loc, "claim": text[:160]})
        return facts, [], notes
    raise Fail(f"no row or feature with identifier {ref!r} in the CSV/map files")


def exec_count(p, tools: Tools):
    from tools import _apply
    sid = p["source_id"]
    df, kind = _frame(sid, tools)
    if isinstance(df, list):
        raise Fail("use a 'query' step for this file")
    conds = []
    for c in p.get("conditions") or []:
        val = c.get("value")
        if c.get("op") in (">", ">=", "<", "<=") or (num(val) is not None and c.get("op") in ("==", "!=") and
                                                      df.get(c.get("column")) is not None and str(df[c["column"]].dtype) != "object"):
            val = num(val)
        col = c.get("column")
        if col not in df.columns:
            close = difflib.get_close_matches(str(col), list(df.columns), n=1, cutoff=0.5)
            if not close:
                raise Fail(f"unknown column {col!r}; columns are {list(df.columns)[:50]}")
            col = close[0]
        conds.append([col, c.get("op"), val])
    try:
        sub = _apply(df, conds)
    except Exception as e:
        raise Fail(str(e))
    desc = " and ".join(f"{c[0]} {c[1]} {c[2] if c[2] is not None else ''}".strip() for c in conds) or "all"
    f = tools.manifest[sid]["Original_File"]
    facts = [{"name": "count", "text": f"count of {kind}s where {desc} = {len(sub)} (of {len(df)} in total)",
              "sid": sid, "loc": f"{kind}s where {desc}", "claim": f"{len(sub)} {kind}s where {desc}"}]
    gb = p.get("group_by")
    if gb and gb in sub.columns:
        vc = sub[gb].value_counts(dropna=False).head(15)
        facts.append({"name": "by_" + gb, "text": f"counts by {gb}: " + ", ".join(f"{_clean(k)}={v}" for k, v in vc.items()),
                      "sid": sid, "loc": f"column {gb}", "claim": f"counts by {gb}"})
    for col in ("_area_m2", "_length_m"):
        if col in sub.columns and len(sub):
            facts.append({"name": "total" + col, "text": f"total {col[1:]} of these {kind}s = {sub[col].sum():.2f}",
                          "sid": sid, "loc": f"{kind}s where {desc}", "claim": f"total {col[1:]}"})
    return facts, [], []


def exec_key_check(p, tools: Tools):
    a, b, key = p["source_id"], p.get("other_source_id") or "", (p.get("key_column") or "reference").strip()
    if not b or b == a:
        others = [s for s in tools.manifest if s != a and tools.manifest[s]["Original_File"].lower().endswith(DATA_EXT[:1] + DATA_EXT[3:])]
        if not others:
            raise Fail("other_source_id is needed")
        b = others[0]
    facts = []
    sets = {}
    for s in (a, b):
        df, kind = _frame(s, tools, p.get("part") or "", key)
        col = key if key in df.columns else (difflib.get_close_matches(key, list(df.columns), n=1, cutoff=0.5) or [None])[0]
        if col is None:
            raise Fail(f"no column {key!r} in {tools.manifest[s]['Original_File']}; columns {list(df.columns)[:40]}")
        vals = df[col].dropna().astype(str).str.strip()
        dup = vals[vals.duplicated(keep=False)]
        sets[s] = set(vals)
        f = tools.manifest[s]["Original_File"]
        facts.append({"name": f"{f}_{col}", "text": f"{f}: {len(vals)} values in {col!r}, {vals.nunique()} distinct, "
                      f"{dup.nunique()} duplicated values" + (f" e.g. {sorted(set(dup))[:5]}" if len(dup) else ""),
                      "sid": s, "loc": f"column {col}", "claim": f"{col}: {vals.nunique()} distinct, {dup.nunique()} duplicated"})
    fa, fb = tools.manifest[a]["Original_File"], tools.manifest[b]["Original_File"]
    oa, ob = sorted(sets[a] - sets[b]), sorted(sets[b] - sets[a])
    facts.append({"name": "only_in", "text": f"values only in {fa}: {len(oa)} {oa[:8]}; only in {fb}: {len(ob)} {ob[:8]}; "
                  f"in both: {len(sets[a] & sets[b])}", "sid": a, "loc": f"column {key}", "claim": f"{len(oa)} only in {fa}, {len(ob)} only in {fb}"})
    return facts, [], []


def exec_query(p, tools: Tools):
    sid = p["source_id"]
    path = tools._path(sid)
    if p.get("cells") and not p.get("filters"):
        raise Fail("a query step takes filters [{column, op, value}], not cells; put the conditions into filters")
    if not p.get("column") and not str(p.get("operation", "")).startswith("group_"):
        p = {**p, "column": p.get("group_by") or p.get("key_column") or ""}
    extra = []
    if p.get("other_source_id") and p["other_source_id"] != sid:  # stack a second file's table (e.g. both tree layers)
        extra = [tools._path(p["other_source_id"])]
    try:
        res = dataengine.run_query(path, p, extra, p.get("_refs"))
    except dataengine.QueryError as e:
        raise Fail(str(e))
    sub = res.pop("_sub", None)
    if p.get("_refs") is not None and sub is not None:
        p["_refs"][re.sub(r"\W", "_", p.get("name") or "result")] = sub
        p["_refs"][p.get("name") or "result"] = sub
    f = tools.manifest[sid]["Original_File"]
    name = re.sub(r"\W", "_", p.get("name") or "result")
    fact = {"name": name, "value": res.get("value"), "text": f"{name}: {f}, {res['text']}", "sid": sid,
            "loc": res["scope"], "claim": res["text"][:200]}
    return [fact], [], []


_FEEDS = {}


def exec_timetable(p, tools: Tools):
    import gtfs
    feeds = []
    for s in tools.manifest:
        if not tools.manifest[s]["Original_File"].lower().endswith((".zip", ".txt", ".csv")):
            continue
        try:
            ts = dataengine.tables(str(tools._path(s)))
        except Exception:
            continue
        if gtfs.is_feed(ts):
            feeds.append((s, ts))
    if not feeds:
        raise Fail("no GTFS timetable (stops, trips, stop_times tables) among the files; use query steps instead")
    key = tuple(s for s, _ in feeds)
    if key not in _FEEDS:
        _FEEDS.clear()
        _FEEDS[key] = gtfs.build([(tools.manifest[s]["Original_File"], ts) for s, ts in feeds])
    st, stops, cals = _FEEDS[key]
    by_label = {tools.manifest[s]["Original_File"]: s for s, _ in feeds}
    ctx = f"{p.get('_context', '')} {p.get('_question', '')}"
    day = gtfs.parse_date(p.get("date")) or gtfs.parse_date(ctx)
    mt = gtfs.parse_minutes(p.get("min_transfer"))
    if mt is None:
        mt = gtfs.parse_minutes(ctx) or 0
    name = re.sub(r"\W", "_", p.get("name") or "timetable")
    q = p.get("_question", "")
    if re.search(r"\bfirst\b[^?]*\blast\b|\blast\b[^?]*\bfirst\b", q, re.I) and not re.search(r"\b\d{1,2}:\d{2}\b", q):
        p = {**p, "after": "", "before": ""}  # first/last of the whole day: a time window the question never gave would hide them
    try:
        if p.get("mode") == "journey" or (p.get("via_stop") and p.get("to_stop")):
            if not p.get("to_stop"):
                raise Fail("journey needs to_stop")
            out, notes = gtfs.journey(st, stops, cals, p.get("from_stop"), p["to_stop"], p.get("via_stop") or "", day,
                                      p.get("after") or "", mt, p.get("route") or "")
            what = "earliest journeys"
        else:
            out, notes = gtfs.departures(st, stops, cals, p.get("from_stop"), p.get("to_stop") or "", p.get("route") or "",
                                         day, p.get("after") or "", p.get("before") or "")
            what = "departures"
    except gtfs.GtfsError as e:
        raise Fail(str(e))
    first = feeds[0][0]
    scope = "; ".join(notes)
    facts = [{"name": f"{name}_count", "value": len(out), "text": f"{name}: {len(out)} {what} found ({scope})",
              "sid": first, "loc": "stops/trips/stop_times/calendar (timetable query)", "claim": f"{len(out)} {what} ({scope})"[:200]}]
    for i, (line, labels) in enumerate(out[:25], start=1):
        sid = by_label.get(next(iter(labels)), first)
        facts.append({"name": f"{name}_{i}", "text": f"{name} {i}: {line}", "sid": sid,
                      "loc": f"stop_times.txt + trips.txt, {what} result {i}", "claim": line[:200]})
    if len(out) > 25:
        facts.append({"name": f"{name}_more", "text": f"... and {len(out) - 25} more; last: {out[-1][0]}", "sid": first,
                      "loc": "stop_times.txt", "claim": f"last: {out[-1][0]}"[:200]})
    return facts, [], [f"timetable rules applied: {scope}"]


EXEC = {"table": exec_table, "records": exec_records, "count": exec_count, "key_check": exec_key_check, "query": exec_query,
        "timetable": exec_timetable}


def question_ids(question: str) -> list[str]:
    ids = [t.strip(".,;:?)(") for t in ID_RE.findall(question)]
    return [t for t in dict.fromkeys(ids) if len(t) >= 4 and not re.search(r"\.(csv|json|geojson|gpkg|gml|xlsx|ods|txt|pdf|md|tif|laz|ifc|xml|zip)$", t, re.I) and re.search(r"\d", t) and re.search(r"[A-Za-z/]", t)
            and not re.fullmatch(r"(19|20)\d\d(s|/\d+)?", t)]


def auto_lookups(question: str, tools: Tools):
    """Rows/features for identifiers named in the question (TPO453, 1912/A1, X1MQXNXA5C4P ...), without the model."""
    facts = []
    named = lambda sid: tools.manifest[sid]["Original_File"].lower() in question.lower()
    order = sorted(tools.manifest, key=lambda sid: not named(sid))  # files named in the question first
    for ref in question_ids(question)[:3]:
        for sid in order:
            if not tools.manifest[sid]["Original_File"].lower().endswith((".csv", ".json", ".sqlite") + dataengine.GEO):
                continue
            try:
                f, _, _ = exec_records({"source_id": sid, "reference": ref, "_only": True}, tools)
                facts += f[:4]
                break
            except Exception:
                continue
    return facts


TOTAL_RE = re.compile(r"^(total|totals|all|yhteensä|yhteensa|summa|gesamt|insgesamt|totaal|totalt|in total|grand total)\b", re.I)


def _year(label):
    m = re.findall(r"(?:19|20)\d\d", str(label))
    return int(m[-1]) if len(m) == 1 or (len(m) == 2 and re.search(r"\d{4}\s*[-/–]\s*\d{2,4}$", str(label))) else None


def auto_calcs(facts, question=""):
    """Exact comparisons between cells read from one table: same series at two years (change, % change, later as % of
    earlier) and a part as a share of its total. Never pairs two different series."""
    cells = [f for f in facts if f.get("cell") and num(f.get("value")) is not None]
    qyears = {int(y) for y in re.findall(r"\b((?:19|20)\d\d)\b", question)}
    calcs, seen = [], set()
    for i, a in enumerate(cells):
        for b in cells[i + 1:]:
            (sa, sha, seca, ra, ca), (sb, shb, secb, rb, cb) = a["cell"], b["cell"]
            if (sa, sha, seca) != (sb, shb, secb):
                continue
            if ra == rb and ca != cb:
                same, la, lb = "row", ca, cb
            elif ca == cb and ra != rb:
                same, la, lb = "col", ra, rb
            else:
                continue
            ya, yb = _year(la), _year(lb)
            if ya and yb and ya != yb:
                if qyears and not {ya, yb} <= qyears:
                    continue  # compare only the years the question asks about
                e, l = (a, b) if ya < yb else (b, a)
                for op, x, y in (("change", e, l), ("pct_change", e, l), ("percent_of", l, e)):
                    key = (op, x["name"], y["name"])
                    if key not in seen:
                        seen.add(key)
                        calcs.append({"name": f"{op}_{x['name']}_to_{y['name']}", "op": op, "a": x["name"], "b": y["name"]})
            elif not (ya or yb):
                ta, tb = bool(TOTAL_RE.search(la.strip())), bool(TOTAL_RE.search(lb.strip()))
                if ta != tb:
                    part, tot = (b, a) if ta else (a, b)
                    key = ("percent_of", part["name"], tot["name"])
                    if key not in seen:
                        seen.add(key)
                        calcs.append({"name": f"share_{part['name']}_of_{tot['name']}", "op": "percent_of", "a": part["name"], "b": tot["name"]})
    return calcs[:16]


def run_plan(p, tools: Tools, context: str, question: str = ""):
    """Run every step; returns (facts, results, notes). Raises Fail with all step errors if nothing worked."""
    facts, results, notes, errors = [], [], [], []
    values, refs = {}, {}
    qids = question_ids(question)
    for i, step in enumerate(p.get("steps") or []):
        task = step.get("task")
        if task == "records" and qids and str(step.get("reference", "")).strip() not in qids:
            step["reference"] = qids[0]  # the model must not invent an identifier
        if task not in EXEC:
            errors.append(f"step {i + 1}: unknown task {task!r}")
            continue
        if task == "query" and not step.get("operation"):
            step["operation"] = "count"
        try:
            f, r, n = EXEC[task]({**step, "_context": context, "_question": question, "_refs": refs}, tools)
        except Fail as e:
            errors.append(f"step {i + 1} ({step.get('name')}): {e}")
            continue
        except Exception as e:
            errors.append(f"step {i + 1} ({step.get('name')}): {type(e).__name__}: {e}")
            continue
        facts += f
        results += r
        notes += n
        for x in f:
            if "value" in x:
                if x["name"] in values:  # the same name used by two steps: name the second by where it was read
                    tag = re.sub(r"\W+", "_", "_".join(re.findall(r"(?:section|row|column) '([^']*)'", str(x.get("text", ""))))).strip("_")
                    new = f"{x['name']}_{tag}" if tag and f"{x['name']}_{tag}" not in values else f"{x['name']}_{len(values)}"
                    x["text"] = x["text"].replace(x["name"], new, 1)
                    x["name"] = new
                values[x["name"]] = x["value"]
    if not facts:
        raise Fail("; ".join(errors) or "no steps")
    # the same cell/row read twice is one fact
    uniq = {}
    for f in facts:
        uniq.setdefault((f.get("sid"), f.get("loc"), str(f["value"]) if "value" in f else f.get("text")), f)
    facts = list(uniq.values())
    if errors:
        notes.append("some steps failed: " + "; ".join(errors)[:400])
    planned = [c for c in (p.get("calculations") or []) if isinstance(c, dict)]
    have = {(c.get("op"), c.get("a"), c.get("b")) for c in planned}
    extra = [c for c in auto_calcs(facts, question) if (c["op"], c["a"], c["b"]) not in have]
    r, n = do_calcs(planned + extra, values)
    return facts, results + r + rankings(r, values), notes + n


def rankings(results, values):
    """Order results of the same kind (e.g. each city's % change) so the writer need not compare numbers itself."""
    groups = {}
    for x in results:
        op = x["text"].split(" = ", 2)[1].split("(")[0] if " = " in x["text"] else ""
        if num(values.get(x["name"])) is not None and op:
            groups.setdefault(op, []).append((x["name"], values[x["name"]]))
    out = []
    for op, items in groups.items():
        if len(items) < 2:
            continue
        items.sort(key=lambda t: -t[1])
        unit = "%" if op in ("pct_change", "percent_of") else ""
        text = f"ranking of {op} results, highest first: " + "; ".join(f"{n} = {r2(v)}{unit}" for n, v in items)
        if len(items) == 2:
            text += f"; gap between them = {r2(items[0][1] - items[1][1])}" + (" percentage points" if unit else "")
        out.append({"name": f"rank_{op}", "text": text})
    return out


# ----------------------------------------------------------------------------------------
WRITE_SYSTEM = """You write the final answer to a city planner's question from facts that were computed exactly from the data.
Rules:
- Use the computed numbers as given; round only as the question or CONTEXT asks (default 2 decimal places). Never recompute.
- The first facts are the ones that answer the question: take the requested figures from them. A count above 0 is not zero.
  Never state a figure that is not in the facts, results or excerpts.
- Timetables: boarding "at" a time means the first departure at or after it; if several options tie, name each of them.
- Answer every part of the question in 1-4 plain English sentences. Give each figure the unit the facts give it
  (kWh, %, m2, ...); never invent a unit: counts of records, rows, casualties or collisions are plain numbers.
- Codes such as [z], [x], [c] or empty cells are NOT zero: say what they mean and that the claim is not supported.
- Many questions test a wrong assumption (a count of rows is not a count of things, a modelled value is not a measurement,
  a subset is not the whole). If the facts or excerpts show the assumption is wrong, say so plainly and give the correct figure.
- Use the excerpts for definitions, caveats and sources (e.g. which survey year, what a code means).
- If the facts do not answer the question, say exactly what the data shows and what cannot be determined.
- Never say a total, count or figure is missing when the facts give it. Compare only figures that measure the same thing,
  and keep each percentage with the base the facts give it. Do not add guesses (suggests, may) that restate a fact with
  a different number.
- When the question asks which record, feature or item, name it with the identifier the facts give.
Reply with JSON only: {"answer": "..."}"""

# requests written as statements ("I need both totals and ...", "Please show ...", "Give ...") are parts to answer too
REQUEST_RE = re.compile(r"^(?:also,?\s+)?(?:(?:I|we)(?:'d| would)? (?:need|want|like|require)\b|please\b|give\b|state\b|"
                        r"report\b|show\b|list\b|provide\b|include\b|tell (?:me|us)\b|name\b|identify\b|explain\b|compare\b)", re.I)
YEAR_RE = re.compile(r"(?<![\w.,])(?:19|20)\d{2}(?![\w,]|\.\d)")
# instructions on how to answer ("Please keep this about ...", "Please round ...") are not parts to answer
CONSTRAINT_RE = re.compile(r"^(?:please\s+)?(?:keep|use|round|leave|ignore|avoid|assume|stick|exclude|do not|don't)\b", re.I)
REQUEST_VERB = re.compile(r"(?:explain|state|give|say|show|list|describe|tell|compare|report|name|identify|note|include|"
                          r"add|confirm|check|flag|say)\b", re.I)


def question_parts(question: str) -> list[str]:
    """The questions and requests of a question, with 'both X and Y' split into one part each."""
    parts = []
    years = list(dict.fromkeys(YEAR_RE.findall(question)))
    for s in re.split(r"(?<=[?.!])\s+", question.strip()):
        s = s.strip()
        if not (s.endswith("?") or REQUEST_RE.match(s)) or (
                CONSTRAINT_RE.match(s) and not re.search(r"(?:\b(?:and|then)\s+|[,;]\s*)(?:tell|give|state|report|show|list)\b", s, re.I)):
            continue
        # a request "... both X and Y": X and Y are separate parts (questions are kept whole: their 'both' is often a subject)
        m = None if s.endswith("?") else re.search(r"\bboth\s+(.+?)\s+and\s+(.+?)\s*[?.!]?$", s)
        if not m:
            parts.append(s)
            continue
        head = s[:m.start()].rstrip(" ,:")
        for k, x in enumerate((m.group(1), m.group(2))):
            x = x.strip(" ,")
            if k == 0 and re.fullmatch(r"(?:the\s+)?[\w-]+(?:\s+[\w-]+){0,2}s", x):
                # "both annual totals": with two or more years named, one figure per year
                x = "both " + x + (f" ({', '.join(years)}: one figure each)" if 2 <= len(years) <= 4 else "")
            # "Give both counts and explain why": the second conjunct is its own request
            parts.append(x[:1].upper() + x[1:] if REQUEST_VERB.match(x) else f"{head} {x}".strip())
    return parts


# ----------------------------------------------------------------------------------------
# Deterministic checks of the written answer against the facts (no model calls). They are conservative: a sentence goes
# only when the facts clearly contradict it or give no support for its figure, and the opening sentence and the sentence
# carrying the lead answer figure are never removed (at most a trailing dependent clause of them).
SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(\[])")
NUM_WORDS = {"a single": 1, "single": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
             "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "a dozen": 12}
COUNT_NOUN = (r"(?:records?|rows?|entries|entry|instances?|observations?|features?|points?|items?|values?|cells?|lines?|"
              r"days?|dates?|hours?|stops?|trips?|routes?|stations?|buildings?|trees?|casualt(?:y|ies)|collisions?)")
COUNT_RE = re.compile(r"(?<![\w.,])(\d[\d,]*(?:\.\d+)?|" + "|".join(sorted(NUM_WORDS, key=len, reverse=True))
                      + r")\s+(?:[A-Za-z-]+\s+){0,2}?" + COUNT_NOUN + r"\b", re.I)
HEDGE_RE = re.compile(r"\b(?:suggests?|suggesting|may|might|possibly|perhaps|likely|probably|presumably|appears?|seems?|"
                      r"implies|implying|(?:this|the|that) (?:difference|gap|discrepancy) indicates)\b", re.I)
MISSING_RE = re.compile(r"\b(?:does|do|did) not (?:provide|give|include|contain|state|report|list|show|specify)\b|"
                        r"\bnot (?:available|provided|given|stated|reported|included|specified)\b|\bunavailable\b|"
                        r"\bcannot be (?:determined|calculated|computed|derived|established)\b|\bno (?:total|overall)\b|"
                        r"\bonly (?:a|the) subset\b", re.I)
WHOLE_RE = re.compile(r"\b(?:total|overall|denominator|whole|entire)\b", re.I)
GIVES_TOTAL = re.compile(r"\b(?:of|out of)\s+(?:all\s+|the\s+)?\d[\d,]*|\b(?:total|all)\b[^;:]{0,40}?\d|\d[\d,]*\s+(?:in )?total\b",
                         re.I)
_APPROX = r"(?:about |around |approximately |roughly |nearly |almost )?"
CHANGE_FROM_RE = re.compile(r"\b(?:increase[sd]?|decrease[sd]?|rise|rose|risen|fell|fallen|fall|grew|grown|growth|"
                            r"drop(?:ped)?|declined?|up|down)\b[^.;,]{0,30}?\bfrom\s+" + _APPROX
                            + r"(\d[\d,]*(?:\.\d+)?)(?:[^.;,]{0,30}?\bto\s+" + _APPROX + r"(\d[\d,]*(?:\.\d+)?))?", re.I)
THAN_RE = re.compile(r"\b(?:(higher|more|greater|larger|bigger|above)|(lower|less|fewer|smaller|below))\s+than\s+"
                     + _APPROX + r"(\d[\d,]*(?:\.\d+)?)", re.I)
PCT_OF_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(?:%|per ?cent\b)\s+of\s+(?:the\s+|all\s+|its\s+)?"
                       r"(?:total\s+|whole\s+|overall\s+|entire\s+)?(?:of\s+)?(\d[\d,]*(?:\.\d+)?)(?![\d%])", re.I)
SHARE_ALL_RE = re.compile(r"(?<![\w.,])(\d[\d,]*(?:\.\d+)?)\s+[^.;%\d]{0,80}?(?:representing|which (?:is|represents)|accounting for|"
                          r"making up|or|=)\s+(?:a share of\s+|about\s+|approximately\s+|roughly\s+)?(\d+(?:\.\d+)?)\s*%\s+of\s+"
                          r"(?:all|the whole|the entire|every)\b(?!\s+(?:of\s+)?(?:the\s+|this\s+|that\s+)?(?:\w+\s+)?"
                          r"(?:group|subset|study|area|selection|class|category|sample|zone|block|them)\b)", re.I)
ALL_N_RE = re.compile(r"\bof (?:all|the total|total)\s+(\d{1,3}(?:,\d{3})+|\d{4,})\b", re.I)
NOT_BUT_RE = re.compile(r"\bnot\b(?:\s+\w+){0,3}?\s+(?:by|per|in|as|on)\s+(?:\w+\s+)?(\w{3,})\b[^.;]{0,60}?\bbut\b", re.I)
NOT_BOTH_RE = re.compile(r"^\s*ANSWER:\s*NO\b[^:]{0,20}?\bnot both\b\s*:?\s*", re.I)
DEP_CLAUSE = re.compile(r"\s*(?:representing|which|accounting|amounting|equal|equivalent|making|corresponding|or\b|"
                        r"i\.e\.|that is|this is|an? (?:increase|decrease|share|rise|drop|total))", re.I)
ID_TOKEN = re.compile(r"(?<![\w-])[A-Z]{1,6}[-_]?\d{2,}[A-Z0-9_-]*(?![\w-])|"
                      r"\b(?:[Oo]bject_?[Ii][Dd]|OBJECTID|objid|osm_id|gml_id)\s*[=:]?\s*'?\d+\b")
# "which tree/record/feature ... fails", "name the ...", "identify the ...": the answer must name the record
WHICH_Q = re.compile(r"\bwhich\s+(?:\w+\s+){0,2}?(?:record|row|feature|tree|building|stop|station|trip|route|item|entry|"
                     r"segment|link|node|polygon|geometry|asset|parcel|object)\w*\b|\bname the\b|\bidentify the\b", re.I)


def _figures(text: str) -> list[tuple[str, float, int, int, int]]:
    """(raw, value, decimals, start, end) of each figure in text; years and parts of names are not figures"""
    out = []
    for m in NUM.finditer(text):
        raw = m.group(0)
        s = raw.replace(",", "") if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", raw) else raw.split(",")[0]
        try:
            v = abs(float(s))
        except ValueError:
            continue
        out.append((raw, v, len(s.split(".")[1]) if "." in s else 0, m.start(), m.start() + len(s)))
    return out


def _is_year(raw: str, v: float) -> bool:
    return bool(re.fullmatch(r"(?:19|20)\d{2}", raw)) and 1900 <= v <= 2100


def _has(v: float, d: int, text: str) -> bool:
    """the figure v (written with d decimals) occurs in text, allowing rounding"""
    return any(abs(round(x, d) - v) < 1e-9 or (d == 0 and abs(x - v) <= 0.5) for _, x, *_ in _figures(text))


def _measure(fact: str) -> str:
    """what a fact measures: its heading with figures, years and file-name digits removed"""
    head = re.split(r":\s", fact, 1)[0][:120]
    return re.sub(r"\s+", " ", re.sub(r"[\d_.\-/=+]+", " ", head)).strip().lower()


def _cut_clause(sent: str, start: int, end: int):
    """sent without the trailing dependent comma clause that holds sent[start:end] (None if that is the main clause)"""
    c0 = sent.rfind(",", 0, start)
    if c0 < 0 or not DEP_CLAUSE.match(sent[c0 + 1:]):
        return None
    m = re.search(r"[,;]", sent[end:])
    c1 = end + m.start() if m else len(sent.rstrip(".!? "))
    return (sent[:c0] + sent[c1:]).strip()


GENERIC_WORDS = {"which", "there", "their", "these", "those", "total", "count", "numbe", "figur", "value", "provi", "recor",
                 "datas", "perce", "based", "every", "singl", "calcu", "share", "subse", "avail", "inclu", "deter",
                 "overa", "denom", "entir", "whole", "about", "other", "within", "selec", "repor", "state", "given"}


def _words(text: str) -> set[str]:
    """5-letter stems of the specific words of a text (generic data words left out)"""
    return {w[:5] for w in re.findall(r"[a-z]{5,}", text.lower())} - GENERIC_WORDS


def _count_grounded(raw: str, sources: str, asked: str) -> bool:
    """a count of things written in a speculative sentence is stated (with that number) somewhere in the sources"""
    v = NUM_WORDS.get(raw.lower())
    if v is None:
        try:
            v = float(raw.replace(",", ""))
        except ValueError:
            return True
    if v > 12 or not float(v).is_integer():
        d = len(raw.split(".")[1]) if "." in raw else 0
        return _has(v, d, sources + " " + asked)
    n = int(v)
    forms = [str(n)] + [w for w, k in NUM_WORDS.items() if k == n]
    alt = "|".join(re.escape(f) for f in forms)
    return bool(re.search(rf"(?<![\w.,-])(?:{alt})\s+(?:[A-Za-z-]+\s+){{0,2}}?{COUNT_NOUN}\b", sources, re.I)
                or re.search(rf"(?:difference|gap|change|differ\w*|apart)\b[^.;]{{0,20}}?[=:]?\s*[+-]?(?:{alt})\b(?![.,]?\d)",
                             sources, re.I)
                or re.search(rf"(?<![\w.,-])(?:{alt})(?![\w.,-])", asked, re.I))


def check_answer(ans: str, question: str, context: str, facts: list, results: list, notes: list,
                 extra: list[str]) -> tuple[str, list[str]]:
    """Remove sentences the facts contradict (a 'missing' claim for a figure they give, a change between figures that
    measure different things, a percentage put on a base it does not match, a speculative count nobody stated) and add
    the requested figures or identifiers of the lead facts that the answer left out. Returns the answer and a log."""
    fact_texts = [f["text"] for f in facts]
    res_texts = [r["text"] for r in results]
    sources = "\n".join(fact_texts + res_texts + list(notes) + list(extra))
    asked = question + " " + context
    sents = SENT_RE.split(ans.strip())
    if not sents or not fact_texts:
        return ans, []
    lead_vals = [(v, d) for raw, v, d, *_ in _figures(fact_texts[0]) if not _is_year(raw, v) and not (v <= 10 and d == 0)]
    lead = next((i for i, s in enumerate(sents)
                 if any(_has(v, dd, s) for v, d in lead_vals for dd in sorted({min(d, 2), d}))), 0)
    protected = {0, lead}
    log, out = [], []
    for i, s in enumerate(sents):
        why, new = "", s
        # (1) a claim that a total/count is missing or only a subset, when a fact the answer uses gives that total
        m = MISSING_RE.search(s)
        if m and WHOLE_RE.search(s[max(0, m.start() - 40): m.end() + 60]):
            tail = _words(s[m.start():])
            for f in fact_texts:
                used = [x for raw, x, d, *_ in _figures(f) if not _is_year(raw, x) and x > 10 and _has(x, d, ans)]
                if GIVES_TOTAL.search(f) and used and tail & _words(f):
                    why = "says a total is missing that the facts give"
                    break
        # (2) a change "from N" between figures of different measures (or in the wrong direction)
        for m in CHANGE_FROM_RE.finditer(s) if not why else []:
            raw_n = m.group(1)
            n = float(raw_n.replace(",", ""))
            dn = len(raw_n.split(".")[1]) if "." in raw_n else 0
            if _is_year(raw_n, n) or (n <= 10 and dn == 0) or _has(n, dn, asked):
                continue
            real = lambda xs: [(raw, v) for raw, v in xs if not _is_year(raw, v) and not (v <= 10 and float(v).is_integer())]
            if m.group(2):
                targets = real([(m.group(2), float(m.group(2).replace(",", "")))])
            else:  # the figure that changed: elsewhere in the sentence, else in the sentence before ("This is an increase from")
                targets = real([(raw, v) for raw, v, d, a, b in _figures(s) if a != m.start(1)])
                if not targets and i:
                    targets = real([(raw, v) for raw, v, *_ in _figures(sents[i - 1])])
            if not targets:
                continue
            raw_m, mv = targets[0]
            dm = len(raw_m.split(".")[1]) if "." in raw_m else 0
            f_n = [f for f in fact_texts if _has(n, dn, f)]
            f_m = [f for f in fact_texts if _has(mv, dm, f)]
            if not f_n or not f_m or any(_has(n, dn, t) and _has(mv, dm, t) for t in fact_texts + res_texts):
                continue
            word = m.group(0).lower()
            wrong_way = (mv < n and re.match(r"(?:increase|rise|rose|risen|grew|grown|growth|up)", word)) or \
                        (mv > n and re.match(r"(?:decrease|fell|fall|drop|declin|down)", word))
            if wrong_way or not {_measure(f) for f in f_n} & {_measure(f) for f in f_m}:
                why = f"change from {raw_n} compares figures of different measures"
                cut = _cut_clause(s, m.start(), m.end())
                if i in protected and cut:
                    new, why = cut, why + " (clause removed)"
                break
        # (3) "M than N" in the wrong direction
        for m in THAN_RE.finditer(s) if not why else []:
            if re.search(r"\b(?:not|no)\s+$", s[max(0, m.start() - 6):m.start()]):
                continue
            raw_n = m.group(3)
            n = float(raw_n.replace(",", ""))
            before = [(raw, v, b) for raw, v, d, a, b in _figures(s[:m.start()]) if not _is_year(raw, v)]
            if not before or _is_year(raw_n, n):
                continue
            raw_m, mv, b = before[-1]
            # only "M unit is higher than N unit" with the same unit right after both figures (e.g. two percentages)
            unit = lambda t: (re.match(r"\s*(%|[A-Za-z²]+)", t) or [None, None])[1]
            u_m, u_n = unit(s[b:]), unit(s[m.end():])
            if not u_m or u_m.lower() != (u_n or "").lower() or len(s[b:m.start()]) > 40:
                continue
            if (m.group(1) and mv < n) or (m.group(2) and mv > n):
                why = f"'{m.group(0)}' contradicts the figures"
                break
        # (4) "P% of N" where P is not 100*a/N for any figure a in the facts
        for m in PCT_OF_RE.finditer(s) if not why else []:
            raw_p, raw_b = m.group(1), m.group(2)
            p, b = float(raw_p.replace(",", "")), float(raw_b.replace(",", ""))
            dp = len(raw_p.split(".")[1]) if "." in raw_p else 0
            if b <= 0 or _is_year(raw_b, b) or not any(_has(b, 0 if b.is_integer() else 2, f) for f in fact_texts):
                continue
            if re.match(r"\s*(?:/|-\d|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b|or (?:less|more|fewer)\b|"
                        r"and (?:over|under|above|below)\b)", s[m.end():], re.I):
                continue  # the base is a label (period 16/17, date, class "50 or less"), not a quantity
            if any(re.search(r"(?<![\d.])" + re.escape(raw_p) + r"\s*%", f) and _has(b, 0 if b.is_integer() else 2, f)
                   for f in fact_texts):
                continue  # one fact states this percentage together with this base
            tol = 0.5 * 10 ** -dp + 1e-9
            if any(abs(100 * a / b - p) <= tol for _, a, *_ in _figures(sources + " " + asked)):
                continue
            why = f"{raw_p}% is not a share of {raw_b} in the facts"
            cut = _cut_clause(s, m.start(), m.end())
            if cut:
                new, why = cut, why + " (clause removed)"
            break
        # (5) a speculative sentence with a count that no fact, result or the question states
        if not why and HEDGE_RE.search(s):
            for m in COUNT_RE.finditer(s):
                if not _count_grounded(m.group(1), sources, asked):
                    why = f"speculative count '{m.group(0)}' is not in the facts"
                    break
        # (5b) "N records ..., representing P% of all records" where P is the share of a subset, not of the whole
        for m in SHARE_ALL_RE.finditer(s) if not why else []:
            raw_n, raw_p = m.group(1), m.group(2)
            n, p = float(raw_n.replace(",", "")), float(raw_p)
            dp = len(raw_p.split(".")[1]) if "." in raw_p else 0
            totals = [float(t.replace(",", "")) for f in fact_texts for t in ALL_N_RE.findall(f)]
            totals = [t for t in totals if t > n]
            if _is_year(raw_n, n) or not totals or any(abs(100 * n / t - p) <= 0.5 * 10 ** -dp + 1e-9 for t in totals):
                continue
            t = max(totals)
            new = s[:m.start(2)] + f"{100 * n / t:.{max(dp, 2)}f}" + s[m.end(2):]
            why = f"{raw_p}% is not {raw_n} as a share of all {t:,.0f} (corrected)"
            break
        # (5c) "not by X but by Y" when the lead fact states the counted records are X-ly ("hourly rows")
        m = None if why else NOT_BUT_RE.search(s)
        if m and re.search(r"\b" + re.escape(m.group(1)[:4]) + r"\w*", fact_texts[0], re.I) and \
                re.search(r"\b" + re.escape(m.group(1)[:4]), asked, re.I):
            why = f"negated claim about '{m.group(1)}' contradicts the lead fact"
        if why and new == s and i in protected:
            why = ""
        if why:
            log.append(f"{why}: {s}")
            if new != s:
                out.append(new)
            continue
        out.append(s)
    ans2 = (" ".join(out).strip() or ans) if log else ans
    # (5d) a direct "NO - not both" answer turned into "neither": the 'neither' clause is replaced by the fact's reason
    nb = next((f for f in fact_texts if NOT_BOTH_RE.match(f)), None)
    m = re.search(r"(?:[;,]\s*(?:and|but|so)?\s*|\.\s+|\s+)\bneither\b[^.]*\.?", ans2, re.I) if nb else None
    if m:
        body = NOT_BOTH_RE.sub("", nb, 1)[:450].rstrip(" ;,.")
        body = re.sub(r"\b[A-Z]{2,}(?:\s+[A-Z]{2,})*\b", lambda x: x.group(0).lower() if len(x.group(0)) > 3 else x.group(0), body)
        ans2 = ans2[:m.start()].rstrip(" ;,.") + ". Not both: " + body + "." + (" " + ans2[m.end():].strip() if ans2[m.end():].strip() else "")
        log.append("'neither' replaced by the 'not both' direct answer")
    # (6b) the question asks for a figure on both/each basis and the answer gives only some of the lead fact's percentages
    # only when the question asks for one count on two bases ("both with all casualties as the denominator and with
    # only known ages"); the added segment must re-express the same count ("= 12.25% of the 5,936 ...")
    if re.search(r"\b(?:both|each)\b.{0,80}\b(?:denominator|base|bases)\b|\bwith (?:all|only)\b.{0,80}\band (?:with|using)\b",
                 question, re.I | re.S):
        segs = [x.strip() for x in re.split(r";\s*", fact_texts[0])]
        pcts = [(sg, mm.group(1)) for sg in segs for mm in [re.search(r"(?<![\d.])(\d+(?:\.\d+)?)\s*%", sg)] if mm]
        have = [sg for sg, p in pcts if re.search(r"(?<![\d.])" + re.escape(p) + r"\s*%", ans2)]
        miss = [sg for sg, p in pcts if sg not in have and re.match(r"=\s*\d", sg)
                and not any(_has(float(p), dd, ans2) for dd in (1, 2))]
        if len(pcts) >= 2 and have and miss:
            fix = lambda t: re.sub(r"\b[A-Z]{3,}\b", lambda x: x.group(0).lower(), re.sub(r"^[^%]*?=\s*(?=\d)", "", t))
            add = "; ".join(fix(sg) for sg in miss[:2] if len(sg) < 160)
            if add:
                ans2 = ans2.rstrip() + f" Also: {add}."
                log.append("added the other requested percentage(s): " + add)
    # (6) identifiers of the direct-answer facts, when the question asks which/what and the answer names none of them
    if WHICH_Q.search(question):
        key_ids = []
        for f in fact_texts:
            if re.match(r"\s*(ANSWER|YES\b|NO\b)", f):
                ids = [x for x in dict.fromkeys(m.group(0) for m in ID_TOKEN.finditer(f))
                       if x.lower() not in asked.lower() and not re.match(r"(?:EPSG|SRC|CRS|UTM|ISO|LOD)", x, re.I)]
                if ids:
                    key_ids.append((f, ids))
        segs = []
        named = any(re.sub(r"\s+", " ", x).lower() in ans2.lower() for _, ids in key_ids for x in ids)
        if key_ids and not named:  # the first direct-answer fact that names records
            f, ids = key_ids[0]
            for x in ids:
                j = f.find(x)
                seg = re.split(r":\s|;\s", f[j:], 1)[0].strip(" .,")[:90]
                if not any(x in sg for sg in segs):
                    segs.append(seg)
        if segs:
            add = ("The record identified in the data is " if len(segs) == 1 else "The records identified in the data are ")
            ans2 += " " + add + "; ".join(segs[:6]) + "."
            log.append("added identifiers: " + "; ".join(segs[:6]))
    # (7) 'year = value' pairs of the lead fact for years the question names (and asks a figure for each/both of) that
    # the answer left out
    if re.search(r"\b(?:both|each|every|totals|respectively)\b", question, re.I):
        lead_f = fact_texts[0]
        head = re.split(r":\s", lead_f, 1)[0]
        body = lead_f[len(head):]
        pairs = list(re.finditer(r"(?<![\w/.-])((?:19|20)\d{2}(?:/(?:19|20)?\d{2})?)\s*=\s*([-+]?\d[\d,]*(?:\.\d+)?)(\s*%)?",
                                 body))
        named = [m for m in pairs if re.search(rf"(?<![\w/.-]){re.escape(m.group(1))}(?![\w/-])", question)]
        miss = []
        for m in named if len({m.group(1) for m in named}) >= 2 else []:
            label, raw = m.group(1), m.group(2)
            v = float(raw.lstrip("+-").replace(",", ""))
            d = len(raw.split(".")[1]) if "." in raw else 0
            if not re.search(rf"(?<![\w/.-]){re.escape(label)}(?![\w/-])", question, re.I):
                continue
            if any(_has(v, dd, ans2) for dd in {d, min(d, 2), min(d, 1)}):
                continue
            miss.append(f"{label} = {raw}{(m.group(3) or '').strip()}")
        if miss and head and len(head) < 120:
            label_head = re.sub(r"[A-Z]{2,}(?:\s+[A-Z]{2,})*", lambda x: x.group(0).lower(), head.strip())
            label_head = label_head[:1].upper() + label_head[1:]
            ans2 += f" {label_head}: " + "; ".join(miss) + "."
            log.append("added requested figures: " + "; ".join(miss))
    return ans2, log


def write(question, context, facts, results, notes, excerpts, manifest, temperature=0, seed=None):
    import vote as _vote
    if temperature == 0 and _vote.SAMPLE_TEMP > 0:  # sampled re-run (qa/vote.py QA_TEMP / QA_SEED)
        temperature, seed = _vote.SAMPLE_TEMP, (_vote.SAMPLE_SEED if seed is None else seed)
    ex, used = [], 0
    for c in excerpts:
        line = f"- {manifest[c['sid']]['Original_File']}, {c['loc']}: {c['text'][:600]}"
        if used + len(line) > EXCERPT_CHARS:
            continue
        ex.append(line)
        used += len(line)
    user = (f"QUESTION: {question}\n\nCONTEXT: {context}\n\nFACTS READ FROM THE DATA:\n"
            + "\n".join("- " + f["text"][:1500] for f in facts)
            + ("\n\nCOMPUTED RESULTS:\n" + "\n".join("- " + r["text"] for r in results) if results else "")
            + ("\n\nNOTES:\n" + "\n".join("- " + n for n in notes) if notes else "")
            + ("\n\nEXCERPTS:\n" + "\n".join(ex) if ex else ""))
    if WRITE_V2:
        # restate the parts of the question and the tools' direct answers last, where a 2B model attends most
        parts = question_parts(question)
        key = [f["text"][:400] for f in facts if re.match(r"\s*(ANSWER|YES\b|NO\b|CHANGE\b)", f["text"])][:3]
        if key:
            user += "\n\nDIRECT ANSWERS FROM THE DATA (state these; do not contradict them):\n" + "\n".join("- " + k for k in key)
        if len(parts) > 1:
            user += "\n\nANSWER EVERY PART:\n" + "\n".join(f"{i}. {p}" for i, p in enumerate(parts, 1))
    words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
    m = re.search(r"\b(one|two|three|four|five|six|\d)\s+decimal", question + " " + context, re.I)
    if m:
        n = words.get(m.group(1).lower()) or int(m.group(1))
        user += f"\n\nROUNDING: give the requested figures to {n} decimal places, copied from the facts (do not round further)."
    r = api("/api/chat", {
        "model": MODEL, "stream": False, "think": THINK_WRITE,
        **({} if THINK_WRITE else {"format": {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}}),
        "messages": [{"role": "system", "content": WRITE_SYSTEM if TIMETABLE_Q.search(question) else
                      "\n".join(l for l in WRITE_SYSTEM.splitlines() if not l.startswith("- Timetables:"))},
                     {"role": "user", "content": user}],
        "options": {"temperature": temperature, "seed": SEED if seed is None else seed, "num_ctx": NUM_CTX,
                    "num_predict": 2500 if THINK_WRITE else 450},
    })
    m = re.search(r"\{.*\}", r["message"].get("content", ""), re.S)
    ans = ""
    if m:
        try:
            ans = answer_text(json.loads(m.group(0)).get("answer", ""))
        except json.JSONDecodeError:
            pass
    if not ans:  # output cut off at the token limit: keep its complete sentences
        ans = salvage_answer(r["message"].get("content", ""))
    return ans, int(r.get("eval_count", 0))


REVISE = os.getenv("QA_REVISE", "off") == "on"  # tested 2026-12-12: slightly worse on the audit sample
REVISE_SYSTEM = """You check and correct a draft answer to a city planner's question. The FACTS were computed exactly from the data.
Write the corrected answer:
1. It must answer every numbered PART. For each part, state the figure, identifier, yes/no or reason the FACTS give.
2. Keep every correct figure, unit and identifier from the draft. If the question asks for a figure, count, total,
   denominator, excluded items, identifier or date that is in the FACTS but missing from the draft, add it.
3. Delete any sentence the FACTS, RESULTS or EXCERPTS do not support: guesses, speculation, remarks about information
   nobody asked for, and any comparison or claim that contradicts the FACTS.
4. Name each thing exactly as the FACTS do (a building is not a parcel; use the exact name or ID).
5. Copy numbers exactly; never compute new numbers.
Use 1-4 plain English sentences. Reply with JSON only: {"answer": "..."}"""
_NUM_RE = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")


def _nums(text: str) -> set:
    out = set()
    for m in _NUM_RE.findall(text or ""):
        v = m.replace(",", "")
        try:
            out.add(round(float(v), 6))
        except ValueError:
            pass
    return out


def revise(question, context, facts, results, notes, excerpts, manifest, draft):
    """One extra call that makes the draft complete and drops unsupported sentences; guarded by number checks."""
    ex, used = [], 0
    for c in excerpts:
        line = f"- {manifest[c['sid']]['Original_File']}, {c['loc']}: {c['text'][:400]}"
        if used + len(line) > EXCERPT_CHARS // 2:
            continue
        ex.append(line)
        used += len(line)
    parts = question_parts(question) or [question]
    user = (f"QUESTION: {question}\n\nCONTEXT: {context}\n\nFACTS:\n" + "\n".join("- " + f["text"][:1200] for f in facts)
            + ("\n\nRESULTS:\n" + "\n".join("- " + r["text"] for r in results) if results else "")
            + ("\n\nNOTES:\n" + "\n".join("- " + n for n in notes) if notes else "")
            + ("\n\nEXCERPTS:\n" + "\n".join(ex) if ex else "")
            + "\n\nPARTS TO ANSWER:\n" + "\n".join(f"{i}. {p}" for i, p in enumerate(parts, 1))
            + f"\n\nDRAFT ANSWER:\n{draft}")
    r = api("/api/chat", {
        "model": MODEL, "stream": False, "think": False,
        "format": {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]},
        "messages": [{"role": "system", "content": REVISE_SYSTEM}, {"role": "user", "content": user}],
        "options": {"temperature": 0, "seed": SEED, "num_ctx": NUM_CTX, "num_predict": 450},
    })
    gen = int(r.get("eval_count", 0))
    m = re.search(r"\{.*\}", r["message"].get("content", ""), re.S)
    new = ""
    if m:
        try:
            new = answer_text(json.loads(m.group(0)).get("answer", ""))
        except json.JSONDecodeError:
            pass
    if not new or len(new) < 20:
        return draft, gen, "revise: empty"
    known = _nums(" ".join([question, context, draft] + [f["text"] for f in facts] + [x["text"] for x in results]
                           + list(notes) + [c["text"] for c in excerpts]))
    support = _nums(" ".join([question, context] + [f["text"] for f in facts] + [x["text"] for x in results]
                             + list(notes) + [c["text"] for c in excerpts]))
    if _nums(new) - known:  # invented a number
        return draft, gen, "revise: rejected new number " + str(sorted(_nums(new) - known)[:3])
    lost = (_nums(draft) & support) - _nums(new) - _nums(question)
    if lost:  # dropped a supported figure
        return draft, gen, "revise: rejected lost figure " + str(sorted(lost)[:3])
    yn = lambda s: (re.match(r"\s*(yes|no)\b", s, re.I) or [None, None])[0]
    if yn(draft) and yn(new) and yn(draft).lower() != yn(new).lower():
        return draft, gen, "revise: rejected yes/no flip"
    return new, gen, "revise: applied"


DOC_QUOTES = os.getenv("QA_DOC_QUOTES", "on") != "off"
# yes/no, scope and meaning questions: their answers are usually stated in metadata, guides or publisher notes
CAVEAT_Q = re.compile(r"^\s*(?:can|could|is|are|does|do|did|should|would|was|were|may|must)\b|\bwhat (?:do|does|did) .{0,60}"
                      r"\b(?:mean|represent|cover|measure|stand for)\b|\bcoverage\b|\bscope\b|\bcaveat|\blimitation|"
                      r"\bsuitable\b|\bsafe to\b|\bassume\b|\btreat\b|\blabel\b|\bpresent (?:this|it|the)\b|"
                      # rules and tests quoted from a catalogue, dictionary or notes ("the consumption test quoted in ...")
                      r"\bquoted\b|\b(?:consumption|eligibility|means|income|qualifying) (?:test|rule|threshold)\b|"
                      r"\baccording to the (?:catalogue|catalog|metadata|dictionary|readme|guide|notes|documentation)\b",
                      re.I | re.M)
DOCS_FOR_QUOTES = (".md", ".txt", ".pdf", ".html", ".htm", ".xsd", ".docx")


def doc_quotes(question: str, context: str, source_ids: list[str], manifest: dict):
    """Verified quotes about the question from the packet's documentation files (guides, notes, metadata, PDFs)."""
    from docreader import read_batches
    doc_ids = [s for s in source_ids if s in manifest and (
        manifest[s]["Original_File"].lower().endswith(DOCS_FOR_QUOTES)
        or re.search(r"meta|catalog|dictionar|readme|notes|guide|capabilit|csw|derivation|licen", manifest[s]["Original_File"], re.I))]
    if not doc_ids:
        return [], 0, 0
    pool = retrieve(question, context, doc_ids, manifest, budget=9000, pin_guides=False, doc_mode=True)
    batches, cur, size = [], [], 0
    for c in pool:
        if size + len(c["text"]) > 4600 and cur:
            batches.append(cur)
            cur, size = [], 0
        cur.append(c)
        size += len(c["text"]) + 60
    if cur:
        batches.append(cur)
    notes, calls, gen = read_batches(question, context, batches[:2], manifest)
    return notes[:6], calls, gen


NUMBER_Q = re.compile(r"how (many|much)|what (was|is|were) the (total|number|share|percentage|average|mean|median)|percent|%|share|"
                      r"\brise\b|\bfall\b|increase|decrease|change|compare|average|mean|median|total|count|sum|difference|gap|"
                      r"rate|ratio|largest|smallest|highest|lowest|most|least|area|length|hectares|GWh|kWh|days", re.I)


def needs_numbers(question: str) -> bool:
    return bool(NUMBER_Q.search(question))


# a timetable question: clock times, departures/arrivals, connections, earliest/first/last services
TIMETABLE_Q = re.compile(r"\b\d{1,2}:\d{2}\b|\bdepart|\barriv|\bconnection|\bearliest\b|\bfirst and last\b", re.I)


def auto_timetable(question: str, context: str, tools: Tools):
    """A timetable look-up built without the model: a route chain in the CONTEXT ("A → B → C") gives a journey;
    otherwise stop names written in the question give departures (from the first named stop, to the second)."""
    import gtfs
    feed_sid = next((s for s in tools.manifest if tools.manifest[s]["Original_File"].lower().endswith(".zip")), next(iter(tools.manifest)))
    step = {"task": "timetable", "name": "timetable", "source_id": feed_sid, "_context": context, "_question": question}
    times = re.findall(r"\b(\d{1,2}:\d{2})\b", question)
    extra = []
    if len(times) >= 2:  # e.g. "reaching X at 08:54 and leaving at 09:00": the gap, for a minimum-transfer rule
        a, b = gtfs.secs(times[0]), gtfs.secs(times[1])
        extra.append({"name": "time_gap", "value": (b - a) // 60, "text": f"times in the question: {times[0]} to {times[1]} = {(b - a) // 60} minutes apart",
                      "sid": feed_sid, "loc": "question times", "claim": f"{times[0]} to {times[1]} = {(b - a) // 60} min"})
    m = re.search(r"\b(\d{1,2}:\d{2})\b", question)
    arrival_time = bool(m and re.search(r"(reach|arriv|get(s|ting)? (in|to))\w*\b[^.?]{0,30}$", question[:m.start()], re.I))
    chain = next((s for s in re.split(r"(?<=[.;])\s+", context) if "→" in s or "->" in s), "")
    if chain and arrival_time:
        return extra  # the first time is an arrival at an interchange, not a departure: no journey search from it
    if chain:
        parts = [x.strip() for x in re.split(r"→|->", chain)]
        parts[0] = parts[0].rsplit(":", 1)[-1].strip()
        parts[-1] = re.split(r"[.;]", parts[-1])[0].strip()
        if len(parts) >= 2 and all(parts):
            step.update(mode="journey", from_stop=parts[0], to_stop=parts[-1], via_stop="/".join(parts[1:-1]))
            if times:
                step["after"] = times[0]
    if "mode" not in step:
        names = set()
        for s in tools.manifest:
            if tools.manifest[s]["Original_File"].lower().endswith(".zip"):
                ts = dataengine.tables(str(tools._path(s)))
                if gtfs.is_feed(ts):
                    names |= set(ts["stops"]["stop_name"].dropna().astype(str))
        found = []
        for n in names:
            if len(gtfs.norm(n)) >= 5:
                m = re.search(r"(?<![A-Za-z0-9])" + re.escape(n) + r"(?![A-Za-z0-9])", question, re.I)
                if m:
                    found.append((m.start(), -len(n), n))
        found = [n for _, _, n in sorted(found)]
        found = [n for i, n in enumerate(found) if not any(n.upper() in o.upper() and n != o for o in found)]
        if not found:
            return extra
        step.update(mode="departures", from_stop=found[0], to_stop=found[1] if len(found) > 1 else "")
        if times:
            step["after"] = times[0]
            if len(times) > 1 and re.search(r"before|until|up to|not including|to \d", question, re.I):
                step["before"] = times[1]
    routes = set()
    for s in tools.manifest:
        if tools.manifest[s]["Original_File"].lower().endswith(".zip"):
            ts = dataengine.tables(str(tools._path(s)))
            if "routes" in ts:
                routes |= set(ts["routes"]["route_id"].dropna().astype(str))
    named = [r for r in routes if re.search(r"(?<![A-Za-z0-9])" + re.escape(r) + r"(?![A-Za-z0-9])", question)]
    if named and step["mode"] == "departures":
        step["route"] = "/".join(sorted(named))
    try:
        f, _, n = exec_timetable(step, tools)
    except Exception:
        return extra
    desc = ", ".join(f"{k}={step[k]!r}" for k in ("mode", "from_stop", "to_stop", "via_stop", "route", "after", "before") if step.get(k))
    return f + extra + [{"name": "timetable_query", "text": f"timetable look-up run automatically: {desc}",
                         "sid": step["source_id"], "loc": "timetable query", "claim": desc[:200]}]


def has_feed(tools: Tools) -> bool:
    import gtfs
    for s in tools.manifest:
        if tools.manifest[s]["Original_File"].lower().endswith((".zip", ".txt")):
            try:
                if gtfs.is_feed(dataengine.tables(str(tools._path(s)))):
                    return True
            except Exception:
                continue
    return False


# which kind of structured file a question is about, when both kinds are supplied
BLDG_Q = re.compile(r"building|roof|\blod\b|volume|mesh|solid|panel|\bpages?\b|inventory|ridge|\bbuilt\b|construction|storey|3dbag|cityjson", re.I)
FEED_Q = re.compile(r"\bstops?\b|route|operator|fare|cost|wheelchair|accessib|weekday|calendar|timetable|\bfeeds?\b|\bbus|\btrips?\b|gtfs|journey", re.I)


def _kind_sources(tools: Tools):
    """(GTFS feed sources, CityJSON sources) among the question's files."""
    import cityjson
    import gtfs
    feeds, cj = [], []
    for s in tools.manifest:
        name = tools.manifest[s]["Original_File"].lower()
        try:
            if name.endswith((".zip", ".txt")) and gtfs.is_feed(dataengine.tables(str(tools._path(s)))):
                feeds.append(s)
            elif name.endswith(".json") and cityjson.is_cityjson(json.load(open(tools._path(s), encoding="utf-8"))):
                cj.append(s)
        except Exception:
            continue
    return feeds, cj


def _safe_domain(fn, question, context, tools):
    """A failing domain tool must never break the question: report it and fall through to the next tool."""
    try:
        return fn(question, context, tools)
    except Exception as e:  # noqa: BLE001
        print(f"{fn.__name__} failed: {type(e).__name__}: {e}", flush=True)
        return []


def auto_domain(question: str, context: str, tools: Tools, timetable_q: bool):
    """Exact facts from a GTFS feed profile or from CityJSON geometry, chosen by what the question is about.
    Returns (facts, sources of the other kind, kind) or ([], [], '')."""
    import cityjson
    import gtfs
    feeds, cj = _kind_sources(tools)
    b, f = bool(BLDG_Q.search(question)), bool(FEED_Q.search(question))
    if not (b or f):
        b, f = bool(BLDG_Q.search(context)), bool(FEED_Q.search(context))
    if cj and b and not f:
        label_sid = {tools.manifest[s]["Original_File"]: s for s in cj}
        pages, buildings = cityjson.load([(tools.manifest[s]["Original_File"], str(tools._path(s))) for s in cj])
        out = [{"name": f"cityjson_{i}", "text": t, "sid": label_sid.get(lab, cj[0]),
                "loc": "CityJSON feature array, decoded with the file's transform (computed from coordinates)", "claim": t[:200]}
               for i, (t, lab) in enumerate(cityjson.facts(pages, buildings, question, context))]
        return out, feeds, "cityjson"
    r = _safe_domain(gtfs_domain, question, context, tools)
    if r:
        return r, [], "gtfsstation"
    if feeds and f and not b and not timetable_q:
        label_sid = {tools.manifest[s]["Original_File"]: s for s in feeds}
        prof = gtfs.profile([(tools.manifest[s]["Original_File"], dataengine.tables(str(tools._path(s)))) for s in feeds])
        out = [{"name": f"feed_{i}", "text": t, "sid": label_sid.get(lab, feeds[0]),
                "loc": "agency/stops/routes/trips/calendar tables (feed profile)", "claim": t[:200]}
               for i, (t, lab) in enumerate(prof)]
        return out, cj, "gtfs"
    r = _safe_domain(keymatch_domain, question, context, tools)
    if r:
        return r, [], "keymatch"
    r = _safe_domain(netex_domain, question, context, tools)
    if r:
        return r, [], "netex"
    r = _safe_domain(point_domain, question, context, tools)
    if r:
        return r, [], "pointlayers"
    r = _safe_domain(stats19_domain, question, context, tools)
    if r:
        return r, [], "stats19"
    r = _safe_domain(bike_domain, question, context, tools)
    if r:
        return r, [], "bikeshare"
    r = _safe_domain(sim_domain, question, context, tools)
    if r:
        return r, [], "simtable"
    r = _safe_domain(snap_domain, question, context, tools)
    if r:
        return r, [], "snapshots"
    r = _safe_domain(gas_domain, question, context, tools)
    if r:
        return r, [], "gasstats"
    r = _safe_domain(series_domain, question, context, tools)
    if r:
        return r, [], "loadseries"
    r = _safe_domain(table_domain, question, context, tools)
    if r:
        return r, [], "featuretable"
    r = _safe_domain(pub_domain, question, context, tools)
    if r:
        return r, [], "pubtable"
    r = _safe_domain(period_domain, question, context, tools)
    if r:
        return r, [], "periodtable"
    r = _safe_domain(raster_domain, question, context, tools)
    if r:
        return r, [], "raster"
    r = _safe_domain(ifc_domain, question, context, tools)
    if r:
        return r, [], "ifc"
    r = _safe_domain(year_domain, question, context, tools)
    if r:
        return r, [], "yeartable"
    r = _safe_domain(grid_domain, question, context, tools)
    if r:
        return r, [], "monthgrid"
    r = _safe_domain(graph_domain, question, context, tools)
    if r:
        return r, [], "graphsqlite"
    r = _safe_domain(bldg_domain, question, context, tools)
    if r:
        return r, [], "buildingrecords"
    r = _safe_domain(geo_domain, question, context, tools)
    if r:
        return r, [], "geoviews"
    r = _safe_domain(json_domain, question, context, tools)
    if r:
        return r, [], "jsonrecords"
    r = _safe_domain(profile_domain, question, context, tools)
    if r:
        return r, [], "csvprofile"
    return [], [], ""


ARITH_Q = re.compile(r"[€$£]\s?\d|\d\s*(?:€|\$|£|EUR|USD|GBP|units)\b|\bper\s+(?:m²|m2|square|unit|hectare|ha|km)|\bbudget\b|\bcharge\b|"
                     r"\bcost\b|\bprice\b|\brate of\b|multipl|\bdivid|\bconvert|in metres|in square metres|in hectares", re.I)
ARITH_TRIGGER = re.compile(r"[€$£]\s?\d|\d\s*(?:€|\$|£|EUR|USD|GBP)\b|per\s+(?:m²|m2|square metre|sq|unit|hectare|ha\b|km)", re.I)
ARITH_SYSTEM = """You write the arithmetic a question needs, using figures from FACTS and numbers stated in the QUESTION/CONTEXT.
Python evaluates each expression exactly. Copy every number exactly as written (no rounding, no thousands commas).
Use only numbers, + - * / ( ) and round(x, n). Name each result briefly. If no arithmetic is needed, return an empty list.
Example shape (RATE, AREA and BUDGET stand for the real numbers you copy from the question and facts):
question "charge RATE per m2 of the AREA m2 footprint; is BUDGET enough?" ->
{"calculations": [{"name": "charge", "expr": "RATE * AREA"}, {"name": "budget_minus_charge", "expr": "BUDGET - RATE * AREA"}]}
Never copy RATE/AREA/BUDGET literally: write the actual numbers.
Reply with JSON only."""


def auto_arith(question: str, context: str, facts: list):
    """One model call that writes arithmetic over the exact figures; Python evaluates it."""
    from pipeline import safe_eval, grounded
    user = (f"QUESTION: {question}\n\nCONTEXT: {context}\n\nFACTS:\n" + "\n".join("- " + f["text"][:700] for f in facts[:12])
            + "\n\nReturn the calculations JSON.")
    schema = {"type": "object", "properties": {"calculations": {"type": "array", "maxItems": 6, "items": {
        "type": "object", "properties": {"name": {"type": "string"}, "expr": {"type": "string"}}, "required": ["name", "expr"]}}},
        "required": ["calculations"]}
    r = api("/api/chat", {"model": MODEL, "stream": False, "think": False, "format": schema,
                          "messages": [{"role": "system", "content": ARITH_SYSTEM}, {"role": "user", "content": user}],
                          "options": {"temperature": 0, "seed": SEED, "num_ctx": NUM_CTX, "num_predict": 400}})
    out = []
    try:
        calcs = repair_json(r["message"]["content"]).get("calculations") or []
    except Exception:
        calcs = []
    for c in calcs[:6]:
        expr = re.sub(r"(?<=\d),(?=\d{3}\b)", "", str(c.get("expr", "")))
        if not re.fullmatch(r"[\d\s.+\-*/()e,round]+", expr) or not re.search(r"\d", expr):
            continue
        if not grounded(expr, question + " " + context + " " + " ".join(f["text"] for f in facts)):
            continue
        try:
            v = float(safe_eval(expr))
        except Exception:
            continue
        name = re.sub(r"\W", "_", str(c.get("name") or "calc"))[:40]
        out.append({"name": name, "text": f"{name} = {expr} = {v:.10g} (rounded {round(v, 2):,.2f})"})
    return out, int(r.get("eval_count", 0))


PUB_Q = re.compile(r"\bmean|median|sample|dwelling|how much|how many|difference|ratio|percent|%|total|combine|compare|"
                   r"kWh|MWh|TWh|figure|precision|rounding|20\d\d", re.I)


def pub_domain(question: str, context: str, tools: Tools):
    """Facts from published workbooks with side-by-side titled sub-tables (count / mean / median by year)."""
    import pubtable
    if not PUB_Q.search(question):
        return []
    books, sid = [], {}
    for s in tools.manifest:
        name, path = tools.manifest[s]["Original_File"], str(tools._path(s))
        if pubtable.is_pub(path):
            books.append((name, path))
            sid[name] = s
    if not books:
        return []
    try:
        fs = pubtable.facts(books, question, context)
    except Exception as e:
        print(f"published-table facts failed: {type(e).__name__}: {e}", flush=True)
        return []
    return [{"name": f"pub_{i}", "text": t, "sid": sid.get(lab, next(iter(sid.values()))),
             "loc": "published table sheet (count / mean / median sub-tables, year row)", "claim": t[:200]}
            for i, (t, lab) in enumerate(fs[:8])]


def year_domain(question: str, context: str, tools: Tools):
    """Facts from small yearly tables with cumulative and annual columns."""
    import yeartable
    paths, sid = [], {}
    for s in tools.manifest:
        name, path = tools.manifest[s]["Original_File"], str(tools._path(s))
        paths.append((name, path))
        sid[name] = s
    if not any(yeartable.is_yeartable(p) for _, p in paths):
        return []
    try:
        fs = yeartable.facts(paths, question, context)
    except Exception as e:
        print(f"year-table facts failed: {type(e).__name__}: {e}", flush=True)
        return []
    return [{"name": f"year_{i}", "text": t, "sid": sid.get(lab, next(iter(sid.values()))),
             "loc": "yearly rows (whole table)", "claim": t[:200]}
            for i, (t, lab) in enumerate(fs[:5])]


def grid_domain(question: str, context: str, tools: Tools):
    """Facts from month-by-year grid CSVs (month rows, year columns, a Totals row)."""
    import monthgrid
    paths, sid = [], {}
    for s in tools.manifest:
        name, path = tools.manifest[s]["Original_File"], str(tools._path(s))
        paths.append((name, path))
        sid[name] = s
    if not any(monthgrid.is_grid(p) for _, p in paths):
        return []
    try:
        fs = monthgrid.facts(paths, question, context)
    except Exception as e:
        print(f"month-grid facts failed: {type(e).__name__}: {e}", flush=True)
        return []
    return [{"name": f"grid_{i}", "text": t, "sid": sid.get(lab, next(iter(sid.values()))),
             "loc": "month rows x year columns (Totals row compared)", "claim": t[:200]}
            for i, (t, lab) in enumerate(fs[:6])]


def profile_domain(question: str, context: str, tools: Tools):
    """Profile facts for record-level CSV columns the question names (blanks, <=0, value counts, keys, coordinates)."""
    import csvprofile
    paths, sid = [], {}
    for s in tools.manifest:
        name, path = tools.manifest[s]["Original_File"], str(tools._path(s))
        paths.append((name, path))
        sid[name] = s
    if not any(csvprofile.is_record_csv(p) for _, p in paths):
        return []
    try:
        fs = csvprofile.facts(paths, question, context)
    except Exception as e:
        print(f"csv-profile facts failed: {type(e).__name__}: {e}", flush=True)
        return []
    if not fs or all(re.match(r"[^:]+: [\d,]+ data rows \(header excluded\)", t) for t, _ in fs):
        return []  # a bare row count is not worth replacing the planner
    return [{"name": f"profile_{i}", "text": t, "sid": sid.get(lab, next(iter(sid.values()))),
             "loc": "CSV rows (every row read as text; computed over the whole file)", "claim": t[:200]}
            for i, (t, lab) in enumerate(fs[:6])]


def keymatch_domain(question: str, context: str, tools: Tools):
    """Shared / one-side-only key counts between a delimited table and an XML file's elements (match by id/GUID)."""
    import keymatch
    if not keymatch.KEYMATCH_Q.search(question):
        return []
    paths, sid = [], {}
    for s in tools.manifest:
        name = tools.manifest[s]["Original_File"]
        paths.append((name, str(tools._path(s))))
        sid[name] = s
    return [{"name": f"keymatch_{i}", "text": t, "sid": sid.get(lab, next(iter(sid.values()))),
             "loc": "table key column vs XML element id attributes (every row and element read)", "claim": t[:200]}
            for i, (t, lab) in enumerate(keymatch.facts(paths, question, context))]


def netex_domain(question: str, context: str, tools: Tools):
    """Facts from SNCF NeTEx station-accessibility XML, the equipment-status CSV and the station-hours CSV."""
    import netex
    paths, sid = [], {}
    for s in tools.manifest:
        name = tools.manifest[s]["Original_File"]
        paths.append((name, str(tools._path(s))))
        sid[name] = s
    names = [n.lower() for n, _ in paths]
    if not any(n.startswith("netex") and n.endswith(".xml") for n in names) and \
            not any("station-hours" in n for n in names):
        return []
    pick = lambda lab: next((v for k, v in sid.items() if (lab == "status" and k.lower().startswith("equipment-status"))
                             or (lab == "hours" and "hours" in k.lower()) or k == lab), next(iter(sid.values())))
    locs = {"status": "Id_equipement row, Etat de fonctionnement (joined to the XML equipment id)",
            "hours": "station row, Jour de la semaine, Horaire en jour normal / jour férié (interval lengths computed)"}
    return [{"name": f"netex_{i}", "text": t, "sid": pick(lab),
             "loc": locs.get(lab, "StopPlace / Quay / EquipmentPlace elements (every element read)"), "claim": t[:200]}
            for i, (t, lab) in enumerate(netex.facts(paths, question, context))]


def gas_domain(question: str, context: str, tools: Tools):
    """Facts from gas-network open-data exports (monthly climate-correction / annual regional-sector tables)."""
    import gasstats
    paths, sid = [], {}
    for s in tools.manifest:
        name, path = tools.manifest[s]["Original_File"], str(tools._path(s))
        paths.append((name, path))
        sid[name] = s
    if not any(gasstats.kind(p) for _, p in paths):
        return []
    try:
        fs = gasstats.facts(paths, question, context)
    except Exception as e:
        print(f"gas facts failed: {type(e).__name__}: {e}", flush=True)
        return []
    return [{"name": f"gas_{i}", "text": t, "sid": sid.get(lab, next(iter(sid.values()))),
             "loc": "rows by year / month / region (computed over the CSV export)", "claim": t[:200]}
            for i, (t, lab) in enumerate(fs[:6])]


def point_domain(question: str, context: str, tools: Tools):
    """Facts from WFS point layers delivered as GeoJSON + GML/GeoPackage (+ XSD field documentation)."""
    import pointlayers
    paths, sid = [], {}
    for s in tools.manifest:
        name, path = tools.manifest[s]["Original_File"], str(tools._path(s))
        paths.append((name, path))
        sid[path] = s
    layers = pointlayers.find(paths)
    if not layers:
        return []
    src = next(iter(layers.values()))["geojson"]
    return [{"name": f"layer_{i}", "text": t, "sid": sid.get(src, next(iter(sid.values()))),
             "loc": "GeoJSON features of each layer (GML/GeoPackage are the same records), computed", "claim": t[:200]}
            for i, t in enumerate(pointlayers.facts(paths, question, context)[:7])]


def graph_domain(question: str, context: str, tools: Tools):
    """Facts from a labelled property-graph projection in SQLite (nodes/edges tables with JSON labels and properties)."""
    import graphsqlite
    paths, sid = [], {}
    for s in tools.manifest:
        name, path = tools.manifest[s]["Original_File"], str(tools._path(s))
        paths.append((name, path))
        sid[path] = s
    gp = graphsqlite.find(paths)
    if not gp:
        return []
    fs = graphsqlite.facts(paths, question, context)
    return [{"name": f"graph_{i}", "text": t, "sid": sid.get(gp, next(iter(sid.values()))),
             "loc": "nodes/edges tables (exact label membership, parsed properties_json, edge endpoints; computed)", "claim": t[:200]}
            for i, t in enumerate(fs[:7])]


def gtfs_domain(question: str, context: str, tools: Tools):
    """Facts from a GTFS Schedule feed with station internals (pathways/levels/transfers): routing, entrances, calendars, trips."""
    import gtfsstation
    paths, sid = [], {}
    for s in tools.manifest:
        name, path = tools.manifest[s]["Original_File"], str(tools._path(s))
        paths.append((name, path))
        sid[path] = s
    T = gtfsstation.find(paths)
    if not T:
        return []
    fs = gtfsstation.facts(paths, question, context)
    main = sid.get(T.get("pathways")) or next(iter(sid.values()))
    return [{"name": f"gtfsst_{i}", "text": t, "sid": main,
             "loc": "GTFS stops/pathways/levels/trips/stop_times/calendar/transfers tables (computed: shortest paths, geodesic distances, service-day counts)",
             "claim": t[:200]}
            for i, t in enumerate(fs[:7])]


def bldg_domain(question: str, context: str, tools: Tools):
    """Facts from building-register API extracts (JSON arrays of building objects with point/shape/address/ref/plot lists)."""
    import buildingrecords
    paths, sid = [], {}
    for s in tools.manifest:
        name, path = tools.manifest[s]["Original_File"], str(tools._path(s))
        paths.append((name, path))
        sid[buildingrecords._name(path)] = s
    if not buildingrecords.find(paths):
        return []
    fs = buildingrecords.facts(paths, question, context)
    return [{"name": f"bldg_{i}", "text": t, "sid": sid.get(lab, next(iter(sid.values()))),
             "loc": f"{lab} building objects joined by id (geometry projected and measured, links counted)", "claim": t[:200]}
            for i, (t, lab) in enumerate(fs[:7])]


def geo_domain(question: str, context: str, tools: Tools):
    """Facts from a register/inventory of GeoJSON point files plus bounded 2D/3D polygon views (+ hits XML, metadata)."""
    import geoviews
    paths, sid = [], {}
    for s in tools.manifest:
        name, path = tools.manifest[s]["Original_File"], str(tools._path(s))
        paths.append((name, path))
        sid[geoviews._name(path)] = s
    if not geoviews.find(paths):
        return []
    fs = geoviews.facts(paths, question, context)
    return [{"name": f"geo_{i}", "text": t, "sid": sid.get(lab, next(iter(sid.values()))),
             "loc": f"{lab or 'all files'} GeoJSON features (computed; projected metrics in the guide's CRS)", "claim": t[:200]}
            for i, (t, lab) in enumerate(fs[:7])]


def json_domain(question: str, context: str, tools: Tools):
    """Facts from inventory exports given as JSON arrays of flat records (+ portal metadata, conventions, cost CSV)."""
    import jsonrecords
    paths, sid = [], {}
    for s in tools.manifest:
        name, path = tools.manifest[s]["Original_File"], str(tools._path(s))
        paths.append((name, path))
        sid[jsonrecords._name(path)] = s
    found = jsonrecords.find(paths)
    if not found:
        return []
    fs = jsonrecords.facts(paths, question, context)
    if not fs:
        return []
    return [{"name": f"records_{i}", "text": t, "sid": sid.get(lab, next(iter(sid.values()))),
             "loc": f"{lab} JSON records (fields/filters computed over every row)", "claim": t[:200]}
            for i, (t, lab) in enumerate(fs[:7])]


def snap_domain(question: str, context: str, tools: Tools):
    """Facts from yearly snapshots of one register (same-header CSVs whose names carry the year)."""
    import snapshots
    paths, sid = [], {}
    for s in tools.manifest:
        name, path = tools.manifest[s]["Original_File"], str(tools._path(s))
        paths.append((name, path))
        sid[name] = s
    if not snapshots.find(paths):
        return []
    try:
        fs = snapshots.facts(paths, question, context)
    except Exception as e:
        print(f"snapshot facts failed: {type(e).__name__}: {e}", flush=True)
        return []
    return [{"name": f"snap_{i}", "text": t, "sid": sid.get(lab, next(iter(sid.values()))),
             "loc": "snapshot rows by Building name (computed over the listed rows)", "claim": t[:200]}
            for i, (t, lab) in enumerate(fs[:6])]


def sim_domain(question: str, context: str, tools: Tools):
    """Facts from a large named-column CSV that comes with a data-dictionary workbook (units, descriptions)."""
    import simtable
    paths, sid = [], {}
    for s in tools.manifest:
        name, path = tools.manifest[s]["Original_File"], str(tools._path(s))
        paths.append((name, path))
        sid[name] = s
    if not simtable.find(paths):
        return []
    try:
        fs = simtable.facts(paths, question, context)
    except Exception as e:
        print(f"sim-table facts failed: {type(e).__name__}: {e}", flush=True)
        return []
    return [{"name": f"sim_{i}", "text": t, "sid": sid.get(lab, next(iter(sid.values()))),
             "loc": "CSV lines (line 1 = header) / ReadMe dictionary rows", "claim": t[:200]}
            for i, (t, lab) in enumerate(fs[:6])]


def bike_domain(question: str, context: str, tools: Tools):
    """Facts from daily / hourly rental-count tables (dteday, cnt, casual, registered, calendar and weather codes)."""
    import bikeshare
    paths, sid = [], {}
    for s in tools.manifest:
        name, path = tools.manifest[s]["Original_File"], str(tools._path(s))
        paths.append((name, path))
        sid[name] = s
    if not any(bikeshare.kind(p) for _, p in paths):
        return []
    try:
        fs = bikeshare.facts(paths, question, context)
    except Exception as e:
        print(f"bike-table facts failed: {type(e).__name__}: {e}", flush=True)
        return []
    return [{"name": f"bike_{i}", "text": t, "sid": sid.get(lab, next(iter(sid.values()))),
             "loc": "daily / hourly table rows (computed over the whole file)", "claim": t[:200]}
            for i, (t, lab) in enumerate(fs[:6])]


def period_domain(question: str, context: str, tools: Tools):
    """Facts from annual series workbooks keyed by period labels (1978/1979, 16/17): cells, changes, screens, extremes."""
    import periodtable
    books, sid = [], {}
    for s in tools.manifest:
        name, path = tools.manifest[s]["Original_File"], str(tools._path(s))
        if path.lower().endswith((".xlsx", ".xlsm")) and periodtable.is_period(path):
            books.append((name, path))
            sid[name] = s
    if not books:
        return []
    try:
        fs = periodtable.facts(books, question, context)
    except Exception as e:
        print(f"period-table facts failed: {type(e).__name__}: {e}", flush=True)
        return []
    return [{"name": f"period_{i}", "text": t, "sid": sid.get(lab, next(iter(sid.values()))),
             "loc": "worksheet rows by period label (cell references given)", "claim": t[:200]}
            for i, (t, lab) in enumerate(fs[:8])]


def table_domain(question: str, context: str, tools: Tools):
    """Facts from small coded-column tables (X1..Y2) the question addresses by column name, row or cell."""
    import featuretable
    tabs, sid = [], {}
    for s in tools.manifest:
        name, path = tools.manifest[s]["Original_File"], str(tools._path(s))
        if featuretable.is_table(path, question):
            tabs.append((name, path))
            sid[name] = s
    if not tabs:
        return []
    try:
        fs = featuretable.facts(tabs, question, context)
    except Exception as e:
        print(f"feature-table facts failed: {type(e).__name__}: {e}", flush=True)
        return []
    return [{"name": f"table_{i}", "text": t, "sid": sid.get(lab, next(iter(sid.values()))),
             "loc": "table rows (physical worksheet rows / CSV lines), computed over the whole table", "claim": t[:200]}
            for i, (t, lab) in enumerate(fs)]


def series_domain(question: str, context: str, tools: Tools):
    """Facts from wide load-diagram CSVs (timestamp + one numeric column per client at a fixed interval)."""
    import loadseries
    out = []
    for s in tools.manifest:
        name, path = tools.manifest[s]["Original_File"], str(tools._path(s))
        if loadseries.is_series(path):
            try:
                fs = loadseries.facts(path, name, question, context)
            except Exception as e:
                print(f"load-series facts failed: {type(e).__name__}: {e}", flush=True)
                continue
            out += [{"name": f"series_{len(out) + i}", "text": t, "sid": s,
                     "loc": "timestamp rows and client columns (computed over the whole file)", "claim": t[:200]}
                    for i, (t, _) in enumerate(fs)]
            try:
                metas = [(tools.manifest[m]["Original_File"], str(tools._path(m))) for m in tools.manifest
                         if tools.manifest[m]["Original_File"].lower().endswith(".json")]
                msid = {tools.manifest[m]["Original_File"]: m for m in tools.manifest}
                nf = loadseries.notes_facts(metas, question, loadseries.load(path)[1])
            except Exception as e:
                print(f"load-series notes failed: {type(e).__name__}: {e}", flush=True)
                nf = []
            if nf:
                lead = [x for x in nf if re.match(r"(?:NO|YES) - ", x[0])]
                rest = [x for x in nf if x not in lead]
                out = ([{"name": f"series_note_{i}", "text": t, "sid": msid.get(lab, s), "loc": "publisher metadata additional_info",
                         "claim": t[:200]} for i, (t, lab) in enumerate(lead)] + out
                       + [{"name": f"series_note_r{i}", "text": t, "sid": msid.get(lab, s), "loc": "publisher metadata additional_info",
                           "claim": t[:200]} for i, (t, lab) in enumerate(rest)])
                if lead or re.search(r"autumn|october|repeated hour", question, re.I):
                    # the coverage profile is noise for a pure publisher-notes question
                    out = [x for x in out if not x["text"].startswith("FILE COVERAGE")] or out
                    if not lead and re.search(r"autumn|october|repeated hour", question, re.I):
                        out.sort(key=lambda x: "AUTUMN" not in x["text"])
    return out


def stats19_domain(question: str, context: str, tools: Tools):
    """Facts from STATS19 road-safety tables (collision / vehicle / casualty / revisions CSVs + code-list workbook)."""
    import stats19
    paths, sid = {}, {}
    for s in tools.manifest:
        name, path = tools.manifest[s]["Original_File"], str(tools._path(s))
        if name.lower().endswith((".csv", ".xlsx", ".xls")):
            k = stats19.kind(path)
            if k:
                paths[k], sid[name] = (name, path), s
    if not ({"collision", "vehicle", "casualty", "revisions"} & set(paths)):
        return []
    try:
        fs = stats19.facts(paths, question, context)
    except Exception as e:
        print(f"STATS19 facts failed: {type(e).__name__}: {e}", flush=True)
        return []
    return [{"name": f"stats19_{i}", "text": t, "sid": sid.get(lab, next(iter(sid.values()))),
             "loc": "STATS19 tables joined on collision_index (+ vehicle_reference), codes from the data-guide workbook",
             "claim": t[:200]} for i, (t, lab) in enumerate(fs)]


def ifc_domain(question: str, context: str, tools: Tools):
    import ifc
    out = []
    wbs = [str(tools._path(s)) for s in tools.manifest if tools.manifest[s]["Original_File"].lower().endswith((".xlsx", ".xlsm", ".xls"))]
    for s in tools.manifest:
        name, path = tools.manifest[s]["Original_File"], str(tools._path(s))
        if name.lower().endswith(".ifc") and ifc.is_ifc(path):
            try:
                fs = ifc.facts(path, name, question, context, wbs)
            except Exception as e:
                print(f"IFC facts failed: {type(e).__name__}: {e}", flush=True)
                continue
            out += [{"name": f"ifc_{len(out) + i}", "text": t, "sid": s,
                     "loc": "IFC entities: IfcSpace / IfcBuildingStorey, property sets and Body geometry (computed from the model)",
                     "claim": t[:200]} for i, (t, _) in enumerate(fs)]
    return out


POINT_Q = re.compile(r"\bpoints?\b|\brecords?\b|\bcodes? \d|classification code|\.laz|\blas\b|point cloud|labelled \d+|class \d+ (?:points|records)", re.I)


def raster_domain(question: str, context: str, tools: Tools):
    """Facts from GeoTIFF rasters inside the supplied polygons (class areas, label changes, surface-minus-terrain)."""
    import lidar
    import rasterstats
    tifs, polys, texts, lases = [], [], [], []
    named_texts, text_sid = [], {}
    for s in tools.manifest:
        name, path = tools.manifest[s]["Original_File"], str(tools._path(s))
        low = name.lower()
        if low.endswith((".tif", ".tiff")) and rasterstats.is_geotiff(path):
            tifs.append((name, path, s))
        elif low.endswith((".las", ".laz")):
            lases.append((name, path, s))
        elif low.endswith((".geojson", ".json")):
            try:
                polys += [(n, i, g, e) for n, i, g, e in rasterstats.load_polygons(path)]
            except Exception:
                pass
        elif low.endswith((".md", ".txt")):
            try:
                texts.append(open(path, encoding="utf-8", errors="replace").read())
                named_texts.append((name, texts[-1]))
                text_sid[name] = s
            except OSError:
                pass
    # [v25] 'starting point', 'percentage points' are not point-cloud questions
    point_q = bool(POINT_Q.search(re.sub(r"\b(?:starting|reference|vantage|focal|key|talking|decimal|percentage)\s+points?\b|"
                                         r"\bpoint(?:s|ed|ing)?\s+out\b", " ", question, flags=re.I))) or (bool(lases) and not tifs)
    fs, out = [], []
    if tifs and (not point_q or re.search(r"raster|height difference|dsm|dtm|grid|pixel", question, re.I)):
        try:
            fs = rasterstats.facts([(n, p) for n, p, _ in tifs], polys, question, context, texts)
        except Exception as e:
            print(f"raster facts failed: {type(e).__name__}: {e}", flush=True)
    sid = {n: s for n, _, s in tifs}
    out = [{"name": f"raster_{i}", "text": t, "sid": sid.get(lab, tifs[0][2]),
            "loc": ("raster cells selected by centre inside the supplied polygon" if polys else "raster grids compared cell by cell")
                   + " (computed from the GeoTIFF grid)", "claim": t[:200]}
           for i, (t, lab) in enumerate(fs)]
    if out:
        # [v25] the notes' own words for a product/term the question names (e.g. a companion product that is not supplied)
        nf = rasterstats.notes_facts(question, named_texts)
        at = 1 if (out[0]["text"].startswith("ANSWER") or re.search(r"how (?:many|much)|\bwhat (?:is|are|was|were) the\b|percent|"
                                                                     r"\bshare\b|\barea\b|\bcount\b", question, re.I)) else 0
        out[at:at] = [{"name": f"notes_{i}", "text": t, "sid": text_sid[n], "loc": "supplied source notes (quoted)", "claim": t[:200]}
                      for i, (t, n) in enumerate(nf)]
        # [v25] a figure per resident/person needs a population that no supplied file gives
        if re.search(r"\bper[ -](?:resident|capita|person|head|inhabitant|household)s?\b", question, re.I):
            pop = False
            for s in tools.manifest:
                nm_ = tools.manifest[s]["Original_File"]
                if nm_.lower().endswith((".tif", ".tiff", ".las", ".laz")):
                    continue
                try:
                    txt = open(str(tools._path(s)), encoding="utf-8", errors="replace").read()
                except OSError:
                    continue
                if re.search(r"(?:popul|resident|inhabitant|household)\w*\W{0,5}[\"':= ]{0,5}[^\n]{0,30}?\d{3,}", txt, re.I):
                    pop = True
            if not pop:
                t = ("NOT IN THE SOURCES: none of the supplied files gives a population, resident or household count, so a figure per "
                     "resident/person cannot be computed from this case alone; only the map figure below (the numerator) is available")
                out.insert(0, {"name": "raster_pop", "text": t, "sid": tifs[0][2], "loc": "all supplied files checked for a population figure",
                               "claim": t[:200]})
    if lases and (point_q or out):
        for name, path, s in lases:
            try:
                lf = lidar.facts(name, path, context + " " + " ".join(texts), question, polys)
            except Exception as e:
                print(f"LAS header failed: {type(e).__name__}: {e}", flush=True)
                continue
            out += [{"name": f"las_{len(out) + i}", "text": t, "sid": s, "loc": "LAS public header and VLRs (read from the file)",
                     "claim": t[:200]} for i, (t, _) in enumerate(lf)]
    if out and re.search(r"date|when|month|year|acqui|flown|flight|collect|publish|window|period", question, re.I):
        for s in tools.manifest:
            name, path = tools.manifest[s]["Original_File"], str(tools._path(s))
            if not name.lower().endswith(".xml"):
                continue
            try:
                x = open(path, encoding="utf-8", errors="replace").read()
            except OSError:
                continue
            d = lambda v: f"{v[:4]}-{v[4:6]}-{v[6:8]}" if re.fullmatch(r"\d{8}", v) else v
            got = {k: [d(v.strip()) for v in re.findall(rf"<{k}>\s*([^<]+?)\s*</{k}>", x)] for k in ("begdate", "enddate", "caldate", "pubdate", "procdate")}
            parts = []
            if got["begdate"] or got["enddate"]:
                parts.append("time period of content = ACQUISITION WINDOW (FGDC timeperd/rngdates): "
                             + "; ".join(f"{b} to {e}" for b, e in zip(got["begdate"], got["enddate"])))
            if got["caldate"]:
                parts.append(f"single calendar date(s) {got['caldate'][:4]}")
            if got["pubdate"]:
                parts.append(f"publication date (pubdate, not the acquisition date) {got['pubdate'][0]}")
            if got["procdate"]:
                parts.append(f"processing date(s) {sorted(set(got['procdate']))[:4]}")
            if parts:
                out.insert(0, {"name": f"meta_{len(out)}", "text": f"METADATA {name}: " + "; ".join(parts), "sid": s,
                               "loc": "FGDC metadata XML date elements", "claim": "; ".join(parts)[:200]})
        # [v25] plain metadata JSON (e.g. boundary metadata): its date/year fields, when the question names one of them
        # ('a 2023 build date' -> buildDate), the year the data represent first
        words = lambda k: [w.lower() for w in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])", k)]
        dateish = re.compile(r"year|date|time|period|updat|build|creat|publish|release", re.I)
        for s in tools.manifest:
            name, path = tools.manifest[s]["Original_File"], str(tools._path(s))
            if not name.lower().endswith(".json"):
                continue
            try:
                j = json.loads(open(path, encoding="utf-8", errors="replace").read())
            except (OSError, ValueError):
                continue
            if not isinstance(j, dict) or j.get("type") == "FeatureCollection":
                continue
            keys = [k for k, v in j.items() if dateish.search(k) and isinstance(v, (str, int, float)) and str(v).strip()]
            ql = question.lower()
            if not any(words(k) and all(re.search(r"\b" + re.escape(w[:5]), ql) for w in words(k)) for k in keys):
                continue
            keys.sort(key=lambda k: 0 if re.search(r"represent|reference|valid", k, re.I) else 1)
            note = lambda k: (" (the year the data represent)" if re.search(r"represent|reference|valid", k, re.I) else
                              " (a production/update date of the file, not the year the data represent)"
                              if re.search(r"build|updat|creat|publish|release|download", k, re.I) else "")
            t = f"METADATA {name}: " + "; ".join(f"{k} = {j[k]}{note(k)}" for k in keys)
            out.insert(0, {"name": f"meta_{len(out)}", "text": t, "sid": s, "loc": "metadata JSON date/year fields", "claim": t[:200]})
        # [v22] CKAN catalogue JSON (package_show): temporal_coverage-from/-to and the notes sentence naming the survey window
        if re.search(r"date|when|month|year|acqui|flown|flight|collect|window|period", question, re.I):
            for s in tools.manifest:
                name, path = tools.manifest[s]["Original_File"], str(tools._path(s))
                if not name.lower().endswith(".json"):
                    continue
                try:
                    j = json.loads(open(path, encoding="utf-8", errors="replace").read())
                except (OSError, ValueError):
                    continue
                stack = [j] if isinstance(j, dict) else [x for x in j if isinstance(x, dict)] if isinstance(j, list) else []
                found = []
                while stack:  # walk nested dicts (package_show wraps the record in "result")
                    dd = stack.pop()
                    if any(str(k).startswith("temporal_coverage") for k in dd):
                        found.append(dd)
                    stack += [v for v in dd.values() if isinstance(v, dict)] + [x for v in dd.values() if isinstance(v, list) for x in v if isinstance(x, dict)]
                parts = []
                for dd in found:
                    val = lambda k: (dd.get(k)[0] if isinstance(dd.get(k), list) and dd.get(k) else dd.get(k)) or ""
                    fr, to = val("temporal_coverage-from"), val("temporal_coverage-to")
                    if fr or to:
                        parts.append(f"temporal coverage (ACQUISITION WINDOW, catalogue temporal_coverage-from/to) {fr} to {to}")
                    for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z])", str(dd.get("notes") or "")):
                        if re.search(r"\b(?:carried out|flown|captured|acquired|collected|surveyed)\b", sent, re.I) and re.search(r"\b(?:19|20)\d{2}\b", sent):
                            parts.append(f"notes: '{sent.strip()}'")
                            break
                parts = list(dict.fromkeys(parts))
                if parts:
                    t = f"METADATA {name}: " + "; ".join(parts)
                    out.insert(0, {"name": f"meta_{len(out)}", "text": t, "sid": s,
                                   "loc": "CKAN catalogue metadata fields temporal_coverage-from/to and notes", "claim": t[:200]})
    return out


def answer(question: str, context: str, source_ids: list[str], manifest: dict) -> dict:
    tools = Tools(source_ids, manifest)
    calls = gen = 0
    trace = {}
    # reports, papers and scanned sheets whose only other files are packet guides / page maps: two-step reader
    from pipeline import DOC_EXT, is_meta
    from imagetext import IMAGE_EXT
    files = [manifest[s]["Original_File"].lower() for s in source_ids if s in manifest]
    if any(f.endswith(DOC_EXT + IMAGE_EXT) for f in files) and all(
            f.endswith(DOC_EXT + IMAGE_EXT + (".md", ".txt")) or is_meta(f) for f in files):
        import docreader
        return docreader.answer(question, context, source_ids, manifest)
    excerpts = retrieve(question, context, source_ids, manifest)
    has_data = any(manifest[s]["Original_File"].lower().endswith(DATA_EXT + (".tif", ".tiff", ".ifc", ".las", ".laz"))
                   or re.match(r"netex.*\.xml$", manifest[s]["Original_File"].lower())  # SNCF NeTEx: netex_domain
                   for s in tools.manifest)
    has_table = any(manifest[s]["Original_File"].lower().endswith(DATA_EXT[:-1]) for s in tools.manifest)
    executed = None
    timetable_q = bool(TIMETABLE_Q.search(question)) and has_feed(tools)
    domain, other, kind = auto_domain(question, context, tools, timetable_q) if has_data else ([], [], "")
    if domain:  # exact facts from the structured files replace the model's own plan for this question
        trace["auto_domain"] = kind
        arith = []
        if ARITH_TRIGGER.search(question):
            try:
                arith, g = auto_arith(question, context, domain)
                calls += 1
                gen += g
            except Exception as e:
                trace["arith_error"] = f"{type(e).__name__}: {e}"
        executed = (domain, arith, [])
    if has_data and not domain:
        error = ""
        for attempt in range(2):
            try:
                p, g = plan(question, context, tools, excerpts, manifest, error)
            except Exception as e:
                trace["plan_error"] = f"{type(e).__name__}: {e}"
                break
            calls += 1
            gen += g
            trace[f"plan{attempt + 1}"] = p
            if attempt == 0 and timetable_q and not any(isinstance(s, dict) and s.get("task") == "timetable" for s in p.get("steps") or []):
                error = ("this question is about the bus/train timetable in the GTFS feed(s); plan a 'timetable' step "
                         "(mode 'departures' or 'journey') with stop names from the CONTEXT/question and the route names in FILES")
                trace["error1"] = error
                continue
            if not p.get("steps"):
                if attempt == 0 and has_table and needs_numbers(question):
                    error = ("you returned no steps, but this question asks for figures and the files include data tables; "
                             "plan steps that read the needed values (use 'table' for spreadsheets)")
                    trace["error1"] = error
                    continue
                break
            try:
                got = run_plan(p, tools, context, question)
            except Fail as e:
                error = str(e)
                trace[f"error{attempt + 1}"] = error
                continue
            failed = [n for n in got[2] if str(n).startswith("some steps failed")]
            if executed is not None:  # repair attempt: keep the first run's facts, add what the repaired plan read
                f0, r0, n0 = executed
                seen = {(x.get("sid"), x.get("loc"), x.get("text")) for x in f0}
                n0 = [n for n in n0 if not str(n).startswith("some steps failed")] if not failed else n0
                executed = (f0 + [x for x in got[0] if (x.get("sid"), x.get("loc"), x.get("text")) not in seen],
                            r0 + [x for x in got[1] if x not in r0], n0 + [n for n in got[2] if n not in n0])
                trace["repair"] = "merged" if not failed else "merged (repair also had failed steps)"
                break
            executed = got
            if failed and attempt == 0 and REPAIR:  # a part of the question would go unanswered: re-plan once
                error = (failed[0] + ". Plan again: fix the failed steps (check the sheet/section/column names "
                         "against FILES) and keep the steps that worked.")
                trace["error1"] = error
                continue
            break
    if timetable_q and not any(str(f.get("loc", "")).startswith(("stops/trips", "stop_times.txt"))
                               and not re.search(r":\s*0 (?:earliest journeys|departures|trips)", f.get("text", ""))
                               for f in (executed or ([],))[0]):
        tt = auto_timetable(question, context, tools)
        if tt:  # the model did not run a timetable step: give the writer the look-up anyway
            trace["auto_timetable"] = tt[-1]["text"]
            f0, r0, n0 = executed or ([], [], [])
            executed = (tt + f0, r0, n0)
    auto = auto_lookups(question, tools) if has_data and not domain else []
    if auto:  # rows for identifiers named in the question are always given to the writer
        f0, r0, n0 = executed or ([], [], [])
        seen = {(x["sid"], x["loc"]) for x in f0}
        executed = ([x for x in auto if (x["sid"], x["loc"]) not in seen] + f0, r0, n0)
    if executed is None and not has_data:  # document-only questions (reports, papers, scanned maps): two-step reader
        import docreader
        rec = docreader.answer(question, context, source_ids, manifest)
        rec["calls"] += calls
        rec["gen_tokens"] += gen
        rec["trace"] = {**trace, **rec["trace"]}
        return rec
    quotes = []
    if DOC_QUOTES and CAVEAT_Q.search(question):
        # scope/caveat questions ("Can I call this every tree?", "What do the geometries represent?"): the answer is in
        # the metadata, guides and notes, so read those for verified quotes and give them to the writer first
        try:
            quotes, c3, g3 = doc_quotes(question, context, source_ids, manifest)
            calls += c3
            gen += g3
        except Exception as e:
            trace["doc_quotes_error"] = f"{type(e).__name__}: {e}"
        if quotes:
            trace["doc_quotes"] = [f"{q['loc']}: {q['text']}" for q in quotes]
    if executed is None:  # failed plans: retrieval pipeline, with the verified documentation quotes first
        try:  # exact facts from a per-document tool (qa/paper_*.py, report_*.py) lead when one recognises the question
            from docreader import tool_facts
            quotes = tool_facts(question, context, source_ids, manifest, trace) + quotes
        except Exception as e:
            trace["tool_facts_error"] = f"{type(e).__name__}: {e}"
        data, c2, g2 = vote.ask_vote(ask, question, context, quotes + excerpts, manifest, calls, gen, SEED, trace)
        ans = re.sub(r"^#+\s*", "", answer_text(data.get("answer", "")), flags=re.M) or "Not determinable from the supplied sources."
        return {"answer": ans, "evidence": format_evidence(data, quotes + excerpts, manifest, question), "calls": calls + c2,
                "gen_tokens": gen + g2, "route": "text", "trace": trace}
    facts, results, notes = executed
    if FIELDDEFS and has_data:  # the documentation's own definition of a field the question asks about (qa/fielddefs.py)
        try:
            import fielddefs
            seen_t = {x.get("text") for x in facts}
            fd = [x for x in fielddefs.facts(question, context, tools) if x["text"] not in seen_t]
            if fd:
                k = 0
                while k < len(facts) and str(facts[k].get("text", "")).startswith("ANSWER"):
                    k += 1
                facts = facts[:k] + fd + facts[k:]
                trace["fielddefs"] = [x["text"][:240] for x in fd]
        except Exception as e:
            trace["fielddefs_error"] = f"{type(e).__name__}: {e}"
    ans, g = write(question, context, facts, results, notes, quotes + excerpts, manifest)
    calls += 1
    gen += g
    if ans and vote.VOTE > 1:  # self-consistency: extra samples, keep the medoid answer (qa/vote.py)
        cands = [ans]
        for s in range(1, vote.room(calls, gen, 1, g, vote.VOTE - 1) + 1):
            a2, g2 = write(question, context, facts, results, notes, quotes + excerpts, manifest,
                           temperature=vote.VOTE_TEMP, seed=SEED + s)
            calls += 1
            gen += g2
            cands.append(a2)
        if len(cands) > 1:
            support = "\n".join([question, context] + [f["text"] for f in facts] + [r["text"] for r in results]
                                + [str(n) for n in notes] + [c["text"] for c in quotes + excerpts])
            i, info = vote.pick(cands, question, support)
            ans = cands[i]
            trace["vote"] = {**info, "n": len(cands), "answers": [x[:300] for x in cands]}
    if ans and REVISE:
        try:
            ans, g, how = revise(question, context, facts, results, notes, quotes + excerpts, manifest, ans)
            calls += 1
            gen += g
            trace["revise"] = how
        except Exception as e:
            trace["revise"] = f"revise error: {type(e).__name__}: {e}"
    if not ans:
        ans = "; ".join(r["text"] for r in results) or "; ".join(f["text"] for f in facts)[:600]
    else:  # deterministic checks against the facts: contradicted sentences out, missing requested figures/identifiers in
        ans, fixes = check_answer(ans, question, context, facts, results, notes,
                                  [q["text"] for q in quotes] + [c["text"] for c in excerpts])
        from pipeline import post_answer
        ans, fx2 = post_answer(ans, question, quotes + excerpts, [], {})
        fixes += fx2
        import answer_guard
        ans, fx3 = answer_guard.lead_figures(ans, question, facts)
        support = "\n".join([question, context] + [f["text"] for f in facts] + [r["text"] for r in results] + list(notes)
                            + [q["text"] for q in quotes] + [c["text"] for c in excerpts])
        ans, fx4 = answer_guard.foreign_units(ans, support)
        fixes += fx3 + fx4
        if fixes:
            trace["answer_checks"] = fixes
    clean = lambda s: re.sub(r"[\r\n|]+", " ", str(s)).strip()
    evidence = [f"{f['sid']} | {manifest[f['sid']]['Original_File']}, {clean(f['loc'])} | {clean(f['claim'])[:200]}" for f in facts]
    evidence[3:3] = [f"{q['sid']} | {manifest[q['sid']]['Original_File']}, {clean(q['loc'])} | {clean(q['text'])[:200]}" for q in quotes[:2]]
    # a definition/caveat passage from a guide is useful evidence too
    for c in excerpts[:6]:
        if manifest[c["sid"]]["Original_File"].lower().endswith((".md", ".txt", ".pdf", ".html")):
            evidence.append(f"{c['sid']} | {manifest[c['sid']]['Original_File']}, {c['loc']} | definitions and conventions used")
            break
    trace.update({"facts": [f["text"] for f in facts], "results": [r["text"] for r in results], "notes": notes})
    return {"answer": ans, "evidence": list(dict.fromkeys(evidence))[:8], "calls": calls, "gen_tokens": gen,
            "route": "data", "trace": trace}
