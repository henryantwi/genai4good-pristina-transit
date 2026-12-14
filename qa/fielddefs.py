"""Generic field-definition facts for data questions. Nothing here knows any particular question or dataset.

When a question names a field / column / code identifier (DHP, Date_Releve, vehicle_type, sszBemerkungen, a quoted
'term') AND asks what it means, measures, records, or whether it can stand in for something, the writer needs the
publisher's own definition, not a guess from the values. facts() finds, in the supplied documentation files only
(notes, readme, data dictionary, metadata, schema, guide), the lines that mention the identifier, preferring lines that
define it, and returns them verbatim with their file and locator.

facts(question, context, tools) -> [{name, text, sid, loc, claim}]  (claim = verbatim source text)
"""
from __future__ import annotations

import re
import unicodedata

from readers import chunks_for


def _fold(t: str) -> str:
    """Accent-free text for matching (Date_Releve ~ Date_relevé); output lines stay verbatim."""
    return "".join(ch for ch in unicodedata.normalize("NFKD", t) if not unicodedata.combining(ch))

ASK = re.compile(r"\bmean(?:s|ing|t)?\b|\bdefin\w*|\brepresent\w*|\brefer(?:s|red)?\s+to\b|\bstand(?:s)?\s+for\b|"
                 r"\bmeasur\w*|\bunits?\b|\binterpret\w*|\bsame\s+as\b|\binstead\s+of\b|\bsubstitut\w*|\bproxy\b|"
                 r"\bstand[- ]in\b|\bin\s+place\s+of\b|\blegend\b|\bdictionar\w*|\bdocument\w*|\binterchangeab\w*|"
                 r"\buse\b[^.?]{1,60}\bas\b|\blabel\w*\b|\bread\b|\bcaution\w*|\bguidance\b|\bassum\w*|\bwarn\w*|"
                 r"\btell\s+us\b|\bestablish\w*|\bsupport\w*|\bactually\s+(?:mean|give|contain|tell)\w*", re.I)
DOC_EXT = (".md", ".txt", ".pdf", ".docx", ".html", ".htm", ".xsd", ".rtf")
DOC_NAME = re.compile(r"dict|schema|meta|readme|notes?\b|notes|guide|codebook|code[-_ ]?list|legend|descri|definit|"
                      r"attribut|variables?|fields?|glossar|documentation|lisezmoi|dictionnaire|beschreib|understanding",
                      re.I)
DEF_S = re.compile(r"\b(?:means?|refers?\s+to|is\s+defined|defined\s+as|indicates?|denotes?|represents?|corresponds?\s+to|"
                   r"describes?|contains?|records?|gives?|is\s+the|are\s+the|measured|in\s+(?:metres|meters|cm|mm|kwh|"
                   r"kw|m2|m²|km|years?|days?))\b|:\s|\s[-–=]\s", re.I)
COMMON_CAPS = {"UK", "US", "USA", "EU", "CSV", "PDF", "GTFS", "JSON", "XML", "API", "ID", "IDS", "URL", "NOT", "AND", "OR",
               "THE", "GIS", "CRS", "UTC", "GMT", "TIFF", "LAS", "LAZ", "IFC", "NO", "YES", "OK", "AM", "PM", "KM",
               "KWH", "MWH", "GWH", "CO2", "ESA", "UN", "UNDP", "NASA", "OSM", "SQL", "BIM", "IEEE", "HTML", "WFS"}
MAX_FACTS, MAX_PER, CUT = 3, 2, 360
UNITS = {"kwh", "kw", "kva", "mwh", "gwh", "twh", "m2", "km2", "co2", "kgco2", "mw", "gw", "wh"}


def identifiers(question: str) -> list[str]:
    """Field-like tokens the question names: snake_case, camelCase, ALLCAPS abbreviations, and quoted terms."""
    out = []
    for m in re.finditer(r"['\"‘“`]([^'\"’”`]{2,40})['\"’”`]", question):
        t = m.group(1).strip()
        if len(t.split()) <= 4 and not re.fullmatch(r"[\d.,\s%]+", t):
            out.append(t)
    out += re.findall(r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b", question)
    out += re.findall(r"\b[a-z]+[A-Z][A-Za-z0-9]*\b", question)
    out += re.findall(r"\b[A-Z][a-z]+[A-Z][A-Za-z0-9]*\b", question)
    out += [w for w in re.findall(r"\b[A-Z][A-Z0-9]{1,7}\b", question) if w not in COMMON_CAPS and not w.isdigit()]
    seen, res = set(), []
    for t in out:
        if t.lower() in UNITS:
            continue
        if t.lower() not in seen:
            seen.add(t.lower())
            res.append(t)
    return res


def _doc_sources(tools) -> list[str]:
    out = []
    for s, m in tools.manifest.items():
        name = m["Original_File"]
        low = name.lower()
        size = int(m.get("Bytes") or 0) if str(m.get("Bytes") or "0").isdigit() else 0
        if low.endswith(DOC_EXT) or (DOC_NAME.search(name) and low.endswith((".csv", ".json", ".xlsx", ".xls", ".xml"))
                                     and size < 3_000_000):
            out.append(s)
    return out


def _lines(text: str) -> list[str]:
    out = []
    for para in re.split(r"\n\s*\n|\n(?=\s*[-*•]\s)|\n(?=\S+\s*[:=|])", text):
        para = re.sub(r"\s+", " ", para).strip()
        if not para:
            continue
        if len(para) <= CUT:
            out.append(para)
        else:
            out += [s.strip() for s in re.split(r"(?<=[.;!?])\s+(?=[A-Z0-9\"'(])", para) if s.strip()]
    return out


def facts(question: str, context: str, tools) -> list[dict]:
    if not ASK.search(question):
        return []
    ids = identifiers(question)
    if not ids:
        return []
    srcs = _doc_sources(tools)
    if not srcs:
        return []
    found = {}  # ident -> [(score, sid, loc, line)]
    for s in srcs:
        try:
            chunks = chunks_for(s, tools.manifest[s]["File"])
        except Exception:  # noqa: BLE001
            continue
        name = tools.manifest[s]["Original_File"]
        per_src = {}
        for c in chunks:
            for ln in _lines(c.get("text", "")):
                if len(ln) < 15:
                    continue
                fl = _fold(ln)
                for t in ids:
                    ft = _fold(t)
                    pats = [(r"(?<![\w])" + re.escape(ft) + r"(?![\w])", 0.0)]
                    if "_" in ft:  # snake_case field also written in prose with spaces ('vehicle type')
                        pats.append((r"(?<![\w])" + re.escape(ft.replace("_", " ")) + r"(?![\w])", -0.5))
                    m, pen = None, 0.0
                    for pat, pn in pats:
                        m = re.search(pat, fl) or (re.search(pat, fl, re.I) if not ft.isupper() else None)
                        if m:
                            pen = pn
                            break
                    if not m:
                        continue
                    # only lines ABOUT the identifier: it leads the line / row and a definition cue follows it
                    if m.start() >= 25 and not re.search(r"\b(?:HEADINGS|[A-Z]{1,2}\d+)\b", fl[:m.start()]):
                        continue
                    if ft.isupper() and not re.match(r"\s*[:=\u2013-]\s", fl[m.end():]):
                        continue  # an abbreviation counts only where a dictionary line defines it ('DHP : ...')
                    if re.search(r";\s*[A-Z]{1,2}\d+(?:\[[^\]]*\])?=-?\d+(?:\.\d+)?;", fl[m.end():m.end() + 60]):
                        continue  # a code-list row (field; code; label), not a definition
                    if not DEF_S.search(fl[m.end():m.end() + 130]):
                        continue
                    sc = 2.5 + pen
                    if DOC_NAME.search(name):
                        sc += 0.5
                    sc -= max(0, len(ln) - 250) / 250
                    per_src.setdefault(t, []).append((sc, s, c.get("loc", "file"), ln[:CUT], name))
        for t, rows in per_src.items():
            if len(rows) > 6 and all(re.search(r"\b[A-Z]{1,2}\d+(?:\[[^\]]*\])?=", r[3]) for r in rows):
                continue  # the field is only listed row after row (a code list / cell dump), no definition
            found.setdefault(t, []).extend(rows)
    out = []
    seen = set()
    for t in ids:
        rows = sorted(found.get(t, []), key=lambda x: -x[0])
        k = 0
        for sc, s, loc, ln, name in rows:
            if ln in seen or sc < 1.5:
                continue
            seen.add(ln)
            out.append({"name": f"fielddef_{len(out)}", "text": f"FIELD DEFINITION of '{t}' in {name} ({loc}), verbatim: {ln}",
                        "sid": s, "loc": loc, "claim": ln[:200]})
            k += 1
            if k >= MAX_PER or len(out) >= MAX_FACTS:
                break
        if len(out) >= MAX_FACTS:
            break
    return out
