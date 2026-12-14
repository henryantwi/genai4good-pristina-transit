"""Generic, question-agnostic fact tools for document questions (papers, reports). Nothing here knows any particular
question or document: every function works from the question's own wording and the supplied sources.

facts(question, context, source_ids, manifest) -> excerpts {sid, loc, text}, placed first for the writer:
  1. KEY FIGURES  - the source sentences / table rows that carry a number and share the question's most distinctive
                    terms (terms weighted by how rare they are in that document), verbatim with their page.
  2. DERIVED      - exact arithmetic on those figures: the complement 100 - p when the question asks about the share
                    outside / not meeting / without; p% of a total N when the document states N for a noun the question
                    uses ("431 bus stops"). Each derived line shows its inputs.
  3. DEFINITIONS  - sentences that define a term the question asks about ("... refer to ...", "... is defined as ...").
  4. PAGE MAP     - when the packet has a page map (excerpt vs original physical pages), the mapping for the pages cited.
The writer still has to reason; the tool only puts the exact figures, their arithmetic and their pages in front of it.
"""
from __future__ import annotations

import json
import math
import re

from readers import ROOT, chunks_for

STOP = set("""the and for that with this from are was were which what when where who whom whose how why can could would
should will shall may might must does did has have had not but its into than then them they their there these those our
your you we us is be been being also only just more most less least very much many such each other any all some per
about over under after before between within without outside inside based using used use data source sources report
paper study table figure page pages excerpt excerpts value values number numbers total share percent percentage rate
question answer brief briefing say says said state states stated quote write claim claims cite cited reported right
correct exactly actually really still yet both either whether same different difference""".split())
NUM = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
PCT = re.compile(r"(?<![\w.])(\d{1,3}(?:\.\d+)?)\s?%")
OUTSIDE = re.compile(r"\b(outside|beyond|not within|without|did not|do not|does not|failed|fail to|non-|remaining|rest of|"
                     r"excluded|not meet|not meeting|lack|lacking|missing|absent|uncovered|not covered|not compliant|"
                     r"non-compliant|complement|100\s?-|100 minus)\b", re.I)
DEFINE_Q = re.compile(r"\b(count(?:s|ed)? as|refer(?:s|red)? to|mean(?:s|t)?|defin\w*|consider(?:ed)?|classif\w*|"
                      r"what (?:is|are) (?:a|an|the)?|label\w*|represent\w*)\b", re.I)
DEFINE_S = re.compile(r"\b(refer(?:s|red)? to|(?:is|are) defined as|defined as|means|denotes|consist(?:s)? of|"
                      r"(?:is|are) considered|(?:is|are) classified as|corresponds? to|represents?)\b", re.I)
MAX_FIG, MAX_DEF, CUT = 6, 2, 320


def _is_meta(name: str) -> bool:
    from pipeline import is_meta
    return is_meta(name)


def _tok(s: str) -> list[str]:
    return [t for t in re.findall(r"[a-z][a-z\-]{2,}", s.lower()) if t not in STOP]


def _units(chunks):
    """(sid, loc, text) sentence/table-row units of the content chunks."""
    out = []
    for c in chunks:
        t = c.get("text", "")
        if t.startswith("TABLE ROWS"):
            head, _, body = t.partition("\n")
            cap = re.sub(r"^TABLE ROWS\s*\(?", "", head)[:120]
            for line in body.split("\n"):
                if re.search(r"\d", line):
                    out.append((c["sid"], c["loc"], f"[{cap.strip(' ():')}] {line.strip()}"))
            continue
        t = re.sub(r"\[page \d+\]", " ", t)
        for s in re.split(r"(?<=[.;!?])\s+(?=[A-Z0-9(\"“])|\n{2,}", t):
            s = re.sub(r"\s+", " ", s).strip()
            if 25 <= len(s) <= 900:
                out.append((c["sid"], c["loc"], s))
    return out


def _cut(s: str, terms: set, n: int = CUT) -> str:
    if len(s) <= n:
        return s
    low = s.lower()
    pos = [low.find(t) for t in terms if low.find(t) >= 0]
    start = max(0, min(pos) - n // 3) if pos else 0
    piece = s[start:start + n]
    if start:
        piece = "..." + piece.split(" ", 1)[-1]
    return piece.rsplit(" ", 1)[0] + "..."


def _weights(question: str, units) -> dict:
    """Question terms weighted by rarity across the document's units (idf); names in the question count double."""
    q = set(_tok(question))
    proper = {w.lower() for w in re.findall(r"\b[A-Z][a-zA-Z]{2,}\b", question)} - STOP
    n = len(units) or 1
    w = {}
    for t in q:
        df = sum(1 for _, _, s in units if t in s.lower())
        if df == 0:
            continue
        w[t] = math.log(n / df) * (2.0 if t in proper else 1.0)
    return w


def key_figures(question: str, units, k: int = MAX_FIG):
    w = _weights(question, units)
    if not w:
        return [], w
    qnums = {x.replace(",", "") for x in NUM.findall(question)}
    scored = []
    for sid, loc, s in units:
        if not re.search(r"\d", s) or re.fullmatch(r"[\d\W]+", s):
            continue
        low = s.lower()
        hit = [t for t in w if t in low]
        if len(hit) < 2:
            continue
        sc = sum(w[t] for t in hit)
        sc += 1.5 * len(qnums & {x.replace(",", "") for x in NUM.findall(s)})
        scored.append((sc, sid, loc, s))
    scored.sort(key=lambda x: -x[0])
    out, seen = [], set()
    for sc, sid, loc, s in scored:
        if scored and sc < 0.5 * scored[0][0]:  # weak matches only distract a 2B writer
            break
        key = s[:90]
        if key in seen:
            continue
        seen.add(key)
        out.append((sid, loc, _cut(s, set(w))))
        if len(out) >= k:
            break
    return out, w


def _totals(question: str, units) -> dict:
    """noun -> (N, sid, loc) for nouns of the question that the document states a count of; the most often stated N."""
    qn = {t for t in _tok(question) if t.endswith("s") and len(t) >= 4}
    found = {}
    for sid, loc, s in units:
        for m in re.finditer(r"(?<![\w.])(\d{2,3}(?:,\d{3})*|\d{2,7})\s+(?:[a-z\-]+\s){0,2}?([a-z\-]{4,}s)\b", s.lower()):
            noun = m.group(2)
            if noun in qn:
                n = int(m.group(1).replace(",", ""))
                found.setdefault(noun, {}).setdefault(n, []).append((sid, loc))
    out = {}
    for noun, ns in found.items():
        n, where = max(ns.items(), key=lambda kv: (len(kv[1]), kv[0]))
        if len(where) >= 2:  # stated at least twice: a document total, not a passing figure
            out[noun] = (n, where[0][0], where[0][1])
    return out


def _fmt(x: float, d: int = 2) -> str:
    return f"{x:,.{d}f}".rstrip("0").rstrip(".") if d else f"{x:,.0f}"


def derived(question: str, figs, totals) -> list[str]:
    lines = []
    outside = bool(OUTSIDE.search(question))
    for sid, loc, s in figs:
        for m in PCT.finditer(s):
            p = float(m.group(1))
            if not 0 < p < 100:
                continue
            d = len(m.group(1).split(".")[1]) if "." in m.group(1) else 0
            if outside:
                lines.append(f"{m.group(1)}% ({loc}) -> complement 100 - {m.group(1)} = {_fmt(100 - p, d)}%")
            low = s.lower()
            for noun, (n, tsid, tloc) in totals.items():
                if noun in low or noun.rstrip("s") in low:
                    c = p * n / 100
                    lines.append(f"{m.group(1)}% of {n:,} {noun} ({tloc}) = {_fmt(c, 2)} {noun}"
                                 + (f"; not: {_fmt(n - c, 2)}" if outside else ""))
    return list(dict.fromkeys(lines))[:8]


def definitions(question: str, units, w: dict, k: int = MAX_DEF):
    if not DEFINE_Q.search(question) and not re.search(r"[\"“'‘][^\"”'’]{3,40}[\"”'’]", question):
        return []
    quoted = {t for q in re.findall(r"[\"“'‘]([^\"”'’]{3,40})[\"”'’]", question) for t in _tok(q)}
    scored = []
    for sid, loc, s in units:
        if not DEFINE_S.search(s):
            continue
        low = s.lower()
        hit = [t for t in (quoted or set(w)) if t in low]
        if not hit:
            continue
        scored.append((sum(w.get(t, 1.0) for t in hit) + 2 * len(quoted & set(hit)), sid, loc, s))
    scored.sort(key=lambda x: -x[0])
    return [(sid, loc, _cut(s, set(w))) for _, sid, loc, s in scored[:k]]


def page_map(source_ids, manifest, figs) -> list[str]:
    pm = [s for s in source_ids if s in manifest and manifest[s]["Original_File"].lower() == "pagemap.json"]
    if not pm:
        return []
    try:
        data = json.loads((ROOT / manifest[pm[0]]["File"]).read_text(encoding="utf-8"))
        mp = {int(p["excerpt_physical_page"]): int(p["original_physical_page"]) for p in data.get("pages", [])}
    except (OSError, ValueError, KeyError, TypeError):
        return []
    out = []
    for sid, loc, _ in figs:
        m = re.match(r"page (\d+)$", loc)
        if m and int(m.group(1)) in mp:
            out.append(f"{manifest[sid]['Original_File']} excerpt physical {loc} = original physical page {mp[int(m.group(1))]}")
    return list(dict.fromkeys(out))


def facts(question: str, context: str, source_ids: list[str], manifest: dict) -> list[dict]:
    content = [s for s in source_ids if s in manifest and not _is_meta(manifest[s]["Original_File"])
               and manifest[s]["Original_File"].lower().endswith((".pdf", ".html", ".htm", ".txt", ".md", ".docx"))]
    if not content:
        return []
    units = []
    for s in content:
        try:
            units += _units(chunks_for(s, manifest[s]["File"]))
        except Exception:
            continue
    if not units:
        return []
    figs, w = key_figures(question, units)
    if not figs:
        return []
    out = [{"sid": sid, "loc": loc, "text": f"KEY FIGURE ({manifest[sid]['Original_File']}, {loc}): {s}"} for sid, loc, s in figs]
    der = derived(question, figs, _totals(question, units))
    if der:
        out.append({"sid": figs[0][0], "loc": figs[0][1], "text": "DERIVED (exact arithmetic on the key figures above): "
                    + "; ".join(der)})
    for sid, loc, s in definitions(question, units, w):
        out.append({"sid": sid, "loc": loc, "text": f"DEFINITION ({manifest[sid]['Original_File']}, {loc}): {s}"})
    pmap = page_map(source_ids, manifest, figs)
    if pmap:
        out.append({"sid": figs[0][0], "loc": figs[0][1], "text": "PAGE MAP: " + "; ".join(pmap)})
    return out
