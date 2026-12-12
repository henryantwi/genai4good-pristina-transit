"""Key overlap between a delimited table and the elements of an XML file ("match by station GUID: how many are shared
and how many occur on only one side?"). The table column whose values overlap the XML element ids the most is the key;
ids such as FR:123:LMO:<guid>:LOC are compared by the GUID they embed when the table's keys are GUIDs."""
from __future__ import annotations

import csv
import io
import re

KEYMATCH_Q = re.compile(r"\bmatch(?:ed|ing)?\s+(?:\w+\s+){0,2}?(?:by|on|using)\b|\bonly (?:on |in )?one side\b|\bone-to-one\b|"
                        r"\bshared\b.{0,80}\bonly\b|\boccur(?:s)? (?:only )?(?:in|on) (?:only )?one\b|\bin both\b.{0,60}\bonly\b",
                        re.I | re.S)
GUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)


def _table(path: str):
    raw = open(path, "rb").read().decode("utf-8-sig", errors="replace")
    head = raw[:5000]
    delim = max([";", ",", "\t", "|"], key=lambda d: head.splitlines()[0].count(d) if head else 0)
    rows = list(csv.reader(io.StringIO(raw), delimiter=delim))
    return (rows[0], rows[1:]) if rows else ([], [])


def _element_ids(path: str, question: str):
    """{tag: [id, ...]} for the XML element types whose names the question uses (StopPlaces -> StopPlace)."""
    text = open(path, "rb").read().decode("utf-8", errors="replace")
    words = {w.lower().rstrip("s") for w in re.findall(r"[A-Za-z][A-Za-z_-]{3,}", question)}
    out = {}
    for tag in set(re.findall(r"<([A-Za-z_][\w.-]*)\s[^>]*\bid=", text)):
        local = tag.split(":")[-1]
        if local.lower().rstrip("s") in words:
            out[tag] = re.findall(r"<" + re.escape(tag) + r"\s[^>]*?\bid=\"([^\"]*)\"", text)
    return out


def _norm(v: str, guid_mode: bool) -> str:
    v = v.strip()
    if guid_mode:
        m = GUID.search(v)
        return m.group(0).lower() if m else ""
    return v


def facts(paths: list[tuple[str, str]], question: str, context: str) -> list[tuple[str, str]]:
    if not KEYMATCH_Q.search(question):
        return []
    tables = [(n, p) for n, p in paths if n.lower().endswith((".csv", ".tsv", ".txt"))]
    xmls = [(n, p) for n, p in paths if n.lower().endswith(".xml")]
    if not tables or not xmls:
        return []
    asked = question + " " + context
    if len(xmls) > 1:  # the edition named in the question/context, else the newest one if the question says newer
        named = [x for x in xmls if re.sub(r"\.xml$", "", x[0], flags=re.I) in asked
                 or any(d in asked for d in re.findall(r"\d{6,}", x[0]))]
        if re.search(r"\bnewer|newest|latest|more recent\b", question, re.I):
            xmls = sorted(xmls, key=lambda x: re.findall(r"\d+", x[0]) or [""])[-1:]
        elif named:
            xmls = named[:1]
    xname, xpath = xmls[0]
    elems = _element_ids(xpath, question)
    if not elems:
        return []
    guid_q = bool(re.search(r"\bguid|uuid\b", question, re.I))
    best = None
    for tname, tpath in tables:
        header, rows = _table(tpath)
        for j, col in enumerate(header):
            vals = [r[j] for r in rows if j < len(r) and r[j].strip()]
            if not vals:
                continue
            gm = guid_q or sum(bool(GUID.fullmatch(v.strip())) for v in vals) > 0.9 * len(vals)
            tkeys = {_norm(v, gm) for v in vals} - {""}
            for tag, ids in elems.items():
                xkeys = {_norm(v, gm) for v in ids} - {""}
                shared = len(tkeys & xkeys)
                if shared and (best is None or shared > best[0]):
                    best = (shared, tname, col, len(vals), tkeys, tag, ids, xkeys, gm)
    if not best:
        return []
    shared, tname, col, nrows, tkeys, tag, ids, xkeys, gm = best
    only_t, only_x = len(tkeys - xkeys), len(xkeys - tkeys)
    how = (f"compared by the GUID embedded in each id (e.g. '{ids[0]}' -> '{_norm(ids[0], True)}')" if gm and ids
           and ids[0].strip().lower() != _norm(ids[0], True) else "compared as exact strings")
    dup_t, dup_x = nrows - len(tkeys), len(ids) - len(xkeys)
    text = (f"KEY MATCH: {tname} column '{col}' ({nrows:,} rows, {len(tkeys):,} distinct keys) vs {xname} <{tag}> id "
            f"attributes ({len(ids):,} elements, {len(xkeys):,} distinct keys), {how}: shared (in both) = {shared:,}; "
            f"only in {tname} = {only_t:,}; only in {xname} = {only_x:,}")
    if dup_t or dup_x:
        text += f"; duplicate keys: {dup_t:,} in {tname}, {dup_x:,} in {xname}"
    out = [(text, tname)]
    if re.search(r"one-to-one|complete|identical|exact copy|same set", question, re.I):
        ok = not only_t and not only_x and not dup_t and not dup_x
        out.insert(0, (f"ANSWER: {'YES' if ok else 'NO'} - {tname} is {'' if ok else 'not '}a complete one-to-one copy of "
                       f"the {tag} elements of {xname}: {shared:,} keys shared, {only_t:,} only in {tname}, "
                       f"{only_x:,} only in {xname}", tname))
    return out
