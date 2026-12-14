"""Doc/text routes: an answer figure that no evidence claim carries, printed in exactly one place in the question's
content sources, gets that sentence as evidence.

The submit-time augment step adds a source sentence for an uncovered answer figure only when >=2 words around the
figure match in both texts, so a figure the answer restates in its own words ("Including 15,000 additional reports",
"the two denominators are 405 and 431") stays unsupported. When the figure has >=3 significant digits or a decimal
part (so a coincidental match is unlikely), is not one of the question's own (hypothetical) inputs, and occurs in
exactly one sentence across the question's non-guide sources (the same sentence in an HTML and a PDF copy counts once;
the PDF copy is preferred), that sentence is added verbatim (cut to a ~340-char window around the figure), provided
it shares >=2 content words with the answer sentence stating the figure. At most two lines are added.
"""
import csv
import json
import re
from pathlib import Path

import readers
from readers import chunks_for

NUM = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
STOP = set("""the and for that with this from are was were which data answer based have has had not but its into than then
them they their there these those what when where who will would should could can may might must does did each other such
only also more most very same some your you our any all both per one two use used using shows show shown states stated
state reported paper study authors total number""".split())
REF = re.compile(r"\b(?:[Ss]ections?|[Pp]ages?|p\.|[Tt]ables?|[Ff]ig(?:ure)?s?\.?|[Vv]ersions?|v)\s?\d[\d.]*(?:\s?(?:and|,|-|–)\s?\d[\d.]*)*")
_CH, _SIDS, _UNITS = {}, None, {}


def _chunks(sid, man):
    if sid not in _CH:
        try:
            _CH[sid] = chunks_for(sid, man[sid]["File"])
        except Exception:
            _CH[sid] = []
    return _CH[sid]


def _figs(t):
    out = set()
    for m in NUM.findall(t or ""):
        v = m.replace(",", "").rstrip(".")
        if "." in v:
            v = v.rstrip("0").rstrip(".")
        if len(v.replace(".", "")) >= 2 and not re.fullmatch(r"(19|20)\d\d|100", v):
            out.add(v)
    return out


def _words(t):
    return {w for w in re.findall(r"[a-z]{4,}", (t or "").lower()) if w not in STOP}


def _nz(x):
    return re.sub(r"[^a-z0-9]+", "", (x or "").lower())


def _qsids(question):
    global _SIDS
    if _SIDS is None:
        _SIDS = {}
        try:
            root = Path(readers.__file__).resolve().parent.parent
            for r in csv.DictReader(open(root / "Test.csv", encoding="utf-8")):
                _SIDS[r["Question"].strip()] = json.loads(r["Source_IDs"])
        except Exception:
            pass
    return _SIDS.get((question or "").strip(), [])


def _units(sid, man):
    """[(loc, sentence, figs)] of a source, [page N] markers resolved."""
    if sid not in _UNITS:
        res = []
        for c in _chunks(sid, man):
            loc0 = c.get("loc", "")
            pieces = re.split(r"\[page (\d+)\]", c.get("text", ""))
            segs = [(loc0, pieces[0])] + [(f"page {pieces[i]}" if loc0.startswith("page ") else loc0, pieces[i + 1])
                                          for i in range(1, len(pieces) - 1, 2)]
            for loc, seg in segs:
                for s in re.split(r"(?<=[.;!?])\s+(?=[A-Z(\[\"'])|\n", seg):
                    s = re.sub(r"\s+", " ", re.sub(r"https?://\S+", " ", s.replace("|", " "))).strip()
                    if len(s) >= 25 and "...." not in s:  # skip table-of-contents leader lines
                        res.append((loc, s, _figs(s)))
        _UNITS[sid] = res
    return _UNITS[sid]


def _window(s, fig, n=340):
    if len(s) <= n:
        return s
    m = next((m for m in NUM.finditer(s) if _figs(m.group()) == {fig}), None)
    if not m:
        return None
    lo = max(0, m.start() - n // 2)
    hi = min(len(s), lo + n)
    lo = max(0, hi - n)
    w = s[lo:hi]
    if lo > 0:
        w = w.split(" ", 1)[1]
    if hi < len(s):
        w = w.rsplit(" ", 1)[0]
    return w.strip() if fig in _figs(w) else None


def apply(ans, ev, question, context, rec, manifest):
    if (rec or {}).get("route") not in ("doc", "text") or not ans:
        return ans, ev
    from pipeline import is_meta
    claims = " ".join(e.split(" | ", 2)[-1] for e in ev)
    qfigs = _figs(question) | _figs(context)
    refs = _figs(" ".join(REF.findall(ans)))  # section / page / table / version numbers are not findings
    missing = [f for f in sorted(_figs(ans) - _figs(claims) - refs)
               if len(f.replace(".", "").lstrip("0")) >= 3 or "." in f]
    rowfigs = [f for f in sorted(_figs(ans) - _figs(claims) - refs - qfigs) if re.fullmatch(r"\d{2}", f)]
    if not missing and not rowfigs:
        return ans, ev
    sids = [s for s in _qsids(question) if s in manifest and not is_meta(manifest[s]["Original_File"])]
    # PDF copies first, so that a sentence printed in both an HTML and a PDF copy is cited from the PDF
    sids.sort(key=lambda s: not manifest[s]["Original_File"].lower().endswith(".pdf"))
    sents = re.split(r"(?<=[.;!?])\s+(?=[A-Z(])", ans)
    out, added = list(ev), 0
    for f in missing:
        if added >= 2:
            break
        hits, seen = [], set()
        for sid in sids:
            for loc, s, sf in _units(sid, manifest):
                if f in sf:
                    k = _nz(s)
                    if k not in seen:
                        seen.add(k)
                        hits.append((sid, loc, s))
        if len(hits) != 1:
            continue  # absent, or printed in several places (ambiguous)
        sid, loc, s = hits[0]
        target = " ".join(a for a in sents if f in _figs(a)) + " " + question
        if len(_words(target) & _words(s)) < (3 if f in qfigs else 2):  # a question figure needs more anchoring
            continue
        w = _window(s, f)
        if not w:
            continue
        line = f"{sid} | {manifest[sid]['Original_File']}, {loc} | {w}"
        if line not in out:
            out.append(line)
            added += 1
    for f in rowfigs:  # a two-digit table cell: anchored by its row label, which the answer names right before it
        if added >= 2:
            break
        labels = {m.group(1) for m in re.finditer(r"\b([A-Za-z][\w-]{2,})\b(?:\W+\w+){0,3}?\W+" + f + r"(?![\d.,]\d)", ans)}
        labels = {l for l in labels if l.lower() not in STOP and not l.islower()}
        hits, seen = [], set()
        for sid in sids:
            for loc, s, sf in _units(sid, manifest):
                if f not in sf:
                    continue
                for l in labels:
                    m = re.search(r"(?<![\w-])" + re.escape(l) + r"((?:\s+\d[\d,]*(?:\.\d+)?){1,8})(?![\w.])", s)
                    if m and f in m.group(1).split() and _nz(s) not in seen:
                        seen.add(_nz(s))
                        hits.append((sid, loc, s, m))
        if len(hits) != 1:
            continue
        sid, loc, s, m = hits[0]
        lo = max(0, m.start() - 200)
        w = s[lo:m.end()]
        w = w.split(" ", 1)[1] if lo > 0 else w
        line = f"{sid} | {manifest[sid]['Original_File']}, {loc} | {w.strip()}"
        if line not in out:
            out.append(line)
            added += 1
    return ans, (out if added else ev)
