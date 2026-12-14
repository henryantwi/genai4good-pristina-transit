"""Doc/text routes: the answer quotes the source ('... states that "X"') but no evidence line carries the quoted words.

Yes/no answers usually rest their verdict on a quoted source phrase ("it only says the model will be updated
'Once published'", "states that 'A symbol or mapped use is not current condition, ...'"). When that quotation is
verbatim source text (alphanumerics compared, so lost spaces / quote styles do not matter) of one of the question's
sources and no evidence claim contains it, add one evidence line: the source sentence holding the quotation (cut to a
~340-char window around it when the sentence is longer), with the file and the page / line block where it sits. A
placeholder line ('most relevant passage') is replaced by it instead. Quotations that the question itself contains
are the user's words, not the answer's reason, and are skipped. At most two lines are added; nothing is written.
"""
import csv
import json
import re
from pathlib import Path

import readers
from readers import chunks_for

PH = re.compile(r"^\s*(?:definitions and conventions used|most relevant passage|supports the answer)\s*$", re.I)
# an opening quote must follow a space / bracket / start (so the apostrophe in "Wajir's" never opens a quotation)
QUOTE = re.compile(r"(?:(?<=[\s(\[:])|^)[\'\"‘“]([^\'\"‘’“”\n]{10,300}?)[\'\"’”](?=[\s.,;:)\]!?]|$)")
_CH, _SIDS = {}, None


def _chunks(sid, man):
    if sid not in _CH:
        try:
            _CH[sid] = chunks_for(sid, man[sid]["File"])
        except Exception:
            _CH[sid] = []
    return _CH[sid]


def _nz(x):
    return re.sub(r"[^a-z0-9à-ÿ]+", "", (x or "").lower())


def _qsids(question):
    """Source_IDs of the question (Test.csv, matched on the question text)."""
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


def _units(c):
    """(loc, sentence) units of a chunk, with [page N] markers resolved."""
    loc0 = c.get("loc", "")
    pieces = re.split(r"\[page (\d+)\]", c.get("text", ""))
    segs = [(loc0, pieces[0])] + [(f"page {pieces[i]}" if loc0.startswith("page ") else loc0, pieces[i + 1])
                                  for i in range(1, len(pieces) - 1, 2)]
    for loc, seg in segs:
        for s in re.split(r"(?<=[.;!?])\s+(?=[A-Z(\[“\"']|\d+(?:\.\d+)+\s+[A-Z])|\n|\s•\s", seg):
            s = re.sub(r"\s+", " ", re.sub(r"https?://\S+", " ", s.replace("|", " "))).strip()
            if len(s) >= 15:
                yield loc, s


def _window(s, q, n=340):
    if len(s) <= n:
        return s
    # raw position of the quotation: align on its first alnum chars
    key = _nz(q)
    idx = [i for i, ch in enumerate(s) if ch.isalnum()]
    p = _nz(s).find(key)
    if p < 0:
        return None
    a, b = idx[p], idx[p + len(key) - 1] + 1
    if b - a > n:
        return None
    lo = max(0, a - (n - (b - a)) // 2)
    hi = min(len(s), lo + n)
    lo = max(0, hi - n)
    w = s[lo:hi]
    if lo > 0:
        w = w.split(" ", 1)[1] if " " in w[:40] else w
    if hi < len(s):
        w = w.rsplit(" ", 1)[0]
    return w.strip() if _nz(q) in _nz(w) else None


def _find(q, sids, man, ans_sent):
    """(sid, loc, unit) holding the quotation; content sources before packet guides, then most overlap with the answer."""
    from pipeline import is_meta
    key = _nz(q)
    words = set(re.findall(r"[a-z]{4,}", ans_sent.lower()))
    best, n = None, 0
    for rank, sid in enumerate(sids):
        if sid not in man:
            continue
        meta = is_meta(man[sid]["Original_File"])
        for c in _chunks(sid, man):
            if key not in _nz(c.get("text", "")):
                continue
            for loc, s in _units(c):
                if key not in _nz(s):
                    continue
                n += 1
                if "=" in s:
                    continue  # a parsed table row: the quotation is a cell label, not a stated reason
                if len(q.split()) < 3 and not _nz(s).startswith(key):
                    continue  # a two-word quotation counts only when it opens the source sentence
                sc = (not meta, len(words & set(re.findall(r"[a-z]{4,}", s.lower()))), -rank, -len(s))
                if best is None or sc > best[0]:
                    best = (sc, sid, loc, s)
    if n > 2 and len(q.split()) < 5:
        return None  # a short phrase used all over the source is a term, not the quoted statement
    return best[1:] if best else None


def apply(ans, ev, question, context, rec, manifest):
    if (rec or {}).get("route") not in ("doc", "text") or not ans:
        return ans, ev
    qs = []
    for m in QUOTE.finditer(ans):
        q = m.group(1).strip()
        if len(q.split()) < 2 or len(_nz(q)) < 12 or _nz(q) in _nz(question):
            continue
        qs.append((q, m.start()))
    if not qs:
        return ans, ev
    cited = [e.split(" | ", 1)[0].strip() for e in ev]
    sids = list(dict.fromkeys([s for s in cited if s in manifest] + _qsids(question)))
    claims = [_nz(e.split(" | ", 2)[-1]) for e in ev]
    sents = [(m.start(), m.end()) for m in re.finditer(r"[^.!?]+(?:[.!?]+|$)", ans)]
    out, added = list(ev), 0
    for q, pos in qs:
        if added >= 2:
            break
        if any(_nz(q) in c for c in claims):
            continue  # already carried by a claim
        sent = next((ans[a:b] for a, b in sents if a <= pos < b), ans)
        hit = _find(q, sids, manifest, sent)
        if not hit:
            continue
        sid, loc, unit = hit
        w = _window(unit, q)
        if not w:
            continue
        line = f"{sid} | {manifest[sid]['Original_File']}, {loc} | {w}"
        if line in out:
            continue
        ph = next((i for i, e in enumerate(out) if len(e.split(" | ", 2)) == 3 and PH.match(e.split(" | ", 2)[2])), None)
        if ph is not None:
            out[ph] = line
        else:
            out.append(line)
        claims.append(_nz(w))
        added += 1
    return ans, (out if added else ev)
