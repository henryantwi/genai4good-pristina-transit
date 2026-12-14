"""Doc/text routes: complete evidence claims that are verbatim source text but were cut mid-sentence.

Claims are copied from the parsed source with a length cap (~230 chars), so many end mid-word
("... but The Unintended Consequences ... can be fully offset by an increas", "Examples include the availability of
information in ") or start mid-sentence ("representing 46 percent of fatalities across Kenya."). The words cut off are
often the ones the answer relies on. When the claim (or its last '...' piece) is found verbatim in a cited-source chunk
and ends without sentence punctuation, it is extended with the source's own following text up to the end of that
sentence; a claim starting mid-sentence (lower-case first letter) is extended back to the sentence start. Only
contiguous verbatim source text is added (whitespace collapsed, '|' dropped), the sentence end must be found within
`MAX_ADD` characters, and the line is left alone otherwise. Locators are unchanged (the text sits in the same chunk).
"""
import re

from readers import chunks_for

PH = re.compile(r"^\s*(?:definitions and conventions used|most relevant passage|supports the answer)\s*$", re.I)
MAX_ADD = 260  # characters added at either end
CAP = 560  # total claim length
_CH, _NZ = {}, {}


def _chunks(sid, man):
    if sid not in _CH:
        try:
            _CH[sid] = chunks_for(sid, man[sid]["File"])
        except Exception:
            _CH[sid] = []
    return _CH[sid]


def _norm(text):
    """(normalized alnum-lower string, raw index of each normalized char)"""
    out, idx = [], []
    for i, ch in enumerate(text):
        if ch.isalnum():
            out.append(ch.lower())
            idx.append(i)
    return "".join(out), idx


def _nz(x):
    return "".join(ch.lower() for ch in x if ch.isalnum())


def _clean(s):
    return re.sub(r"\s+", " ", s.replace("|", " ")).strip()


END = re.compile(r"[.!?](?=[\"'”’)]?(?:\s+[A-Z(\[“\"'0-9]|\s*$))")
STOP = re.compile(r"\[page \d+\]|\s\|\s|\n\s*\n")


def _forward(raw, j):
    """raw text from j to the end of its sentence (None if no end within MAX_ADD or a block boundary comes first)."""
    seg = raw[j:j + MAX_ADD + 1]
    stop = STOP.search(seg)
    m = END.search(seg)
    if not m or (stop and stop.start() < m.start()):
        return None
    return seg[:m.end()]


def _backward(raw, i):
    """raw text from the start of the sentence holding position i up to i (None if not found within MAX_ADD)."""
    lo = max(0, i - MAX_ADD)
    seg = raw[lo:i]
    stops = [m.end() for m in STOP.finditer(seg)]
    ends = [m.end() for m in END.finditer(seg)]
    cut = max(stops + ends) if (stops or ends) else (0 if lo == 0 else None)
    if cut is None:
        return None
    pre = seg[cut:]
    if not pre.strip() or not re.match(r"\s*[A-Z0-9(\[\"'“]", pre):
        return None  # must begin a sentence
    return pre.lstrip()


def _locate(piece, sid, loc, man):
    """(chunk raw text, raw start, raw end) of the piece's verbatim occurrence, preferring the cited chunk."""
    want = loc.split(", ", 1)[1] if ", " in loc else loc
    want = re.sub(r"\s*\(.*\)$", "", want).strip()
    key = _nz(piece)
    if len(key) < 25:
        return None
    hits = []
    for k, c in enumerate(_chunks(sid, man)):
        if (sid, k) not in _NZ:
            _NZ[(sid, k)] = _norm(c.get("text", ""))
        n, idx = _NZ[(sid, k)]
        p = n.find(key)
        if p < 0 or n.find(key, p + 1) >= 0:
            continue  # absent or ambiguous inside the chunk
        hits.append((c.get("loc") == want, c.get("text", ""), idx[p], idx[p + len(key) - 1] + 1))
    if not hits:
        return None
    hits.sort(key=lambda h: not h[0])
    if len(hits) > 1 and hits[0][0] == hits[1][0]:
        # same text in several chunks: fine as long as the completions agree; take the first
        pass
    return hits[0][1:]


def _complete(claim, sid, loc, man):
    parts = re.split(r"\s*(?:\.\.\.|…)\s*", claim)
    head, last = parts[0], parts[-1]
    new_last, new_head = last, head
    # trailing: the claim (or its last piece) stops before its sentence ends
    if last and not re.search(r"[.!?;:)\]\"'”’]\s*$", last):
        hit = _locate(last, sid, loc, man)
        if hit:
            raw, a, b = hit
            ext = _forward(raw, b)
            if ext and re.search(r"[A-Za-z]{3,}", ext):  # not just a citation bracket ' [2].'
                new_last = _clean(raw[a:b] + ext)
    # leading: the claim starts mid-sentence (lower-case word)
    if head and re.match(r"[a-z]", head) and len(parts) == 1:
        hit = _locate(head, sid, loc, man)
        if hit:
            raw, a, b = hit
            pre = _backward(raw, a)
            if pre and len(pre) <= 170 and not re.search(r"\b(?:Figure|Fig\.|Table|Source:)", pre):
                base = new_last if len(parts) == 1 else head
                new_head = _clean(pre + " " + base) if not pre.endswith(" ") else _clean(pre + base)
                if len(parts) == 1:
                    new_last = new_head
    if len(parts) == 1:
        out = new_last
    else:
        out = " ... ".join(parts[:-1] + [new_last])
    if out == claim or _nz(out) == _nz(claim) or len(out) > CAP:
        return None
    return out


def apply(ans, ev, question, context, rec, manifest):
    if (rec or {}).get("route") not in ("doc", "text") or not ans:
        return ans, ev
    out, changed = [], False
    for e in ev:
        p = e.split(" | ", 2)
        if len(p) < 3 or p[0] not in manifest or PH.match(p[2]):
            out.append(e)
            continue
        sid, loc, claim = p
        try:
            new = _complete(claim.strip(), sid, loc, manifest)
        except Exception:
            new = None
        if not new:
            out.append(e)
            continue
        out.append(f"{sid} | {loc} | {new}")
        changed = True
    return ans, (list(dict.fromkeys(out)) if changed else ev)
