"""Doc/text routes: an evidence claim that is NOT the cited source's own text (the 2B writer paraphrased or
summarised it, e.g. "Garissa Total=14.5 and Wajir Total=10.7", "35% of deaths are within 20 meters of a matatu stop")
is replaced by the verbatim source sentence / table row that carries every figure of the claim and most of its
content words. The page in the locator is updated to where that sentence sits. If no single verbatim unit covers the
claim, two units may (each must hold part of the claim's figures and share words with it). Lines with no confident
verbatim match are left unchanged. Nothing is written: the new claim is copied from the parsed source.
"""
import re

from readers import chunks_for

STOP = set("""the and for that with this from are was were which data answer based have has had not but its into than then
them they their there these those what when where who will would should could can may might must does did each other such
only also more most very same some your you our any all both per one two use used using shows show shown states stated
state defined define defines means mean reported reports report document paper study authors""".split())
PH = re.compile(r"^\s*(?:definitions and conventions used|most relevant passage|supports the answer)\s*$", re.I)
NUM = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
_CH = {}


def _chunks(sid, man):
    if sid not in _CH:
        _CH[sid] = chunks_for(sid, man[sid]["File"])
    return _CH[sid]


def _nz(x):
    """alphanumerics only: tolerant of PDF hyphenation ('peo- ple'), lost spaces ('July1886fire') and quote styles."""
    return re.sub(r"[^a-z0-9à-ÿ]+", "", x.lower())


def _figs(t):
    out = set()
    for m in NUM.findall(t or ""):
        v = m.replace(",", "").rstrip(".")
        if "." in v:
            v = v.rstrip("0").rstrip(".")
        if len(v.replace(".", "")) >= 2:
            out.add(v)
    return out


def _words(t):
    return {w for w in re.findall(r"[a-zà-ÿ]{4,}", (t or "").lower()) if w not in STOP}


def _units(c):
    """(loc, text) sentence / table-row units of a chunk, with [page N] markers resolved."""
    loc0 = c.get("loc", "")
    pieces = re.split(r"\[page (\d+)\]", c.get("text", ""))
    segs = [(loc0, pieces[0])] + [(f"page {pieces[i]}" if loc0.startswith("page ") else loc0, pieces[i + 1])
                                  for i in range(1, len(pieces) - 1, 2)]
    for loc, seg in segs:
        for s in re.split(r"(?<=[.;!?])\s+(?=[A-Z(\[])|\n|\s/\s(?=[A-Z][^=]{0,40}=)", seg):
            s = re.sub(r"\s+", " ", re.sub(r"https?://\S+", " ", s)).strip()
            if 25 <= len(s) <= 600:
                yield loc, s


QUOTE = re.compile(r"[\'\"\u2018\u201c]([^\'\"\u2018\u2019\u201c\u201d]{15,300}?)[\'\"\u2019\u201d](?=[\s.,;:)\]]|$)")
_HAY = {}


def _hay(sid, man):
    if sid not in _HAY:
        t = " ".join(c.get("text", "") for c in _chunks(sid, man))
        t = re.sub(r"\[page \d+\]|\[\d{1,3}(?:[,\u2013-]\d{1,3})*\]", " ", t)  # page markers, numeric citations
        _HAY[sid] = _nz(t)
    return _HAY[sid]


def _toks(t):
    t = re.sub(r"(\w)-\s+(\w)", r"\1\2", t)
    return re.findall(r"[a-z0-9à-ÿ]+(?:\.\d+)?", t.lower())


def _elided(claim, sid, man):
    """The claim's tokens appear in order inside one source unit, within a span <= 3x the claim (a faithful
    selection such as a table excerpt with rows left out, or a quote missing '(minibus)')."""
    ct = _toks(re.sub(r"\.\.\.|…", " ", claim))
    if len(ct) < 4:
        return False
    for c in _chunks(sid, man):
        for s in [re.sub(r"\[page \d+\]", " ", c.get("text", ""))]:
            st = _toks(s)
            if len(st) < len(ct):
                continue
            for i0, t0 in enumerate(st):
                if t0 != ct[0]:
                    continue
                j, lim = 1, min(len(st), i0 + 3 * len(ct))
                for i in range(i0 + 1, lim):
                    if j < len(ct) and st[i] == ct[j]:
                        j += 1
                if j == len(ct):
                    return True
    return False


def _verbatim(claim, sid, man):
    hay = _hay(sid, man)
    raw = [s for s in re.split(r"\.\.\.|…|\[[^\]]*\]", claim) if len(s.split()) >= 3]
    if not raw:
        return True  # too short to judge: leave it
    if all(_nz(s) in hay for s in raw):
        return True
    if _elided(claim, sid, man):
        return True
    # a claim that frames a verbatim quotation ("Requirement CS.3 specifies 'min step access. 0.90 m'") is kept when
    # every figure of the claim sits inside the verbatim quotes and the frame around them is short
    qs = [q for q in QUOTE.findall(claim) if len(q.split()) >= 3]
    if qs and all(_nz(q) in hay for q in qs):
        rest = QUOTE.sub(" ", claim)
        if not (_figs(rest) - set().union(*[_figs(q) for q in qs])) and len(_words(rest)) <= 8:
            return True
    return False


def _cut(s, claim, n=340):
    """The source unit itself, or (if longer than n) its n-char word window holding most of the claim's figures/words."""
    s = re.sub(r"\s{2,}", " ", re.sub(r"[\r\n|]+", " ", s)).strip()
    if len(s) <= n:
        return s
    cf, cw = _figs(claim), _words(claim)
    starts = [0] + [m.end() for m in re.finditer(r"\s+", s)]
    best = (-1.0, 0)
    for st in starts:
        if st > len(s) - 40:
            break
        w = s[st:st + n]
        sc = 10 * len(cf & _figs(w)) + len(cw & _words(w)) - 0.001 * st
        if sc > best[0]:
            best = (sc, st)
    st = best[1]
    out = s[st:st + n]
    return out.rsplit(" ", 1)[0] if len(s) > st + n else out


def _cands(claim, sid, man, want_loc):
    cf, cw = _figs(claim), _words(claim)
    for c in _chunks(sid, man):
        for loc, s in _units(c):
            yield loc, s, _figs(s), _words(s), (1.5 if loc == want_loc else 0)


def _best(claim, sid, man, want_loc):
    """[(loc, unit)] : one verbatim unit holding every claim figure and most claim words, else two units that
    together hold every claim figure (each holding some, and sharing >= 2 words with the claim)."""
    claim = re.sub(r"\[[^\]]*\]", " ", claim)  # the writer's bracketed notes are not part of the quote
    cf, cw = _figs(claim), _words(claim)
    if not cw:
        return None
    one, part = [], []
    for loc, s, sf, sw, bonus in _cands(claim, sid, man, want_loc):
        ov = len(cw & sw)
        if cf and cf <= sf:
            need = max(3, int(0.6 * len(cw) + 0.999))
            if ov >= need:
                one.append((3 * len(cf) + ov - 0.05 * len(sf - cf) + bonus, [(loc, s)]))
        elif not cf:
            need = max(5, int(0.7 * len(cw) + 0.999))
            if ov >= need:
                one.append((ov + bonus, [(loc, s)]))
        if len(cf) >= 2 and cf & sf and not cf <= sf and ov >= 2:
            part.append((cf & sf, ov + bonus - 0.05 * len(sf - cf), loc, s))
    if one:
        return max(one, key=lambda x: x[0])[1]
    best = None
    for i, (fa, sa, la, ua) in enumerate(part):
        for fb, sb, lb, ub in part[i + 1:]:
            if fa | fb >= cf and not fa >= fb and not fb >= fa:
                sc = sa + sb
                if best is None or sc > best[0]:
                    best = (sc, [(la, ua), (lb, ub)])
    return best[1] if best else None


def apply(ans, ev, question, context, rec, manifest):
    if (rec or {}).get("route") not in ("doc", "text"):
        return ans, ev
    out, changed = [], False
    for e in ev:
        p = e.split(" | ", 2)
        if len(p) < 3 or p[0] not in manifest or PH.match(p[2]):
            out.append(e); continue
        sid, loc, claim = p
        try:
            if _verbatim(claim, sid, manifest):
                out.append(e); continue
        except Exception:
            out.append(e); continue
        m = re.search(r"\bpage \d+\b", loc)
        want = m.group(0) if m else (loc.split(", ", 1)[1] if ", " in loc else loc)
        try:
            b = _best(claim, sid, manifest, want)
        except Exception:
            b = None
        if b is None:
            out.append(e); continue
        cl = re.sub(r"\[[^\]]*\]", " ", claim)
        lines = []
        for nloc, s in b:
            new_loc = loc
            if m and nloc.startswith("page ") and nloc != m.group(0):
                new_loc = loc[:m.start()] + nloc + loc[m.end():]
            cut = _cut(s, cl)
            if (_figs(cl) & _figs(s)) - _figs(cut):
                lines = None; break  # the window lost a figure the claim carries
            if cut.count("=") < 2 and len(_words(cl) & _words(cut)) < 0.3 * len(_words(cut)):
                lines = None; break  # mostly unrelated text around a shared phrase
            lines.append(f"{sid} | {new_loc} | {cut}")
        if not lines:
            out.append(e); continue
        out.extend(lines)
        changed = True
    return ans, (list(dict.fromkeys(out)) if changed else ev)
