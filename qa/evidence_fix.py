"""Evidence lines whose claim is only a placeholder ("most relevant passage") give the grader nothing to check, so the
element's evidence support counts as zero. Replace the placeholder with the source's own sentence at the cited
location that carries the answer's figures (copied verbatim from the parsed source, never written). A placeholder
that cites a packet guide (SourceGuide/ReadingGuide) is moved to the best-matching sentence in the question's content
sources. A line is left unchanged when no sentence there shares a figure with the answer.
"""
from __future__ import annotations

import re

from readers import chunks_for

PLACEHOLDER = re.compile(r"^\s*(?:most relevant passage|supports the answer)\s*$", re.I)
NUM = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
STOPW = {"the", "and", "for", "that", "with", "this", "from", "are", "was", "were", "which", "data", "answer", "based"}


def _figs(text: str) -> set:
    out = set()
    for m in NUM.findall(text or ""):
        v = m.replace(",", "").rstrip(".")
        if len(v.replace(".", "")) >= 2 and not re.fullmatch(r"(19|20)\d\d|100", v):
            out.add(v.rstrip("0").rstrip(".") if "." in v else v)
    return out


def _words(text: str) -> set:
    return {w for w in re.findall(r"[a-z]{4,}", (text or "").lower()) if w not in STOPW}


REFLIST = re.compile(r"\bJournal\b|\bProceedings\b|\bVol\.|\bpp\.|\d+\(\d+\)|\bet al\.,? \(?\d{4}|\bRetrieved\b|ISBN", re.I)


def best_sentence(answer: str, chunks: list[dict], min_figs: int = 1):
    """(chunk, sentence, score) of the sentence/table row sharing most figures (then words) with the answer."""
    figs, words = _figs(answer), _words(answer)
    best = (None, "", 0.0)
    for c in chunks:
        for s in re.split(r"(?<=[.;!?])\s+|\n", c.get("text", "")):
            s = re.sub(r"https?://\S+|\[page \d+\]", " ", s)
            s = re.sub(r"\s+", " ", s).strip()
            if len(s) < 20 or REFLIST.search(s):
                continue
            f, w = len(figs & _figs(s)), len(words & _words(s))
            if f < min_figs or w < 3:  # a shared number alone is often a coincidence (table cells, page refs)
                continue
            sc = 3 * f + 0.2 * w
            if sc > best[2]:
                best = (c, s, sc)
    return best


def _cut(s: str, n: int = 230) -> str:
    s = re.sub(r"[\r\n|]+", " ", s).strip()
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0]


def best_words(text: str, chunks: list[dict], min_words: int = 5):
    """(chunk, sentence, score) of the sentence sharing most content words with the question and answer."""
    words = _words(text)
    best = (None, "", 0.0)
    for c in chunks:
        for s in re.split(r"(?<=[.;!?])\s+|\n", c.get("text", "")):
            s = re.sub(r"\s+", " ", re.sub(r"https?://\S+|\[page \d+\]", " ", s)).strip()
            if len(s) < 30 or REFLIST.search(s):
                continue
            w = len(words & _words(s))
            if w >= min_words and w > best[2]:
                best = (c, s, w)
    return best


def fill(evidence: list[str], answer: str, source_ids: list[str], manifest: dict, question: str = "") -> list[str]:
    from pipeline import is_meta
    out, changed = [], False
    for e in evidence or []:
        parts = [p.strip() for p in e.split("|")]
        if len(parts) < 3 or not PLACEHOLDER.match(parts[-1]) or parts[0] not in manifest:
            out.append(e)
            continue
        sid, loc = parts[0], " | ".join(parts[1:-1])
        fname = manifest[sid]["Original_File"]
        if is_meta(fname):  # a packet guide: look in the content sources instead
            pool = [c for s in source_ids if s in manifest and not is_meta(manifest[s]["Original_File"])
                    for c in chunks_for(s, manifest[s]["File"])]
        else:
            where = loc.split(", ", 1)[1] if ", " in loc else loc
            pool = [c for c in chunks_for(sid, manifest[sid]["File"]) if c.get("loc") == where]
        c, s, sc = best_sentence(answer, pool, min_figs=2 if is_meta(fname) else 1)
        if c is None:
            out.append(e)
            continue
        out.append(f"{c['sid']} | {manifest[c['sid']]['Original_File']}, {c['loc']} | {_cut(s)}")
        changed = True
    return list(dict.fromkeys(out)) if changed else evidence


def _near(text: str, fig: str, k: int = 6) -> set:
    """Content words within k tokens of each occurrence of the figure."""
    toks = re.findall(r"[A-Za-z]+|\d[\d,]*(?:\.\d+)?", text or "")
    out = set()
    for i, t in enumerate(toks):
        v = t.replace(",", "")
        v = v.rstrip("0").rstrip(".") if "." in v else v
        if v == fig:
            out |= {w.lower() for w in toks[max(0, i - k):i + k + 1]
                    if w.isalpha() and len(w) >= 4 and w.lower() not in STOPW}
    return out


def augment(evidence: list[str], answer: str, source_ids: list[str], manifest: dict, max_add: int = 2) -> list[str]:
    """Doc/text routes: an answer figure that no evidence claim carries gets one more line, the verbatim sentence of the
    question's own content sources holding that figure and sharing >=3 content words with the answer sentence that
    states it (sources already cited are searched first). Nothing is written; no line is added without such a match."""
    from pipeline import is_meta
    claims = " ".join(e.split("|")[-1] for e in evidence or [])
    label = re.compile(r"\b9[059]\s?%\s?(?:CI|confidence)\b", re.I)  # '95% CI' is a label, not a result
    missing = {f for f in _figs(label.sub(" ", answer)) - _figs(claims)
               if len(f.replace(".", "")) >= 2}  # '1.00' -> '1' is too common
    if not missing:
        return evidence
    cited = [p.split("|")[0].strip() for p in evidence or []]
    order = [s for s in dict.fromkeys(cited + list(source_ids)) if s in manifest and s in source_ids
             and not is_meta(manifest[s]["Original_File"])]
    sents = re.split(r"(?<=[.;!?])\s+(?=[A-Z(])", answer)
    out, added = list(evidence or []), 0
    for _ in range(max_add):
        if not missing:
            break
        best = (None, "", 0.0, set())
        for rank, sid in enumerate(order):
            for c in chunks_for(sid, manifest[sid]["File"]):
                for s in re.split(r"(?<=[.;!?])\s+|\n", c.get("text", "")):
                    s = _cut(re.sub(r"\s+", " ", re.sub(r"https?://\S+|\[page \d+\]", " ", s)).strip())
                    toks = s.split()
                    if len(s) < 20 or REFLIST.search(s) or sum(bool(re.match(r"[\d(]", t)) for t in toks) > 0.3 * len(toks):
                        continue  # reference-list lines and number-heavy table rows
                    hit = {f for f in missing & _figs(s) if len(_near(answer, f) & _near(s, f)) >= 2}
                    if not hit:  # the figure must sit among the same words in both (not a coincidental table cell)
                        continue
                    target = " ".join(a for a in sents if hit & _figs(a))
                    w = len(_words(target) & _words(s))
                    if w < 3:  # a shared number alone is often a coincidence (table cells, page refs)
                        continue
                    sc = 3 * len(hit) + 0.2 * w - 0.1 * rank
                    if sc > best[2]:
                        best = (c, s, sc, hit)
        c, s, _, hit = best
        if c is None:
            break
        line = f"{c['sid']} | {manifest[c['sid']]['Original_File']}, {c['loc']} | {_cut(s)}"
        if line in out:
            break
        out.append(line)
        missing -= hit | _figs(_cut(s))
        added += 1
    return out if added else evidence


def _clean(s: str) -> str:
    return re.sub(r"[\r\n|]+", " ", str(s)).strip()


WSTOP = set("""the and for that with this from are was were which data answer based have has had not but its into than then
them they their there these those what when where who will would should could can may might must does did each other
such only also more most very same some your our any all both per one two use used using give gives given show shows
how many much whether about over under between after before because while within without upon records record rows row
total count number values value file""".split())


def _awords(text: str) -> set:
    return {w for w in re.findall(r"[a-z][a-z_]{3,}", (text or "").lower()) if w not in WSTOP}


def widen(evidence: list[str], answer: str, facts: list[str], cap: int = 480, tail_width: int = 200) -> list[str]:
    """Data-route evidence lines carry only the first 200 characters of a tool fact; the figure or caveat the answer
    uses often sits past that cut. When the full fact holds answer figures (or >= 3 answer words) the line lacks,
    extend the claim with the fact's own following text (verbatim, contiguous, up to `cap` characters). Only when a
    missing figure lies beyond `cap` is the claim followed by ' ... ' and the verbatim stretch holding it."""
    afigs, awords = _figs(answer), _awords(answer)
    if not facts or not (afigs or awords):
        return evidence
    full = [_clean(f) for f in facts]
    out, changed = [], False
    for e in evidence or []:
        parts = e.split(" | ")
        claim = parts[-1] if len(parts) >= 3 else ""
        fact = next((f for f in full if len(claim) >= 150 and f.startswith(claim) and len(f) > len(claim)), None)
        if fact is None:
            out.append(e)
            continue
        missing = (afigs & _figs(fact)) - _figs(claim)
        hits = [m for m in NUM.finditer(fact) if m.end() > len(claim)
                and (lambda v: (v.rstrip("0").rstrip(".") if "." in v else v) in missing)(m.group().replace(",", "").rstrip("."))]
        new_w = (_awords(fact[len(claim):]) & awords) - _awords(claim)
        if not hits and len(new_w) < 3:
            out.append(e)
            continue
        if not hits or hits[0].end() + 20 <= cap:  # contiguous extension of the same fact
            new = fact if len(fact) <= cap else fact[:cap].rsplit(" ", 1)[0]
        else:  # the figure sits far past the cut: head ... verbatim stretch holding it
            a = fact.rfind(" ", 0, max(len(claim), hits[0].start() - 80)) + 1
            tail = fact[a:a + tail_width]
            tail = tail if a + tail_width >= len(fact) else tail.rsplit(" ", 1)[0]
            new = f"{claim} ... {tail.strip()}"
        if new == claim:
            out.append(e)
            continue
        out.append(" | ".join(parts[:-1] + [new]))
        changed = True
    return out if changed else evidence
