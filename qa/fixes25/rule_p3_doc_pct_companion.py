"""Doc/text routes: the cited paper prints a count and its percentage together, either in prose
("3.2 million people (6.7%)", "41.6 million people or 87.4%") or as a survey-table row
("<label> (n = 600) Yes 503 (83.8)"), but the answer states only one half. Copy the missing half from the source
next to the half the answer states: "3.2 million (6.7%)", "83.8% (503 of 600)". Only the sources the evidence cites
are searched; the pair must be unambiguous there (the stated half pairs with exactly one other figure), the stated
percentage must carry a decimal or the count must be a 'million' figure, and the source text around the pair must
share >=2 content words with the answer sentence. The source sentence is added as evidence when no claim carries the
copied figure. Nothing is written: both figures and the evidence line are copied from readers.chunks_for."""
import re
from readers import chunks_for
from evidence_fix import _cut

N = r"\d[\d,]*(?:\.\d+)?"
PROSE = re.compile(rf"(?<![\w.\[–-])(?P<a>{N})\s?(?P<m>million|billion)(?:\s(?:people|Kenyans|persons|households|inhabitants))?"
                   rf"\s?(?:\(|or\s)(?P<p>\d{{1,3}}\.\d+)\s?%")
ROW = re.compile(rf"\(n\s?=\s?(?P<d>\d[\d,]*)\)\s+Yes\s+(?P<a>\d[\d,]*)\s+\((?P<p>\d{{1,3}}\.\d)\)")
STOP = set("the and for that with this from are was were which have has had not but its into than then them they their "
           "there these those what when where would could should about also only more most".split())
_CH = {}


def _chunks(sid, man):
    if sid not in _CH:
        try:
            _CH[sid] = chunks_for(sid, man[sid]["File"])
        except Exception:
            _CH[sid] = []
    return _CH[sid]


def _words(t):
    return {w for w in re.findall(r"[a-z]{4,}", (t or "").lower()) if w not in STOP}


def _pct_at(p, a):
    return re.search(r"(?<![\d.])" + re.escape(p) + r"\s?%", a)


def _num_at(v, a):
    return re.search(r"(?<![\d.,])" + re.escape(v) + r"(?![\d]|[.,]\d)", a)


def _sent_of(a, pos):
    st = max(a.rfind(". ", 0, pos), a.rfind("? ", 0, pos), -1) + 1
    en = a.find(". ", pos)
    return a[st:en if en >= 0 else len(a)]


def apply(ans, ev, question, context, rec, manifest):
    if (rec or {}).get("route") not in ("doc", "text") or not ans:
        return ans, ev
    cited = list(dict.fromkeys(e.split(" | ")[0].strip() for e in ev if " | " in e))
    cited = [s for s in cited if s in manifest]
    pairs = []  # (kind, a, unit/d, p, sid, chunk, start, end)
    for sid in cited:
        for c in _chunks(sid, manifest):
            t = c.get("text", "")
            for m in PROSE.finditer(t):
                pairs.append(("prose", m.group("a"), m.group("m"), m.group("p"), sid, c, m.start(), m.end()))
            for m in ROW.finditer(t):
                pairs.append(("row", m.group("a"), m.group("d"), m.group("p"), sid, c, m.start(), m.end()))
    if not pairs:
        return ans, ev
    claims = " ".join(e.split(" | ")[-1] for e in ev)
    new, add_ev, done = ans, [], set()
    for kind, a, u, p, sid, c, st, en in pairs:
        if (kind, a, p) in done:
            continue
        t = c.get("text", "")
        win = t[max(0, st - 160):en + 40]
        if kind == "prose":
            am = re.search(r"(?<![\d.,])" + re.escape(a) + r"\s?" + u + r"\b", new)
            pm = _pct_at(p, new)
            if bool(am) == bool(pm):
                continue
            if am:  # answer has the count: the count must pair with only this percentage in the cited sources
                others = {q for k2, a2, u2, q, *_ in pairs if k2 == "prose" and a2 == a and u2 == u}
                if len(others) != 1:
                    continue
                if len(_words(win) & _words(_sent_of(new, am.start()))) < 2:
                    continue
                ins_at, ins = am.end(), f" ({p}%)"
            else:
                others = {(a2, u2) for k2, a2, u2, q, *_ in pairs if k2 == "prose" and q == p}
                if len(others) != 1:
                    continue
                if len(_words(win) & _words(_sent_of(new, pm.start()))) < 2:
                    continue
                ins_at, ins = pm.end(), f" ({a} {u} people)" if re.search(rf"{re.escape(a)}\s?{u}\s(?:people)", t[st:en]) else f" ({a} {u})"
        else:  # survey-table row: answer states the percentage only
            pm = _pct_at(p, new)
            if not pm or _num_at(a, new.replace(f"n={u}", "").replace(f"n = {u}", "")):
                continue
            others = {(a2, u2) for k2, a2, u2, q, *_ in pairs if k2 == "row" and q == p}
            if len(others) != 1:
                continue
            label = t[max(0, st - 100):st]
            label = re.split(r"\)\s", label)[-1] if ") " in label else label
            if len(_words(label) & _words(_sent_of(new, pm.start()))) < 2:
                continue
            ins_at, ins = pm.end(), f" ({a} of {u})"
        if new[ins_at:ins_at + len(ins)] == ins:
            continue
        new = new[:ins_at] + ins + new[ins_at:]
        done.add((kind, a, p))
        figs = [a, p]
        if not all(re.search(r"(?<![\d.])" + re.escape(f) + r"(?![\d])", claims) for f in figs):
            s0 = max(t.rfind(". ", 0, st) + 2, st - 180) if kind == "prose" else max(0, st - 110)
            seg = re.sub(r"\s+", " ", t[s0:en + 60]).strip()
            if kind == "prose":
                e2 = seg.find(". ", seg.find(p))
                seg = seg[:e2 + 1] if e2 > 0 else seg
            else:
                seg = seg[seg.find(" ", 0) + 1:] if s0 > 0 else seg
            line = f"{sid} | {manifest[sid]['Original_File']}, {c['loc']} | {_cut(seg)}"
            if line not in ev and line not in add_ev:
                add_ev.append(line)
                claims += " " + seg
    if new == ans:
        return ans, ev
    return new, ev + add_ev
