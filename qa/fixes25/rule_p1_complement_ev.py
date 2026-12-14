"""Evidence for complement shares ("share outside X = 100 - share within X").

Doc/text answers that derive a percentage P as 100 minus a printed table value cannot be supported by a sentence
carrying P (it is not printed). The existing augment step skips number-heavy table rows, so such answers keep a
caption or an unrelated sentence as evidence. When the answer says it took a complement, P is in no evidence claim,
and a parsed table row of a cited source holds the cell value 100-P next to an entity the answer names right before P,
add one evidence line quoting that row verbatim: "<entity cell> ... <cell holding 100-P>".
"""
import re
from readers import chunks_for

COMP = re.compile(r"\b(?:outside|100\s*(?:minus|−|-|–)|subtract\w*|complement\w*|not within|beyond)\b", re.I)
PCT = re.compile(r"(?<![\d.,])(\d{1,2}\.\d{1,2})\s?%")


def apply(ans, ev, question, context, rec, manifest):
    if (rec or {}).get("route") not in ("doc", "text") or not ans:
        return ans, ev
    if not (COMP.search(ans) and COMP.search(question or "")):
        return ans, ev
    claims = " ".join(e.split("|")[-1] for e in ev)
    sids = [s for s in dict.fromkeys(e.split("|")[0].strip() for e in ev) if s in manifest]
    rows = []
    for sid in sids:
        try:
            for c in chunks_for(sid, manifest[sid]["File"]):
                for line in c.get("text", "").split("\n"):
                    if line.count(" | ") >= 2 and "=" in line:
                        rows.append((sid, c["loc"], line))
        except Exception:
            continue
    if not rows:
        return ans, ev
    out = list(ev)
    for m in PCT.finditer(ans):
        p = m.group(1)
        if p in claims:
            continue
        d = len(p.split(".")[1])
        comp = f"{100 - float(p):.{d}f}"
        sent = re.split(r"(?<=[.!?])\s+", ans[:m.start()])[-1][-160:]
        names = [n for n in re.findall(r"\b[A-Z][a-z]{2,}\b", sent)
                 if n.lower() not in {"the", "scenario", "for", "under", "and", "with", "this", "that", "based"}]
        hit = None
        for ent in reversed(names):
            for sid, loc, line in rows:
                cells = [x.strip() for x in line.split(" | ")]
                ec = [x for x in cells if re.search(rf"=\s*{re.escape(ent)}\b", x)]
                vc = [x for x in cells if re.search(rf"=\s*{re.escape(comp)}(?![\d])", x)]
                if len(ec) == 1 and len(vc) == 1:
                    hit = f"{sid} | {manifest[sid]['Original_File']}, {loc} | {ec[0]} ... {vc[0]}"
                    break
            if hit:
                break
        if hit and hit not in out:
            out.append(hit)
    return ans, out
