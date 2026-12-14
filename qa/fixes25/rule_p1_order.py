"""Ranking order contradicted by the answer's own figures.

When the question asks to prioritise / rank / order named items by the largest (or smallest) value, and the answer
states an order "A, B and C" but then gives each of A, B, C a figure ("A at 64.65%", "B (75.79%)", "C: 59.28%") whose
sort disagrees with that order, rewrite the stated order to the order the answer's own figures imply.
Only the answer's own words are reordered; nothing is invented.
"""
import re

Q_RANK = re.compile(r"\b(?:prioriti[sz]\w*|rank\w*|order\w*|sort\w*)\b[^?.]{0,120}?\b(?:by|from)\s+(?:the\s+)?"
                    r"(?P<dir>largest|highest|most|greatest|biggest|smallest|lowest|least|fewest)\b", re.I)
DESC = {"largest", "highest", "most", "greatest", "biggest"}
NAME = r"[A-Z][\w'’-]*(?: [A-Z][\w'’-]*){0,2}"
LIST = re.compile(rf"(?P<lst>(?P<n0>{NAME})(?:(?:,\s*|,?\s+(?:and|then)\s+|\s*(?:>|→|->)\s*){NAME}){{1,7}})")
NUM = r"[-+]?\d[\d,]*(?:\.\d+)?"


def _names(lst):
    return [x.strip() for x in re.split(r",\s*(?:and\s+|then\s+)?|\s+(?:and|then)\s+|\s*(?:>|→|->)\s*", lst) if x.strip()]


def apply(ans, ev, question, context, rec, manifest):
    qm = Q_RANK.search(question or "")
    if not qm or not ans:
        return ans, ev
    desc = qm.group("dir").lower() in DESC
    for m in LIST.finditer(ans):
        names = _names(m.group("lst"))
        if len(names) < 2 or len(set(names)) != len(names):
            continue
        if not all(re.search(rf"\b{re.escape(n)}\b", question) for n in names):
            continue
        head = re.split(r"(?<=[.!?])\s+", ans[:m.start("lst")])[-1]
        if not re.search(r"\b(?:order|priorit\w*|rank\w*|sequence|sorted)\b", head[-160:], re.I):
            continue
        vals, units = {}, set()
        for n in names:
            found = []
            for fm in re.finditer(rf"\b{re.escape(n)}\b\s*(?:at|with|:|=|\(|-|–|has|had|of)?\s*(?:a\s+(?:share|value)\s+of\s+)?"
                                  rf"(?P<v>{NUM})\s?(?P<u>%|percent)?", ans):
                if m.start("lst") <= fm.start() < m.end("lst"):
                    continue
                found.append((float(fm.group("v").replace(",", "")), fm.group("u") or ""))
            if len({v for v, _ in found}) != 1:
                vals = None
                break
            vals[n] = found[0][0]
            units.add(found[0][1])
        if not vals or len(units) != 1 or len(set(vals.values())) != len(vals):
            continue
        want = sorted(names, key=lambda n: vals[n], reverse=desc)
        if want == names:
            continue
        lst = m.group("lst")
        # rebuild with the original separators
        seps = re.findall(r",\s*(?:and\s+|then\s+)?|\s+(?:and|then)\s+|\s*(?:>|→|->)\s*", lst)
        new = want[0] + "".join(s + w for s, w in zip(seps, want[1:]))
        ans = ans[:m.start("lst")] + new + ans[m.end("lst"):]
        break
    return ans, ev
