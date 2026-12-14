"""Data route: the answer reproduces a list of items from a tool fact but drops the figures the fact attaches to them.
 (a) count enumeration: the fact lists "name1 (n1), name2 (n2), ..., nameK (nK)" whose counts add up to a total the
     same fact states ("(total 285 spaces)"), the answer lists the same >=3 names with none of the counts ->
     the answer's name list is replaced by the fact's enumeration span (verbatim, with its total).
 (b) list aggregate: the fact gives a list literal ['a', 'b', ...] of N items and then "... over these N <items> = X"
     (sum/total/mean); the answer names every item but not X -> " (<that clause>)" is inserted after the answer's list.
Only verbatim tool text is inserted; the existing words of the answer are kept."""
import re
from submit_fixes import _d_present

N = r"\d[\d,]*(?:\.\d+)?"
ENUM = re.compile(r"((?:[A-Za-z0-9][\w.\-]*(?: [\w.\-]+){0,3} \(\d[\d,]*\), ){2,}[A-Za-z0-9][\w.\-]*(?: [\w.\-]+){0,3} \(\d[\d,]*\))"
                  r"(?P<tot> \(total (?P<t>\d[\d,]*)[^()]{0,30}\))?")
ITEM = re.compile(r"([A-Za-z0-9][\w.\-]*(?: [\w.\-]+){0,3}) \((\d[\d,]*)\)")
LIST = re.compile(r"\[((?:'[^']{1,40}'(?:,\s*)?){2,})\]")
AGG = re.compile(rf"((?:sum|total|mean|median|average)\b[^;=\[\]]{{0,80}}?over these (?P<n>\d+) [a-z]+ = (?P<v>{N})(?:\s?(?:m2|m²|km2|m|kWh|s|%))?)")


def _name_re(n):
    return r"(?<![\w.-])" + re.escape(n) + r"(?![\w-])"


def _enum(ans, facts):
    for f in facts:
        for m in ENUM.finditer(f):
            items = ITEM.findall(m.group(1))
            names = [n.split(": ")[-1].strip() for n, _ in items]
            cnts = [int(c.replace(",", "")) for _, c in items]
            if len(items) < 3:
                continue
            tot = m.group("t")
            if not tot:
                tm = re.search(r"\btotal (\d[\d,]*)", f[m.end():m.end() + 40])
                tot = tm.group(1) if tm else None
            if not tot or sum(cnts) != int(tot.replace(",", "")):
                continue  # the figures are counts only when they add up to the stated total (not class codes)
            pos = [re.search(_name_re(n), ans) for n in names]
            if not all(pos):
                continue
            if any(re.search(_name_re(n) + r"[^.;]{0,14}?\b" + str(c) + r"\b", ans) for n, c in zip(names, cnts)):
                continue
            st, en = min(p.start() for p in pos), max(p.end() for p in pos)
            span = ans[st:en]
            if len(span) > sum(map(len, names)) + 8 * len(names):
                continue  # names scattered over the answer, not one list
            new_span = m.group(1) + (m.group("tot") or "")
            return ans[:st] + new_span + ans[en:], [f"enum: {span} -> {new_span}"]
    return ans, []


def _listagg(ans, facts):
    for f in facts:
        for m in LIST.finditer(f):
            items = re.findall(r"'([^']+)'", m.group(1))
            pos = [re.search(r"(?<![\w-])'?" + re.escape(i) + r"'?(?![\w-])", ans) for i in items]
            if not all(pos):
                continue
            for g in AGG.finditer(f[m.end():m.end() + 400]):
                if int(g.group("n")) != len(items) or _d_present(g.group("v"), ans):
                    continue
                st, en = min(p.start() for p in pos), max(p.end() for p in pos)
                if en - st > sum(map(len, items)) + 9 * len(items):
                    continue
                ins = f" ({g.group(1)})"
                return ans[:en] + ins + ans[en:], [f"listagg: {ins}"]
    return ans, []


BRK = re.compile(r"(?P<e>[A-Za-z0-9][\w.\-]*): (?P<n>\d[\d,]*) (?P<w>[a-z]+) \((?P<b>(?:[A-Za-z_]+ \d[\d,]*, )+[A-Za-z_]+ \d[\d,]*)\)")
QSTOP = set("that this with from have does would what which there their about into prove show list".split())


def _breakdown(ans, facts, question):
    """(c) the answer states 'E ... N <noun>' and the fact gives 'E: N <noun> (TYPE a, TYPE b, ...)' where a TYPE
    contains a question keyword ('roof' -> IFCROOF) the answer never names: the fact's breakdown replaces the answer's
    own '(such as ...)' parenthetical after that figure, or is inserted after the noun."""
    qk = {w for w in re.findall(r"[a-z]{4,}", question.lower()) if w not in QSTOP}
    for f in facts:
        for m in BRK.finditer(f):
            e, n, w, b = m.group("e"), m.group("n"), m.group("w"), m.group("b")
            types = [t.split(" ")[0] for t in b.split(", ")]
            hit = [t for t in types if any(k in t.lower() for k in qk)]
            if not hit or any(re.search(re.escape(t), ans, re.I) for t in hit):
                continue
            am = re.search(_name_re(e) + r"[^.;]{0,40}?(?<![\d.,])" + re.escape(n) + r"(?![\d]|[.,]\d)((?: [a-z]+){0,3} " + w + r")", ans)
            if not am:
                continue
            end = am.end()
            pm = re.match(r" \((?:such as|e\.g\.|including)[^()]{0,80}\)", ans[end:])
            ins = f" ({b})"
            new = ans[:end] + ins + ans[end + (pm.end() if pm else 0):]
            return new, [f"breakdown: {ins}"]
    return ans, []


def apply(ans, ev, question, context, rec, manifest):
    if (rec or {}).get("route") != "data" or not ans:
        return ans, ev
    facts = [re.sub(r"\s+", " ", str(f)) for f in ((rec.get("trace") or {}).get("facts") or [])]
    a, _ = _enum(ans, facts)
    a, _ = _listagg(a, facts)
    a, _ = _breakdown(a, facts, question or "")
    return a, ev
