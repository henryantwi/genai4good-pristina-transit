"""Exact facts from inventory exports delivered as JSON arrays of flat records (one object per row, e.g. a CKAN
datastore dump), optionally with portal metadata JSON, a Markdown file of analysis conventions/rules and a small cost
CSV.  Facts are chosen by the question: which native fields and category values it names, numeric filters
(``Field code 4``, ``Act_height=0``, ``Height>0``), record look-ups, prefixes, letter-case normalisation, and any
named screening rule / band table / exclusion screen that the conventions file defines (parsed from its text)."""
import csv
import json
import math
import re
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations

NUMV = re.compile(r"^-?\d+(?:\.\d+)?$")


@lru_cache(maxsize=8)
def _load(path):
    try:
        d = json.load(open(path, encoding="utf-8"))
    except Exception:
        return None
    if isinstance(d, dict):  # CKAN datastore_search style wrapper
        d = (d.get("result") or {}).get("records") if isinstance(d.get("result"), dict) else d.get("records")
    if not isinstance(d, list) or len(d) < 50 or not all(isinstance(r, dict) for r in d[:50]):
        return None
    keys = set(d[0])
    if len(keys) < 3 or any(isinstance(v, (dict, list)) for v in d[0].values()):
        return None
    return d


def _name(path):
    b = path.replace("\\", "/").split("/")[-1]
    b = re.sub(r"^SRC_[0-9a-f]+__", "", b)
    return re.sub(r"\.[^.]+$", "", b)


def find(paths):
    """{'data': {name: path}, 'rules': text, 'meta': {name: dict}, 'costs': path or None}"""
    data, meta, rules, costs = {}, {}, "", None
    for _, p in paths:
        low = p.lower()
        if low.endswith(".json"):
            recs = _load(p)
            if recs is not None:
                data[_name(p)] = p
                continue
            try:
                d = json.load(open(p, encoding="utf-8"))
                if isinstance(d, dict) and isinstance(d.get("result"), dict) and "resources" in d["result"]:
                    meta[_name(p)] = d["result"]
            except Exception:
                pass
        elif low.endswith(".md") or low.endswith(".txt"):
            try:
                t = open(p, encoding="utf-8", errors="replace").read()
            except Exception:
                continue
            if re.search(r"convention|rule", t, re.I):
                rules += "\n" + t
        elif low.endswith(".csv"):
            try:
                rows = list(csv.reader(open(p, encoding="utf-8-sig")))
            except Exception:
                continue
            if 2 <= len(rows) <= 60 and len(rows[0]) == 2 and all(len(r) == 2 and NUMV.match(r[1].strip()) for r in rows[1:]):
                costs = p
    if not data:
        return None
    return {"data": data, "rules": rules, "meta": meta, "costs": costs}


# ----------------------------------------------------------------- helpers
def _blank(v):
    return v is None or (isinstance(v, str) and v.strip() == "")


def _isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _f(x, n=2):
    if isinstance(x, float):
        x = round(x, n)
        if x == int(x) and n <= 2:
            return f"{int(x):,}" if abs(x) >= 1000 else str(int(x)) if x == int(x) else str(x)
        return f"{x:,.{n}f}" if abs(x) >= 1000 else f"{x:.{n}f}"
    return f"{x:,}" if isinstance(x, int) and abs(x) >= 1000 else str(x)


def _pct(a, b):
    return f"{100.0 * a / b:.2f}%" if b else "n/a"


def _core(v):
    return v.split(" (")[0].strip() if isinstance(v, str) else str(v)


def _mentions(text, phrase):
    return re.search(r"(?<![\w])" + re.escape(phrase) + r"(?![\w])", text, re.I) is not None


def _norm_dash(s):
    return s.replace("–", "-").replace("—", "-").replace("�", "-")


def _fields(recs):
    keys = list(recs[0])
    return [k for k in keys if k != "_id"]


def _key_field(recs, fields):
    for pat in (r"^id$|_code$|_id$", r"^(fid|objectid)$"):
        for k in fields:
            if re.search(pat, k, re.I):
                return k
    return None


def _label_fields(recs, fields):
    """text fields that say where a record is (used when listing records)"""
    out = [k for k in fields if re.search(r"loc|site|street|address|area|name", k, re.I) and not re.search(r"common|species", k, re.I)]
    return out[:4]


def _fields_in(q, fields):
    out = []
    for k in fields:
        if re.search(r"(?<![\w])" + re.escape(k) + r"(?![\w])", q):
            out.append(k)
    for k in fields:  # lower-case mention in a 'no <field> band/value/text' phrase
        if k not in out and re.search(r"\bno\s+" + re.escape(k) + r"\s+(?:band|value|text|label)", q, re.I):
            out.append(k)
    return out


# ----------------------------------------------------------------- rule parsing (from the conventions text)
def _quoted(s):
    return re.findall(r"\"([^\"]+)\"", s)


def _parse_rules(text):
    """Named selection rules: [{'name','include':[(field,[values])],'exclude':[(field,[values])]}]"""
    rules = []
    for sent in re.split(r"(?<=\.)\s+(?=[A-Z])", text):
        m = re.search(r"(?:The\s+)?([\w\- ]+?)\s+(?:screening\s+)?rule\s+selects\s+(.*)", sent)
        if not m:
            continue
        name, body = m.group(1).strip(), m.group(2)
        inc, exc = [], []
        for part in re.split(r",\s*(?=(?:and\s+)?(?:excludes\s+)?[A-Z]\w*\s+(?:exactly|in)\s)|\band\s+(?=excludes)", body):
            mm = re.search(r"(excludes\s+)?([A-Za-z_]\w*)\s+(?:exactly|in)\s+(.*)", part.strip())
            if mm and _quoted(mm.group(3)):
                (exc if mm.group(1) else inc).append((mm.group(2), _quoted(mm.group(3))))
        if inc:
            rules.append({"name": name, "include": inc, "exclude": exc})
    return rules


def _parse_exclusion(text):
    """'... screen removes only Field exactly "a", "b" and "c"' -> (field, [values])"""
    m = re.search(r"removes only\s+([A-Za-z_]\w*)\s+exactly\s+((?:\"[^\"]+\"[,\s]*(?:and\s+)?)+)", text)
    return (m.group(1), _quoted(m.group(2))) if m else None


def _parse_bands(text):
    """'use 0, 5, 10 metres for the six X bands "a", "b", ...' -> {band: edge}"""
    m = re.search(r"use\s+([\d.,\s]+?)\s*(?:metres|m)\s+for the\s+\w+\s+\w+\s+bands\s+((?:\"[^\"]+\"[,\s]*(?:and\s+|or\s+)?)+)", text)
    if not m:
        return None
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", m.group(1))]
    bands = _quoted(m.group(2))
    return dict(zip(bands, nums)) if len(nums) == len(bands) else None


def _sel(recs, rule):
    out = []
    for r in recs:
        if all(r.get(f) in vals for f, vals in rule["include"]) and not any(r.get(f) in vals for f, vals in rule["exclude"]):
            out.append(r)
    return out


# ----------------------------------------------------------------- facts
def _numeric_filters(q, fields):
    """[(field, op, value)] from 'Field code 4', 'Field=0', 'Field>0', 'Tree_code 607'"""
    out = []
    for k in fields:
        for m in re.finditer(r"(?<![\w])" + re.escape(k) + r"(?![\w])\s*(?:code\s*|value\s*|of\s*)?(=|>=|<=|>|<)?\s*(-?\d+(?:\.\d+)?)(?![\w.])", q):
            out.append((k, m.group(1) or "=", float(m.group(2))))
    return out


def _cmp(v, op, x):
    if not _isnum(v):
        return False
    return {"=": v == x, ">": v > x, "<": v < x, ">=": v >= x, "<=": v <= x}[op]


def _value_matches(q, recs, fields):
    """(field, value, count) for category values the question names (full value or the part before ' (')."""
    qn = _norm_dash(q)
    out = []
    for k in fields:
        cnt = Counter(r.get(k) for r in recs)
        strs = [v for v in cnt if isinstance(v, str) and v.strip()]
        if not strs or len(strs) > 1500:
            continue
        for v in strs:
            c = _core(v)
            if NUMV.match(c) or len(c) < 4:
                continue
            if _cs(qn, v) or _cs(qn, c):
                out.append((k, v, cnt[v]))
    # drop a value whose every mention lies inside the mention of a longer matched value ('Mature' in 'Over Mature')
    keep = []
    for k, v, c in out:
        t = qn
        for _, v2, _ in out:
            for x in (v2, _core(v2)):
                if x not in (v, _core(v)) and _core(v) in x:
                    t = t.replace(x, " ")
        if _cs(t, v) or _cs(t, _core(v)):
            keep.append((k, v, c))
    return keep


def _cs(text, phrase):
    return re.search(r"(?<![\w])" + re.escape(phrase) + r"(?![\w])", text) is not None


def _num_summary(rows, f):
    vals = [r.get(f) for r in rows if _isnum(r.get(f))]
    if not vals:
        return None
    pos = [v for v in vals if v > 0]
    return {"n": len(vals), "mean": sum(vals) / len(vals), "min": min(vals), "max": max(vals), "zeros": sum(1 for v in vals if v == 0),
            "pos_n": len(pos), "pos_mean": (sum(pos) / len(pos)) if pos else None, "nonnum": len(rows) - len(vals)}


def facts(paths, question: str, context: str = ""):
    found = find(paths)
    if not found:
        return []
    q = question
    ql = q.lower()
    qn = _norm_dash(q)
    data = {n: _load(p) for n, p in found["data"].items()}
    named = [n for n in data if _mentions(q, n)]
    dsets = named or list(data)
    rules_txt = found["rules"]
    out = []

    def add(t, lab):
        if t and (t, lab) not in out:
            out.append((t, lab))

    # ---------------- named screening rule (and the inspection-allocation scenario built on it)
    for rule in _parse_rules(rules_txt):
        nm = rule["name"]
        if not (_mentions(q, nm) or (re.search(r"screening", ql) and not _parse_exclusion(rules_txt) or
                                     re.search(r"screening rule|screening records", ql))):
            continue
        for n in dsets:
            recs = data[n]
            if not all(f in recs[0] for f, _ in rule["include"]):
                continue
            sel = _sel(recs, rule)
            crit = "; ".join(f"{f} in {vals}" for f, vals in rule["include"]) + \
                   "".join(f"; excluding {f} = {vals}" for f, vals in rule["exclude"])
            street = next((f for f in recs[0] if re.search(r"street|road|address", f, re.I)), None)
            txt = f"ANSWER: {len(sel):,} {n} records qualify under the {nm} rule ({crit}); records with unknown (null) values do NOT qualify."
            if street:
                nb = sum(1 for r in sel if not _blank(r.get(street)))
                txt += f" Of these {len(sel):,}, {nb:,} have nonblank {street} text (after trimming) and {len(sel) - nb:,} have blank/null {street}."
            add(txt, n)
            if street:
                g = Counter((r.get(street) or "").strip().lower() for r in sel if not _blank(r.get(street)))
                raw = defaultdict(Counter)
                for r in sel:
                    if not _blank(r.get(street)):
                        raw[r[street].strip().lower()][r[street]] += 1
                top = g.most_common(5)
                if top and re.search(r"street|most|rank|start", ql):
                    alls = Counter((r.get(street) or "").strip().lower() for r in recs if not _blank(r.get(street)))
                    big, bigc = alls.most_common(1)[0]
                    lead = top[0]
                    add(f"ANSWER: the {street} with the most {nm} records (letter case ignored) is '{lead[0].upper()}' with {lead[1]} qualifying records "
                        f"(spellings: {dict(raw[lead[0]])}); next: " + ", ".join(f"{s.upper()} {c}" for s, c in top[1:5]) +
                        f". The {street} with the largest OVERALL inventory is '{big.upper()}' ({bigc:,} records in total), which has "
                        f"{g.get(big, 0)} {nm} records" + (" - so it does NOT win this ranking." if big != lead[0] else " - it also wins this ranking."), n)
                if found["costs"] and re.search(r"cost|credit|budget|pair", ql):
                    rows = list(csv.reader(open(found["costs"], encoding="utf-8-sig")))[1:]
                    cost = {r[0].strip(): float(r[1]) for r in rows}
                    capm = re.search(r"(\d[\d,]*)\s*(?:credits?|units?|€|eur)", ql)
                    cap = float(capm.group(1).replace(",", "")) if capm else None
                    cov = {s: g.get(s.lower(), 0) for s in cost}
                    best = []
                    for a, b in combinations(cost, 2):
                        c = cost[a] + cost[b]
                        if cap is None or c <= cap:
                            best.append((cov[a] + cov[b], -c, a, b))
                    best.sort(reverse=True)
                    if best:
                        k, nc, a, b = best[0]
                        ties = [x for x in best if x[0] == k]
                        add(f"ANSWER: choose {a.upper()} + {b.upper()}: total cost {_f(-nc)} credits (cap {_f(cap) if cap else 'none'}), covering {k} {nm} records "
                            f"({a} {cov[a]} + {b} {cov[b]}); " + ("tied optimal pairs: " + "; ".join(f"{x[2]}+{x[3]} ({_f(-x[1])} credits)" for x in ties[1:4]) + "; " if len(ties) > 1 else "") +
                            "per-street coverage and cost: " + ", ".join(f"{s} {cov[s]} records/{_f(cost[s])} credits" for s in cost) +
                            ". Costs are hypothetical organiser assumptions.", n)

    # ---------------- exclusion screen
    ex = _parse_exclusion(rules_txt)
    if ex:
        f, vals = ex
        hits = sum(1 for v in vals if _mentions(q, v))
        if hits >= 2:
            for n in dsets:
                recs = data[n]
                if f not in recs[0]:
                    continue
                cnt = Counter(r.get(f) for r in recs)
                rem = len(recs) - sum(cnt[v] for v in vals)
                add(f"ANSWER: excluded {f} groups: " + "; ".join(f"'{v}' = {cnt[v]}" for v in vals) +
                    f" (total removed {sum(cnt[v] for v in vals)}); records left = {len(recs):,} - {sum(cnt[v] for v in vals)} = {rem:,}. "
                    "The remainder is NOT a verified living-tree census (other labels such as unknown/dead variants are not checked).", n)

    # ---------------- band lower edges
    bands = _parse_bands(rules_txt)
    if bands and re.search(r"lower[- ]edge|lower edges|band", ql) and re.search(r"mean|average", ql):
        for n in dsets:
            recs = data[n]
            f = next((k for k in _fields(recs) if Counter(r.get(k) for r in recs).keys() >= set(bands)), None)
            if not f:
                continue
            use = [bands[r[f]] for r in recs if r.get(f) in bands]
            nb = sum(1 for r in recs if r.get(f) not in bands)
            top = max(bands, key=bands.get)
            add(f"ANSWER: {len(use):,} {n} records have a {f} band (usable); {nb:,} have no band and are left out. Mean of band LOWER edges = "
                f"{sum(use) / len(use):.2f} m (edges {dict((k, v) for k, v in bands.items())}; counts " +
                ", ".join(f"{b} {sum(1 for r in recs if r.get(f) == b)}" for b in bands) +
                f"). This is a conservative lower bound, NOT an observed mean; the open-ended top band '{top}' has no upper limit, "
                "so the bands give NO finite upper bound and no exact observed mean.", n)

    # ---------------- per-dataset filters named in the question
    for n in dsets:
        recs = data[n]
        fields = _fields(recs)
        key = _key_field(recs, fields)
        fq = _fields_in(q, fields)
        if "Height" in fq and "Act_height" in fq and not re.search(r"(?<![\w])Height(?![\w])", q):
            fq.remove("Height")
        numf = _numeric_filters(q, fields)
        vm = _value_matches(q, recs, fields)
        vm.sort(key=lambda x: 0 if re.search(r"(?:labelled|labeled|marked|named|recorded as)\s+['\"]?" + re.escape(str(x[1])), q, re.I) else 1)
        # values matched in a field the question does not name: keep only the most specific (longest) per field
        nums = [k for k in fq if any(_isnum(r.get(k)) for r in recs[:500])]

        # literal string present in the question in quotes or scientific-looking id
        for lit in re.findall(r"(?<![\w])(\d\.\d+E[+-]\d+)(?![\w])", q):
            for k in fields:
                c = sum(1 for r in recs if r.get(k) == lit)
                if c:
                    add(f"ANSWER: {c} {n} rows have {k} exactly the string '{lit}' (stored as TEXT, a placeholder-like value). Do NOT convert it to the "
                        f"number 0 or merge them: these are {c} separate records (different _id rows), not one confirmed tree.", n)

        # numeric filters (record look-up when the field is unique)
        numf = [(k, op, x) for k, op, x in numf if any(_isnum(r.get(k)) for r in recs[:500])]
        m = re.search(r"\brecord\s+(\d+)\b", q, re.I)
        if m and not numf:
            x = float(m.group(1))
            for k in fields:
                if k.lower() in ("fid", "_id") or not any(_isnum(r.get(k)) for r in recs[:500]):
                    continue
                if len({r.get(k) for r in recs}) == len(recs) and sum(1 for r in recs if r.get(k) == x) == 1:
                    numf = [(k, "=", x)]
                    break
        looked_up = False
        for k, op, x in numf:
            if looked_up:
                break
            rows = [r for r in recs if _cmp(r.get(k), op, x)]
            uniq = len({r.get(k) for r in recs}) == len(recs)
            if uniq and op == "=" and len(rows) == 1:
                r = rows[0]
                add(f"ANSWER: record {k} = {_f(x if x != int(x) else int(x))}: " + "; ".join(f"{f} = {r.get(f)!r}" for f in fields if f != k) + ".", n)
                if re.search(r"owner|public access|council", ql):
                    loc = "; ".join(f"{f} = {r.get(f)!r}" for f in fields if isinstance(r.get(f), str) and re.search(r"garden|private|house|hse|school|church", r.get(f), re.I))
                    add(f"ANSWER: NO - being listed in a public tree inventory does not establish council ownership or current public access; the record has no "
                        f"ownership or access field" + (f", and its own location text ({loc}) points to private land" if loc else "") + ".", n)
                looked_up = True
                continue
            others = [f for f in nums if f != k]
            txt = f"ANSWER: {len(rows):,} {n} records have {k} {op} {_f(int(x) if x == int(x) else x)}"
            if op == "=" and x == 0:
                for fv in vm:
                    if fv[0] != k:
                        inn = sum(1 for r in rows if r.get(fv[0]) == fv[1])
                        txt += f"; of these {inn} are {fv[0]} '{fv[1]}' and {len(rows) - inn} are NOT"
            for o in others:
                s = _num_summary(rows, o)
                if s:
                    txt += f"; their raw {o} range = {_f(s['min'])} to {_f(s['max'])} (mean {s['mean']:.2f}, {s['n']} numeric values)"
                    if op == "=" and re.search(r"metre|meter|measurement", ql) and not (s["min"] <= x <= s["max"]):
                        txt = (f"ANSWER: NO - {k} = {_f(x)} is a CODE, not {_f(x)} metres: the {len(rows):,} {n} rows with {k} = {_f(x)} have actual {o} "
                               f"from {_f(s['min'])} to {_f(s['max'])} (mean {s['mean']:.2f}), which never equals {_f(x)}. " + txt[len("ANSWER: "):])
            add(txt + ".", n)

        # value groups
        seen_ci = set()
        for k, v, c in vm:
            nonnull = sum(1 for r in recs if not _blank(r.get(k)))
            txt = (f"ANSWER: {n} {k} = '{v}': {c:,} records = {_pct(c, len(recs))} of all {len(recs):,} {n} rows; "
                   f"= {_pct(c, nonnull)} of the {nonnull:,} rows with a recorded (non-null) {k}")
            rows = [r for r in recs if r.get(k) == v]
            if re.search(r"letter case|ignore case|ignoring case|normalis|normaliz|spelling", ql):
                lv = v.strip().lower()
                if lv in seen_ci:
                    continue
                seen_ci.add(lv)
                var = Counter(r.get(k) for r in recs if isinstance(r.get(k), str) and r[k].strip().lower() == lv)
                txt = (f"ANSWER: ignoring letter case, '{v}' totals {sum(var.values()):,} {n} records, split: " +
                       "; ".join(f"'{a}' = {b}" for a, b in var.most_common()) + f" (exact '{v}' alone = {c})")
            for o in nums:
                if o == k:
                    continue
                s = _num_summary(rows, o)
                if s:
                    txt += (f"; {o}: raw mean of all {s['n']} numeric values (zeros included) = {s['mean']:.2f}, min {_f(s['min'])}, max {_f(s['max'])}, "
                            f"zeros = {s['zeros']}")
                    if re.search(r"positive|>\s*0|nonzero|non-zero", ql):
                        txt += (f"; keeping strictly positive values: n = {s['pos_n']}, mean = {s['pos_mean']:.2f} (removed {s['n'] - s['pos_n']} zero values). "
                                f"Values are the stored {o} numbers (no unit conversion). Filtering does NOT by itself identify the removed zeros as bad "
                                f"measurements")
            for k2, v2, _ in vm:
                if k2 != k:
                    both = sum(1 for r in rows if r.get(k2) == v2)
                    txt += f"; of these, {both:,} also have {k2} = '{v2}'"
                    if (re.search(r"planting location|vacant|empty|stump|\bsite\b", str(v), re.I)
                            and re.search(r"existing|confirm", ql)):
                        txt = (f"ANSWER: {c:,} {n} rows are labelled {k} = '{v}'. YES, {both:,} of those {c:,} rows also have {k2} = '{v2}'. "
                               f"But NO, that does not make them confirmed existing trees: '{v}' describes a location, not a tree, so a {k2} value on "
                               f"such a row is a conflicting attribute, not confirmation. Detail: " + txt[len('ANSWER: '):])
            for k2 in fq:
                if k2 != k and k2 not in nums and k2 not in [a for a, _, _ in vm]:
                    nb = sum(1 for r in rows if _blank(r.get(k2)))
                    txt += f"; within this group {nb} have no {k2} (null/blank)"
            add(txt + ".", n)

        # two matched values of the same field: separate counts already given; compare groups when several locations named
        groups = [(k, v) for k, v, _ in vm]
        if len(groups) >= 2 and nums and re.search(r"compare|which has|higher|more records", ql):
            parts = []
            for k, v in groups:
                rows = [r for r in recs if r.get(k) == v]
                s = _num_summary(rows, nums[0])
                parts.append((v, len(rows), s["mean"] if s else None))
            mr = max(parts, key=lambda x: x[1])
            mm = max([p for p in parts if p[2] is not None], key=lambda x: x[2])
            add("ANSWER: " + "; ".join(f"{v}: {c:,} records, raw mean {nums[0]} = {m:.2f}" for v, c, m in parts) +
                f". MORE records: {mr[0]}; HIGHER mean: {mm[0]}.", n)

        # prefix group ('starts with Acer followed by a space')
        m = re.search(r"starts? with\s+['\"]?([A-Z][\w-]*)['\"]?(\s+followed by a space)?", q)
        if m:
            pre = m.group(1) + (" " if m.group(2) else "")
            for k in (fq or fields):
                rows = [r for r in recs if isinstance(r.get(k), str) and r[k].startswith(pre)]
                if rows:
                    txt = f"ANSWER: {len(rows):,} {n} records have {k} starting with '{pre}'"
                    for k2, v2, _ in vm:
                        if k2 != k:
                            c2 = sum(1 for r in rows if r.get(k2) == v2)
                            txt += f"; {c2} of them have {k2} = '{v2}' = {_pct(c2, len(rows))} of the group"
                    add(txt + ".", n)
                    break

        # case/space-normalised ranking of a text field
        if re.search(r"normalis|normaliz", ql) and re.search(r"most|top|largest", ql):
            for k in fq or fields:
                vals = [r.get(k) for r in recs if isinstance(r.get(k), str) and r[k].strip()]
                if not vals or not re.search(r"street|name|road", k, re.I):
                    continue
                g = Counter(re.sub(r"\s+", " ", v.strip()).lower() for v in vals)
                top, tc = g.most_common(1)[0]
                var = Counter(v for v in vals if re.sub(r"\s+", " ", v.strip()).lower() == top)
                add(f"ANSWER: after case-and-space normalisation the {k} with the most records is '{top.upper()}' with {tc:,} records; "
                    "it combines the spellings " + "; ".join(f"'{a}' = {b}" for a, b in var.most_common()) +
                    ". Searching one exact spelling only counts that variant, so it gives a slightly smaller number.", n)
                break

        # circle from a diameter band
        if re.search(r"circular|circle", ql):
            nums_q = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", qn)]
            for k in fields:
                for v, c in Counter(r.get(k) for r in recs).items():
                    mm = re.match(r"^(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*m", v or "")
                    if mm and float(mm.group(1)) in nums_q and float(mm.group(2)) in nums_q:
                        a, b = float(mm.group(1)), float(mm.group(2))
                        add(f"ANSWER: {k} band '{v}' is carried by {c:,} {n} records. Assumed circle with diameter {_f(a)} to {_f(b)} m: area = pi*(d/2)^2 = "
                            f"{math.pi * a * a / 4:.2f} to {math.pi * b * b / 4:.2f} m2 per record. Summing assumed circles is NOT measured canopy cover "
                            "(crowns overlap, shapes are assumed, no observed geometry).", n)

        # max of a numeric field: which records attain it
        if re.search(r"maximum|max\b|highest|largest", ql):
            near = [k for k in nums if re.search(r"(?:maximum|max|highest|largest)\s+" + re.escape(k), q)]
            kq = [k for k in fq if k not in near and len({r.get(k) for r in recs}) == len(recs)]
            if kq:
                key = kq[0]
            for k in (near or nums[:1]):
                s = _num_summary(recs, k)
                rows = [r for r in recs if r.get(k) == s["max"]]
                labs = _label_fields(recs, fields)
                add(f"ANSWER: stored maximum {k} = {_f(s['max'])}, attained by {len(rows)} record(s): " +
                    "; ".join(f"{key} {r.get(key)}" + "".join(f", {lf} = {r.get(lf)!r}" for lf in labs) for r in rows[:6]) +
                    f". The stored value is the source record; do not silently change it (flag it instead). Second-highest {k} = "
                    f"{_f(max((r.get(k) for r in recs if _isnum(r.get(k)) and r.get(k) < s['max']), default=0))}.", n)

        # field-level facts for named fields (nulls, trim-blank, distinct)
        for k in fq:
            if looked_up or (any(k == a for a, _, _ in numf) and len(fq) == 1):
                continue
            if len({r.get(k) for r in recs}) == len(recs):  # unique key field: its profile is noise
                continue
            vals = [r.get(k) for r in recs]
            nul = sum(1 for v in vals if v is None)
            blank = sum(1 for v in vals if _blank(v))
            emp = sum(1 for v in vals if isinstance(v, str) and v.strip() == "")
            dist = len({v for v in vals if v is not None})
            distb = len({v for v in vals if not _blank(v)})
            txt = (f"{n} field {k}: JSON null in {nul:,} of {len(recs):,} rows ({_pct(nul, len(recs))}); empty-after-trim text in {emp:,}; "
                   f"blank (null OR empty after trim) = {blank:,} ({_pct(blank, len(recs))}); nonblank = {len(recs) - blank:,} ({_pct(len(recs) - blank, len(recs))}); "
                   f"distinct non-null labels = {dist:,}" + (f" (distinct nonblank = {distb:,})" if distb != dist else ""))
            if any(_isnum(v) for v in vals[:500]):
                s = _num_summary(recs, k)
                txt += f"; numeric: >0 in {s['pos_n']:,} rows, =0 in {s['zeros']:,}, mean {s['mean']:.2f}, max {_f(s['max'])}"
                iv = sorted({v for v in vals if _isnum(v)})
                if len(iv) <= 8 and all(float(v) == int(v) for v in iv) and re.search(r"compar|combine|averag|midpoint|metre|meter", ql):
                    txt = (f"ANSWER: {n} {k} holds only {len(iv)} distinct integer values {[int(v) for v in iv]} - a CODE (class), not a height in metres, "
                           f"so it is not comparable with metre values or band midpoints without a published code-to-metre mapping. Detail: " + txt)
            else:
                top = Counter(v for v in vals if not _blank(v)).most_common(3)
                txt += "; top: " + ", ".join(f"'{a}' {b}" for a, b in top)
            add(txt + ".", n)
        if len([k for k in fq if any(_isnum(r.get(k)) for r in recs[:500])]) >= 2 and re.search(r">\s*0|positive", ql):
            ks = [k for k in fq if any(_isnum(r.get(k)) for r in recs[:500])]
            add("ANSWER: " + "; ".join(f"{k} > 0 keeps {sum(1 for r in recs if _isnum(r.get(k)) and r[k] > 0):,} {n} rows" for k in ks) +
                f" (of {len(recs):,}); the counts DIFFER, so the fields are not interchangeable.", n)
        # label composition: a distinct-label count is not a species count
        if re.search(r"distinct", ql) and re.search(r"biodiversity|biological species|species count|rank", ql):
            for k in fq:
                labs = {str(r.get(k)).strip() for r in recs if not _blank(r.get(k)) and not _isnum(r.get(k))}
                if len(labs) < 20:
                    continue
                hyb = [x for x in labs if re.search(r"\sx\s|×", x)]
                cult = [x for x in labs if re.search(r"['‘’\"](?!s\b)|\bcv\.?\b|\bvar\.|\bvariety\b", x, re.I)]
                gen = [x for x in labs if re.search(r"\bspp?\.?$|\bspecies$", x, re.I)]
                non = [x for x in labs if re.search(r"stump|vacant|unknown|dead|planting|not in list|\bpit\b|\bnone\b", x, re.I)]
                add(f"ANSWER: NO - {n} {k} has {len(labs):,} distinct labels, but they are not all biological species: {len(hyb)} hybrid labels (e.g. "
                    f"{', '.join(repr(x) for x in sorted(hyb)[:2])}), {len(cult)} cultivar/variety labels (e.g. {', '.join(repr(x) for x in sorted(cult)[:2])}), "
                    f"{len(gen)} genus-level 'spp' labels (e.g. {', '.join(repr(x) for x in sorted(gen)[:2])}) and {len(non)} non-tree/unknown labels "
                    f"(e.g. {', '.join(repr(x) for x in sorted(non)[:3])}). Label counts depend on naming practice, so they cannot rank biodiversity on their own.", n)
        # two text fields blank together
        tf = [k for k in fq if not any(_isnum(r.get(k)) for r in recs[:500])]
        if len(tf) >= 2:
            a, b = tf[:2]
            mb = re.search(r"blank\s+(\w+)", q)
            if mb and mb.group(1) == b:
                a, b = b, a
            ba = [r for r in recs if _blank(r.get(a))]
            nb_ = sum(1 for r in ba if not _blank(r.get(b)))
            if re.search(r"together|still have", ql):
                add(f"ANSWER: {'YES' if nb_ else 'NO'} - {nb_:,} {n} rows have blank {a} but a NONBLANK {b}; {len(ba) - nb_:,} rows have both {a} and {b} blank "
                    f"(of {len(ba):,} rows with blank {a}). So the two fields are {'NOT always' if nb_ else 'always'} missing together.", n)
            add(f"ANSWER: {len(ba):,} {n} rows have blank {a} (after trim); of these {sum(1 for r in ba if not _blank(r.get(b))):,} still have nonblank {b} and "
                f"{sum(1 for r in ba if _blank(r.get(b))):,} have {b} blank too.", n)

        # inventory: rows, distinct IDs, duplicates
        if key and re.search(r"dedup|duplicate|more than once|distinct (?:ID|key)|inventory total", q, re.I):
            ids = Counter(r.get(key) for r in recs)
            dup = {i: c for i, c in ids.items() if c > 1}
            add(f"ANSWER: {n} has {len(recs):,} rows; distinct {key} values = {len(ids):,}; {key} values occurring more than once = {len(dup):,} "
                f"(covering {sum(dup.values()):,} rows); an {key}-only deduplication would discard {len(recs) - len(ids):,} rows. "
                f"Most repeated: " + ", ".join(f"'{i}' x{c}" for i, c in sorted(dup.items(), key=lambda x: -x[1])[:3]) + ".", n)

        # coordinates / dates present?
        if re.search(r"x/y|latitude|longitude|coordinat|map\b|on a map|observation date|per-record .*date|date", ql):
            geo = [k for k in fields if re.search(r"^(x|y|lat|lon|lng|latitude|longitude|easting|northing|geom|shape)", k, re.I)]
            dat = [k for k in fields if re.search(r"date|time|year|survey", k, re.I)]
            md = found["meta"].get(n + "_metadata") or next((v for kk, v in found["meta"].items() if kk.startswith(n)), None)
            txt = f"{n} export fields are {fields}: coordinate columns = {geo or 'NONE (no X/Y or latitude/longitude columns)'}; per-record date fields = {dat or 'NONE'}"
            if md:
                txt += (f"; portal metadata: Spatial Projection = {md.get('Spatial Projection')!r}, issued {md.get('issued')}, metadata_modified {md.get('metadata_modified')}, "
                        "resource last_modified " + ", ".join(f"{x.get('format')} {str(x.get('last_modified'))[:10]}" for x in md.get("resources", [])) +
                        " - a portal file-update date is NOT a per-record observation date")
            add(txt + ".", n)
    return sorted(out, key=lambda t: 0 if t[0].startswith("ANSWER") else 1)
