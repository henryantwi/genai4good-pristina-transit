"""Exact facts from published statistical workbooks whose sheets hold several sub-tables side by side, each titled
("Table 5a: Number of dwellings in sample by property type", "Table 5b: Mean gas consumption (kWh) by ...") with a
'Year' header row and one row per year.

The question picks the fuel / measure (titles), the year(s) and the categories (column headers); facts give, for one year,
every quantity the sheet publishes for those categories (count, mean, median) and the comparisons a question asks for."""
import re
from functools import lru_cache

WORDS = re.compile(r"[a-z]+|\d+")


def _norm(s):
    s = str(s).lower().replace("-", " ")
    s = re.sub(r"(?<=[a-z])s\b", "", s)  # plural -> singular
    return " ".join(WORDS.findall(s))


@lru_cache(maxsize=6)
def parse(path: str):
    """[{sheet, title, kind ('count'|'mean'|'median'|other), headers, rows {year: {header: value}}}]"""
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    out = []
    for ws in wb.worksheets:
        rows = [list(r) for r in ws.iter_rows(values_only=True)]
        for i, r in enumerate(rows[:-1]):
            hdr = rows[i + 1]
            for j, v in enumerate(r):
                if not (isinstance(v, str) and re.match(r"\s*Table\s+\w+(?:\.\d+)?[a-z]?\s*:", v)):
                    continue
                if j >= len(hdr) or str(hdr[j]).strip().lower() != "year":
                    continue
                k = j + 1
                heads = []
                while k < len(hdr) and hdr[k] not in (None, ""):
                    heads.append(str(hdr[k]).strip())
                    k += 1
                data = {}
                for rr in rows[i + 2:]:
                    if j >= len(rr) or rr[j] in (None, ""):
                        break
                    data[str(rr[j]).strip()] = {h: rr[j + 1 + n] for n, h in enumerate(heads) if j + 1 + n < len(rr)}
                t = v.strip()
                kind = ("mean" if re.search(r"\bmean\b", t, re.I) else "median" if re.search(r"median", t, re.I)
                        else "count" if re.search(r"number of|sample", t, re.I) else "value")
                out.append({"sheet": ws.title, "title": t, "kind": kind, "headers": heads, "rows": data})
    wb.close()
    return out


@lru_cache(maxsize=6)
def notes(path: str):
    """Sentences from the cover / notes sheets (consumption-year definitions, rounding rules, category changes)."""
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    out = []
    for ws in wb.worksheets:
        if not re.search(r"cover|note", ws.title, re.I):
            continue
        for r in ws.iter_rows(values_only=True):
            for v in r:
                if isinstance(v, str) and len(v.strip()) > 25:
                    out.append(re.sub(r"\s+", " ", v.replace("�", "-")).strip())
    wb.close()
    return out


def note_facts(books, q):
    """Publisher notes that answer coverage-period, rounding or category-definition questions."""
    want = []
    if re.search(r"\bdates?\b|period|calendar|\bcover(?:s|ed|age)?\b|gas year|electricity year", q, re.I):
        want.append(r"refers to the period|years (?:from \d{4} onwards )?are|years used cover|earlier gas years|^- (?:prior|\d{4}:)")
    if re.search(r"round|precision|decimal", q, re.I):
        want.append(r"\bround")
    nums = set(re.findall(r"\b\d{3,4}\b", q)) - set(re.findall(r"\b(?:19|20)\d\d\b", q))
    seen, out = set(), []
    for label, path in books:
        try:
            ss = notes(path)
        except Exception:
            continue
        hit = [x for x in ss if any(re.search(w, x, re.I) for w in want) or (len(nums) >= 2 and sum(bool(re.search(r"(?<![\d.])" + n + r"(?![\d.])", x)) for n in nums) >= 2)]
        hit = [x for x in hit if x not in seen]
        seen.update(hit)
        if hit:
            txt = f"PUBLISHER NOTES ({label}): " + " ".join(hit)
            per = re.findall(r"(?:the )?(\w+) year (\d{4}) refers to the period ([\w-]+ \d{4}) to ([\w-]+ \d{4})", " ".join(hit))
            if per:
                txt += " => " + "; ".join(f"{f} year {y} = {a} to {b}" for f, y, a, b in per) + " (NOT calendar year " + per[0][1] + ")"
            out.append((txt, label))
    return out


def is_pub(path: str) -> bool:
    if not path.lower().endswith((".xlsx", ".xlsm")):
        return False
    try:
        return len(parse(path)) >= 3
    except Exception:
        return False


def _fmt(v, kind):
    if not isinstance(v, (int, float)):
        return str(v)
    return f"{v:,.0f}" if kind == "count" else f"{v:,.2f}"


def _match_headers(q, heads):
    """headers named in the question: all words of the header (numbers included) appear in the question."""
    q = re.sub(r"(?i)\b(?:england|wales|scotland)\b", " ", q)  # places pick the workbook, not a column
    nq = " " + _norm(q) + " "
    found = []
    upto = [int(x) for x in re.findall(r"(?:up to|or less than|under|below)\s+(\d+)", q, re.I)]
    for h in heads:
        nh = _norm(h)
        if not nh or nh in ("year", "unknown"):
            continue
        toks = nh.split()
        nums = [t for t in toks if t.isdigit()]
        words = [t for t in toks if not t.isdigit() and t not in ("or", "to", "and", "le", "les", "over", "up")]
        if len(nh) == 1:  # one-letter bands (EPC 'A') only when written as 'band A' / 'A band'
            if re.search(r"\bband\s+" + re.escape(h) + r"\b|\b" + re.escape(h) + r"\s+band\b", q):
                found.append(h)
            continue
        band = re.fullmatch(r"\s*(\d+)\s*(?:or less|-\s*(\d+))\s*", h, re.I)
        if band and upto:
            if int(band.group(2) or band.group(1)) <= upto[0]:
                found.append(h)
            continue
        if nums and not all(re.search(r"\b" + n + r"\b", nq) for n in nums):
            continue
        if words and not all(re.search(r"\b" + w + r"\b", nq) for w in words):
            continue
        if not nums and not words:
            continue
        found.append(h)
    # 'Semi detached' also contains 'detached': keep the longer header only when the question has its extra words
    return [h for h in found if not any(o != h and _norm(h) in _norm(o) and o in found and False for o in found)]


def facts(books, question: str, context: str):
    """books: [(label, path)].  Returns [(text, label)]."""
    q = question
    fuel = [f for f in ("gas", "electricity") if re.search(r"\b" + f, q, re.I)] or ["gas"]
    years = re.findall(r"\b(20\d\d|19\d\d)\b", q)
    lead, out, hyp = [], [], []
    nf = note_facts(books, q)
    cross = {}
    for label, path in books:
        tabs = parse(path)
        place = ("Scotland" if re.search(r"scotland", label, re.I) else "England and Wales" if re.search(r"_EW_|england|wales", label, re.I)
                 else label)
        if re.search(r"scotland", q, re.I) and place != "Scotland" and not re.search(r"england|wales", q, re.I):
            continue
        if re.search(r"england|wales", q, re.I) and place == "Scotland" and not re.search(r"scotland", q, re.I):
            continue
        # sheets: same fuel, best header match
        cand = {}
        for t in tabs:
            if fuel and not any(re.search(f, t["title"], re.I) for f in fuel) and t["kind"] != "count":
                continue
            cand.setdefault(t["sheet"], []).append(t)
        scored = []
        for sh, ts in cand.items():
            titles = " ".join(x["title"] for x in ts)
            if fuel and not any(re.search(f, titles, re.I) for f in fuel):
                continue
            hs = _match_headers(q, ts[0]["headers"])
            scored.append((len(hs), sh, ts, hs))
        if not scored:
            continue
        scored.sort(key=lambda x: (-x[0], x[1]))
        best = [s for s in scored if s[0] == scored[0][0] and s[0] > 0][:2] or [s for s in scored if re.search(
            r"property type|country|region", " ".join(x["title"] for x in s[2]), re.I)][:1] or scored[:1]
        for n, sh, ts, hs in best:
            yrs = years or [max(ts[0]["rows"], key=lambda y: str(y))]
            for y in yrs:
                y = str(y)
                if y not in ts[0]["rows"]:
                    continue
                cats = hs or []
                show = cats + [h for h in ts[0]["headers"] if h not in cats]
                vals = {t["kind"]: t["rows"].get(y, {}) for t in ts}
                tt = {t["kind"]: t["title"] for t in ts}
                parts = []
                for h in show:
                    seg = "; ".join(f"{k} {_fmt(vals[k].get(h), k)}" for k in ("count", "mean", "median") if k in vals)
                    parts.append(f"{h}: {seg}")
                fuel_txt = "/".join(fuel) or "values"
                txt = (f"{place.upper()} {y} ({label} sheet {sh}: {' | '.join(tt.values())}): "
                       + " || ".join(parts[:len(cats) or 14]))
                if cats:
                    txt += " || other columns: " + " || ".join(parts[len(cats):])
                (lead if cats else out).append((txt, label))
                m = vals.get("mean", {})
                c = vals.get("count", {})
                for h in cats:
                    if isinstance(m.get(h), (int, float)):
                        cross.setdefault((y, h), {})[place] = (m[h], c.get(h), label)
                md = vals.get("median", {})
                num = lambda d, h: d.get(h) if isinstance(d.get(h), (int, float)) else None
                nq = _norm(q)
                homes = [(int(mm.group(1)), h) for h in cats if num(m, h)
                         for mm in [re.search(r"\b(\d+) (?:[a-z]+ )?" + re.escape(_norm(h)), nq)] if mm]
                if homes and re.search(r"hypothetical|homes|houses|flats|dwellings", q, re.I):
                    tot = sum(n * m[h] for n, h in homes)
                    txt = (f"HYPOTHETICAL {' + '.join(f'{n} x {h}' for n, h in homes)} at the published {place} {y} mean "
                           f"{fuel_txt} use (NOT the population-weighted mean): "
                           + " + ".join(f"{n} x {_fmt(m[h], 'mean')} kWh = {n * m[h]:,.2f} kWh" for n, h in homes)
                           + f"; total = {tot:,.2f} kWh = {tot / 1000:,.4f} MWh")
                    cut = re.search(r"(?:fell|fall|falls|reduc\w*|cut|drop\w*|sav\w*|lower\w*) by (\d+(?:\.\d+)?)\s*%", q, re.I)
                    if cut:
                        sv = tot * float(cut.group(1)) / 100
                        txt += f"; {cut.group(1)}% saving = {sv:,.2f} kWh = {sv / 1000:,.4f} MWh"
                        pr = re.search(r"([£$€])\s*(\d+(?:\.\d+)?)\s*(?:per|/)\s*kWh", q, re.I)
                        if pr:
                            txt += f"; at {pr.group(1)}{pr.group(2)} per kWh = {pr.group(1)}{sv * float(pr.group(2)):,.2f}"
                    hyp.append((txt, label))
                if len(cats) >= 2 and num(m, cats[0]) and num(m, cats[1]):
                    a, b = cats[0], cats[1]
                    lead.insert(0, (f"{place.upper()} {y} MEAN {fuel_txt.upper()} {a} vs {b}: {_fmt(m[a], 'mean')} kWh vs "
                                    f"{_fmt(m[b], 'mean')} kWh; difference {m[a] - m[b]:+,.2f} kWh; ratio {a}/{b} = {m[a] / m[b]:.4f}; "
                                    f"{b} vs {a}: {100 * (m[b] - m[a]) / m[a]:+.2f}% of {a}", label))
                    if num(c, a) and num(c, b):
                        w = (m[a] * c[a] + m[b] * c[b]) / (c[a] + c[b])
                        lead.insert(0, (f"{place.upper()} {y} COMBINED {a} + {b}: dwellings {c[a]:,.0f} + {c[b]:,.0f} = "
                                        f"{c[a] + c[b]:,.0f}; count-weighted mean = ({_fmt(m[a], 'mean')} x {c[a]:,.0f} + "
                                        f"{_fmt(m[b], 'mean')} x {c[b]:,.0f}) / {c[a] + c[b]:,.0f} = {w:,.2f} kWh. A combined MEDIAN cannot be "
                                        f"obtained by weighting the two medians ({_fmt(md.get(a), 'median')} and {_fmt(md.get(b), 'median')}): "
                                        f"it needs the underlying distributions", label))
                allc = next((h for h in ts[0]["headers"] if _norm(h).startswith("all dwelling")), None)
                if allc and num(m, allc) and num(md, allc) and re.search(r"mean|median|typical", q, re.I):
                    lead.append((f"{place.upper()} {y} ALL DWELLINGS {fuel_txt.upper()}: sample {_fmt(c.get(allc), 'count')} dwellings; "
                                 f"mean {_fmt(m[allc], 'mean')} kWh; median {_fmt(md[allc], 'median')} kWh; mean is "
                                 f"{100 * (m[allc] - md[allc]) / md[allc]:+.2f}% of the median (the median is the typical home; the mean "
                                 f"is pulled up by high users)"
                                 + (f"; sample x mean = {c[allc] * m[allc] / 1e9:,.4f} TWh (this sample only)" if num(c, allc) else ""),
                                 label))
                if allc and num(c, allc) and re.search(r"sample total|adding all|subtotal|all houses|all flats", q, re.I):
                    subs = [h for h in ts[0]["headers"] if _norm(h).startswith("all ") and h != allc]
                    leaf = [h for h in ts[0]["headers"] if h not in subs and h != allc and num(c, h)]
                    lead.insert(0, (f"{place.upper()} {y} SAMPLE TOTAL ({sh}): All dwellings = {c[allc]:,.0f}. Subtotals: "
                                    + "; ".join(f"{h} {_fmt(c.get(h), 'count')}" for h in subs)
                                    + f". Leaf columns ({', '.join(leaf)}) sum to {sum(c[h] for h in leaf):,.0f}; adding every column "
                                    f"including the subtotals gives {sum(v for v in c.values() if isinstance(v, (int, float))) - c[allc]:,.0f}, "
                                    f"which double counts", label))
    for (y, h), d in cross.items():
        if len(d) == 2 and len(cross) <= 2:
            pos = lambda p: (q.lower().find(p.split()[0].lower()) % 10000) if p.split()[0].lower() in q.lower() else 9999
            pa, pb = sorted(d, key=pos)
            kw = r"(?:against|relative to|vs\.?|versus|compared (?:with|to)|baseline)\s+(?:the\s+)?"
            base = next((p for p in (pa, pb) if re.search(kw + p.split()[0], q, re.I)), pb)
            oth = pa if base == pb else pb
            (mo, _, lo), (mbase, _, lb) = d[oth], d[base]
            lead.insert(0, (f"{y} MEAN {'/'.join(fuel).upper()} {h}: {oth} {mo:,.2f} kWh vs {base} {mbase:,.2f} kWh; difference "
                            f"{mo - mbase:+,.2f} kWh; {oth} is {100 * (mo - mbase) / mbase:+.2f}% relative to {base} "
                            f"(= ({mo:,.2f} - {mbase:,.2f}) / {mbase:,.2f})", lb))
    if not nf and (len(fuel) == 2 or re.search(r"electricity sample", q, re.I)):
        gaps = []
        for label, path in books:
            tabs = parse(path)
            got = {}
            for t in tabs:
                if t["kind"] != "count":
                    continue
                sheet_titles = " ".join(x["title"] for x in tabs if x["sheet"] == t["sheet"])
                f = ("gas" if re.search(r"\bgas\b", sheet_titles, re.I) else
                     "electricity" if re.search(r"electric", sheet_titles, re.I) else None)
                allc = next((h for h in t["headers"] if _norm(h).startswith("all dwelling")), None)
                y = (years or [max(t["rows"], key=str)])[0]
                if f and allc and f not in got and isinstance(t["rows"].get(str(y), {}).get(allc), (int, float)):
                    got[f] = (t["rows"][str(y)][allc], t["sheet"], y)
            if len(got) == 2:
                g, e = got["gas"], got["electricity"]
                place = "Scotland" if re.search(r"scotland", label, re.I) else "England and Wales"
                gaps.append((place, label, g, e))
        gaps.sort(key=lambda x: x[0] != "England and Wales")
        if gaps:
            lead.insert(0, (f"{gaps[0][2][2]} SAMPLE SIZES (electricity minus gas): " + "; ".join(
                f"{pl.upper()} ({lb}): electricity {e[0]:,.0f} dwellings ({e[1]}) vs gas {g[0]:,.0f} ({g[1]}) = {e[0] - g[0]:+,.0f} dwellings"
                for pl, lb, g, e in gaps) + ". These are different matched/filtered samples, so the gap is NOT a count of homes without gas",
                gaps[0][1]))
    if nf and not re.search(r"\bmean\b|median|how many|compare", q, re.I):
        return nf
    return nf + hyp + lead + out
