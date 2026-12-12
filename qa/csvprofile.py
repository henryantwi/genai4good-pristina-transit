"""Exact profile facts from record-level CSV exports (tree inventories, measurement histories, coverage tables) for
the columns a question names: row counts, blank / zero-or-negative / positive counts, value breakdowns, distinct key
combinations and duplicates, complete coordinate pairs, raw encoding and decimal-comma reading, key overlap between
two files, and whether named areas (boroughs) occur.

Every value is read as text first, so blanks stay blank and '11,00' is never silently turned into 1100."""
import re
import unicodedata
from functools import lru_cache

import pandas as pd

ALIAS = {r"\bdiameters?\b": ["DHP", "RAD_DHP"], r"\bstreet\b|off-street|hors rue|\bH and R\b|\bR and H\b": ["INV_TYPE", "Invent", "RAD_TYPE"],
         r"\bplanting date|date_plantation\b": ["Date_Plantation", "Date_plant"], r"\bspecies\b": ["Essence_latin", "Essence_Latin", "ESSENCE_LATIN"]}


def _fold(s):
    s = re.sub(r"[^\w]+", " ", str(s).replace("�", " "))
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


@lru_cache(maxsize=12)
def meta(path):
    raw = open(path, "rb").read(200000)
    try:
        raw.decode("utf-8")
        enc = "utf-8-sig"
        utf8 = True
    except UnicodeDecodeError:
        enc, utf8 = "cp1252", False
    first = raw.split(b"\n")[0].decode(enc if utf8 else "cp1252", errors="replace")
    sep = ";" if first.count(";") > first.count(",") else ","
    head = [str(h) for h in pd.read_csv(path, sep=sep, encoding=enc, nrows=0, dtype=str).columns]
    return {"enc": enc, "utf8": utf8, "sep": sep, "head": head}


@lru_cache(maxsize=24)
def col(path, name):
    m = meta(path)
    s = pd.read_csv(path, sep=m["sep"], encoding=m["enc"], usecols=[name], dtype=str, keep_default_na=False)[name]
    return s.str.strip()


@lru_cache(maxsize=12)
def nrows(path):
    m = meta(path)
    return len(pd.read_csv(path, sep=m["sep"], encoding=m["enc"], usecols=[0], dtype=str, keep_default_na=False))


def _num(s):
    t = s.str.replace(" ", "", regex=False).str.replace(" ", "", regex=False)
    comma = t.str.contains(r"^-?\d+,\d+$", regex=True)
    t = t.where(~comma, t.str.replace(",", ".", regex=False))
    return pd.to_numeric(t, errors="coerce"), int(comma.sum())


def _named(q, head):
    out = []
    for h in head:
        if len(h) < 2:
            continue
        m = re.search(r"(?<![A-Za-z0-9_])" + re.escape(h.strip()) + r"(?![A-Za-z0-9_])", q, re.I)
        if m:
            out.append((m.start(), h))
    for h in head:  # RAD_DHP answers a question about 'DHP'
        suf = h.strip().split("_")[-1]
        if "_" in h and len(suf) >= 3 and h not in [x for _, x in out]:
            m = re.search(r"(?<![A-Za-z0-9_])" + re.escape(suf) + r"(?![A-Za-z0-9_])", q, re.I)
            if m and not any(x.strip().upper() == suf.upper() for x in head):
                out.append((m.start() + 0.5, h))
    for pat, names in ALIAS.items():
        m = re.search(pat, q, re.I)
        if m:
            for n in names:
                if n in head and n not in [h for _, h in out]:
                    out.append((10 ** 6 + m.start(), n))
    return [h for _, h in sorted(out)]


@lru_cache(maxsize=8)
def _doctext(path):
    try:
        if path.lower().endswith(".pdf"):
            from pypdf import PdfReader
            return " ".join((pg.extract_text() or "") for pg in PdfReader(path).pages)
        if path.lower().endswith((".txt", ".md")):
            return open(path, encoding="utf-8", errors="replace").read()
    except Exception:
        return ""
    return ""


def _meanings(vals, paths):
    """'H pour Hors rue' style definitions of short codes found in the supplied documents."""
    if not vals or any(len(str(v)) > 3 for v in vals):
        return ""
    found = []
    for l, p in paths:
        t = re.sub(r"\s+", " ", _doctext(p))
        for v in vals:
            m = re.search(r"(?<![A-Za-z])" + re.escape(str(v)) + r"\s+(?:pour|=|:|for|means)\s+([^.;:()]{3,40}?)(?=\s{2,}|\s+[A-Z]\s+(?:pour|=)|\s*[A-Z][a-z_]+\s*:|$)", t)
            if m:
                found.append(f"{v} = '{m.group(1).strip()}'")
        if found:
            return f". Documented meanings ({l}): " + "; ".join(found)
    return ""


def is_record_csv(path):
    if not path.lower().endswith(".csv"):
        return False
    try:
        return len(meta(path)["head"]) >= 3
    except Exception:
        return False


def facts(paths, question: str, context: str = ""):
    q = question
    csvs = [(l, p) for l, p in paths if is_record_csv(p)]
    if not csvs:
        return []
    lead, out = [], []
    keyq = re.search(r"distinct|combination|pairs?\b|duplicate|identify one|unique|overcount|key", q, re.I)
    for label, path in csvs:
        m = meta(path)
        head = m["head"]
        named = _named(q, head)
        mention = re.search(re.escape(re.sub(r"\.csv$", "", label)), q, re.I) or (len(csvs) == 1)
        if not named and not mention:
            continue
        n = nrows(path)
        small = n <= 200
        if small and not named:
            continue
        # ---- encoding / decimal comma ---------------------------------------------------------------------------
        if re.search(r"utf-?8|decode|encoding|accents?|11,00|decimal", q, re.I):
            seg = [f"{label}: {'decodes as UTF-8' if m['utf8'] else 'does NOT decode as UTF-8; it reads cleanly as Windows-1252 / Latin-1'}; "
                   f"field separator '{m['sep']}'"]
            for h in named:
                s = col(path, h)
                v, nc = _num(s)
                first = next((x for x in s if x), "")
                if nc:
                    seg.append(f"{h}: {nc:,} values use a DECIMAL COMMA (first value '{first}' = {str(first).replace(',', '.')}, not "
                               f"{first.replace(',', '')})")
            lead.append(("; ".join(seg), label))
        # ---- row count ----------------------------------------------------------------------------------------------
        if re.search(r"how many rows|rows do we|rows (?:are|in)|row count|more rows|number of rows|measurements|tree count|records? in|"
                     r"no \w+ file|file in this package|unavailable", q, re.I) or mention:
            out.append((f"{label}: {n:,} data rows (header excluded); columns: {', '.join(head[:40])}", label))
        # ---- distinct key combinations ------------------------------------------------------------------------------
        keys = [h for h in named if not re.search(r"lat|long|coord|^x$|^y$|dhp|date", h, re.I)]
        if keyq and len(keys) >= 2:
            df = pd.concat([col(path, h) for h in keys], axis=1)
            d = df.drop_duplicates()
            dup = df.duplicated(keep=False)
            lead.insert(0, ((f"YES - ROW COUNT OVERCOUNTS THE KEYS: {n:,} rows but only {len(d):,} distinct {'/'.join(keys)} combinations. "
                             if len(d) < n else f"NO - every row has its own key ({n:,} rows = {len(d):,} combinations). ")
                            + f"{label} KEY CHECK ({' + '.join(keys)}): {n:,} rows; {len(d):,} distinct combinations; rows sharing a "
                            f"combination with another row: {int(dup.sum()):,} ({int(df.duplicated().sum()):,} surplus rows); rows with a blank "
                            f"key part: {int((df == '').any(axis=1).sum()):,} - so the pair "
                            + ("DOES identify one row" if len(d) == n else "does NOT identify one row (row count overcounts the keys)"),
                            label))
        # ---- per-column profile ---------------------------------------------------------------------------------------
        for h in named:
            if keyq and len(keys) >= 2 and h in keys:
                continue
            s = col(path, h)
            blank = int((s == "").sum())
            v, nc = _num(s)
            numeric = v.notna().sum() >= 0.8 * max(1, (s != "").sum()) and not re.search(r"emp_no|_no\b|\bid\b|^no_|code", h, re.I)
            if numeric and re.search(r"blank|missing|zero|negative|positive|at or below|<= ?0|measure|bucket|dead", q, re.I):
                le0 = int((v <= 0).sum())
                lead.insert(0, ((f"NO - not every row has a positive {h}: {le0:,} present values are zero or negative. "
                                 if le0 and re.search(r"positive", q, re.I) else "")
                                + (f"ANSWER: blank {h} = {blank:,} rows; {h} value at or below zero = {le0:,} rows (zero {int((v == 0).sum()):,}, "
                                   f"negative {int((v < 0).sum()):,}); {blank:,} + {le0:,} = {blank + le0:,} rows in the importer's combined bucket. "
                                   if re.search(r"blank", q, re.I) and re.search(r"zero|<= ?0", q, re.I) else "")
                                + (f"SEPARATE COUNTS FOR {h}: BLANK (no value) = {blank:,} rows; AT OR BELOW ZERO (a value is present) = "
                                   f"{le0:,} rows; the two groups do NOT overlap (blank rows have no value, so they are not among the {le0:,}); "
                                   f"together {blank + le0:,} rows. " if re.search(r"blank", q, re.I) and re.search(r"zero|<= ?0", q, re.I) else "")
                                + f"{label} {h}: {n:,} rows; BLANK {blank:,}; present {n - blank:,}, of which zero or negative (<= 0) "
                                f"{le0:,} (zero {int((v == 0).sum()):,}, negative {int((v < 0).sum()):,}) and positive {int((v > 0).sum()):,}"
                                + (f"; unparseable {int(((s != '') & v.isna()).sum()):,}" if ((s != '') & v.isna()).any() else "")
                                + (". Non-blank does not mean positive" if le0 else ""), label))
            elif not numeric and re.search(r"date", h, re.I) and re.search(r"blank|missing|when|use .* as|planting", q, re.I):
                lead.insert(0, (f"{label} {h}: blank in {blank:,} of {n:,} rows; present {n - blank:,}" + (
                    f"; e.g. {next(x for x in s if x)}" if n - blank else ""), label))
            elif not numeric:
                u = s[s != ""].nunique()
                vc = s.replace("", "(blank)").value_counts()
                if u <= 30 and re.search(r"how many|split|breakdown|count|mean|explain|stand for|categor", q, re.I):
                    lead.insert(0, ((f"NO - {h} IS BLANK IN ALL {n:,} ROWS of {label}, so no split can be counted from it (street "
                                     f"addresses do not supply the code). " if u == 0 else "")
                                    + f"{label} {h} VALUE COUNTS (total {n:,} rows): " + "; ".join(f"code {k} in {c:,} rows" for k, c in vc.items())
                                    + _meanings([k for k in vc.index if k != "(blank)"], paths), label))
                elif re.search(r"distinct|labels?|species", q, re.I):
                    quoted = [x for x in re.findall(r"\b([A-Z][A-Z ]{5,}[A-Z])\b", q) if x in set(s)]
                    lead.insert(0, (f"{label} {h}: {u:,} distinct non-blank labels" + (f" (blank in {blank:,} rows)" if blank else "")
                                    + "; most common: " + "; ".join(f"{k} {c:,}" for k, c in vc.head(6).items())
                                    + "".join(f"; '{x}' occurs in {int((s == x).sum()):,} rows (a placeholder, not a species)" for x in quoted),
                                    label))
        # ---- coordinate pairs ------------------------------------------------------------------------------------------
        if re.search(r"coordinates?|\blat(?:itude)?\b|\blong(?:itude)?\b|\bmap|coord|nearest|projected", q, re.I):
            pairs = []
            for a, b in (("Latitude", "Longitude"), ("Coord_X", "Coord_Y"), ("Coord X", "Coord Y"), ("X", "Y"), ("Longitude", "Latitude")):
                if a in head and b in head and (a, b) not in pairs and (b, a) not in pairs:
                    pairs.append((a, b))
            if pairs:
                seg = []
                for a, b in pairs:
                    sa, sb = col(path, a), col(path, b)
                    seg.append(f"{a}/{b}: {int(((sa != '') & (sb != '')).sum()):,} complete pairs, {int(((sa == '') & (sb == '')).sum()):,} "
                               f"both blank")
                full = [int(((col(path, a) != '') & (col(path, b) != '')).sum()) for a, b in pairs]
                lead.insert(0, ((f"NO USABLE COORDINATES: {label} has {', '.join(a + '/' + b for a, b in pairs)} columns but ALL {n:,} rows are "
                                 f"blank (0 complete pairs), so nothing can be located or mapped from this file. " if not any(full) else "")
                                + ("ANSWER: " + "; ".join(f"{a}/{b} = {k:,} complete pairs" + (" (ALL BLANK - that is why a map using them is empty)" if not k else "")
                                                          for (a, b), k in zip(pairs, full)) + ". " if any(full) and not all(full) else "")
                                + f"{label} COORDINATES ({n:,} rows): " + "; ".join(seg), label))

    # ---- key overlap between two record files --------------------------------------------------------------------------
    if len(csvs) >= 2 and re.search(r"join|identifier pairs|subtract|removed|history", q, re.I):
        big = [(l, p) for l, p in csvs if nrows(p) > 200]
        if len(big) >= 2:
            (la, pa), (lb, pb) = big[0], big[1]
            ha, hb = meta(pa)["head"], meta(pb)["head"]
            pa_keys = [h for h in ha if re.search(r"type$|emp_no$", h, re.I)]
            pb_keys = [h for h in hb if re.search(r"type$|emp_no$", h, re.I)]
            if len(pa_keys) == 2 and len(pb_keys) == 2:
                A = pd.concat([col(pa, h) for h in pa_keys], axis=1).drop_duplicates()
                Bk = pd.concat([col(pb, h) for h in pb_keys], axis=1).drop_duplicates()
                A.columns = Bk.columns = ["t", "e"]
                Bk["e"] = Bk["e"].str.lstrip("0")
                A["e"] = A["e"].str.lstrip("0")
                both = A.merge(Bk, on=["t", "e"])
                lead.insert(0, ((f"JOIN ON THE INVENTORY KEY {'+'.join(pa_keys)} ({la}) = {'+'.join(pb_keys)} ({lb}), not on a species name "
                                 f"({len(both):,} key pairs occur in both files). " if re.search(r"join|which fields", q, re.I) else "")
                                + f"KEY OVERLAP {la} ({'+'.join(pa_keys)}) vs {lb} ({'+'.join(pb_keys)}): {la} has {nrows(pa):,} rows and "
                                f"{len(A):,} distinct pairs; {lb} has {nrows(pb):,} rows and {len(Bk):,} distinct pairs; pairs in both: {len(both):,}; "
                                f"only in {la}: {len(A) - len(both):,}; only in {lb}: {len(Bk) - len(both):,}. Subtracting row or pair counts "
                                "is not a count of removed trees (history rows are repeated measurements; files differ in coverage)", la))
                sp = [h for h in ha + hb if re.search(r"essence_latin", h, re.I)]
                if sp and re.search(r"latin|species", q, re.I):
                    lp = next(p for l, p in big if sp[0] in meta(p)["head"])
                    s = col(lp, sp[0])
                    out.insert(0, (f"{sp[0]} has only {s.nunique():,} distinct values over {len(s):,} rows: a species name is shared by "
                                   f"many trees and cannot identify one tree", la))

    # ---- named areas (boroughs) in a coverage table and in the records ------------------------------------------------------
    small = [(l, p) for l, p in csvs if nrows(p) <= 200]
    bigs = [(l, p) for l, p in csvs if nrows(p) > 200]
    for sl, sp in small:
        h = meta(sp)["head"]
        namec = next((c for c in h if re.search(r"arrond|borough|district|name|nom", c, re.I) and not c.lower().startswith("unnamed")), None)
        codec = next((c for c in h if re.search(r"num|code|^no", c, re.I)), None)
        if not namec:
            continue
        names = col(sp, namec)
        hits = [i for i, v in enumerate(names) if v and re.search(r"\b" + re.escape(_fold(v)) + r"\b", _fold(q))]
        for i in hits[:3]:
            row = {c: col(sp, c).iloc[i] for c in h}
            txt = f"{sl} row for {names.iloc[i]}: " + "; ".join(f"{c.strip()} = {v}" for c, v in row.items())
            code = row.get(codec, "").strip() if codec else ""
            for bl, bp in bigs:
                bh = meta(bp)["head"]
                cc = next((c for c in bh if c.upper() in ("ARROND", "ARROND_NO", "NO_ARROND")), None)
                nc = next((c for c in bh if re.search(r"arrond_nom|nom_arrond", c, re.I)), None)
                if cc and code:
                    k = int((col(bp, cc) == code).sum())
                    txt += f". {bl}: {k:,} rows with {cc} = {code}"
                    if k and re.search(r"no .* file|unavailable|not (?:in|included)|missing", q, re.I):
                        txt = (f"THE PACKAGE DOES CONTAIN {names.iloc[i]} RECORDS: {bl} has {k:,} rows with {cc} = {code}; the coverage "
                               f"row describes the unified file, it does not mean no file was supplied. " + txt)
                if nc:
                    k2 = int((col(bp, nc).map(_fold) == _fold(names.iloc[i])).sum())
                    txt += f"; {k2:,} rows with {nc} = '{names.iloc[i]}'"
            for dl, dp in paths:
                dt = _fold(_doctext(dp))
                mm = re.search(re.escape(_fold(names.iloc[i])) + r" (\d{1,3})\b", dt) if dt else None
                if mm:
                    txt += f". {dl} lists '{names.iloc[i]}' with number {mm.group(1)}" + (
                        f" ({'SAME as' if mm.group(1) == code else 'DIFFERENT from'} the {sl} number {code})" if code else "")
            lead.insert(0, (txt, sl))
    return lead + out
