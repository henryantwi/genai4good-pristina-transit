"""Data route: a later sentence denies a figure the answer has already given.
"... 225 casualties ... across 208 separate collisions. The dataset does not provide a total count of separate
collisions involved; it only lists 208 unique collision records ..." The denial ("does not provide / contain / give /
report a (total) count|number of <X>") contradicts both the answer's own earlier sentence and the stored facts. When
 * an earlier sentence states a figure N directly before the head noun of <X> ("208 separate collisions"),
 * a stored fact states the same N before the same noun, and
 * the denying sentence carries no figure the rest of the answer lacks,
the denying sentence is removed. Nothing is written.
"""
import re

SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(\[])")
DENY = re.compile(r"\b(?:does|do|did)\s+not\s+(?:provide|contain|give|report|include|state|specify|list)\s+"
                  r"(?:a|an|the|any)?\s*(?:total\s+|exact\s+|overall\s+|separate\s+|specific\s+)?(?:count|number|figure|tally)\s+of\s+"
                  r"((?:[A-Za-z][\w-]*\s+){0,3}?[A-Za-z][\w-]*?s)\b", re.I)
NUM = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
STOP = {"the", "a", "an", "total", "separate", "unique", "distinct", "of", "any"}


def _nums(s):
    return {x.replace(",", "") for x in NUM.findall(s)}


def apply(ans, ev, question, context, rec, manifest):
    if rec.get("route") != "data":
        return ans, ev
    tr = rec.get("trace") or {}
    facts = " ".join(str(x) for x in (tr.get("facts") or []) + (tr.get("results") or []))
    sents = [s for s in SENT_RE.split(ans.strip()) if s.strip()]
    if len(sents) < 2:
        return ans, ev
    for i, s in enumerate(sents):
        if i == 0:
            continue
        m = DENY.search(s)
        if not m:
            continue
        head = m.group(1).split()[-1].lower()
        if head in STOP or len(head) < 4:
            continue
        before = " ".join(sents[:i])
        pat = re.compile(r"(?<![\w.,])(\d[\d,]*)\s+(?:[A-Za-z][\w-]*\s+){0,2}?" + re.escape(head) + r"\b", re.I)
        stated = {x.group(1).replace(",", "") for x in pat.finditer(before)}
        in_facts = {x.group(1).replace(",", "") for x in pat.finditer(facts)}
        if not (stated & in_facts):
            continue
        others = " ".join(x for j, x in enumerate(sents) if j != i)
        if _nums(s) - _nums(others):
            continue
        new = " ".join(x for j, x in enumerate(sents) if j != i)
        return new, ev
    return ans, ev
