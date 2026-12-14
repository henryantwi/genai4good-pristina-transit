"""P4 rule: a 'Yes' that an adjusted ratio still clearly/significantly shows lower/higher odds or risk, while the
answer's own adjusted 95% interval spans 1.

Trigger: the question asks whether a ratio estimate (odds / risk / hazard) still clearly or significantly shows a
difference after adjustment; the answer opens with 'Yes'; and an estimate the answer itself labels adjusted carries an
interval (lo, hi) with lo < 1 < hi. Then the lead is flipped to 'No' by negating the answer's own verb ('clearly shows'
-> 'does not clearly show'), and a concession sentence 'Although <interval reason>, <yes-claim>.' keeps only its
reason. Every figure stays the answer's own.
"""
import re

Q_TRIG = re.compile(r"\b(?:odds|risk|hazard|ratio)\b", re.I)
Q_CLEAR = re.compile(r"\b(?:clearly|significant(?:ly)?|still)\b", re.I)
Q_ADJ = re.compile(r"\badjust", re.I)
CI = re.compile(r"(\d+(?:\.\d+)?)\s*\(\s*(?:95\s*%\s*CI\s*[:,]?\s*)?(\d+(?:\.\d+)?)\s*(?:,|–|—|-|to)\s*(\d+(?:\.\d+)?)\s*\)")
VERB = re.compile(r"\b((?:clearly|still|significantly)\s+)?(shows|indicates|demonstrates|has|remains|show|indicate|have|remain)\b")
NEG = {"shows": ("does not ", "show"), "indicates": ("does not ", "indicate"), "demonstrates": ("does not ", "demonstrate"),
       "has": ("does not ", "have"), "remains": ("does not ", "remain"),
       "show": ("do not ", "show"), "indicate": ("do not ", "indicate"), "have": ("do not ", "have"), "remain": ("do not ", "remain")}
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def _adjusted_spans_one(ans):
    for m in CI.finditer(ans):
        before = ans[max(0, m.start() - 60):m.start()].lower()
        if "adjusted" not in before or re.search(r"\b(?:crude|unadjusted)\b[^.;]*$", before):
            continue
        lo, hi = float(m.group(2)), float(m.group(3))
        if lo < 1.0 < hi:
            return True
    return False


def apply(ans, ev, question, context, rec, manifest):
    q = question or ""
    if not ans or not (Q_TRIG.search(q) and Q_CLEAR.search(q) and Q_ADJ.search(q)):
        return ans, ev
    m0 = re.match(r"\s*Yes\b\s*[,.:;]?\s*", ans)
    if not m0 or not _adjusted_spans_one(ans):
        return ans, ev
    sents = SENT.split(ans[m0.end():].strip())
    first = sents[0]
    v = VERB.search(first)
    if not v:
        return ans, ev
    aux, base = NEG[v.group(2)]
    first = first[:v.start()] + aux + (v.group(1) or "") + base + first[v.end():]
    sents[0] = "No, " + first[0].lower() + first[1:] if not re.match(r"[A-Z]{2}|[A-Z][a-z]*[A-Z]", first) else "No, " + first
    for i in range(1, len(sents)):
        c = re.match(r"(?:Although|Though|While|Even though)\s+([^,]+(?:,[^,]+)*?),\s+(?:it|this|the \w+)\s+(?:still\s+)?remains\b[^.]*\.$", sents[i])
        if c and re.search(r"\b(?:includes?|spans?|crosses?|contains?)\s+1(?:\.0+)?\b|not\s+(?:statistically\s+)?significant", c.group(1)):
            r = c.group(1).strip()
            sents[i] = r[0].upper() + r[1:] + "."
    return " ".join(sents), ev
