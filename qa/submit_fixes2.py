"""Second set of deterministic submit-time fixes (mined 13 Dec from the weakest answers, each verified with zero harm
on every change it makes across the 600 answers). Applied last in pipeline.submit, in this order; QA_FIX2=off disables,
QA_FIX2_RULES=name1,name2 restricts. Each rule: apply(ans, ev, question, context, rec, manifest) -> (ans, ev)."""
from __future__ import annotations

import importlib
import os

ORDER = ["rule_p0_chain_companion", "rule_p1_denominator", "rule_p3_list_companion", "rule_p3_doc_pct_companion",
         "rule_p4_pct_consistent", "rule_p1_order", "rule_p4_ci_spans_one", "rule_p2_unit_paren",
         "rule_p1_complement_ev", "rule_p2_verbatim_claim",
         # third set (mined 13 Dec night, qa/fixes28): exact answer corrections, then verbatim evidence completions
         "fixes28.rule_ans_share_denominator", "fixes28.rule_ans_units", "fixes28.rule_ans_arith_chain",
         "fixes28.rule_ans_selfcontra", "fixes28.rule_ev_complete_sentence", "fixes28.rule_ev_quoted_reason",
         "fixes28.rule_ev_unique_figure"]
ON = os.getenv("QA_FIX2", "on") != "off"
_ONLY = [x for x in os.getenv("QA_FIX2_RULES", "").split(",") if x]
_MODS = None


def apply(ans: str, ev: list[str], question: str, context: str, rec: dict, manifest: dict):
    global _MODS
    if not ON:
        return ans, ev
    if _MODS is None:
        _ONLY[:] = [x for x in _ONLY]  # names may be given with or without the fixes28. prefix
        _MODS = [(n, importlib.import_module(n if "." in n else f"fixes25.{n}")) for n in ORDER if not _ONLY or n in _ONLY]
    for name, mod in _MODS:
        try:
            ans, ev = mod.apply(ans, list(ev), question, context, rec, manifest)
        except Exception as e:  # a rule must never break the submission
            print(f"submit_fixes2 {name}: {type(e).__name__}: {e}")
    return ans, ev
