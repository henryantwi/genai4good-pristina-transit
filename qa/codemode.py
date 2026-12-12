"""Code mode: the model answers by writing Python that runs in the Pydantic Monty sandbox.

The model gets one tool, run_python(code). The code runs in a Monty session
(variables persist between calls) and can only reach the data through the
host functions in tools.py. When it is done, the model replies with JSON:
{"answer": "...", "evidence": [{"source_id", "locator", "claim"}]}.

Budget per question (challenge limit: 15 model calls, 12,000 generated tokens):
at most MAX_CALLS + 1 calls and about 11,800 generated tokens.
"""
from __future__ import annotations

import json
import os
import re

from pydantic_monty import Monty

from pipeline import MODEL, NUM_CTX, SEED, api, retrieve, table_views
from readers import chunks_for
from tools import TOOL_DOC, Tools

MAX_CALLS = 10            # exploration calls; +1 final review call (limit is 15)
LOOP_TOKENS = 8000        # generated tokens for exploration; the review gets the rest of 12,000
REVIEW_TOKENS = 3500
OUTPUT_CHARS = 3000
EXCERPT_CHARS = 6000
VIEW_CHARS = 3500
THINK = os.getenv("QA_THINK", "final")   # off | final | all  (qwen thinking mode)
PLAN_ONLY = re.compile(r"\b(I will|I'll|let me|I need to|we need to|I would need|next step)\b", re.I)

REVIEW_SYSTEM = """You write the final answer for a city-planning question from an analyst's code outputs.
Rules:
- Use ONLY values printed in the code outputs or shown in the excerpts. Copy numbers exactly; never recompute in your head.
- Answer every part of the question in 1-4 plain sentences, with units and the rounding the question asks for.
- If a value is a code such as [z], [x], [c] or is missing, it is not zero: say what it means and that the claim is not supported.
- If the outputs do not contain what is needed, say what the data shows and what cannot be determined.
- Evidence: cite the source ids, and precise locators (sheet + cell, line, page, feature reference) that the outputs came from.
Reply with JSON only: {"answer": "...", "evidence": [{"source_id": "SRC_...", "locator": "...", "claim": "..."}]}"""

SYSTEM = f"""You answer questions for city planners from the question's source files.
Work like an analyst: inspect the data with the run_python tool, compute exact results in code, then answer.

{TOOL_DOC}

Files can NOT be opened with open(); read data ONLY through the functions above, using the SRC_... ids.

Examples:
  r = query_rows("SRC_ab12", [["reference", "==", "TPO453"]], columns=["reference", "made_date", "confirmed_date"])
  print(r)
  row = r["rows"][0]; print(days_between(row["made_date"], row["confirmed_date"]))

  rows = read_sheet("SRC_cd34", "Tulokset", 1, 12)
  for row in rows: print(row["row"], row["cells"].get("A"), row["cells"].get("Z"), row["cells"].get("AA"))

  r = query_rows("SRC_ef56", [["reference", "==", "1912/A1"]], columns=["reference", "_area_m2"])
  print(r["count"], r["rows"][0]["_area_m2"] / 10000)

  print(days_between("2018-04-20", "2018-05-25"))           # 35
  print(pct_change(cell("SRC_cd34", "Tulokset", "Z9"), cell("SRC_cd34", "Tulokset", "AA9")))
  print(share(cell("SRC_cd34", "Tulokset", "AA5"), cell("SRC_cd34", "Tulokset", "AA9")))

Rules:
- Never guess numbers or do arithmetic in your head: read values and compute them in run_python, then print them.
- Start by calling describe() on the files you need. Keep each code snippet short. Variables persist between calls.
- Follow the CONTEXT rules exactly: units, rounding (round only at the end), CRS, which file/sheet to use, date conventions.
- Many questions are traps: codes like [z] or [x] are not zero, a shared address is not proof of the same building,
  modelled or estimated values are not measurements, missing data is not "none". Say so plainly when the data does not support a claim.
- When finished, reply WITHOUT a tool call, with JSON only:
  {{"answer": "1-4 plain English sentences answering every part, with units", "evidence": [{{"source_id": "SRC_...", "locator": "sheet X, cell AA9 / line 120 / page 4 / feature reference=...", "claim": "what it supports"}}]}}"""

RUN_TOOL = {
    "type": "function",
    "function": {
        "name": "run_python",
        "description": "Run Python code in a sandbox that has the data functions. Returns printed output and the value of the last expression.",
        "parameters": {"type": "object", "properties": {"code": {"type": "string", "description": "Python code"}},
                       "required": ["code"]},
    },
}

_POOL = None


def pool():
    global _POOL
    if _POOL is None:
        _POOL = Monty(request_timeout=180)
        _POOL.__enter__()
    return _POOL


def _parse_final(text: str):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
        return data if isinstance(data, dict) and str(data.get("answer", "")).strip() else None
    except json.JSONDecodeError:
        return None


def answer(question: str, context: str, source_ids: list[str], manifest: dict) -> dict:
    tools = Tools(source_ids, manifest)
    files = "\n".join(f"- {f['source_id']}: {f['file']}" for f in tools.list_files())
    excerpts = [c for c in retrieve(question, context, source_ids, manifest) if not c["loc"].endswith("(focused view)")]
    ex_text, used = [], 0
    for c in excerpts:
        line = f"[{c['sid']} | {manifest[c['sid']]['Original_File']}, {c['loc']}] {c['text']}"
        if used + len(line) > EXCERPT_CHARS:
            continue
        ex_text.append(line)
        used += len(line)
    # focused spreadsheet views: row labels + only the columns whose headings match the question
    chunks = []
    for sid in tools.manifest:
        chunks += chunks_for(sid, manifest[sid]["File"])
    views = [f"[{v['sid']} | {manifest[v['sid']]['Original_File']}, {v['loc']}]\n{v['text']}"
             for v in table_views(question, chunks, max_views=2, max_chars=VIEW_CHARS)]
    # describe the most relevant data files up front so the model sees ids, sheets and columns
    data_ext = (".csv", ".xlsx", ".ods", ".geojson", ".gpkg", ".gml")
    order = list(dict.fromkeys([c["sid"] for c in excerpts] + list(tools.manifest)))
    described = []
    for sid in order:
        if manifest[sid]["Original_File"].lower().endswith(data_ext) and len(described) < 3:
            try:
                described.append(f"describe({sid!r})  # {manifest[sid]['Original_File']}\n{tools.describe(sid)[:1800]}")
            except Exception as e:
                described.append(f"describe({sid!r}) failed: {e}")
    brief = (f"QUESTION: {question}\n\nCONTEXT: {context}\n\nFILES:\n{files}\n\n"
             + ("DATA FILE STRUCTURE:\n" + "\n\n".join(described) + "\n\n" if described else "")
             + ("FOCUSED TABLE VIEWS (cell refs with column headings; read exact values with cell()):\n"
                + "\n\n".join(views) + "\n\n" if views else "")
             + "SEARCH EXCERPTS (may be incomplete; verify with code):\n" + "\n".join(ex_text))
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": brief}]
    seen_code = set()
    calls = gen = 0
    final = None
    log = []
    nudged = False
    with pool().checkout(limits={"max_feed_duration_secs": 120, "max_memory": 512_000_000}) as session:
        while calls < MAX_CALLS and gen < LOOP_TOKENS:
            last = calls == MAX_CALLS - 1 or gen > LOOP_TOKENS - 1200
            if last:
                messages.append({"role": "user", "content": "Budget nearly used. Reply now with the final JSON only."})
            r = api("/api/chat", {
                "model": MODEL, "stream": False, "think": THINK == "all", "messages": messages,
                **({} if last else {"tools": [RUN_TOOL]}),
                "options": {"temperature": 0, "seed": SEED, "num_ctx": NUM_CTX, "num_predict": 1200},
            })
            calls += 1
            gen += int(r.get("eval_count", 0))
            msg = r["message"]
            messages.append({k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")})
            tcs = msg.get("tool_calls") or []
            if not tcs:
                final = _parse_final(msg.get("content", ""))
                text = (final or {}).get("answer", "") or msg.get("content", "")
                # a plan ("I will check...") is not an answer: push the model to actually run code
                if not last and not nudged and (not log or (PLAN_ONLY.search(text) and not re.search(r"\d", text))):
                    nudged = True
                    final = None
                    messages.append({"role": "user", "content": "You have not checked the data yet. Do not describe a plan: "
                                     "call run_python now to read the exact values, then answer."})
                    continue
                if final or last:
                    break
                messages.append({"role": "user", "content": "Reply with the final JSON only, in the required format."})
                continue
            for tc in tcs:
                code = (tc.get("function", {}).get("arguments") or {}).get("code", "")
                printed = []
                try:
                    value = session.feed_run(code, external_lookup=tools.functions(),
                                             print_callback=lambda st, t: printed.append(t))
                    out = "".join(printed)
                    if value is not None:
                        out += f"\n=> {value!r}"
                except Exception as e:  # sandbox errors go back to the model so it can fix its code
                    out = "".join(printed) + f"\nERROR {type(e).__name__}: {e}"
                    if "PermissionError" in out or "open(" in code:
                        out += ("\nHINT: files cannot be opened. Use the data functions with a source id, e.g. "
                                "query_rows('SRC_...', [['column', '==', 'value']]) or read_sheet('SRC_...', 'Sheet1').")
                    elif "NameError" in out:
                        out += "\nHINT: only these functions exist: " + ", ".join(tools.functions())
                if code.strip() in seen_code:
                    out += "\nHINT: you already ran this exact code. Change approach or give the final JSON."
                seen_code.add(code.strip())
                out = out.strip() or "(no output; use print())"
                if len(out) > OUTPUT_CHARS:
                    out = out[:OUTPUT_CHARS] + f"\n... [truncated {len(out) - OUTPUT_CHARS} chars; print less]"
                log.append({"code": code, "output": out[:1500]})
                messages.append({"role": "tool", "content": out, "tool_name": "run_python"})

    # final review: a fresh, short prompt with only the question, the draft and what the code printed
    if log and (THINK != "off" or not final):
        work = "\n\n".join(f"CODE:\n{x['code']}\nOUTPUT:\n{x['output']}" for x in log)[-7000:]
        draft = json.dumps(final, ensure_ascii=False) if final else "(none)"
        review = [{"role": "system", "content": REVIEW_SYSTEM},
                  {"role": "user", "content": f"QUESTION: {question}\n\nCONTEXT: {context}\n\nFILES:\n{files}\n\n"
                                              f"CODE AND OUTPUTS:\n{work}\n\nDRAFT ANSWER: {draft}\n\n"
                                              "Check the draft against the outputs, fix it if needed, and reply with the final JSON."}]
        try:
            r = api("/api/chat", {
                "model": MODEL, "stream": False, "think": THINK != "off", "messages": review,
                "options": {"temperature": 0, "seed": SEED, "num_ctx": NUM_CTX,
                            "num_predict": max(800, min(REVIEW_TOKENS, 11800 - gen))},
            })
            calls += 1
            gen += int(r.get("eval_count", 0))
            reviewed = _parse_final(r["message"].get("content", ""))
            if reviewed:
                final = reviewed
        except Exception:
            pass

    if not final:
        text = (messages[-1].get("content") or "").strip() if messages else ""
        final = {"answer": text[:800] or "The supplied sources were not sufficient to determine the answer.",
                 "evidence": []}

    evidence = []
    for e in final.get("evidence") or []:
        if not isinstance(e, dict):
            continue
        sid = str(e.get("source_id", "")).strip()
        if sid not in tools.manifest:
            continue
        loc = re.sub(r"[\r\n|]+", " ", str(e.get("locator", ""))).strip() or "whole file"
        claim = re.sub(r"[\r\n|]+", " ", str(e.get("claim", ""))).strip() or "supports the answer"
        fname = tools.manifest[sid]["Original_File"]
        if fname not in loc:
            loc = f"{fname}, {loc}"
        evidence.append(f"{sid} | {loc} | {claim}")
    if not evidence:  # fall back to what the code actually read, then to the top search excerpt
        for sid, loc in tools.touched[:4]:
            evidence.append(f"{sid} | {tools.manifest[sid]['Original_File']}, {loc} | data used for the answer")
    if not evidence and excerpts:
        c = excerpts[0]
        evidence.append(f"{c['sid']} | {manifest[c['sid']]['Original_File']}, {c['loc']} | most relevant passage")
    ans = re.sub(r"^#+\s*", "", str(final.get("answer", "")).strip(), flags=re.M)
    return {"answer": ans, "evidence": list(dict.fromkeys(evidence))[:6], "calls": calls, "gen_tokens": gen, "log": log}
