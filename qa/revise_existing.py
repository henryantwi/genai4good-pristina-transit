"""Apply planner.revise to answers already in outputs/test_preds.jsonl (data route only), in place.

Runs when outputs/revise_todo.json exists (a JSON list of IDs); called from `pipeline.py test` after answering.
Resumable: revised IDs are logged in outputs/revise_done.jsonl. The original file is kept as
outputs/test_preds_before_revise.jsonl. Each revised answer costs one extra model call (calls + 1 <= 15).
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
sys.path.insert(0, str(ROOT / "qa"))


def _list(tr, key):
    v = tr.get(key)
    if isinstance(v, list):
        return v
    try:
        return json.loads(v or "[]")
    except (TypeError, json.JSONDecodeError):
        return []


def main():
    todo_path = OUT / "revise_todo.json"
    if not todo_path.exists():
        return
    import pandas as pd
    import planner
    from pipeline import post_answer
    preds_path = OUT / "test_preds.jsonl"
    backup = OUT / "test_preds_before_revise.jsonl"
    if not backup.exists():
        backup.write_bytes(preds_path.read_bytes())
    done_path = OUT / "revise_done.jsonl"
    done = {}
    if done_path.exists():
        for l in done_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                done[r["ID"]] = r
    test = pd.read_csv(ROOT / "Test.csv", keep_default_na=False).set_index("ID")
    base = {json.loads(l)["ID"]: json.loads(l) for l in backup.read_text(encoding="utf-8").splitlines() if l.strip()}
    ids = [i for i in json.loads(todo_path.read_text()) if i in base and i not in done]
    print(f"revise: {len(ids)} to do, {len(done)} done", flush=True)
    for n, qid in enumerate(ids, 1):
        p = base[qid]
        tr = p.get("trace") or {}
        if p.get("route") != "data" or "facts" not in tr or p.get("calls", 0) >= 15:
            rec = {"ID": qid, "answer": p["answer"], "how": "skip", "gen": 0}
        else:
            q = test.loc[qid]
            facts = [{"text": str(t)} for t in _list(tr, "facts")]
            results = [{"text": str(t)} for t in _list(tr, "results")]
            notes = [str(x) for x in _list(tr, "notes")] + [str(x) for x in _list(tr, "doc_quotes")]
            t = time.time()
            try:
                new, g, how = planner.revise(q.Question, q.Context, facts, results, notes, [], {}, p["answer"])
            except Exception as e:  # keep the old answer
                new, g, how = p["answer"], 0, f"revise error: {type(e).__name__}: {e}"
            if new != p["answer"]:
                try:
                    new, _ = post_answer(new, q.Question, [{"text": f["text"], "sid": "", "loc": ""} for f in facts + results], [], {})
                except Exception as e:
                    how += f" (post_answer error: {e})"
            rec = {"ID": qid, "answer": new, "how": how, "gen": g}
            print(f"[revise {n}/{len(ids)}] {qid[:8]} {how} {time.time() - t:.0f}s", flush=True)
        with done_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        done[qid] = rec
    # rewrite test_preds.jsonl from the backup plus revisions
    lines = []
    for qid, p in base.items():
        r = done.get(qid)
        if r and r["how"] != "skip" and not r["how"].startswith("revise error"):
            p = dict(p, answer=r["answer"], calls=p.get("calls", 0) + 1, gen_tokens=p.get("gen_tokens", 0) + r["gen"],
                     trace=dict(p.get("trace") or {}, revise=r["how"]))
        lines.append(json.dumps(p, ensure_ascii=False))
    preds_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    applied = sum(1 for r in done.values() if r["how"] == "revise: applied")
    print(f"revise: finished, {applied} answers changed of {len(done)}", flush=True)


if __name__ == "__main__":
    main()
