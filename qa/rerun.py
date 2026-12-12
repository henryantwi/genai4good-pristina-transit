"""Re-answer a list of Test questions (in the given order) into outputs/test_preds.jsonl, replacing their old answers.
usage: python qa/rerun.py IDS.json      (resumable: IDs already re-answered in this run are skipped)
The old answers are kept in outputs/test_preds_before_rerun.jsonl."""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "qa"))
os.environ.setdefault("QA_MODE", "plan")
os.environ.setdefault("QA_THINK_PLAN", "off")
import pandas as pd  # noqa: E402

import planner  # noqa: E402

ids = json.load(open(sys.argv[1]))
preds_path = ROOT / "outputs" / "test_preds.jsonl"
done_path = ROOT / "outputs" / "rerun_done.jsonl"
backup = ROOT / "outputs" / "test_preds_before_rerun.jsonl"
if not backup.exists():
    backup.write_bytes(preds_path.read_bytes())
test = pd.read_csv(ROOT / "Test.csv", keep_default_na=False).set_index("ID")
manifest = pd.read_csv(ROOT / "SourceManifest.csv", keep_default_na=False).set_index("Source_ID").to_dict("index")
done = set()
if done_path.exists():
    done = {json.loads(l)["ID"] for l in done_path.read_text(encoding="utf-8").splitlines() if l.strip()}
todo = [i for i in ids if i not in done]
print(f"{len(todo)} to answer ({len(done)} already done)", flush=True)
for n, qid in enumerate(todo, 1):
    r = test.loc[qid]
    t = time.time()
    try:
        rec = {"ID": qid, **planner.answer(r.Question, r.Context, json.loads(r.Source_IDs), manifest)}
    except Exception as e:  # keep the old answer for this question
        print(f"[{n}/{len(todo)}] {qid} FAILED {type(e).__name__}: {e}", flush=True)
        continue
    with done_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    # rewrite test_preds.jsonl with this answer replacing the old one
    lines = [l for l in preds_path.read_text(encoding="utf-8").splitlines() if l.strip() and json.loads(l)["ID"] != qid]
    lines.append(json.dumps(rec, ensure_ascii=False))
    tmp = preds_path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, preds_path)
    print(f"[{n}/{len(todo)}] {time.time() - t:.0f}s {rec.get('trace', {}).get('auto_domain', rec.get('route'))} :: {rec['answer'][:110]}", flush=True)
print("RERUN COMPLETE", flush=True)
