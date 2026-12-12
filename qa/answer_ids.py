"""Answer a list of Test questions with the full pipeline into a separate JSONL file (does not touch test_preds.jsonl).
usage: python qa/answer_ids.py IDS.txt|IDS.json OUT.jsonl     (resumable: IDs already in OUT are skipped)"""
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

src = Path(sys.argv[1]).read_text(encoding="utf-8")
ids = json.loads(src) if src.lstrip().startswith("[") else [l.strip() for l in src.splitlines() if l.strip()]
out = Path(sys.argv[2])
test = pd.read_csv(ROOT / "Test.csv", keep_default_na=False).set_index("ID")
manifest = pd.read_csv(ROOT / "SourceManifest.csv", keep_default_na=False).set_index("Source_ID").to_dict("index")
done = set()
if out.exists():
    done = {json.loads(l)["ID"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip()}
todo = [i for i in ids if i not in done]
print(f"{len(todo)} to answer ({len(done)} already done)", flush=True)
for n, qid in enumerate(todo, 1):
    r = test.loc[qid]
    t = time.time()
    try:
        rec = {"ID": qid, **planner.answer(r.Question, r.Context, json.loads(r.Source_IDs), manifest)}
    except Exception as e:
        print(f"[{n}/{len(todo)}] {qid} FAILED {type(e).__name__}: {e}", flush=True)
        continue
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tr = rec.get("trace", {}) if isinstance(rec.get("trace"), dict) else {}
    print(f"[{n}/{len(todo)}] {qid[:8]} {time.time() - t:.0f}s {tr.get('auto_domain', rec.get('route'))} calls={rec.get('calls')} "
          f":: {rec['answer'][:150]}", flush=True)
print("DONE", flush=True)
