"""Print Train predictions next to the reference answers: python qa/compare.py [preds.jsonl]"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
preds_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs" / "train_preds.jsonl"
train = pd.read_csv(ROOT / "Train.csv").set_index("ID")
for line in preds_path.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    p = json.loads(line)
    r = train.loc[p["ID"]]
    print("Q:  ", r.Question[:150])
    print("REF:", r.Answer)
    print("GOT:", p["answer"])
    print("     route", p.get("route"), "| calls", p.get("calls"), "| tokens", p.get("gen_tokens"))
    tr = p.get("trace") or {}
    for k in ("plan_error", "plan1", "error1", "plan2", "error2"):
        if k in tr:
            print(f"     {k}:", json.dumps(tr[k], ensure_ascii=False)[:600])
    for k in ("facts", "results", "notes"):
        for x in tr.get(k) or []:
            print(f"     {k[:-1]}:", str(x)[:300])
    print("     EV:", p["evidence"][:3])
    print()
