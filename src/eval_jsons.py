"""
provide 2 jsons and evaluate them as it is done in ./bench.py 
"""
import sys 
import json 
from pathlib import Path

from .eval import evaluate
from .normalize import normalize

if __name__ == '__main__': 
    pred_path, gold_path = Path(sys.argv[1]), Path(sys.argv[2]) 
    pred, gold = json.load(open(pred_path)), json.load(open(gold_path))

    result = evaluate(normalize(gold['data']), normalize(pred))
    totals = {"tp": 0, "wrong": 0, "fn": 0, "fp": 0}
    for k in ("tp", "wrong", "fn", "fp"):
        totals[k] += result[k]
    print(f"  P={result['precision']:.3f} R={result['recall']:.3f} F1={result['f1']:.3f} "
            f"(tp={result['tp']} wrong={result['wrong']} fn={result['fn']} fp={result['fp']})")
    for f in result["fields"]:
        if f["status"] != "tp":
            print(f"    {f['status']} {f['field']}: gold={f['gold']!r} pred={f['pred']!r}")



