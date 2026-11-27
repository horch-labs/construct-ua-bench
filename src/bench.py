import json
from pathlib import Path

from rich import print 

from .doc import doc_to_images, is_supported
from .eval import evaluate
from .llm import call_llm
from .normalize import load_schema, normalize
from .prompts import BASE_TEMPLATE

_data_path = './docs/examples'


def _ordered_documents(contract_dir: Path, data: dict) -> list:
    """Supported document files, in the order they appear in contract.json."""
    docs_dir = contract_dir / "documents"
    if not docs_dir.is_dir():
        return []
    files = [f for f in docs_dir.iterdir() if f.is_file() and is_supported(f)]
    order = {}
    for i, d in enumerate(data.get("documents", [])):
        order.setdefault(Path(d.get("title", "")).stem, i)
    return sorted(files, key=lambda f: (order.get(f.stem, len(order)), f.name))


def iter_contracts(data_path=_data_path, dpi: int = 150):
    """Yield one sample per contract folder in data_path.

    Each sample: {"contract_id", "gold" (normalized API data), "documents": [{"name", "images"}]}
    where images are PNG bytes, one per page.
    """
    for contract_dir in sorted(Path(data_path).iterdir()):
        contract_file = contract_dir / "contract.json"
        if not contract_file.is_file():
            continue
        data = json.loads(contract_file.read_text(encoding="utf-8"))["data"]
        documents = []
        for f in _ordered_documents(contract_dir, data):
            try:
                documents.append({"name": f.name, "images": doc_to_images(f, dpi=dpi)})
            except Exception as e:
                print(f"[{contract_dir.name}] skip {f.name}: {e}")
        yield {"contract_id": contract_dir.name, "gold": data, "documents": documents}


def build_prompt(schema: dict) -> str:
    return BASE_TEMPLATE.replace("{{JSON_SCHEMA}}", json.dumps(schema, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    import sys
    import time

    from dotenv import load_dotenv

    load_dotenv()

    model = sys.argv[1] if len(sys.argv) > 1 else "gpt-6-luna"
    prompt = build_prompt(load_schema())

    totals = {"contracts": 0, "failed": 0, "pages": 0, "tp": 0, "wrong": 0, "fn": 0, "fp": 0,
              "prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0, "cost_known": True}
    per_contract = []  # (precision, recall, f1) of each evaluated contract, for macro averages
    started = time.time()

    for sample in iter_contracts():
        # TODO for debugging keep this contract 
        if sample['contract_id'] == 'UA-2026-11-25-019445-a-a1':
            images = [img for d in sample["documents"] for img in d["images"]]
            print(f"{sample['contract_id']}: {len(images)} pages -> {model}")
            totals["contracts"] += 1
            totals["pages"] += len(images)
            try:
                pred, usage = call_llm(prompt, images, model, reasoning_effort=None)
            except Exception as e:
                print(f"  extraction failed: {e}")
                totals["failed"] += 1
                continue
            totals["prompt_tokens"] += usage["prompt_tokens"]
            totals["completion_tokens"] += usage["completion_tokens"]
            if usage["cost"] is None:
                totals["cost_known"] = False
            else:
                totals["cost"] += usage["cost"]

            result = evaluate(normalize(sample["gold"]), normalize(pred))
            for k in ("tp", "wrong", "fn", "fp"):
                totals[k] += result[k]
            per_contract.append((result["precision"], result["recall"], result["f1"]))
            print(f"  P={result['precision']:.3f} R={result['recall']:.3f} F1={result['f1']:.3f} "
                  f"(tp={result['tp']} wrong={result['wrong']} fn={result['fn']} fp={result['fp']}) "
                  f"tokens={usage['total_tokens']}")
            for f in result["fields"]:
                if f["status"] != "tp":
                    print(f"    {f['status']} {f['field']}: gold={f['gold']!r} pred={f['pred']!r}")

    # micro-averaged over all fields of all contracts
    tp, wrong, fn, fp = (totals[k] for k in ("tp", "wrong", "fn", "fp"))
    precision = tp / (tp + wrong + fp) if tp + wrong + fp else 0.0
    recall = tp / (tp + wrong + fn) if tp + wrong + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    # macro: mean of per-contract scores (failed contracts are not included)
    n = len(per_contract)
    macro_p, macro_r, macro_f1 = (sum(s[i] for s in per_contract) / n if n else 0.0 for i in range(3))

    cost = f"${totals['cost']:.4f}" + ("" if totals["cost_known"] else " (some calls without known price)")

    print("\n===== summary =====")
    print(f"model:     {model}")
    print(f"contracts: {totals['contracts']} ({totals['failed']} failed), pages: {totals['pages']}")
    print(f"fields:    tp={tp} wrong={wrong} fn={fn} fp={fp}")
    print(f"micro:     P={precision:.3f} R={recall:.3f} F1={f1:.3f}")
    print(f"macro:     P={macro_p:.3f} R={macro_r:.3f} F1={macro_f1:.3f} (mean over {n} contracts)")
    print(f"tokens:    prompt={totals['prompt_tokens']} completion={totals['completion_tokens']} "
          f"total={totals['prompt_tokens'] + totals['completion_tokens']}")
    print(f"cost:      {cost}")
    print(f"time:      {time.time() - started:.1f}s")
