import json
from pathlib import Path

from rich import print 

from .doc import doc_to_images
from .constants import BENCH_DIR, DET_SCHEMA_PATH, FULL_SCHEMA_PATH
from .eval import evaluate
from .llm import call_llm
from .normalize import load_schema, normalize
from .prompts import (
    ONE_SHOT_DET_TEMPLATE,
    ONE_SHOT_TEMPLATE
)

_data_path = BENCH_DIR

# LiteLLM provider prefixes we have API keys for in .env (<PROVIDER>_API_KEY)
PROVIDERS = ("openai", "anthropic", "gemini", "deepseek", "groq", "zai", "cohere", "mistral", "openrouter")

# schema variant -> (schema file, prompt template); the schema is both shown to the model
# and used to project gold and pred before evaluation, so only its fields are scored
SCHEMAS = {
    "full": (FULL_SCHEMA_PATH, ONE_SHOT_TEMPLATE),
    "det": (DET_SCHEMA_PATH, ONE_SHOT_DET_TEMPLATE),
}


def _ordered_documents(contract_dir: Path, data: dict) -> list:
    """Document files, in the order they appear in contract.json (by name otherwise)."""
    docs_dir = contract_dir / "documents"
    if not docs_dir.is_dir():
        return []
    files = [f for f in docs_dir.iterdir() if f.is_file()]
    order = {}
    for i, d in enumerate(data.get("documents", [])):
        order.setdefault(Path(d.get("title", "")).stem, i)
    return sorted(files, key=lambda f: (order.get(f.stem, len(order)), f.name))


def iter_contracts(data_path=_data_path, contract_ids=None):
    """Yield one sample per contract folder in data_path (only `contract_ids`, if given).

    Each sample: {"contract_id", "gold" (normalized API data), "documents": [{"name", "images"}]}
    where images are PNG bytes, one per page.
    """
    for contract_dir in sorted(Path(data_path).iterdir()):
        contract_file = contract_dir / "contract.json"
        if not contract_file.is_file() or (contract_ids and contract_dir.name not in contract_ids):
            continue
        data = json.loads(contract_file.read_text(encoding="utf-8"))["data"]
        documents = []
        for f in _ordered_documents(contract_dir, data):
            try:
                images = doc_to_images(f)
            except Exception as e:
                print(f"[{contract_dir.name}] skip {f.name}: {e}")
                continue
            if images:  # signatures yield no pages
                documents.append({"name": f.name, "images": images})
        yield {"contract_id": contract_dir.name, "gold": data, "documents": documents}


def build_prompt(schema: dict, template: str = ONE_SHOT_TEMPLATE) -> str:
    return template.replace("{{JSON_SCHEMA}}", json.dumps(schema, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    import argparse
    import time

    from dotenv import load_dotenv

    load_dotenv()

    parser = argparse.ArgumentParser(description="Run the extraction benchmark on the contracts in ./bench.")
    parser.add_argument("model", nargs="?", default="gpt-6-luna",
                        help="model name as the provider calls it (default: %(default)s); "
                             "for openrouter include the vendor, e.g. qwen/qwen2.5-vl-72b-instruct")
    parser.add_argument("--provider", default="openai", choices=PROVIDERS,
                        help="LiteLLM provider; its API key is read from .env (default: %(default)s)")
    parser.add_argument("--contract", action="append", dest="contracts", metavar="ID",
                        help="only run this contract id (repeatable); default: all contracts")
    parser.add_argument("--schema", default="full", choices=SCHEMAS,
                        help="schema (and matching prompt) to extract and evaluate with (default: %(default)s)")
    args = parser.parse_args()

    missing = [c for c in args.contracts or [] if not (_data_path / c / "contract.json").is_file()]
    if missing:
        raise SystemExit(f"unknown contract id(s) in {_data_path}: {', '.join(missing)}")

    model = f"{args.provider}/{args.model}"  # LiteLLM routes by "<provider>/<model>"
    schema_path, template = SCHEMAS[args.schema]
    schema = load_schema(schema_path)
    prompt = build_prompt(schema, template)

    totals = {"contracts": 0, "failed": 0, "pages": 0, "tp": 0, "wrong": 0, "fn": 0, "fp": 0,
              "prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0, "cost_known": True}
    per_contract = []  # (precision, recall, f1) of each evaluated contract, for macro averages
    started = time.time()

    for sample in iter_contracts(contract_ids=set(args.contracts or [])):
        images = [img for d in sample["documents"] for img in d["images"]]
        print(f"{sample['contract_id']}: {len(images)} pages -> {model}")
        totals["contracts"] += 1
        totals["pages"] += len(images)
        try:
            pred, usage = call_llm(
                prompt, 
                images, 
                model, 
                reasoning_effort='medium', # setting reasoning mode as `medium` is probably the most fair and cost effective option
                drop_params=True # TODO drops parameters that are not supported for the provided provider and warns about it, e.g. command-a-plus-05-2026 from 
                                 # cohere does not support reasoning_effort => drops and warns about it  
            )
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

        result = evaluate(normalize(sample["gold"], schema), normalize(pred, schema))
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
    print(f"schema:    {args.schema} ({schema_path.name})")
    print(f"contracts: {totals['contracts']} ({totals['failed']} failed), pages: {totals['pages']}")
    print(f"fields:    tp={tp} wrong={wrong} fn={fn} fp={fp}")
    print(f"micro:     P={precision:.3f} R={recall:.3f} F1={f1:.3f}")
    print(f"macro:     P={macro_p:.3f} R={macro_r:.3f} F1={macro_f1:.3f} (mean over {n} contracts)")
    print(f"tokens:    prompt={totals['prompt_tokens']} completion={totals['completion_tokens']} "
        f"total={totals['prompt_tokens'] + totals['completion_tokens']}")
    print(f"cost:      {cost}")
    print(f"time:      {time.time() - started:.1f}s")
