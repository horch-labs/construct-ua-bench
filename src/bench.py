import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import litellm
from rich import print

from .doc import doc_to_images
from .constants import BENCH_DB_PATH, BENCH_DIR, DET_SCHEMA_PATH, FULL_SCHEMA_PATH
from .eval import evaluate
from .llm import call_llm
from .normalize import load_schema, normalize
from .prompts import (
    ONE_SHOT_DET_TEMPLATE,
    ONE_SHOT_TEMPLATE
)

_data_path = BENCH_DIR

# LiteLLM provider prefixes we have API keys for in .env (<PROVIDER>_API_KEY),
# plus self-hosted providers like vllm (routed via LiteLLM's hosted_vllm)
PROVIDERS = ("openai", "anthropic", "gemini", "deepseek", "groq", "zai", "cohere", "mistral", "openrouter", "xai", "vllm")
LITELLM_PROVIDER = {"vllm": "hosted_vllm"}
DEFAULT_VLLM_API_BASE = "http://localhost:8000/v1"


def resolve_llm_target(provider: str, model_name: str, api_base: str | None = None) -> tuple[str, dict]:
    """Map CLI provider/model/api_base to LiteLLM's model string and extra call_llm kwargs."""
    litellm_provider = LITELLM_PROVIDER.get(provider, provider)
    model = f"{litellm_provider}/{model_name}"
    kwargs = {}
    if provider == "vllm":
        api_base = (
            api_base
            or os.getenv("VLLM_API_BASE")
            or os.getenv("HOSTED_VLLM_API_BASE")
            or DEFAULT_VLLM_API_BASE
        )
        api_key = os.getenv("VLLM_API_KEY") or os.getenv("HOSTED_VLLM_API_KEY")
        if api_key:
            kwargs["api_key"] = api_key
    if api_base:
        kwargs["api_base"] = api_base
    return model, kwargs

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


def iter_contracts(data_path=_data_path, contract_ids=None, skip=()):
    """Yield one sample per contract folder in data_path (only `contract_ids`, if given;
    ids in `skip` are left out before their documents are rendered).

    Each sample: {"contract_id", "gold" (normalized API data), "documents": [{"name", "images"}]}
    where images are JPEG bytes, one per page.
    """
    for contract_dir in sorted(Path(data_path).iterdir()):
        contract_file = contract_dir / "contract.json"
        if (not contract_file.is_file() or contract_dir.name in skip
                or (contract_ids and contract_dir.name not in contract_ids)):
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


# ---------- results db ----------
# One row per (provider, model, schema, contract), written right after the contract is processed,
# so an interrupted run loses at most the contract in flight and is resumed by running it again.

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS results (
    provider          TEXT NOT NULL,
    model             TEXT NOT NULL,
    schema            TEXT NOT NULL,   -- full | det
    contract_id       TEXT NOT NULL,
    status            TEXT NOT NULL,   -- success | failed
    error_type        TEXT,            -- exception class name, if failed
    error_message     TEXT,
    prediction        TEXT,            -- JSON returned by the model, as parsed
    reasoning         TEXT,            -- reasoning/thinking trace, if returned by the provider
    pages             INTEGER,
    prompt_tokens     INTEGER,
    completion_tokens INTEGER,
    cost              REAL,            -- USD; NULL if litellm has no price for the model
    finished_at       TEXT NOT NULL,   -- UTC, ISO 8601
    PRIMARY KEY (provider, model, schema, contract_id)
)
"""


def open_db(path=BENCH_DB_PATH) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.execute(_SCHEMA_SQL)
    cols = {r[1] for r in db.execute("PRAGMA table_info(results)")}
    if "reasoning" not in cols:
        db.execute("ALTER TABLE results ADD COLUMN reasoning TEXT")
    return db


def save_result(db, run: dict, contract_id: str, *, status: str, pages: int, prediction=None,
                reasoning: str | None = None, usage=None, error: BaseException | None = None) -> None:
    usage = usage or {}
    db.execute(
        """INSERT OR REPLACE INTO results (
            provider, model, schema, contract_id, status, error_type, error_message,
            prediction, reasoning, pages, prompt_tokens, completion_tokens, cost, finished_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (run["provider"], run["model"], run["schema"], contract_id, status,
         type(error).__name__ if error else None, str(error) if error else None,
         json.dumps(prediction, ensure_ascii=False) if prediction is not None else None,
         reasoning,
         pages, usage.get("prompt_tokens"), usage.get("completion_tokens"), usage.get("cost"),
         datetime.now(timezone.utc).isoformat(timespec="seconds")),
    )
    db.commit()


def done_ids(db, run: dict, retry_failed: bool = False) -> set:
    """Contracts of this run that already have a result (successful only, with retry_failed)."""
    sql = "SELECT contract_id FROM results WHERE provider = ? AND model = ? AND schema = ?"
    if retry_failed:
        sql += " AND status = 'success'"
    return {r[0] for r in db.execute(sql, (run["provider"], run["model"], run["schema"]))}


# ---------- errors ----------

_NO_FUNDS_RE = re.compile(
    r"insufficient[_ ](?:quota|balance|funds|credits?)|credit balance is too low|"
    r"exceeded your current quota|payment required|out of credits",
    re.IGNORECASE,
)


def is_out_of_funds(e: BaseException) -> bool:
    """True if the provider refused the call because the account has no money / quota left.

    Providers report this differently (OpenAI: 429 insufficient_quota, Anthropic: 400
    "credit balance is too low", DeepSeek/OpenRouter: 402), so the status and text are both checked.
    """
    if isinstance(e, (litellm.exceptions.PaymentRequiredError, litellm.exceptions.BudgetExceededError)):
        return True
    if getattr(e, "status_code", None) == 402:
        return True
    return bool(_NO_FUNDS_RE.search(str(e)))


# ---------- summary ----------

def summarize(db, run: dict, schema: dict, data_path=_data_path, contract_ids=None) -> dict:
    """Scores and usage over every stored result of this run (all sessions so far)."""
    rows = db.execute(
        "SELECT * FROM results WHERE provider = ? AND model = ? AND schema = ? ORDER BY contract_id",
        (run["provider"], run["model"], run["schema"]),
    ).fetchall()
    if contract_ids:
        rows = [r for r in rows if r["contract_id"] in contract_ids]

    totals = {"contracts": len(rows), "failed": 0, "pages": 0, "tp": 0, "wrong": 0, "fn": 0, "fp": 0,
              "prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0, "cost_known": True}
    per_contract = []  # (precision, recall, f1) of each evaluated contract, for macro averages
    errors = {}
    for r in rows:
        totals["pages"] += r["pages"] or 0
        # usage counts for failed contracts too (e.g. a reply that was not valid JSON is still billed)
        totals["prompt_tokens"] += r["prompt_tokens"] or 0
        totals["completion_tokens"] += r["completion_tokens"] or 0
        if r["cost"] is not None:
            totals["cost"] += r["cost"]
        elif r["prompt_tokens"]:  # tokens were used but litellm has no price for the model
            totals["cost_known"] = False
        if r["status"] != "success":
            totals["failed"] += 1
            errors[r["error_type"]] = errors.get(r["error_type"], 0) + 1
            continue
        gold_file = Path(data_path) / r["contract_id"] / "contract.json"
        gold = json.loads(gold_file.read_text(encoding="utf-8"))["data"]
        result = evaluate(normalize(gold, schema), normalize(json.loads(r["prediction"]), schema))
        for k in ("tp", "wrong", "fn", "fp"):
            totals[k] += result[k]
        per_contract.append((result["precision"], result["recall"], result["f1"]))

    # micro-averaged over all fields of all contracts
    tp, wrong, fn, fp = (totals[k] for k in ("tp", "wrong", "fn", "fp"))
    totals["precision"] = tp / (tp + wrong + fp) if tp + wrong + fp else 0.0
    totals["recall"] = tp / (tp + wrong + fn) if tp + wrong + fn else 0.0
    p, rc = totals["precision"], totals["recall"]
    totals["f1"] = 2 * p * rc / (p + rc) if p + rc else 0.0
    # macro: mean of per-contract scores (failed contracts are not included)
    n = totals["evaluated"] = len(per_contract)
    totals["macro"] = tuple(sum(s[i] for s in per_contract) / n if n else 0.0 for i in range(3))
    totals["errors"] = errors
    return totals


def print_summary(t: dict, model: str, schema_name: str, schema_path: Path, elapsed: float) -> None:
    cost = f"${t['cost']:.4f}" + ("" if t["cost_known"] else " (some calls without known price)")
    print("\n===== summary =====")
    print(f"model:     {model}")
    print(f"schema:    {schema_name} ({schema_path.name})")
    print(f"contracts: {t['contracts']} ({t['failed']} failed), pages: {t['pages']}")
    for name, count in sorted(t["errors"].items()):
        print(f"  {name}: {count}")
    print(f"fields:    tp={t['tp']} wrong={t['wrong']} fn={t['fn']} fp={t['fp']}")
    print(f"micro:     P={t['precision']:.3f} R={t['recall']:.3f} F1={t['f1']:.3f}")
    mp, mr, mf = t["macro"]
    print(f"macro:     P={mp:.3f} R={mr:.3f} F1={mf:.3f} (mean over {t['evaluated']} contracts)")
    print(f"tokens:    prompt={t['prompt_tokens']} completion={t['completion_tokens']} "
          f"total={t['prompt_tokens'] + t['completion_tokens']}")
    print(f"cost:      {cost}")
    print(f"time:      {elapsed:.1f}s (this session)")


if __name__ == "__main__":
    import argparse
    import time

    from dotenv import load_dotenv

    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Run the extraction benchmark on the contracts in ./bench. Results are stored in SQLite; "
                    "running the same model/provider/schema again continues where it stopped.")
    parser.add_argument("model", nargs="?", default="gpt-6-luna",
                        help="model name as the provider calls it (default: %(default)s); "
                             "for openrouter/vllm include the vendor/served name, e.g. qwen/qwen2.5-vl-72b-instruct")
    parser.add_argument("--provider", default="openai", choices=PROVIDERS,
                        help="LiteLLM provider; its API key is read from .env (default: %(default)s)")
    parser.add_argument("--api-base", default=None, metavar="URL",
                        help="custom OpenAI-compatible API base URL (for --provider vllm, falls back to "
                             f"VLLM_API_BASE, HOSTED_VLLM_API_BASE, or {DEFAULT_VLLM_API_BASE})")
    parser.add_argument("--contract", action="append", dest="contracts", metavar="ID",
                        help="only run this contract id (repeatable); default: all contracts")
    parser.add_argument("--schema", default="full", choices=SCHEMAS,
                        help="schema (and matching prompt) to extract and evaluate with (default: %(default)s)")
    parser.add_argument("--bench", type=Path, default=_data_path,
                        help="directory with contract folders (default: %(default)s)")
    parser.add_argument("--db", type=Path, default=BENCH_DB_PATH,
                        help="SQLite file with the results (default: %(default)s)")
    parser.add_argument("--wait", type=float, default=0.0, metavar="SECONDS",
                        help="minimum pause between the end of one request and the start of the next, "
                             "e.g. for rate-limited free tiers (default: %(default)s)")
    parser.add_argument("--reasoning-effort", default="medium",
                        choices=("none", "minimal", "low", "medium", "high"),
                        help="reasoning effort passed to LiteLLM (default: %(default)s)")
    parser.add_argument("--max-tokens", type=int, default=32768,
                        help="max completion tokens per request (default: %(default)s)")
    parser.add_argument("--retry-failed", action="store_true",
                        help="run again the contracts that failed before (default: skip every stored contract)")
    args = parser.parse_args()

    missing = [c for c in args.contracts or [] if not (args.bench / c / "contract.json").is_file()]
    if missing:
        raise SystemExit(f"unknown contract id(s) in {args.bench}: {', '.join(missing)}")

    model, llm_kwargs = resolve_llm_target(args.provider, args.model, args.api_base)
    if "api_base" in llm_kwargs:
        print(f"api_base: {llm_kwargs['api_base']}")
    schema_path, template = SCHEMAS[args.schema]
    schema = load_schema(schema_path)
    prompt = build_prompt(schema, template)
    run = {"provider": args.provider, "model": args.model, "schema": args.schema}
    contract_ids = set(args.contracts or [])

    db = open_db(args.db)
    skip = done_ids(db, run, retry_failed=args.retry_failed)
    if skip:
        print(f"resuming: {len(skip)} contract(s) already in {args.db}, skipping them")

    started = time.time()
    stopped = None  # set to the exception that ends the run early (no funds)
    last_request = None  # time.monotonic() when the previous request finished

    for sample in iter_contracts(data_path=args.bench, contract_ids=contract_ids, skip=skip):
        cid = sample["contract_id"]
        images = [img for d in sample["documents"] for img in d["images"]]
        print(f"{cid}: {len(images)} pages -> {model}")
        if last_request is not None and args.wait > 0:
            # time spent rendering this contract's pages already counts towards the pause
            pause = args.wait - (time.monotonic() - last_request)
            if pause > 0:
                print(f"  waiting {pause:.1f}s")
                time.sleep(pause)
        try:
            pred, usage, reasoning = call_llm(
                prompt,
                images,
                model,
                reasoning_effort=args.reasoning_effort,
                max_tokens=args.max_tokens,
                drop_params=True, # TODO drops parameters that are not supported for the provided provider and warns about it, e.g. command-a-plus-05-2026 from
                                  # cohere does not support reasoning_effort => drops and warns about it
                **llm_kwargs,
            )
        except Exception as e:
            if is_out_of_funds(e):
                # not stored: the contract was not processed, it runs again on resume
                stopped = e
                print(f"  out of funds, stopping: {type(e).__name__}: {e}")
                break
            print(f"  extraction failed: {type(e).__name__}: {e}")
            # a reply that is not valid JSON was still paid for: keep its tokens, cost, and reasoning trace
            save_result(db, run, cid, status="failed", pages=len(images), error=e,
                        reasoning=getattr(e, "reasoning", None),
                        usage=getattr(e, "usage", None))
            continue
        finally:
            last_request = time.monotonic()  # failed requests count against rate limits too

        save_result(db, run, cid, status="success", pages=len(images), prediction=pred,
                    reasoning=reasoning, usage=usage)
        result = evaluate(normalize(sample["gold"], schema), normalize(pred, schema))
        print(f"  P={result['precision']:.3f} R={result['recall']:.3f} F1={result['f1']:.3f} "
              f"(tp={result['tp']} wrong={result['wrong']} fn={result['fn']} fp={result['fp']}) "
              f"tokens={usage['total_tokens']}")
        for f in result["fields"]:
            if f["status"] != "tp":
                print(f"    {f['status']} {f['field']}: gold={f['gold']!r} pred={f['pred']!r}")

    totals = summarize(db, run, schema, data_path=args.bench, contract_ids=contract_ids)
    db.close()
    print_summary(totals, model, args.schema, schema_path, time.time() - started)
    if stopped is not None:
        raise SystemExit(f"stopped early, out of funds ({type(stopped).__name__}); "
                         f"top up and run the same command again to continue")
