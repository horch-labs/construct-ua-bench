"""Fetch a sample of signed contracts (active / terminated) with their documents, spread over years.

For every year in --years the script collects --per-year contracts created that year
(by `dateCreated`) and stores each one as

    <out>/<contractID>/contract.json   # {"data": <contract projected to schemas/simple_schema.json>}
    <out>/<contractID>/documents/...   # attached files under their original titles

How contracts are picked: the public feed is ordered by modification time and accepts a
plain unix timestamp as `offset`, so the script jumps to random moments inside a window
[year start, year start + --window-years], reads a feed page there and takes a few random
contracts created in that year. Only contracts with at least one downloadable,
non-signature, public document are kept.

Contracts created in a year but modified only much later (outside the window) are not sampled.

Progress is kept in <out>/fetch_state.sqlite: every checked contract id (saved or skipped)
with its year, so the script can be stopped and started again without re-checking anything,
and per-year counts come from a query instead of being held in memory.

Usage:
    python -m src.fetch --out data --per-year 1000 --years 2016-2026
"""

import argparse
import json
import mimetypes
import random
import shutil
import sqlite3
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from .config import DATA_DIR, PROZORRO_API as API, SIGNED_STATUSES as SIGNED
from .count import fetch
from .normalize import load_schema, project

SIGNATURE_FORMATS = {"application/pkcs7-signature", "application/pkcs7-mime", "application/x-pkcs7-signature"}
SIGNATURE_EXT = {".p7s", ".p7m", ".sig", ".asice", ".asics", ".pkcs7"}
PER_PAGE = 5  # contracts taken from one random feed page, keeps the sample diverse


def _ext(doc: dict) -> str:
    return Path(doc.get("title") or "").suffix.lower()


def _is_wanted(doc: dict) -> bool:
    if doc.get("confidentiality") == "buyerOnly" or not doc.get("url"):
        return False
    return doc.get("format") not in SIGNATURE_FORMATS and _ext(doc) not in SIGNATURE_EXT


def _documents(data: dict) -> list:
    """Latest version of every wanted document (same id = versions of one document)."""
    latest = {}
    for doc in data.get("documents", []):
        latest[doc["id"]] = doc
    return [d for d in latest.values() if _is_wanted(d)]


def _filename(doc: dict, used: set) -> str:
    name = (doc.get("title") or doc["id"]).replace("/", "_").replace("\\", "_").replace("\0", "").strip()
    stem, ext = Path(name).stem, Path(name).suffix
    if not ext:
        ext = mimetypes.guess_extension(doc.get("format") or "") or ""
    candidate, n = f"{stem}{ext}", 2
    while candidate.lower() in used:
        candidate, n = f"{stem}_{n}{ext}", n + 1
    used.add(candidate.lower())
    return candidate


def _download(url: str, path: Path, max_bytes: int, retries: int = 3) -> None:
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                size = int(r.headers.get("Content-Length") or 0)
                if max_bytes and size > max_bytes:
                    raise ValueError(f"file too large ({size} bytes)")
                with open(path, "wb") as f:
                    shutil.copyfileobj(r, f)
            return
        except ValueError:
            raise
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(5 * (attempt + 1))


def save_contract(contract_id: str, out: Path, schema: dict, max_bytes: int) -> dict:
    """Fetch one contract and its documents.

    Returns a state row {id, contractID, year, status, saved, documents}; saved=0 when the
    contract was checked but skipped (wrong status, no usable documents, nothing downloaded).
    """
    data = fetch(f"{API}/contracts/{contract_id}")["data"]
    row = {
        "id": contract_id,
        "contractID": data.get("contractID"),
        "year": (data.get("dateCreated") or "")[:4],
        "status": data.get("status"),
        "saved": 0,
        "documents": [],
    }
    docs = _documents(data)
    if data.get("status") not in SIGNED or not docs:
        return row

    target = out / data["contractID"]
    if target.exists():
        return {**row, "saved": 1, "documents": sorted(p.name for p in (target / "documents").iterdir())}
    tmp = out / f".tmp_{contract_id}"
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "documents").mkdir(parents=True)
    try:
        saved, used = [], set()
        for doc in docs:
            name = _filename(doc, used)
            try:
                _download(doc["url"], tmp / "documents" / name, max_bytes)
                saved.append(name)
            except Exception as e:
                print(f"  [{data['contractID']}] skip document {name}: {e}", flush=True)
        if not saved:
            return row
        (tmp / "contract.json").write_text(
            json.dumps({"data": project(data, schema)}, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        tmp.rename(target)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return {**row, "saved": 1, "documents": saved}


def _candidates(year: int, window_years: int, rng: random.Random):
    """Endless stream of contract ids created in `year`, read from random points of the feed."""
    start = datetime(year, 1, 1, tzinfo=timezone.utc).timestamp()
    end = min(datetime(year + window_years, 1, 1, tzinfo=timezone.utc).timestamp(), time.time())
    while True:
        offset = rng.uniform(start, end)
        query = urllib.parse.urlencode({"limit": 1000, "opt_fields": "status,dateCreated", "offset": f"{offset:.3f}"})
        page = fetch(f"{API}/contracts?{query}")["data"]
        hits = [c["id"] for c in page
                if c.get("status") in SIGNED and (c.get("dateCreated") or "").startswith(str(year))]
        yield from rng.sample(hits, min(PER_PAGE, len(hits)))


class State:
    """Checked contract ids and per-year counts, kept in SQLite on disk (not in memory)."""

    def __init__(self, path: Path):
        self.db = sqlite3.connect(path)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS contracts ("
            " id TEXT PRIMARY KEY, contractID TEXT, year TEXT, status TEXT,"
            " saved INTEGER, documents TEXT)"
        )
        self.db.execute("CREATE INDEX IF NOT EXISTS contracts_year_saved ON contracts (year, saved)")

    def seen(self, contract_id: str) -> bool:
        return self.db.execute("SELECT 1 FROM contracts WHERE id=?", (contract_id,)).fetchone() is not None

    def add(self, row: dict) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO contracts VALUES (?,?,?,?,?,?)",
            (row["id"], row["contractID"], row["year"], row["status"], row["saved"],
             json.dumps(row["documents"], ensure_ascii=False)),
        )
        self.db.commit()

    def saved_count(self, year: int) -> int:
        return self.db.execute(
            "SELECT COUNT(*) FROM contracts WHERE year=? AND saved=1", (str(year),)
        ).fetchone()[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DATA_DIR, help="output root (default: %(default)s)")
    parser.add_argument("--per-year", type=int, default=1000)
    parser.add_argument("--years", default="2016-2026", help="range like 2016-2026")
    parser.add_argument("--window-years", type=int, default=2, help="modification window after the year start")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-file-mb", type=float, default=50, help="skip larger documents (0 = no limit)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    first, last = (int(y) for y in args.years.split("-"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    state = State(out / "fetch_state.sqlite")
    years = range(first, last + 1)

    schema = load_schema()
    max_bytes = int(args.max_file_mb * 1024 * 1024)
    rng = random.Random(args.seed)

    with ThreadPoolExecutor(args.workers) as pool:
        for year in years:
            candidates = _candidates(year, args.window_years, rng)
            print(f"== {year}: {state.saved_count(year)}/{args.per_year} already saved", flush=True)
            while (remaining := args.per_year - state.saved_count(year)) > 0:
                # only the ids of the current batch live in memory; everything checked before is in SQLite
                batch = set()
                while len(batch) < min(args.workers * 2, remaining):
                    cid = next(candidates)
                    if cid not in batch and not state.seen(cid):
                        batch.add(cid)
                futures = [pool.submit(save_contract, cid, out, schema, max_bytes) for cid in batch]
                for fut in as_completed(futures):
                    try:
                        state.add(fut.result())  # main thread only writes to SQLite
                    except Exception as e:
                        # not recorded, so this contract can be picked again on a later run
                        print(f"  contract failed: {e}", flush=True)
                print(f"  {year}: {state.saved_count(year)}/{args.per_year}", flush=True)

    print("done:", {y: state.saved_count(y) for y in years})


if __name__ == "__main__":
    main()
