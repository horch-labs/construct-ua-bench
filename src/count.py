"""Count unique signed contracts (status active or terminated) in the public Prozorro feed.

Walks GET /api/2.5/contracts?opt_fields=status,dateCreated page by page (1000 per page).
Test contracts are excluded by the feed itself (no `mode` param).

The feed is ordered by modification time, so a contract modified during the walk shows up
again at the end. Seen ids are kept in SQLite on disk, so such contracts are counted once
with their latest status.

The walk is resumable: progress lives in <state_dir>/count_state.json and <state_dir>/count_ids.sqlite.

Usage: python -m src.count [state_dir]   (default: .cache/count)
"""

import json
import sqlite3
import sys
import time
import urllib.request
from pathlib import Path

from .constants import COUNT_STATE_DIR, PROZORRO_API as API, SIGNED_STATUSES as SIGNED

START_URL = f"{API}/contracts?limit=1000&opt_fields=status,dateCreated"


def fetch(url, retries=5):
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception as e:
            print(f"retry {attempt + 1}/{retries}: {e}", flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"failed to fetch {url}")


def summary(db) -> dict:
    statuses = dict(db.execute("SELECT status, COUNT(*) FROM ids GROUP BY status").fetchall())
    placeholders = ",".join("?" * len(SIGNED))
    by_year = dict(db.execute(
        f"SELECT year, COUNT(*) FROM ids WHERE status IN ({placeholders}) GROUP BY year ORDER BY year",
        tuple(SIGNED),
    ).fetchall())
    return {
        "unique": sum(statuses.values()),
        "signed": sum(by_year.values()),
        "statuses": statuses,
        "signed_by_year": by_year,
    }


def count(state_dir=COUNT_STATE_DIR, log_every=100) -> dict:
    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "count_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"url": START_URL, "pages": 0, "dups": 0}

    db = sqlite3.connect(state_dir / "count_ids.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS ids (id TEXT PRIMARY KEY, status TEXT, year TEXT)")

    while True:
        page = fetch(state["url"])
        if not page["data"]:
            break
        for it in page["data"]:
            if db.execute("SELECT 1 FROM ids WHERE id=?", (it["id"],)).fetchone():
                state["dups"] += 1
            db.execute(
                "INSERT OR REPLACE INTO ids VALUES (?,?,?)",
                (it["id"], it.get("status"), (it.get("dateCreated") or "")[:4]),
            )
        db.commit()
        state.update(url=page["next_page"]["uri"], pages=state["pages"] + 1, last=page["data"][-1]["dateModified"])
        state_path.write_text(json.dumps(state))
        if state["pages"] % log_every == 0:
            s = summary(db)
            print(f"page {state['pages']} at {state['last']}: unique {s['unique']}, signed {s['signed']}", flush=True)

    result = {**summary(db), "dups": state["dups"], "pages": state["pages"]}
    (state_dir / "count_result.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    result = count(sys.argv[1] if len(sys.argv) > 1 else COUNT_STATE_DIR)
    print(json.dumps(result, indent=2))
