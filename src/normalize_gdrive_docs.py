"""Normalize contract documents in a Google Drive folder to numbered page JPEGs.

For each contract_id (filtered by --ids-csv if given) inside --folder:
  1. Downloads <contract_id>/contract.json and <contract_id>/documents (or docs/) via rclone.
  2. Orders document files identically to src.bench._ordered_documents
     (order in contract.json["data"]["documents"], falling back to filename).
  3. Converts every document to page JPEG bytes using src.doc.doc_to_images
     (exact benchmark logic: 150 DPI, max side 2000 px, JPEG quality 75, no upscale for images,
      LibreOffice for office docs, 7z for archives, skip signatures).
  4. Numbers all pages sequentially across files (0001.jpg, 0002.jpg, ...) and uploads them
     to <contract_id>/docs_norm on Google Drive.

Resumable via a JSONL state file (--state); contracts already recorded with status "ok"
are skipped on re-runs unless --force is passed.

Usage:
    python -m src.normalize_gdrive_docs \
        --folder https://drive.google.com/drive/u/0/folders/1KEY0TIgxDPrCKmXYfwDbWr4bjnV5stLO \
        --ids-csv ~/Downloads/construct-train.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from .constants import ROOT
from .doc import doc_to_images

DEFAULT_FOLDER = "1KEY0TIgxDPrCKmXYfwDbWr4bjnV5stLO"
DEFAULT_REMOTE = "oleksahorch-drive"
DEFAULT_STATE = ROOT / ".cache" / "normalize_gdrive_docs.jsonl"


def parse_folder_id(value: str) -> str:
    """Accept a bare Drive folder ID or a drive.google.com folder URL."""
    m = re.search(r"/folders/([\w-]+)", value) or re.search(r"[?&]id=([\w-]+)", value)
    return m.group(1) if m else value.strip()


def load_contract_ids(csv_path: Path) -> list[str]:
    """Read unique contract IDs from a CSV (preserving order)."""
    ids: list[str] = []
    seen: set[str] = set()
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return ids
        col = "id" if "id" in reader.fieldnames else reader.fieldnames[0]
        for row in reader:
            cid = (row.get(col) or "").strip()
            if cid and cid not in seen:
                seen.add(cid)
                ids.append(cid)
    return ids


def load_done_ids(state_path: Path) -> set[str]:
    done: set[str] = set()
    if not state_path.exists():
        return done
    with state_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("status") == "ok":
                done.add(rec["contract_id"])
    return done


def _ordered_documents(docs_dir: Path, data: dict) -> list[Path]:
    """Exact same ordering as src.bench._ordered_documents:
    order in contract.json["data"]["documents"] by stem, then filename."""
    if not docs_dir.is_dir():
        return []
    files = [f for f in docs_dir.iterdir() if f.is_file()]
    order: dict[str, int] = {}
    for i, d in enumerate(data.get("documents", [])):
        order.setdefault(Path(d.get("title", "")).stem, i)
    return sorted(files, key=lambda f: (order.get(f.stem, len(order)), f.name))


def _rclone(args: list[str], folder_id: str, timeout: int = 600) -> subprocess.CompletedProcess:
    cmd = [
        "rclone",
        *args,
        "--drive-root-folder-id", folder_id,
        "--retries", "5",
        "--low-level-retries", "10",
    ]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def _remote_path(remote: str, *parts: str) -> str:
    r = remote.rstrip(":")
    rel = "/".join(p.strip("/") for p in parts if p)
    return f"{r}:{rel}"


def process_contract(
    contract_id: str,
    *,
    remote: str,
    folder_id: str,
    output_dirname: str = "docs_norm",
    skip_remote_existing: bool = False,
    dry_run: bool = False,
) -> dict:
    t0 = time.monotonic()
    result: dict = {
        "contract_id": contract_id,
        "status": "ok",
        "files": 0,
        "pages": 0,
        "skipped_files": [],
        "error": None,
        "elapsed_s": 0.0,
        "finished_at": "",
    }

    try:
        # 1. Inspect contract folder on Drive
        ls_proc = _rclone(["lsf", _remote_path(remote, contract_id)], folder_id, timeout=120)
        if ls_proc.returncode != 0:
            raise RuntimeError(f"rclone lsf failed: {ls_proc.stderr.strip()}")
        entries = {line.strip() for line in ls_proc.stdout.splitlines() if line.strip()}

        if skip_remote_existing and f"{output_dirname}/" in entries:
            check_proc = _rclone(
                ["lsf", _remote_path(remote, contract_id, output_dirname)],
                folder_id,
                timeout=120,
            )
            if check_proc.returncode == 0 and any(
                line.strip() for line in check_proc.stdout.splitlines()
            ):
                result["status"] = "skipped_remote"
                result["pages"] = len([l for l in check_proc.stdout.splitlines() if l.strip()])
                return result

        if "documents/" in entries:
            docs_sub = "documents"
        elif "docs/" in entries:
            docs_sub = "docs"
        else:
            raise RuntimeError(f"no documents/ or docs/ directory found (entries: {sorted(entries)})")

        with tempfile.TemporaryDirectory(prefix=f"norm_{contract_id}_") as tmp_str:
            tmp = Path(tmp_str)
            local_contract_dir = tmp / contract_id
            local_docs_dir = local_contract_dir / docs_sub
            local_norm_dir = tmp / output_dirname
            local_docs_dir.mkdir(parents=True, exist_ok=True)
            local_norm_dir.mkdir(parents=True, exist_ok=True)

            # 2. Download contract.json (if present) and documents/
            data: dict = {}
            if "contract.json" in entries:
                cp_json = _rclone(
                    [
                        "copyto",
                        _remote_path(remote, contract_id, "contract.json"),
                        str(local_contract_dir / "contract.json"),
                    ],
                    folder_id,
                    timeout=120,
                )
                if cp_json.returncode == 0 and (local_contract_dir / "contract.json").is_file():
                    raw = json.loads((local_contract_dir / "contract.json").read_text(encoding="utf-8"))
                    data = raw.get("data", raw) if isinstance(raw, dict) else {}

            cp_docs = _rclone(
                [
                    "copy",
                    _remote_path(remote, contract_id, docs_sub),
                    str(local_docs_dir),
                    "--transfers", "4",
                ],
                folder_id,
                timeout=600,
            )
            if cp_docs.returncode != 0:
                raise RuntimeError(f"rclone copy docs failed: {cp_docs.stderr.strip()}")

            # 3. Order and normalize documents using exact benchmark logic (src.doc.doc_to_images)
            ordered_files = _ordered_documents(local_docs_dir, data)
            result["files"] = len(ordered_files)

            page_num = 0
            for f in ordered_files:
                try:
                    images = doc_to_images(f)
                except Exception as e:
                    result["skipped_files"].append({"file": f.name, "error": f"{type(e).__name__}: {e}"})
                    continue
                for img_bytes in images:
                    page_num += 1
                    (local_norm_dir / f"{page_num:04d}.jpg").write_bytes(img_bytes)

            result["pages"] = page_num

            # 4. Upload docs_norm back to Drive (sync ensures clean state on retries)
            if not dry_run and page_num > 0:
                up = _rclone(
                    [
                        "sync",
                        str(local_norm_dir),
                        _remote_path(remote, contract_id, output_dirname),
                        "--transfers", "8",
                        "--create-empty-src-dirs",
                    ],
                    folder_id,
                    timeout=1800,
                )
                if up.returncode != 0:
                    raise RuntimeError(f"rclone sync upload failed: {up.stderr.strip()}")

    except Exception as e:
        result["status"] = "failed"
        result["error"] = f"{type(e).__name__}: {e}"
    finally:
        result["elapsed_s"] = round(time.monotonic() - t0, 2)
        result["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

    return result


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--folder", default=DEFAULT_FOLDER, help="Google Drive folder ID or URL")
    p.add_argument("--remote", default=DEFAULT_REMOTE, help="rclone remote name (default: %(default)s)")
    p.add_argument("--ids-csv", type=Path, required=True, help="CSV file with contract IDs (column 'id')")
    p.add_argument("--output-dir", default="docs_norm", help="Output folder name inside each contract on Drive")
    p.add_argument("--workers", type=int, default=4, help="Parallel worker threads (default: 4)")
    p.add_argument("--state", type=Path, default=DEFAULT_STATE, help="JSONL state file for resumability")
    p.add_argument("--limit", type=int, default=None, help="Process at most N remaining contracts")
    p.add_argument("--force", action="store_true", help="Reprocess contracts even if recorded ok in state")
    p.add_argument(
        "--skip-remote-existing",
        action="store_true",
        help="Skip contracts that already have a non-empty output dir on Drive",
    )
    p.add_argument("--dry-run", action="store_true", help="Convert locally without uploading to Drive")
    args = p.parse_args()

    fid = parse_folder_id(args.folder)
    all_ids = load_contract_ids(args.ids_csv.expanduser())
    done_ids = set() if args.force else load_done_ids(args.state)
    todo = [cid for cid in all_ids if cid not in done_ids]
    if args.limit is not None:
        todo = todo[: args.limit]

    print(
        f"Folder: {fid} | Remote: {args.remote} | Total CSV IDs: {len(all_ids)} | "
        f"Already done: {len(done_ids)} | To process: {len(todo)} | Workers: {args.workers}",
        flush=True,
    )
    if not todo:
        print("Nothing to do.", flush=True)
        return

    args.state.parent.mkdir(parents=True, exist_ok=True)
    state_lock = threading.Lock()
    counts = {"ok": 0, "skipped_remote": 0, "failed": 0, "pages": 0, "skipped_files": 0}
    completed = 0
    t_start = time.monotonic()

    def _record(rec: dict) -> None:
        nonlocal completed
        with state_lock:
            completed += 1
            st = rec["status"]
            counts[st] = counts.get(st, 0) + 1
            counts["pages"] += rec.get("pages", 0)
            counts["skipped_files"] += len(rec.get("skipped_files", []))
            if not args.dry_run:
                with args.state.open("a", encoding="utf-8") as sf:
                    sf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            skip_note = f", skipped_files={len(rec['skipped_files'])}" if rec["skipped_files"] else ""
            err_note = f" | ERROR: {rec['error']}" if rec["error"] else ""
            print(
                f"[{completed}/{len(todo)}] {rec['contract_id']}: {st} "
                f"(files={rec['files']}, pages={rec['pages']}{skip_note}, {rec['elapsed_s']}s){err_note}",
                flush=True,
            )

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(
                process_contract,
                cid,
                remote=args.remote,
                folder_id=fid,
                output_dirname=args.output_dir,
                skip_remote_existing=args.skip_remote_existing,
                dry_run=args.dry_run,
            ): cid
            for cid in todo
        }
        for fut in as_completed(futs):
            _record(fut.result())

    elapsed = time.monotonic() - t_start
    print(
        f"\nFinished in {elapsed:.1f}s | ok={counts['ok']}, skipped_remote={counts['skipped_remote']}, "
        f"failed={counts['failed']}, total_pages={counts['pages']}, skipped_files={counts['skipped_files']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
