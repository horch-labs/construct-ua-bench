"""Percentile stats of the contract dataset in ./bench (one folder per contract).

Per contract: items, suppliers, document files (all / images / other = neither PDF nor image) and the token count
of the gold output (contract.json "data", serialized compactly the way a model would emit it,
o200k_base encoding as used by GPT-4o / GPT-4.1 / o-series). Per document file: size in MB.
File types are detected by content (magic bytes), not extension: some PDFs are named like
"... від 12.10.2018".

Usage:
    python -m src.data_stats [--bench bench]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import tiktoken
from rich.console import Console
from rich.table import Table

from .config import BENCH_DIR

ENCODING = "o200k_base"
PERCENTILES = (0, 25, 50, 75, 90, 95, 100)
IMAGE_MAGIC = (b"\xff\xd8\xff", b"\x89PNG", b"BM", b"II*\x00", b"MM\x00*", b"GIF8", b"RIFF")
MB = 1024 * 1024


def file_kind(path: Path) -> str:
    with path.open("rb") as f:
        head = f.read(8)
    if head.startswith(b"%PDF"):
        return "pdf"
    if head.startswith(IMAGE_MAGIC):
        return "image"
    return "other"


def contract_stats(contract_dir: Path, enc) -> tuple:
    data = json.loads((contract_dir / "contract.json").read_text(encoding="utf-8"))["data"]
    files = [f for f in (contract_dir / "documents").rglob("*") if f.is_file()]
    kinds = [file_kind(f) for f in files]
    output = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    row = {
        "items_count": len(data.get("items") or []),
        "suppliers_count": len(data.get("suppliers") or []),
        "files_count": len(files),
        "other_files_count": sum(k == "other" for k in kinds),  # neither PDF nor image (docx, rtf, zip, ...)
        "img_files_count": sum(k == "image" for k in kinds),
        "output_tokens": len(enc.encode(output)),
    }
    return row, [f.stat().st_size / MB for f in files]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bench", type=Path, default=BENCH_DIR)
    args = p.parse_args()

    enc = tiktoken.get_encoding(ENCODING)
    contract_dirs = sorted(d for d in args.bench.iterdir() if (d / "contract.json").is_file())
    rows, file_sizes = [], []
    for d in contract_dirs:
        row, sizes = contract_stats(d, enc)
        rows.append(row)
        file_sizes += sizes
    if not rows:
        raise SystemExit(f"no contracts found in {args.bench}")

    total_mb = sum(f.stat().st_size for f in args.bench.rglob("*") if f.is_file()) / MB
    console = Console()
    console.print(f"contracts: [bold]{len(rows)}[/]   dataset size: [bold]{total_mb:.1f} MB[/]   "
                  f"document files: [bold]{len(file_sizes)}[/]")

    table = Table(title=f"Per-contract percentiles (output tokens: {ENCODING})")
    table.add_column("feature")
    for q in PERCENTILES:
        table.add_column(f"p{q}", justify="right")
    table.add_column("mean", justify="right")
    table.add_column("total", justify="right")

    for name in rows[0]:
        values = np.array([r[name] for r in rows])
        table.add_row(name, *(f"{v:g}" for v in np.percentile(values, PERCENTILES)),
                      f"{values.mean():.1f}", str(values.sum()))
    sizes = np.array(file_sizes)
    table.add_row("doc_file_size_mb", *(f"{v:.2f}" for v in np.percentile(sizes, PERCENTILES)),
                  f"{sizes.mean():.2f}", f"{sizes.sum():.1f}")
    console.print(table)


if __name__ == "__main__":
    main()
