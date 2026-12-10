"""Percentile stats of the contract dataset in ./bench (one folder per contract).

Per contract: items, suppliers, document files (all / images / other = neither PDF nor image), pages and the token count
of the gold output (contract.json "data" with `_alternatives` stripped, serialized compactly the
way a model would emit it, o200k_base encoding as used by GPT-4o / GPT-4.1 / o-series).
Pages are counted the way evaluation renders documents into page images (src.doc.doc_page_count:
office files via LibreOffice, archives unpacked, signatures = 0, unconvertible files = 0 as bench skips them).
Per document file: size in MB, plus a breakdown of all document file formats.
PDFs and images are detected by content (magic bytes), not extension: some PDFs are named like
"... від 12.10.2018"; other formats fall back to the lowercased extension.

Usage:
    python -m src.data_stats [--bench bench]
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import tiktoken
from rich.console import Console
from rich.table import Table

from .constants import BENCH_DIR
from .doc import doc_page_count, file_kind
from .eval import strip_alternatives

ENCODING = "o200k_base"
PERCENTILES = (0, 25, 50, 75, 90, 95, 100)
MB = 1024 * 1024
# magic bytes -> format name, for content-based detection of PDFs and images
FORMAT_MAGIC = (
    (b"%PDF", "pdf"), (b"\xff\xd8\xff", "jpg"), (b"\x89PNG", "png"), (b"BM", "bmp"),
    (b"II*\x00", "tif"), (b"MM\x00*", "tif"), (b"GIF8", "gif"), (b"RIFF", "webp"),
)
EXT_ALIASES = {"jpeg": "jpg", "tiff": "tif"}


def file_format(path: Path) -> str:
    """Format by magic bytes for PDFs/images, else the lowercased extension ('none' if missing)."""
    with path.open("rb") as f:
        head = f.read(8)
    for magic, fmt in FORMAT_MAGIC:
        if head.startswith(magic):
            return fmt
    ext = path.suffix.lower().lstrip(".")
    return EXT_ALIASES.get(ext, ext) or "none"


def page_count(path: Path) -> int:
    try:
        return doc_page_count(path)
    except Exception as e:  # bench skips documents it cannot convert
        print(f"  {path.parent.parent.name}/{path.name}: 0 pages ({e})")
        return 0


def contract_stats(contract_dir: Path, enc) -> tuple:
    data = json.loads((contract_dir / "contract.json").read_text(encoding="utf-8"))["data"]
    files = [f for f in (contract_dir / "documents").rglob("*") if f.is_file()]
    kinds = [file_kind(f) for f in files]
    pages = [page_count(f) for f in files]
    output = json.dumps(strip_alternatives(data), ensure_ascii=False, separators=(",", ":"))
    row = {
        "items_count": len(data.get("items") or []),
        "suppliers_count": len(data.get("suppliers") or []),
        "files_count": len(files),
        "other_files_count": sum(k not in ("pdf", "image") for k in kinds),  # neither PDF nor image (docx, rtf, zip, ...)
        "img_files_count": sum(k == "image" for k in kinds),
        "pages_count": sum(pages),
        "output_tokens": len(enc.encode(output)),
    }
    return row, [(file_format(f), f.stat().st_size / MB, n) for f, n in zip(files, pages)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bench", type=Path, default=BENCH_DIR)
    args = p.parse_args()

    enc = tiktoken.get_encoding(ENCODING)
    contract_dirs = sorted(d for d in args.bench.iterdir() if (d / "contract.json").is_file())
    rows, file_sizes = [], []
    format_counts, format_mb, format_pages, format_contracts = Counter(), defaultdict(float), Counter(), Counter()
    for d in contract_dirs:
        row, files = contract_stats(d, enc)
        rows.append(row)
        for fmt, size, pages in files:
            format_counts[fmt] += 1
            format_mb[fmt] += size
            format_pages[fmt] += pages
            file_sizes.append(size)
        format_contracts.update({fmt for fmt, _, _ in files})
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

    fmt_table = Table(title="Document file formats")
    fmt_table.add_column("format")
    fmt_table.add_column("files", justify="right")
    fmt_table.add_column("share", justify="right")
    fmt_table.add_column("contracts", justify="right")
    fmt_table.add_column("size MB", justify="right")
    fmt_table.add_column("pages", justify="right")
    for fmt, n in format_counts.most_common():
        fmt_table.add_row(fmt, str(n), f"{n / len(file_sizes):.1%}", str(format_contracts[fmt]),
                          f"{format_mb[fmt]:.1f}", str(format_pages[fmt]))
    console.print(fmt_table)


if __name__ == "__main__":
    main()
