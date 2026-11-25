import json
from pathlib import Path

from .doc import doc_to_images, is_supported
from .normalize import normalize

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
        yield {"contract_id": contract_dir.name, "gold": normalize(data), "documents": documents}


if __name__ == "__main__":
    for sample in iter_contracts():
        pages = sum(len(d["images"]) for d in sample["documents"])
        print(sample["contract_id"], [d["name"] for d in sample["documents"]], f"{pages} pages")
        breakpoint()