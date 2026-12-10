"""Convert contract documents to page images (JPEG bytes, one per page).

The format is detected from the file content where possible, not trusted from the extension
(some PDFs are named like "... від 12.10.2018"):

- PDF: rendered with PyMuPDF at DPI (150).
- Images (jpg, png, bmp, tiff incl. multi-page, gif, webp): rendered with PyMuPDF at the same
  dpi, but never upscaled beyond the image's own pixel size.
- Every page is downscaled (aspect kept) so its longest side is at most MAX_SIDE (2000) px.
- Office formats (doc, docx, rtf, odt, xls, xlsx, ods, ppt, pptx, odp): converted to PDF with
  LibreOffice (`soffice` must be on PATH), then rendered.
- Archives (zip, 7z, rar): unpacked with `7z` (must be on PATH); every member is converted
  recursively, in name order.
- Digital signatures (.p7s etc.) yield no pages. Anything else raises ValueError.
"""

import shutil
import subprocess
import tempfile
from pathlib import Path

import pymupdf

from .constants import SIGNATURE_EXT

OFFICE_EXT = {".doc", ".docx", ".rtf", ".odt", ".xls", ".xlsx", ".ods", ".ppt", ".pptx", ".odp"}
ARCHIVE_EXT = {".zip", ".7z", ".rar"}
DPI = 150  # pages render at 150 px per inch: A4 -> ~1240 x 1754 px
MAX_SIDE = 2000  # longest side of a rendered page, px; keeps provider image limits safe
JPEG_QUALITY = 75  # ~6x smaller than PNG, no visible loss on scans; keeps 100+ page docs under API request limits
IMAGE_MAGIC = (b"\xff\xd8\xff", b"\x89PNG", b"BM", b"II*\x00", b"MM\x00*", b"GIF8", b"RIFF")
ARCHIVE_MAGIC = (b"PK\x03\x04", b"7z\xbc\xaf\x27\x1c", b"Rar!")


def file_kind(path) -> str:
    """'pdf' | 'image' | 'office' | 'archive' | 'signature' | 'unknown'."""
    path = Path(path)
    ext = path.suffix.lower()
    with path.open("rb") as f:
        head = f.read(8)
    if head.startswith(b"%PDF"):
        return "pdf"
    if head.startswith(IMAGE_MAGIC):
        return "image"
    if ext in SIGNATURE_EXT:
        return "signature"
    if ext in OFFICE_EXT:  # checked before archives: docx/xlsx are zip containers too
        return "office"
    if ext in ARCHIVE_EXT or head.startswith(ARCHIVE_MAGIC):
        return "archive"
    return "unknown"


def _office_to_pdf(path: Path, out_dir: Path, timeout: int = 120) -> Path:
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice:
        raise RuntimeError("LibreOffice (soffice) is required to convert office documents")
    # Separate profile dir so parallel runs don't fight over the LibreOffice lock.
    profile = (out_dir / "lo_profile").as_uri()
    subprocess.run(
        [soffice, f"-env:UserInstallation={profile}", "--headless",
         "--convert-to", "pdf", "--outdir", str(out_dir), str(path)],
        check=True, capture_output=True, timeout=timeout,
    )
    pdf = out_dir / (path.stem + ".pdf")
    if not pdf.exists():
        raise RuntimeError(f"LibreOffice did not produce a PDF for {path}")
    return pdf


def _render(doc: pymupdf.Document, no_upscale: bool = False) -> list:
    images = []
    for page in doc:
        zoom = DPI / 72  # PDF sizes are in points (1/72 inch), so zoom = pixels per point
        if no_upscale:
            # get_images() is empty for pages opened from image files; get_image_info() is not
            info = page.get_image_info()
            if info and page.rect.width:
                zoom = min(zoom, info[0]["width"] / page.rect.width)  # native pixel width / page width
        zoom = min(zoom, MAX_SIDE / max(page.rect.width, page.rect.height))  # downscale, keep aspect
        images.append(page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).tobytes("jpg", jpg_quality=JPEG_QUALITY))
    return images


def _archive_to_images(path: Path) -> list:
    if not shutil.which("7z"):
        raise RuntimeError("7z is required to unpack archives")
    images = []
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["7z", "x", "-y", f"-o{tmp}", str(path)], check=True, capture_output=True)
        for member in sorted(p for p in Path(tmp).rglob("*") if p.is_file()):
            try:
                images += doc_to_images(member)
            except ValueError as e:
                print(f"  {path.name}: skip member {member.name}: {e}")
    return images


def doc_to_images(path, max_pages=None) -> list:
    """Return the document's pages as a list of JPEG images (bytes); [] for signatures."""
    path = Path(path)
    kind = file_kind(path)
    if kind == "signature":
        images = []
    elif kind == "pdf":
        with pymupdf.open(path, filetype="pdf") as doc:
            images = _render(doc)
    elif kind == "image":
        with pymupdf.open(path) as doc:
            images = _render(doc, no_upscale=True)
    elif kind == "office":
        with tempfile.TemporaryDirectory() as tmp:
            with pymupdf.open(_office_to_pdf(path, Path(tmp))) as doc:
                images = _render(doc)
    elif kind == "archive":
        images = _archive_to_images(path)
    else:
        raise ValueError(f"unsupported document format: {path.name}")
    return images if max_pages is None else images[:max_pages]


def doc_page_count(path) -> int:
    """Number of page images doc_to_images would return, without rendering them.

    Same dispatch as doc_to_images: 0 for signatures, office files go through LibreOffice,
    archive members are counted recursively (unsupported members skipped), anything else raises ValueError.
    """
    path = Path(path)
    kind = file_kind(path)
    if kind == "signature":
        return 0
    if kind == "pdf":
        with pymupdf.open(path, filetype="pdf") as doc:
            return doc.page_count
    if kind == "image":
        with pymupdf.open(path) as doc:
            return doc.page_count
    if kind == "office":
        with tempfile.TemporaryDirectory() as tmp:
            with pymupdf.open(_office_to_pdf(path, Path(tmp))) as doc:
                return doc.page_count
    if kind == "archive":
        if not shutil.which("7z"):
            raise RuntimeError("7z is required to unpack archives")
        count = 0
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["7z", "x", "-y", f"-o{tmp}", str(path)], check=True, capture_output=True)
            for member in sorted(p for p in Path(tmp).rglob("*") if p.is_file()):
                try:
                    count += doc_page_count(member)
                except ValueError:
                    pass
        return count
    raise ValueError(f"unsupported document format: {path.name}")
