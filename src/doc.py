"""Convert contract documents to page images.

PDF is rendered directly with PyMuPDF. Office formats (docx, doc, odt, pptx, ppt)
are first converted to PDF with LibreOffice (`soffice` must be on PATH).
"""

import shutil
import subprocess
import tempfile
from pathlib import Path

import pymupdf

PDF_EXT = {".pdf"}
OFFICE_EXT = {".docx", ".doc", ".odt", ".pptx", ".ppt"}
SUPPORTED_EXT = PDF_EXT | OFFICE_EXT


def is_supported(path) -> bool:
    return Path(path).suffix.lower() in SUPPORTED_EXT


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


def _render_pdf(pdf_path: Path, dpi: int, max_pages) -> list:
    images = []
    with pymupdf.open(pdf_path) as doc:
        for i, page in enumerate(doc):
            if max_pages is not None and i >= max_pages:
                break
            images.append(page.get_pixmap(dpi=dpi).tobytes("png"))
    return images


def doc_to_images(path, dpi: int = 150, max_pages=None) -> list:
    """Return the document's pages as a list of PNG images (bytes)."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext in PDF_EXT:
        return _render_pdf(path, dpi, max_pages)
    if ext in OFFICE_EXT:
        with tempfile.TemporaryDirectory() as tmp:
            return _render_pdf(_office_to_pdf(path, Path(tmp)), dpi, max_pages)
    raise ValueError(f"Unsupported document format: {path.name}")
