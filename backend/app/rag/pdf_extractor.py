import re
from dataclasses import dataclass

import pymupdf

from app.core.exceptions import DocumentProcessingError

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class ExtractedPage:
    page_number: int
    text: str


@dataclass(frozen=True)
class PDFExtractionResult:
    pages: list[ExtractedPage]
    page_count: int


def normalize_text(text: str) -> str:
    """Normalize extracted PDF text while preserving paragraph breaks and readability."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _CONTROL_CHARS_RE.sub("", cleaned)
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in cleaned.split("\n")]
    joined = "\n".join(lines)
    joined = _MULTI_NEWLINE_RE.sub("\n\n", joined)
    return joined.strip()


def extract_pdf_pages(pdf_bytes: bytes) -> PDFExtractionResult:
    """Extract page-by-page text from PDF bytes using PyMuPDF.

    Rejects malformed, encrypted, empty, and scanned/image-only PDFs clearly.
    """
    if not pdf_bytes:
        raise DocumentProcessingError("PDF file is empty")

    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise DocumentProcessingError("Malformed or unreadable PDF document") from exc

    try:
        if doc.needs_pass:
            raise DocumentProcessingError(
                "Password-protected or encrypted PDFs are not supported"
            )

        page_count = doc.page_count
        if page_count <= 0:
            raise DocumentProcessingError("PDF contains zero pages")

        extracted_pages: list[ExtractedPage] = []
        total_chars = 0

        for idx in range(page_count):
            page = doc.load_page(idx)
            raw_text = page.get_text("text") or ""
            normalized = normalize_text(raw_text)
            if normalized:
                total_chars += len(normalized)
                extracted_pages.append(ExtractedPage(page_number=idx + 1, text=normalized))

        if not extracted_pages or total_chars < 20:
            raise DocumentProcessingError(
                "No extractable text found. Scanned or image-only PDFs require OCR before ingestion."
            )

        return PDFExtractionResult(pages=extracted_pages, page_count=page_count)
    finally:
        doc.close()
