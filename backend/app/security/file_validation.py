import hashlib
import re
from pathlib import Path

from app.core.exceptions import PayloadTooLargeError, ValidationError

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")
_ALLOWED_CONTENT_TYPES = {
    "",
    "application/pdf",
    "application/x-pdf",
    "application/octet-stream",
    "binary/octet-stream",
}


def sanitize_filename(filename: str | None) -> str:
    """Strip directory traversal components and unsafe characters from an uploaded filename."""
    raw = (filename or "").strip()
    base = Path(raw).name if raw else "document.pdf"
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip(" ._")
    if not cleaned:
        cleaned = "document"
    if not cleaned.lower().endswith(".pdf"):
        cleaned = f"{cleaned}.pdf"
    if len(cleaned) > 180:
        stem = cleaned[:-4][:176]
        cleaned = f"{stem}.pdf"
    return cleaned


def validate_pdf_upload(
    *,
    filename: str | None,
    content_type: str | None,
    data: bytes,
    max_size: int,
) -> tuple[str, str]:
    """Validate uploaded PDF bytes, extension, MIME type, magic header, and size.

    Returns (sanitized_filename, sha256_hex).
    """
    if not data:
        raise ValidationError("Uploaded file is empty")

    if len(data) > max_size:
        max_mb = max_size / (1024 * 1024)
        raise PayloadTooLargeError(f"File exceeds maximum allowed size of {max_mb:.1f} MB")

    raw_name = (filename or "").strip()
    if raw_name and not raw_name.lower().endswith(".pdf"):
        raise ValidationError("Only .pdf files are supported")

    normalized_ct = (content_type or "").split(";")[0].strip().lower()
    if normalized_ct not in _ALLOWED_CONTENT_TYPES:
        raise ValidationError("Unsupported file content type; expected application/pdf")

    # Verify PDF magic header (%PDF-) near start of file
    header_window = data[:1024]
    if b"%PDF-" not in header_window:
        raise ValidationError("Invalid PDF file signature; file content is not a valid PDF")

    sanitized_name = sanitize_filename(raw_name or "document.pdf")
    content_hash = hashlib.sha256(data).hexdigest()
    return sanitized_name, content_hash
