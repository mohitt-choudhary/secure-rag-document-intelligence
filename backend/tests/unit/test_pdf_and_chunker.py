import pytest

from app.core.exceptions import DocumentProcessingError, PayloadTooLargeError, ValidationError
from app.rag.chunker import SentenceAwareChunker
from app.rag.pdf_extractor import ExtractedPage, extract_pdf_pages
from app.security.file_validation import sanitize_filename, validate_pdf_upload
from tests.conftest import make_pdf_bytes, make_scanned_pdf_bytes


def test_sanitize_filename_removes_traversal_and_unsafe_chars() -> None:
    assert sanitize_filename("../../etc/passwd") == "passwd.pdf"
    assert sanitize_filename("my report (final)!.pdf") == "my report _final_.pdf"
    assert sanitize_filename("") == "document.pdf"


def test_validate_pdf_upload_rejects_invalid_inputs() -> None:
    with pytest.raises(ValidationError):
        validate_pdf_upload(filename="doc.pdf", content_type="application/pdf", data=b"", max_size=1024)

    with pytest.raises(PayloadTooLargeError):
        validate_pdf_upload(
            filename="big.pdf",
            content_type="application/pdf",
            data=b"%PDF-1.4" + b"x" * 2048,
            max_size=1024,
        )

    with pytest.raises(ValidationError):
        validate_pdf_upload(
            filename="notes.txt",
            content_type="text/plain",
            data=b"%PDF-1.4 content",
            max_size=1024,
        )

    with pytest.raises(ValidationError):
        validate_pdf_upload(
            filename="fake.pdf",
            content_type="application/pdf",
            data=b"<html>not a pdf</html>",
            max_size=1024,
        )


def test_extract_pdf_pages_preserves_page_numbers() -> None:
    pdf_bytes = make_pdf_bytes(
        [
            "Page one covers quarterly revenue growth of 24 percent.",
            "Page two discusses cloud infrastructure cost optimization.",
        ]
    )
    result = extract_pdf_pages(pdf_bytes)
    assert result.page_count == 2
    assert len(result.pages) == 2
    assert result.pages[0].page_number == 1
    assert "revenue growth" in result.pages[0].text
    assert result.pages[1].page_number == 2
    assert "cloud infrastructure" in result.pages[1].text


def test_extract_pdf_pages_rejects_malformed_and_scanned_pdfs() -> None:
    with pytest.raises(DocumentProcessingError):
        extract_pdf_pages(b"corrupt-bytes")

    scanned_bytes = make_scanned_pdf_bytes()
    with pytest.raises(DocumentProcessingError, match="OCR"):
        extract_pdf_pages(scanned_bytes)


def test_sentence_aware_chunker_attaches_full_metadata() -> None:
    pages = [
        ExtractedPage(
            page_number=1,
            text=(
                "Sentence one introduces the platform architecture. "
                "Sentence two explains PostgreSQL metadata persistence. "
                "Sentence three covers ChromaDB vector storage and user filtering. "
                "Sentence four details strict citation validation."
            ),
        ),
        ExtractedPage(
            page_number=2,
            text="Page two discusses Kubernetes and Render deployment requirements in detail.",
        ),
    ]
    chunker = SentenceAwareChunker(chunk_size=130, chunk_overlap=25)
    chunks = chunker.chunk_pages(
        pages,
        user_id="user-123",
        document_id="doc-456",
        document_name="architecture.pdf",
    )

    assert len(chunks) >= 3
    assert chunks[0].chunk_index == 0
    assert chunks[0].page_number == 1
    assert chunks[-1].page_number == 2
    for idx, chunk in enumerate(chunks):
        meta = chunk.to_metadata()
        assert meta["user_id"] == "user-123"
        assert meta["document_id"] == "doc-456"
        assert meta["document_name"] == "architecture.pdf"
        assert meta["chunk_index"] == idx
        assert meta["page_number"] in (1, 2)
