import re
from dataclasses import dataclass

from app.rag.pdf_extractor import ExtractedPage

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class TextChunk:
    """A page-scoped text chunk with mandatory ownership and provenance metadata."""

    chunk_id: str
    text: str
    user_id: str
    document_id: str
    document_name: str
    page_number: int
    chunk_index: int
    embedding_model: str = ""
    embedding_dimensions: int = 0

    def to_metadata(self) -> dict[str, str | int]:
        meta: dict[str, str | int] = {
            "user_id": self.user_id,
            "document_id": self.document_id,
            "document_name": self.document_name,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
        }
        if self.embedding_model:
            meta["embedding_model"] = self.embedding_model
        if self.embedding_dimensions:
            meta["embedding_dimensions"] = self.embedding_dimensions
        return meta


class SentenceAwareChunker:
    """Splits page text into overlapping chunks while respecting paragraph and sentence boundaries."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150) -> None:
        if chunk_size < 100:
            raise ValueError("chunk_size must be at least 100 characters")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_pages(
        self,
        pages: list[ExtractedPage],
        *,
        user_id: str,
        document_id: str,
        document_name: str,
        embedding_model: str = "",
        embedding_dimensions: int = 0,
    ) -> list[TextChunk]:
        """Convert extracted pages into ordered TextChunks with provenance metadata."""
        chunks: list[TextChunk] = []
        chunk_index = 0

        for page in pages:
            page_segments = self._split_text_into_chunks(page.text)
            for segment in page_segments:
                chunk_id = f"{document_id}_p{page.page_number}_c{chunk_index}"
                chunks.append(
                    TextChunk(
                        chunk_id=chunk_id,
                        text=segment,
                        user_id=str(user_id),
                        document_id=str(document_id),
                        document_name=document_name,
                        page_number=page.page_number,
                        chunk_index=chunk_index,
                        embedding_model=embedding_model,
                        embedding_dimensions=embedding_dimensions,
                    )
                )
                chunk_index += 1

        return chunks

    def _split_text_into_chunks(self, text: str) -> list[str]:
        units = self._split_into_units(text)
        if not units:
            return []

        results: list[str] = []
        current_parts: list[str] = []
        current_len = 0

        for unit in units:
            separator_len = 1 if current_parts else 0
            if current_len + separator_len + len(unit) <= self.chunk_size:
                current_parts.append(unit)
                current_len += separator_len + len(unit)
                continue

            if current_parts:
                chunk_text = " ".join(current_parts).strip()
                if chunk_text:
                    results.append(chunk_text)
                overlap_text = self._tail_overlap(chunk_text)
                current_parts = [overlap_text] if overlap_text else []
                current_len = len(overlap_text)
            else:
                current_parts = []
                current_len = 0

            # If unit itself still exceeds chunk_size after overlap, split by words/slices
            separator_len = 1 if current_parts else 0
            if current_len + separator_len + len(unit) <= self.chunk_size:
                current_parts.append(unit)
                current_len += separator_len + len(unit)
            else:
                if current_parts:
                    current_parts = []
                    current_len = 0
                for sub_piece in self._split_oversized_unit(unit):
                    if len(sub_piece) == self.chunk_size or (results and not current_parts):
                        results.append(sub_piece)
                    else:
                        current_parts = [sub_piece]
                        current_len = len(sub_piece)

        if current_parts:
            tail = " ".join(current_parts).strip()
            if tail:
                results.append(tail)

        return results

    def _split_into_units(self, text: str) -> list[str]:
        units: list[str] = []
        for paragraph in text.split("\n\n"):
            lines = [ln.strip() for ln in paragraph.splitlines() if ln.strip()]
            if not lines:
                continue
            merged_blocks: list[str] = []
            pending_heading: str | None = None
            for line in lines:
                is_short_heading = (
                    len(line) <= 40
                    and len(line.split()) <= 5
                    and line[-1] not in ".!?:|"
                    and not any(ch.isdigit() for ch in line)
                    and line[0].isupper()
                )
                if (
                    pending_heading is None
                    and not (
                        merged_blocks
                        and not merged_blocks[-1].endswith((".", "!", "?", ":", "|"))
                        and line[0].islower()
                    )
                    and is_short_heading
                ):
                    pending_heading = line
                    continue

                if pending_heading is not None:
                    line = f"{pending_heading} {line}"
                    pending_heading = None

                if (
                    merged_blocks
                    and not merged_blocks[-1].endswith((".", "!", "?", ":", "|"))
                    and line[0].islower()
                ):
                    merged_blocks[-1] = f"{merged_blocks[-1]} {line}"
                else:
                    merged_blocks.append(line)

            if pending_heading is not None:
                merged_blocks.append(pending_heading)

            for block in merged_blocks:
                for sentence in _SENTENCE_SPLIT_RE.split(block):
                    sent = sentence.strip()
                    if sent:
                        units.append(sent)
        return units

    def _tail_overlap(self, text: str) -> str:
        if self.chunk_overlap <= 0 or not text:
            return ""
        if len(text) <= self.chunk_overlap:
            return text
        candidate = text[-self.chunk_overlap :]
        # Advance to the first word boundary so we don't start mid-word
        space_idx = candidate.find(" ")
        if 0 <= space_idx < len(candidate) - 1:
            return candidate[space_idx + 1 :].strip()
        return candidate.strip()

    def _split_oversized_unit(self, unit: str) -> list[str]:
        words = unit.split()
        if len(words) <= 1:
            return [
                unit[i : i + self.chunk_size]
                for i in range(0, len(unit), self.chunk_size - self.chunk_overlap)
            ]

        pieces: list[str] = []
        buf: list[str] = []
        buf_len = 0
        for word in words:
            if len(word) > self.chunk_size:
                if buf:
                    pieces.append(" ".join(buf))
                    buf = []
                    buf_len = 0
                for i in range(0, len(word), self.chunk_size):
                    pieces.append(word[i : i + self.chunk_size])
                continue

            sep = 1 if buf else 0
            if buf_len + sep + len(word) <= self.chunk_size:
                buf.append(word)
                buf_len += sep + len(word)
            else:
                chunk = " ".join(buf)
                pieces.append(chunk)
                overlap = self._tail_overlap(chunk)
                buf = [overlap, word] if overlap and len(overlap) + 1 + len(word) <= self.chunk_size else [word]
                buf_len = len(" ".join(buf))

        if buf:
            pieces.append(" ".join(buf))
        return pieces
