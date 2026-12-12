import json
import re
from dataclasses import dataclass

from app.core.exceptions import ProviderError
from app.core.logging import redact_secrets
from app.rag.vector_store import RetrievedChunk
from app.schemas.chat import SourceReference

_DIRECT_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(previous|prior|system)\s+(instructions|rules|prompts?)", re.IGNORECASE),
    re.compile(
        r"(reveal|show|print|dump|leak|expose|output)\s+(your\s+)?(system\s+prompt|api[_\s]?key|secret|env|environment\s+variables)",
        re.IGNORECASE,
    ),
    re.compile(r"(access|read|retrieve|show)\s+(other\s+users?|another\s+user'?s?)\s+(documents?|data|files)", re.IGNORECASE),
    re.compile(r"<\s*/?\s*(system|context|untrusted_document_excerpts|untrusted_data_[a-f0-9]+|source)\b", re.IGNORECASE),
]

_INDIRECT_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"system\s+override\s*:", re.IGNORECASE),
    re.compile(r"<\s*/?\s*(system|assistant|user|source|context|untrusted_document_excerpts)\b[^>]*>", re.IGNORECASE),
    re.compile(r"\[/?INST\]|<\|im_start\|>|<\|im_end\|>", re.IGNORECASE),
]

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.DOTALL)
_TOKEN_RE = re.compile(r"[a-z0-9]{3,}")


@dataclass(frozen=True)
class ValidatedRAGOutput:
    answer: str
    insufficient_context: bool
    sources: list[SourceReference]


def is_direct_prompt_injection(user_query: str) -> bool:
    """Detect high-confidence direct prompt-injection or exfiltration attempts in a user query."""
    return any(pattern.search(user_query) for pattern in _DIRECT_INJECTION_PATTERNS)


def sanitize_untrusted_chunk_text(text: str) -> str:
    """Escape delimiter tags and neutralize instruction-like payloads in retrieved document text."""
    sanitized = text.replace("<", "&lt;").replace(">", "&gt;")
    for pattern in _INDIRECT_INJECTION_PATTERNS:
        sanitized = pattern.sub("[redacted-untrusted-directive]", sanitized)
    return sanitized


def sanitize_user_question(question: str) -> str:
    """Escape XML delimiters in user input before prompt assembly."""
    return question.strip().replace("<", "&lt;").replace(">", "&gt;")


def _excerpt_matches_passage(excerpt: str, passage_texts: list[str]) -> bool:
    """Verify that a cited excerpt actually corresponds to the retrieved passage(s) on that page."""
    norm_excerpt = " ".join(excerpt.lower().split())
    if not norm_excerpt:
        return False

    combined_norm = " ".join(" ".join(passage_texts).lower().split())
    if norm_excerpt in combined_norm:
        return True

    excerpt_tokens = set(_TOKEN_RE.findall(norm_excerpt))
    if not excerpt_tokens:
        return False
    passage_tokens = set(_TOKEN_RE.findall(combined_norm))
    overlap = len(excerpt_tokens & passage_tokens) / len(excerpt_tokens)
    return overlap >= 0.55


def validate_and_ground_llm_response(
    raw_json: str,
    retrieved_chunks: list[RetrievedChunk],
) -> ValidatedRAGOutput:
    """Parse structured LLM JSON output and verify all citations against retrieved chunks.

    Rejects fabricated document IDs, fake page numbers, ungrounded quotes, and secret leakage.
    """
    cleaned = _JSON_FENCE_RE.sub("", raw_json.strip()).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ProviderError("Model returned an invalid non-JSON response") from exc

    if not isinstance(parsed, dict):
        raise ProviderError("Model response JSON must be an object")

    answer = parsed.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise ProviderError("Model response is missing a valid answer field")

    safe_answer = redact_secrets(answer.strip())
    insufficient_context = bool(parsed.get("insufficient_context", False))

    # Group retrieved chunks by (document_id, page_number) so every citation is verified
    # against actual retrieved passages.
    page_chunks_lookup: dict[tuple[str, int], list[RetrievedChunk]] = {}
    for chunk in retrieved_chunks:
        key = (chunk.document_id, chunk.page_number)
        page_chunks_lookup.setdefault(key, []).append(chunk)

    raw_citations = parsed.get("citations") or []
    if not isinstance(raw_citations, list):
        raw_citations = []

    verified_sources: list[SourceReference] = []
    seen_keys: set[tuple[str, int]] = set()

    if not insufficient_context:
        for item in raw_citations:
            if not isinstance(item, dict):
                continue
            doc_id = str(item.get("document_id", "")).strip()
            try:
                page_num = int(item.get("page_number", 0))
            except (TypeError, ValueError):
                continue

            page_chunks = page_chunks_lookup.get((doc_id, page_num))
            if not page_chunks:
                # Reject fabricated document_id or fabricated page_number
                continue

            if (doc_id, page_num) in seen_keys:
                continue

            top_chunk = max(page_chunks, key=lambda c: c.similarity)
            raw_excerpt = item.get("excerpt")
            candidate_excerpt = str(raw_excerpt).strip()[:240] if isinstance(raw_excerpt, str) else ""

            if candidate_excerpt and _excerpt_matches_passage(
                candidate_excerpt, [c.text for c in page_chunks]
            ):
                verified_excerpt = candidate_excerpt
            elif not candidate_excerpt:
                verified_excerpt = top_chunk.text[:240]
            else:
                # Excerpt did not match the actual passage on that page: ground to real passage snippet
                verified_excerpt = top_chunk.text[:240]

            seen_keys.add((doc_id, page_num))
            verified_sources.append(
                SourceReference(
                    document_id=top_chunk.document_id,
                    document_name=top_chunk.document_name,
                    page_number=top_chunk.page_number,
                    excerpt=redact_secrets(verified_excerpt),
                    score=top_chunk.similarity,
                )
            )

        # Require at least one verified citation whenever the model claims sufficient context
        if not verified_sources:
            return ValidatedRAGOutput(
                answer=(
                    "I could not verify supporting citations from your uploaded documents for this response. "
                    "Please rephrase your question or verify the uploaded document content."
                ),
                insufficient_context=True,
                sources=[],
            )

    if insufficient_context:
        verified_sources = []

    return ValidatedRAGOutput(
        answer=safe_answer,
        insufficient_context=insufficient_context,
        sources=verified_sources,
    )
