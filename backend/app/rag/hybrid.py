import re
from dataclasses import dataclass

from app.rag.vector_store import RetrievedChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Function words and generic RAG framing words that add noise to lexical matching
_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "according",
        "all",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "been",
        "by",
        "can",
        "could",
        "describe",
        "detail",
        "details",
        "did",
        "do",
        "document",
        "documents",
        "does",
        "explain",
        "file",
        "files",
        "for",
        "from",
        "give",
        "had",
        "has",
        "have",
        "how",
        "i",
        "in",
        "info",
        "information",
        "is",
        "it",
        "its",
        "list",
        "me",
        "mentioned",
        "my",
        "of",
        "on",
        "or",
        "pdf",
        "please",
        "provide",
        "show",
        "some",
        "summarize",
        "summary",
        "tell",
        "that",
        "the",
        "their",
        "there",
        "these",
        "this",
        "those",
        "to",
        "uploaded",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)


@dataclass(frozen=True)
class RankedChunk:
    chunk: RetrievedChunk
    lexical_overlap: float
    hybrid_score: float


def _normalize_token(token: str) -> str:
    """Lightly normalize common English plural/verb suffixes without aggressive stemming."""
    if len(token) > 5 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def extract_query_terms(text: str) -> set[str]:
    """Extract normalized meaningful query tokens excluding stopwords."""
    raw_tokens = _TOKEN_RE.findall(text.lower())
    return {
        _normalize_token(tok)
        for tok in raw_tokens
        if len(tok) >= 2 and tok not in _STOPWORDS
    }


def compute_lexical_overlap(query_terms: set[str], passage_text: str) -> float:
    """Compute fraction of meaningful query terms present in passage text."""
    if not query_terms:
        return 0.0
    passage_tokens = {
        _normalize_token(tok)
        for tok in _TOKEN_RE.findall(passage_text.lower())
        if len(tok) >= 2
    }
    if not passage_tokens:
        return 0.0
    matched = sum(1 for term in query_terms if term in passage_tokens)
    return matched / len(query_terms)


def rerank_hybrid_chunks(
    *,
    question: str,
    candidates: list[RetrievedChunk],
    top_k: int,
    similarity_threshold: float,
    lexical_weight: float = 0.35,
) -> list[RetrievedChunk]:
    """Filter and rerank tenant-scoped vector candidates using dense + lexical hybrid scoring.

    Preserves strict insufficient-context rejection for unrelated queries while recovering
    relevant passages whose dense similarity falls below naive cutoffs on dense or multi-topic pages.
    """
    if not candidates or top_k <= 0:
        return []

    query_terms = extract_query_terms(question)
    lexical_floor = max(0.04, similarity_threshold * 0.4)

    passing: list[RankedChunk] = []
    for chunk in candidates:
        lex = compute_lexical_overlap(query_terms, chunk.text)
        sem = float(chunk.similarity)
        if sem < similarity_threshold and not (lex > 0.0 and sem >= lexical_floor):
            continue
        hybrid = sem + lexical_weight * lex
        passing.append(RankedChunk(chunk=chunk, lexical_overlap=lex, hybrid_score=hybrid))

    if not passing:
        return []

    passing.sort(key=lambda item: (item.hybrid_score, item.chunk.similarity), reverse=True)

    # Prune low-signal distractors when strong lexical + semantic matches exist
    has_lexical_hit = any(item.lexical_overlap > 0.0 for item in passing)
    top_score = passing[0].hybrid_score
    if has_lexical_hit:
        filtered = [
            item
            for item in passing
            if item.lexical_overlap > 0.0
            or item.chunk.similarity >= max(similarity_threshold, 0.22)
            or item.hybrid_score >= top_score * 0.65
        ]
        if filtered:
            passing = filtered

    return [item.chunk for item in passing[:top_k]]
