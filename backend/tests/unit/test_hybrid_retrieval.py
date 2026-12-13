import json

import pytest

from app.core.config import Settings
from app.providers.base import EmbeddingProvider, LLMProvider
from app.rag.chunker import ExtractedPage, SentenceAwareChunker
from app.rag.hybrid import rerank_hybrid_chunks
from app.rag.pipeline import RAGPipeline
from app.rag.vector_store import RetrievedChunk


def _chunk(cid: str, text: str, similarity: float, *, doc_id: str = "doc-1", page: int = 1) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        text=text,
        document_id=doc_id,
        document_name="resume.pdf",
        page_number=page,
        chunk_index=int(cid.split("_c")[-1]) if "_c" in cid else 0,
        similarity=similarity,
    )


def test_hybrid_rerank_recovers_exact_education_chunk_from_low_dense_score() -> None:
    candidates = [
        _chunk("d1_p1_c1", "Skills Programming Languages: Python, Java, SQL, FastAPI.", similarity=0.1631),
        _chunk("d1_p1_c3", "Projects Java MVC Licence Generation and Verification System.", similarity=0.1549),
        _chunk("d1_p1_c0", "Summary Specializing in Agentic AI and full-stack development.", similarity=0.1361),
        _chunk(
            "d1_p1_c6",
            "Tech Stack: Docker Education JIET Group of Institutions — B.Tech, Computer Science | CGPA: 8.64/10",
            similarity=0.1187,
        ),
    ]

    ranked = rerank_hybrid_chunks(
        question="What is my Education Background?",
        candidates=candidates,
        top_k=5,
        similarity_threshold=0.12,
    )

    assert len(ranked) >= 1
    assert ranked[0].chunk_id == "d1_p1_c6"
    assert "JIET Group of Institutions" in ranked[0].text
    # Zero-lexical distractors below semantic certainty threshold are pruned
    assert all(chunk.chunk_id != "d1_p1_c0" for chunk in ranked)


def test_hybrid_rerank_rejects_unrelated_queries_for_insufficient_context() -> None:
    candidates = [
        _chunk("d1_p1_c0", "Summary Specializing in Agentic AI and full-stack development.", similarity=0.06),
        _chunk("d1_p1_c6", "Education JIET Group of Institutions — B.Tech Computer Science.", similarity=0.05),
    ]

    ranked = rerank_hybrid_chunks(
        question="What is the submarine reactor core coolant specification?",
        candidates=candidates,
        top_k=5,
        similarity_threshold=0.12,
    )

    assert ranked == []


def test_sentence_aware_chunker_preserves_single_newline_headings_and_soft_wraps() -> None:
    page_text = (
        "Summary\n"
        "Specializing in Agentic AI and\n"
        "full-stack backend systems.\n"
        "Education\n"
        "JIET Group of Institutions — B.Tech CSE | CGPA: 8.64/10"
    )
    chunker = SentenceAwareChunker(chunk_size=120, chunk_overlap=0)
    chunks = chunker.chunk_pages(
        [ExtractedPage(page_number=1, text=page_text)],
        user_id="user-1",
        document_id="doc-1",
        document_name="resume.pdf",
    )

    assert len(chunks) >= 2
    assert any("Education JIET Group of Institutions" in c.text for c in chunks)
    # Soft wrap ("and\nfull-stack") stays joined into a single coherent sentence
    assert any("Agentic AI and full-stack backend systems." in c.text for c in chunks)


def test_rag_pipeline_aliases_uuids_and_preserves_citation_security() -> None:
    real_doc_id = "3a2299ec-210a-4e35-a905-47639977985b"

    class FakeEmbedder(EmbeddingProvider):
        provider_name = "mock"
        model_name = "mock-emb"
        dimensions = 4

        def embed_texts(self, texts: list[str], *, task_type: str = "document") -> list[list[float]]:
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    class FakeVectorStore:
        def query_user_chunks(self, **_kwargs) -> list[RetrievedChunk]:
            return [_chunk("c1", "Skills: Python, FastAPI, PostgreSQL", 0.42, doc_id=real_doc_id, page=1)]

    class CapturingLLM(LLMProvider):
        provider_name = "mock"
        model_name = "mock-llm"

        def __init__(self, bad_id: bool = False) -> None:
            self.bad_id = bad_id
            self.seen_prompt = ""

        def generate_json(self, *, system_prompt: str, user_prompt: str) -> str:
            self.seen_prompt = user_prompt
            cited_id = "doc-99" if self.bad_id else "doc-1"
            return json.dumps(
                {
                    "answer": "Skills include Python, FastAPI, and PostgreSQL.",
                    "insufficient_context": False,
                    "citations": [
                        {
                            "document_id": cited_id,
                            "document_name": "resume.pdf",
                            "page_number": 1,
                            "excerpt": "Skills: Python, FastAPI, PostgreSQL",
                        }
                    ],
                }
            )

    settings = Settings(_env_file=None, rag_similarity_threshold=0.12)
    llm_ok = CapturingLLM(bad_id=False)
    pipeline_ok = RAGPipeline(
        embedding_provider=FakeEmbedder(),
        llm_provider=llm_ok,
        vector_store=FakeVectorStore(),  # type: ignore[arg-type]
        settings=settings,
    )
    res_ok = pipeline_ok.answer_question(user_id="user-1", question="What are the skills?")
    assert 'document_id="doc-1"' in llm_ok.seen_prompt
    assert real_doc_id not in llm_ok.seen_prompt
    assert res_ok.insufficient_context is False
    assert len(res_ok.sources) == 1
    assert res_ok.sources[0].document_id == real_doc_id

    llm_bad = CapturingLLM(bad_id=True)
    pipeline_bad = RAGPipeline(
        embedding_provider=FakeEmbedder(),
        llm_provider=llm_bad,
        vector_store=FakeVectorStore(),  # type: ignore[arg-type]
        settings=settings,
    )
    res_bad = pipeline_bad.answer_question(user_id="user-1", question="What are the skills?")
    assert res_bad.insufficient_context is True
    assert res_bad.sources == []
