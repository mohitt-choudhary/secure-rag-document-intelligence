from fastapi.testclient import TestClient

from app.api.dependencies import get_embedding_provider
from app.providers.embedding_providers import DeterministicMockEmbeddingProvider
from app.rag.vector_store import ChromaVectorStore
from tests.conftest import make_pdf_bytes, register_user


def test_duplicate_upload_skips_when_vectors_exist_and_reindexes_when_missing(
    client: TestClient,
    vector_store: ChromaVectorStore,
) -> None:
    embed_calls = {"count": 0}

    class CountingEmbedder(DeterministicMockEmbeddingProvider):
        def embed_texts(self, texts: list[str], *, task_type: str = "document") -> list[list[float]]:
            if task_type == "document":
                embed_calls["count"] += 1
            return super().embed_texts(texts, task_type=task_type)

    counting_embedder = CountingEmbedder(dimensions=128)
    client.app.dependency_overrides[get_embedding_provider] = lambda: counting_embedder

    token, user = register_user(client, email="reindex_user@example.com")
    headers = {"Authorization": f"Bearer {token}"}

    pdf_bytes = make_pdf_bytes(
        [
            "Education: JIET Group of Institutions, B.Tech Computer Science and Engineering.",
            "Skills: Python, FastAPI, PostgreSQL, ChromaDB, Docker.",
        ]
    )

    # 1. Initial upload indexes document and creates Chroma vectors
    first = client.post(
        "/api/documents/upload",
        headers=headers,
        files={"file": ("resume.pdf", pdf_bytes, "application/pdf")},
    )
    assert first.status_code == 201, first.text
    doc = first.json()
    doc_id = doc["id"]
    assert doc["status"] == "completed"
    assert doc["vectors_indexed"] is True
    assert doc["indexed_chunk_count"] == doc["chunk_count"]
    assert embed_calls["count"] == 1
    assert vector_store.count_document_chunks(user_id=user["id"], document_id=doc_id) == doc["chunk_count"]

    # 2. Duplicate upload when vectors still exist -> skips ingestion & avoids duplicate chunks
    second = client.post(
        "/api/documents/upload",
        headers=headers,
        files={"file": ("resume_copy.pdf", pdf_bytes, "application/pdf")},
    )
    assert second.status_code == 201, second.text
    second_doc = second.json()
    assert second_doc["id"] == doc_id
    assert second_doc["vectors_indexed"] is True
    assert embed_calls["count"] == 1
    assert vector_store.count_document_chunks(user_id=user["id"], document_id=doc_id) == doc["chunk_count"]

    # 3. Simulate ephemeral /tmp/chroma reset while PostgreSQL retains completed document row
    vector_store.delete_document_chunks(user_id=user["id"], document_id=doc_id)
    assert vector_store.count_document_chunks(user_id=user["id"], document_id=doc_id) == 0

    # Status/details & chat must NOT masquerade empty ChromaDB as a healthy indexed document
    status_resp = client.get(f"/api/documents/{doc_id}/status", headers=headers)
    assert status_resp.status_code == 200
    status_body = status_resp.json()
    assert status_body["status"] == "completed"
    assert status_body["vectors_indexed"] is False
    assert status_body["indexed_chunk_count"] == 0
    assert "missing" in (status_body["error_message"] or "").lower()

    detail_resp = client.get(f"/api/documents/{doc_id}", headers=headers)
    assert detail_resp.status_code == 200
    assert detail_resp.json()["vectors_indexed"] is False

    sess_resp = client.post(
        "/api/chat/sessions",
        headers=headers,
        json={"title": "Reindex Check", "document_id": doc_id},
    )
    assert sess_resp.status_code == 201
    session_id = sess_resp.json()["id"]

    blocked_chat = client.post(
        f"/api/chat/sessions/{session_id}/messages",
        headers=headers,
        json={"content": "What is my education background?"},
    )
    assert blocked_chat.status_code == 422
    assert "missing" in blocked_chat.json()["detail"].lower()

    # Also block unscoped chat when user's completed documents all have 0 ChromaDB vectors
    unscoped_sess = client.post(
        "/api/chat/sessions",
        headers=headers,
        json={"title": "Unscoped Check"},
    )
    assert unscoped_sess.status_code == 201
    blocked_unscoped = client.post(
        f"/api/chat/sessions/{unscoped_sess.json()['id']}/messages",
        headers=headers,
        json={"content": "What are my skills?"},
    )
    assert blocked_unscoped.status_code == 422
    assert "missing" in blocked_unscoped.json()["detail"].lower()

    # 4. Re-uploading the same PDF reindexes under the existing document ID
    reupload = client.post(
        "/api/documents/upload",
        headers=headers,
        files={"file": ("resume.pdf", pdf_bytes, "application/pdf")},
    )
    assert reupload.status_code == 201, reupload.text
    reindexed = reupload.json()
    assert reindexed["id"] == doc_id
    assert reindexed["original_filename"] == doc["original_filename"]
    assert reindexed["status"] == "completed"
    assert reindexed["vectors_indexed"] is True
    assert reindexed["indexed_chunk_count"] == reindexed["chunk_count"]
    assert embed_calls["count"] == 2
    assert vector_store.count_document_chunks(user_id=user["id"], document_id=doc_id) == reindexed["chunk_count"]

    # Chat now succeeds against the existing session with grounded citations
    recovered_chat = client.post(
        f"/api/chat/sessions/{session_id}/messages",
        headers=headers,
        json={"content": "What is the JIET Group of Institutions education engineering degree?"},
    )
    assert recovered_chat.status_code == 200, recovered_chat.text
    assistant = recovered_chat.json()["assistant_message"]
    assert assistant["insufficient_context"] is False
    assert len(assistant["sources"]) >= 1
    assert assistant["sources"][0]["document_id"] == doc_id


def test_missing_vector_detection_and_reindexing_remain_tenant_isolated(
    client: TestClient,
    vector_store: ChromaVectorStore,
) -> None:
    token_a, user_a = register_user(client, email="iso_a@example.com")
    token_b, user_b = register_user(client, email="iso_b@example.com")
    headers_a = {"Authorization": f"Bearer {token_a}"}
    headers_b = {"Authorization": f"Bearer {token_b}"}

    shared_pdf = make_pdf_bytes(["Confidential project delta specification for tenant isolation verification."])

    up_a = client.post(
        "/api/documents/upload",
        headers=headers_a,
        files={"file": ("secret_a.pdf", shared_pdf, "application/pdf")},
    )
    assert up_a.status_code == 201
    doc_a_id = up_a.json()["id"]

    # User B uploading identical PDF gets an independent document ID and independent vectors
    up_b = client.post(
        "/api/documents/upload",
        headers=headers_b,
        files={"file": ("secret_b.pdf", shared_pdf, "application/pdf")},
    )
    assert up_b.status_code == 201
    doc_b_id = up_b.json()["id"]
    assert doc_b_id != doc_a_id

    # Wiping User A's vectors does NOT affect User B, and User B cannot query or read User A's doc
    vector_store.delete_document_chunks(user_id=user_a["id"], document_id=doc_a_id)
    assert vector_store.count_document_chunks(user_id=user_a["id"], document_id=doc_a_id) == 0
    assert vector_store.count_document_chunks(user_id=user_b["id"], document_id=doc_b_id) >= 1

    assert client.get(f"/api/documents/{doc_a_id}/status", headers=headers_b).status_code == 404
    assert client.get(f"/api/documents/{doc_b_id}/status", headers=headers_b).json()["vectors_indexed"] is True

    # User A re-uploading reindexes ONLY User A's document_id
    re_a = client.post(
        "/api/documents/upload",
        headers=headers_a,
        files={"file": ("secret_a.pdf", shared_pdf, "application/pdf")},
    )
    assert re_a.status_code == 201
    assert re_a.json()["id"] == doc_a_id
    assert re_a.json()["vectors_indexed"] is True
    assert vector_store.count_document_chunks(user_id=user_a["id"], document_id=doc_a_id) >= 1
    assert vector_store.count_document_chunks(user_id=user_b["id"], document_id=doc_b_id) >= 1
