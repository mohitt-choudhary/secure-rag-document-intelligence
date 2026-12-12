from fastapi.testclient import TestClient

from app.rag.vector_store import ChromaVectorStore
from tests.conftest import make_pdf_bytes, make_scanned_pdf_bytes, register_user


def test_health_and_readiness(client: TestClient) -> None:
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"

    ready_resp = client.get("/ready")
    assert ready_resp.status_code == 200
    assert ready_resp.json()["status"] == "ready"
    assert ready_resp.json()["database"] == "ok"
    assert ready_resp.json()["vector_store"] == "ok"


def test_auth_register_login_and_me_flow(client: TestClient) -> None:
    token, user = register_user(client, email="bob@example.com")
    assert user["email"] == "bob@example.com"

    # Duplicate email returns 409
    dup_resp = client.post(
        "/api/auth/register",
        json={"email": "bob@example.com", "full_name": "Bob", "password": "StrongPassword123!"},
    )
    assert dup_resp.status_code == 409

    # Wrong password returns 401
    bad_login = client.post(
        "/api/auth/login",
        json={"email": "bob@example.com", "password": "WrongPassword!"},
    )
    assert bad_login.status_code == 401

    # Valid login returns token
    good_login = client.post(
        "/api/auth/login",
        json={"email": "bob@example.com", "password": "StrongPass123!"},
    )
    assert good_login.status_code == 200
    assert "access_token" in good_login.json()

    # Protected /me endpoint
    assert client.get("/api/auth/me").status_code == 401
    me_resp = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me_resp.status_code == 200
    assert me_resp.json()["email"] == "bob@example.com"


def test_end_to_end_rag_ingestion_retrieval_chat_and_deletion(
    client: TestClient,
    vector_store: ChromaVectorStore,
) -> None:
    token, user = register_user(client)
    headers = {"Authorization": f"Bearer {token}"}

    pdf_bytes = make_pdf_bytes(
        [
            "SolarTech Policy Handbook. Employees receive 20 days of paid annual vacation leave.",
            "Remote work stipend provides 1200 USD per year for ergonomic home office equipment.",
        ]
    )

    upload_resp = client.post(
        "/api/documents/upload",
        headers=headers,
        files={"file": ("handbook.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_resp.status_code == 201, upload_resp.text
    doc = upload_resp.json()
    assert doc["status"] == "completed"
    assert doc["page_count"] == 2
    assert doc["chunk_count"] >= 2
    doc_id = doc["id"]

    # Duplicate upload deduplicates cleanly
    dup_upload = client.post(
        "/api/documents/upload",
        headers=headers,
        files={"file": ("handbook_copy.pdf", pdf_bytes, "application/pdf")},
    )
    assert dup_upload.status_code == 201
    assert dup_upload.json()["id"] == doc_id

    # Verify vector store contains chunks
    assert vector_store.count_document_chunks(user_id=user["id"], document_id=doc_id) >= 2

    # Create chat session and ask grounded question
    sess_resp = client.post(
        "/api/chat/sessions",
        headers=headers,
        json={"title": "Policy QA", "document_id": doc_id},
    )
    assert sess_resp.status_code == 201
    session_id = sess_resp.json()["id"]

    msg_resp = client.post(
        f"/api/chat/sessions/{session_id}/messages",
        headers=headers,
        json={"content": "How many days of paid annual vacation leave do employees receive?"},
    )
    assert msg_resp.status_code == 200, msg_resp.text
    turn = msg_resp.json()
    assistant = turn["assistant_message"]
    assert assistant["insufficient_context"] is False
    assert "20 days" in assistant["content"]
    assert len(assistant["sources"]) >= 1
    assert assistant["sources"][0]["document_id"] == doc_id
    assert assistant["sources"][0]["page_number"] == 1

    # Ask unrelated question -> insufficient_context=True
    missing_resp = client.post(
        f"/api/chat/sessions/{session_id}/messages",
        headers=headers,
        json={"content": "What is the submarine reactor core coolant specification?"},
    )
    assert missing_resp.status_code == 200
    assert missing_resp.json()["assistant_message"]["insufficient_context"] is True
    assert missing_resp.json()["assistant_message"]["sources"] == []

    # Delete document and verify vector cleanup
    del_resp = client.delete(f"/api/documents/{doc_id}", headers=headers)
    assert del_resp.status_code == 204
    assert vector_store.count_document_chunks(user_id=user["id"], document_id=doc_id) == 0
    assert client.get(f"/api/documents/{doc_id}", headers=headers).status_code == 404


def test_scanned_pdf_marks_document_failed_with_clear_status(client: TestClient) -> None:
    token, _user = register_user(client, email="scan@example.com")
    headers = {"Authorization": f"Bearer {token}"}

    scanned_bytes = make_scanned_pdf_bytes()
    upload_resp = client.post(
        "/api/documents/upload",
        headers=headers,
        files={"file": ("scanned.pdf", scanned_bytes, "application/pdf")},
    )
    assert upload_resp.status_code == 201
    doc = upload_resp.json()
    assert doc["status"] == "failed"
    assert "OCR" in (doc["error_message"] or "")

    list_resp = client.get("/api/documents", headers=headers)
    assert list_resp.status_code == 200
    assert list_resp.json()["stats"]["failed"] == 1
