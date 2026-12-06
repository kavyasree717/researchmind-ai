import os
from types import SimpleNamespace
from typing import cast
from uuid import uuid4

import pytest
from fastapi import HTTPException
from sqlalchemy.orm import Session

from app.api import documents
from app.models.user import User
from app.services.document_retrieval import (
    document_query_terms,
    hybrid_rank_document_candidates,
)
from app.services.pdf_processor import hash_extracted_content


class MissingDocumentDB:
    def scalar(self, *_args):
        return None


def test_delete_document_requires_owned_document():
    db = MissingDocumentDB()
    with pytest.raises(HTTPException) as exc:
        documents.delete_document(
            uuid4(),
            db=cast(Session, db),
            current_user=cast(User, SimpleNamespace(id=uuid4())),
        )
    assert exc.value.status_code == 404


def test_reindex_document_requires_owned_document():
    db = MissingDocumentDB()
    with pytest.raises(HTTPException) as exc:
        documents.reindex_document(
            uuid4(),
            db=cast(Session, db),
            current_user=cast(User, SimpleNamespace(id=uuid4())),
        )
    assert exc.value.status_code == 404


def test_extracted_text_hash_ignores_pdf_whitespace_and_case_differences():
    first = hash_extracted_content([{"text": "Research   on RAG"}])
    second = hash_extracted_content([{"text": "research on rag"}])
    assert first == second


def test_hybrid_ranking_uses_keywords_and_rejects_irrelevant_candidates():
    semantically_similar = (
        SimpleNamespace(id="chunk-1", content="Vector retrieval systems"),
        SimpleNamespace(filename="semantic.pdf"),
        0.1,
    )
    keyword_match = (
        SimpleNamespace(
            id="chunk-2",
            content="Solar battery chemistry improves electric vehicle range.",
        ),
        SimpleNamespace(filename="keyword.pdf"),
        0.7,
    )
    irrelevant = (
        SimpleNamespace(id="chunk-3", content="A discussion of ancient pottery."),
        SimpleNamespace(filename="irrelevant.pdf"),
        0.6,
    )

    ranked = hybrid_rank_document_candidates(
        "electric vehicle battery chemistry",
        [semantically_similar, keyword_match, irrelevant],
        limit=5,
        minimum_score=0.65,
    )

    assert [row[0].id for row in ranked] == ["chunk-2", "chunk-1"]
    assert ranked[0][4] == 1.0
    assert document_query_terms("How does an EV battery work?") == [
        "electric",
        "vehicle",
        "battery",
        "work",
    ]


@pytest.mark.skipif(
    os.getenv("RESEARCHMIND_RUN_LIVE_DOCUMENT_TESTS") != "1",
    reason="Set RESEARCHMIND_RUN_LIVE_DOCUMENT_TESTS=1 to use the local database.",
)
def test_live_document_upload_search_reindex_and_delete(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    from sqlalchemy import func, select

    from app.api import documents as document_api
    from app.core.security import get_current_user
    from app.database import SessionLocal, engine, get_db
    from app.main import app
    from app.models.document import Document, DocumentChunk
    from app.models.evidence import Evidence
    from app.models.research import ResearchSession

    if engine.url.host not in {"localhost", "127.0.0.1", "::1"}:
        pytest.skip("Live document tests are restricted to a local database.")

    import fitz

    user_id = uuid4()
    session_id = uuid4()
    identifier = user_id.hex
    test_user = User(
        id=user_id,
        username=f"lifecycle_{identifier}",
        email=f"lifecycle_{identifier}@example.invalid",
        hashed_password="integration-test-only",
        is_active=True,
    )
    db = SessionLocal()
    db.add(test_user)
    db.commit()
    try:
        db.add(ResearchSession(
            id=session_id,
            user_id=user_id,
            title="Lifecycle integration test",
            query="electric vehicle battery safety",
            domain="technology",
            status="active",
        ))
        db.commit()
    except Exception:
        db.rollback()
        db.query(User).filter(User.id == user_id).delete()
        db.commit()
        raise
    finally:
        db.close()

    original_overrides = app.dependency_overrides.copy()
    active_user = {"user": SimpleNamespace(id=user_id)}

    def override_db():
        request_db = SessionLocal()
        try:
            yield request_db
        finally:
            request_db.close()

    def override_user():
        return active_user["user"]

    def deterministic_embeddings(texts):
        return [[0.01] * 384 for _ in texts]

    monkeypatch.setattr(document_api, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(document_api, "embed_texts", deterministic_embeddings)
    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_current_user] = override_user

    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text(
        (72, 72),
        "Electric vehicle battery safety requires careful thermal testing.",
    )
    pdf_bytes = pdf.tobytes()
    pdf.close()
    upload = {
        "file": (
            "lifecycle-test.pdf",
            pdf_bytes,
            "application/pdf",
        ),
    }

    try:
        with TestClient(app) as client:
            response = client.post(
                "/documents/upload",
                files=upload,
                data={"session_id": str(session_id)},
            )
            assert response.status_code == 201, response.text
            document_id = response.json()["document_id"]
            storage_path = tmp_path / f"{document_id}.pdf"
            assert storage_path.exists()

            duplicate = client.post(
                "/documents/upload",
                files=upload,
                data={"session_id": str(session_id)},
            )
            assert duplicate.status_code == 409

            search = client.get(
                "/documents/search",
                params={"q": "electric vehicle battery safety"},
            )
            assert search.status_code == 200, search.text
            assert search.json()["results_count"] == 1
            assert "thermal testing" in search.json()["results"][0]["content"]

            with SessionLocal() as verify_db:
                document = verify_db.get(Document, document_id)
                assert document is not None
                old_chunk = verify_db.scalar(
                    select(DocumentChunk).where(
                        DocumentChunk.document_id == document.id
                    )
                )
                assert old_chunk is not None
                old_chunk_id = old_chunk.id
                verify_db.add(Evidence(
                    session_id=session_id,
                    evidence_text=old_chunk.content,
                    evidence_type="document",
                    document_chunk_id=old_chunk_id,
                    evidence_metadata={},
                ))
                verify_db.commit()

            reindex = client.post(f"/documents/{document_id}/reindex")
            assert reindex.status_code == 200, reindex.text
            with SessionLocal() as verify_db:
                document = verify_db.get(Document, document_id)
                assert document.document_metadata["index_version"] == 2
                chunks = verify_db.scalars(
                    select(DocumentChunk).where(
                        DocumentChunk.document_id == document.id
                    )
                ).all()
                assert len(chunks) == 2
                preserved_chunk = verify_db.get(DocumentChunk, old_chunk_id)
                assert preserved_chunk is not None
                assert preserved_chunk.embedding is None
                evidence = verify_db.scalar(
                    select(Evidence).where(
                        Evidence.document_chunk_id == old_chunk_id
                    )
                )
                assert evidence is not None

            active_user["user"] = SimpleNamespace(id=uuid4())
            unauthorized = client.post(
                f"/documents/{document_id}/reindex"
            )
            assert unauthorized.status_code == 404
            unauthorized_delete = client.delete(
                f"/documents/{document_id}"
            )
            assert unauthorized_delete.status_code == 404
            with SessionLocal() as verify_db:
                assert verify_db.get(Document, document_id) is not None

            active_user["user"] = SimpleNamespace(id=user_id)
            deletion = client.delete(f"/documents/{document_id}")
            assert deletion.status_code == 200, deletion.text
            assert deletion.json()["cleanup_pending"] is False
            assert not storage_path.exists()

            with SessionLocal() as verify_db:
                assert verify_db.get(Document, document_id) is None
                assert verify_db.scalar(
                    select(func.count()).select_from(DocumentChunk).where(
                        DocumentChunk.document_id == document_id
                    )
                ) == 0
                assert verify_db.scalar(
                    select(func.count()).select_from(Evidence).where(
                        Evidence.session_id == session_id
                    )
                ) == 0
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(original_overrides)
        with SessionLocal() as cleanup_db:
            document_ids = select(Document.id).where(
                Document.user_id == user_id
            )
            chunk_ids = select(DocumentChunk.id).where(
                DocumentChunk.document_id.in_(document_ids)
            )
            cleanup_db.query(Evidence).filter(
                Evidence.document_chunk_id.in_(chunk_ids)
            ).delete(synchronize_session=False)
            cleanup_db.query(DocumentChunk).filter(
                DocumentChunk.document_id.in_(document_ids)
            ).delete(synchronize_session=False)
            cleanup_db.query(Document).filter(
                Document.user_id == user_id
            ).delete(synchronize_session=False)
            cleanup_db.query(ResearchSession).filter(
                ResearchSession.id == session_id
            ).delete(synchronize_session=False)
            cleanup_db.query(User).filter(User.id == user_id).delete(
                synchronize_session=False
            )
            cleanup_db.commit()
        for path in tmp_path.iterdir():
            if path.is_file():
                path.unlink()
