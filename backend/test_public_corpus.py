import os
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy import select

from app.core.security import get_current_user
from app.database import SessionLocal, engine, get_db
from app.models.document import Document, DocumentChunk
from app.services import public_corpus
from app.services.document_scope import document_access_scope


def _valid_record(**overrides):
    record = {
        "provider_id": "europe-pmc-open-access",
        "record_id": "PMC0000001",
        "title": "Open-access research record",
        "source_url": "https://europepmc.org/articles/PMC0000001",
        "license": "CC-BY-4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "attribution": "Authors of the article, Europe PMC record PMC0000001",
        "rights_verified": True,
        "domains": ["scientific_research", "healthcare"],
    }
    record.update(overrides)
    return record


def test_manifest_covers_all_supported_domains():
    manifest = public_corpus.load_public_source_manifest()
    covered_domains = {
        domain
        for source in manifest["sources"]
        for domain in source["domains"]
    }

    assert set(manifest["full_text_license_allowlist"]) == {
        "CC0-1.0",
        "CC-BY-4.0",
        "PDM-1.0",
    }
    from app.services.research_information import CANONICAL_DOMAINS

    assert covered_domains == set(CANONICAL_DOMAINS)


def test_record_validation_requires_verified_per_record_license():
    assert public_corpus.validate_public_document_record(_valid_record())[
        "source_key"
    ] == "europe-pmc-open-access:PMC0000001"

    with pytest.raises(ValueError, match="allowlisted"):
        public_corpus.validate_public_document_record(
            _valid_record(license="CC-BY-NC-SA-4.0")
        )
    with pytest.raises(ValueError, match="rights_verified"):
        public_corpus.validate_public_document_record(
            _valid_record(rights_verified=False)
        )


def test_metadata_only_sources_cannot_be_ingested():
    with pytest.raises(ValueError, match="metadata-only"):
        public_corpus.validate_public_document_record({
            **_valid_record(),
            "provider_id": "openstax-biology-2e",
        })


def test_source_domains_must_be_supported_by_provider():
    with pytest.raises(ValueError, match="not approved"):
        public_corpus.validate_public_document_record(
            _valid_record(domains=["automotive"])
        )


def test_source_url_must_belong_to_approved_provider():
    with pytest.raises(ValueError, match="HTTPS source_url"):
        public_corpus.validate_public_document_record(
            _valid_record(source_url="https://example.com/article")
        )


def test_existing_source_text_is_idempotent_and_changed_text_is_rejected(
    monkeypatch,
):
    record = _valid_record()
    normalized_hash = public_corpus.hash_extracted_content(
        [{"page_number": 1, "text": "Verified source text."}]
    )
    existing = SimpleNamespace(content_hash=normalized_hash)

    class ExistingSourceDB:
        def scalar(self, _statement):
            return existing

    document, created = public_corpus.ingest_public_document(
        ExistingSourceDB(),
        record,
        "Verified source text.",
    )
    assert document is existing
    assert created is False

    with pytest.raises(ValueError, match="different text"):
        public_corpus.ingest_public_document(
            ExistingSourceDB(),
            record,
            "Changed source text.",
        )


def test_ingestion_creates_shared_document_with_license_provenance(monkeypatch):
    class NewSourceDB:
        def __init__(self):
            self.items = []

        def scalar(self, _statement):
            return None

        def add(self, item):
            self.items.append(item)

        def flush(self):
            for item in self.items:
                if isinstance(item, Document) and item.id is None:
                    item.id = uuid4()

    database = NewSourceDB()
    monkeypatch.setattr(
        public_corpus,
        "embed_texts",
        lambda texts: [[0.0] * 384 for _ in texts],
    )
    document, created = public_corpus.ingest_public_document(
        database,
        _valid_record(),
        "This verified open source passage supports a research finding. " * 30,
    )

    chunks = [item for item in database.items if isinstance(item, DocumentChunk)]
    assert created is True
    assert document.user_id is None
    assert document.is_public is True
    assert document.source_license == "CC-BY-4.0"
    assert document.source_attribution == _valid_record()["attribution"]
    assert document.source_license_verified_at is not None
    assert len(chunks) > 1


def test_public_document_access_scope_includes_public_and_private_documents():
    user_id = uuid4()
    statement = select(Document.id).where(document_access_scope(user_id))
    sql = str(statement.compile(compile_kwargs={"literal_binds": True}))

    assert f"documents.user_id = '{user_id.hex}'" in sql
    assert "documents.is_public IS true" in sql


@pytest.mark.skipif(
    os.getenv("RESEARCHMIND_RUN_LIVE_DOCUMENT_TESTS") != "1",
    reason="Set RESEARCHMIND_RUN_LIVE_DOCUMENT_TESTS=1 to use the local database.",
)
def test_live_public_source_is_searchable_but_not_user_deletable(monkeypatch):
    from fastapi.testclient import TestClient

    from app.api import documents as document_api
    from app.main import app
    from app.models.evidence import Evidence

    if engine.url.host not in {"localhost", "127.0.0.1", "::1"}:
        pytest.skip("Live document tests are restricted to a local database.")

    record = _valid_record(record_id=f"live-{uuid4().hex}")
    text = (
        "Verified public research describes how forest canopy carbon storage "
        "changes after restoration. " * 20
    )
    monkeypatch.setattr(
        public_corpus,
        "embed_texts",
        lambda texts: [[0.01] * 384 for _ in texts],
    )
    with SessionLocal() as db:
        document, created = public_corpus.ingest_public_document(
            db,
            record,
            text,
        )
        assert created is True
        document_id = document.id
        source_key = document.source_key
        db.commit()

    user = SimpleNamespace(id=uuid4())
    original_overrides = app.dependency_overrides.copy()

    def override_db():
        request_db = SessionLocal()
        try:
            yield request_db
        finally:
            request_db.close()

    def override_user():
        return user

    monkeypatch.setattr(
        document_api,
        "embed_texts",
        lambda texts: [[0.01] * 384 for _ in texts],
    )
    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_current_user] = override_user
    try:
        with TestClient(app) as client:
            search = client.get(
                "/documents/search",
                params={"q": "forest canopy carbon storage"},
            )
            assert search.status_code == 200, search.text
            result = search.json()["results"][0]
            assert result["is_public"] is True
            assert result["license"] == "CC-BY-4.0"
            assert result["attribution"] == record["attribution"]

            deletion = client.delete(f"/documents/{document_id}")
            assert deletion.status_code == 404
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(original_overrides)
        with SessionLocal() as cleanup_db:
            chunk_ids = select(DocumentChunk.id).where(
                DocumentChunk.document_id == document_id
            )
            cleanup_db.query(Evidence).filter(
                Evidence.document_chunk_id.in_(chunk_ids)
            ).delete(synchronize_session=False)
            cleanup_db.query(DocumentChunk).filter(
                DocumentChunk.document_id == document_id
            ).delete(synchronize_session=False)
            cleanup_db.query(Document).filter(
                Document.source_key == source_key
            ).delete(synchronize_session=False)
            cleanup_db.commit()
