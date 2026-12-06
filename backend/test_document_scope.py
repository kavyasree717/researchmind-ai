from uuid import uuid4
from types import SimpleNamespace

from sqlalchemy import select

from app.models.document import Document
from app.services.document_scope import document_session_scope
from app.services import research_agent


def test_session_scoped_search_includes_shared_and_session_documents():
    session_id = uuid4()
    statement = select(Document.id).where(
        document_session_scope(session_id)
    )
    sql = str(statement.compile(compile_kwargs={"literal_binds": True}))

    assert "documents.session_id IS NULL" in sql
    assert (
        f"documents.session_id = '{str(session_id).replace('-', '')}'" in sql
    )


def test_search_without_session_keeps_all_owned_documents_in_scope():
    assert document_session_scope(None) is None


class FakeDocumentQuery:
    def __init__(self):
        self.filters = []

    def join(self, *_args):
        return self

    def filter(self, clause):
        self.filters.append(str(clause))
        return self

    def count(self):
        return 1

    def with_entities(self, *_args):
        return self

    def order_by(self, *_args):
        return self

    def limit(self, *_args):
        return self

    def all(self):
        return [
            (
                SimpleNamespace(
                    id=uuid4(),
                    content="Relevant document evidence. " * 8,
                    chunk_metadata={"page_number": 1},
                ),
                SimpleNamespace(
                    id=uuid4(),
                    filename="research.pdf",
                    source_url=None,
                    source_license=None,
                    source_license_url=None,
                    source_attribution=None,
                    is_public=False,
                    source_key=None,
                ),
                0.1,
            )
        ]


class FakeDocumentDatabase:
    def __init__(self):
        self.query_result = FakeDocumentQuery()

    def query(self, *_args):
        return self.query_result


def test_research_agent_retrieves_global_uploads_for_new_sessions(monkeypatch):
    session_id = uuid4()
    database = FakeDocumentDatabase()
    monkeypatch.setattr(
        research_agent,
        "embed_texts",
        lambda _texts: [[0.0] * 384],
    )
    analysis = {
        "requires_web": False,
        "requires_documents": True,
        "needs_latest": False,
        "subject_terms": ["document", "evidence"],
    }

    result = research_agent.run_research(
        query="What does the document report?",
        domain="general",
        user=SimpleNamespace(id=uuid4()),
        db=database,
        use_web=False,
        use_documents=True,
        session_id=session_id,
        analysis_result=analysis,
    )

    assert result["retrieval_metrics"]["documents"]["accepted"] == 1
    assert result["evidence"][0]["source_type"] == "document"
    assert any(
        "documents.session_id IS NULL" in clause
        and "documents.session_id =" in clause
        for clause in database.query_result.filters
    )
    assert any("documents.is_public IS true" in clause
               for clause in database.query_result.filters)
