from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch
from uuid import uuid4

from sqlalchemy.orm import Session

from fastapi import HTTPException

from app.api.rag import AskRequest, ask_question
from app.models.user import User


class FakeResult:
    def __init__(self, rows: list[tuple[Any, Any, float]]):
        self.rows = rows

    def all(self) -> list[tuple[Any, Any, float]]:
        return self.rows


class FakeDatabase:
    def __init__(self, rows=None):
        self.statement = None
        self.rows = rows if rows is not None else [
            (
                SimpleNamespace(
                    id=uuid4(),
                    chunk_metadata={"page_number": 2},
                    content="The document's relevant passage.",
                ),
                SimpleNamespace(
                    filename="research.pdf",
                    source_url=None,
                    source_license=None,
                    source_license_url=None,
                    source_attribution=None,
                    is_public=False,
                ),
                0.1,
            )
        ]

    def execute(
        self,
        statement: Any,
    ) -> FakeResult:
        self.statement = statement
        return FakeResult(self.rows)


def test_rag_passes_question_and_retrieved_context_as_prompt():
    request = AskRequest(question="What does the document say?")
    current_user = SimpleNamespace(id=uuid4())
    db = FakeDatabase()

    with (
        patch("app.api.rag.embed_texts", return_value=[[0.1, 0.2]]),
        patch(
            "app.api.rag.generate_answer",
            return_value="The relevant answer.",
        ) as generate_answer,
    ):
        response = ask_question(
            request=request,
            db=cast(Session, db),
            current_user=cast(User, current_user),
        )

    assert response["answer"] == "The relevant answer."
    prompt = generate_answer.call_args.kwargs["prompt"]
    assert request.question in prompt
    assert "The document's relevant passage." in prompt
    assert "Answer using only the document excerpts" in prompt
    assert "Cite factual statements" in prompt
    compiled = db.statement.compile()
    assert any(
        isinstance(value, float) and abs(value - 0.35) < 1e-8
        for value in compiled.params.values()
    )
    assert any(
        isinstance(value, str) and "%document%" in value
        for value in compiled.params.values()
    )


def test_rag_session_search_includes_shared_uploads():
    session_id = uuid4()
    request = AskRequest(
        question="What does the document say?",
        session_id=session_id,
    )
    db = FakeDatabase()

    with (
        patch("app.api.rag.embed_texts", return_value=[[0.1, 0.2]]),
        patch("app.api.rag.generate_answer", return_value="The answer."),
    ):
        ask_question(
            request=request,
            db=cast(Session, db),
            current_user=cast(User, SimpleNamespace(id=uuid4())),
        )

    sql = str(db.statement)
    assert "documents.session_id IS NULL" in sql
    assert "documents.session_id =" in sql
    assert "documents.is_public" in sql


def test_rag_returns_not_found_when_no_relevant_chunks_remain():
    request = AskRequest(question="What does the document say?")

    with patch("app.api.rag.embed_texts", return_value=[[0.1, 0.2]]):
        try:
            ask_question(
                request=request,
                db=cast(Session, FakeDatabase(rows=[])),
                current_user=cast(User, SimpleNamespace(id=uuid4())),
            )
        except HTTPException as error:
            assert error.status_code == 404
            assert "No relevant document chunks found" in error.detail
        else:
            raise AssertionError("Expected HTTP 404 when no relevant chunks exist")


def test_rag_surfaces_empty_llm_response_as_bad_gateway():
    request = AskRequest(question="What does the document say?")
    current_user = SimpleNamespace(id=uuid4())

    with (
        patch("app.api.rag.embed_texts", return_value=[[0.1, 0.2]]),
        patch("app.api.rag.generate_answer", return_value=None),
    ):
        try:
            ask_question(
                request=request,
                db=cast(Session, FakeDatabase()),
                current_user=cast(User, current_user),
            )
        except HTTPException as error:
            assert error.status_code == 502
            assert error.detail == "The answer service returned no content."
        else:
            raise AssertionError("Expected an HTTP 502 for an empty answer")
