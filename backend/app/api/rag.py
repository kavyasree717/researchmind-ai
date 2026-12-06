import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.core.security import get_current_user
from app.models.user import User
from app.models.document import Document, DocumentChunk
from app.services.embeddings import embed_texts
from app.services.llm import generate_answer
from app.services.document_scope import (
    document_access_scope,
    document_session_scope,
)
from app.services.document_retrieval import (
    document_query_terms,
    hybrid_rank_document_candidates,
)


router = APIRouter(prefix="/rag", tags=["RAG"])


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    session_id: uuid.UUID | None = None


@router.post("/ask")
def ask_question(
    request: AskRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> dict[str, Any]:
    try:
        # 1. Convert question into an embedding
        query_vector = embed_texts([request.question])[0]

        # 2. Calculate similarity with stored document chunks
        distance = DocumentChunk.embedding.cosine_distance(
            query_vector
        ).label("distance")

        statement = (
            select(
                DocumentChunk,
                Document,
                distance,
            )
            .join(
                Document,
                Document.id == DocumentChunk.document_id,
            )
            .where(
                document_access_scope(current_user.id),
                DocumentChunk.embedding.is_not(None),
            )
        )

        max_distance = 1.0 - float(settings.rag_similarity_threshold)
        lexical_terms = document_query_terms(request.question)
        lexical_match = or_(*[
            DocumentChunk.content.ilike(f"%{term}%")
            for term in lexical_terms
        ]) if lexical_terms else None
        if lexical_match is not None:
            statement = statement.where(
                or_(distance <= max_distance, lexical_match)
            )
        else:
            statement = statement.where(distance <= max_distance)

        session_scope = document_session_scope(request.session_id)
        if session_scope is not None:
            statement = statement.where(session_scope)

        results = db.execute(
            statement.order_by(distance).limit(25)
        ).all()
        document_candidates = [
            (chunk, document, float(chunk_distance))
            for chunk, document, chunk_distance in results
        ]

        ranked_results = hybrid_rank_document_candidates(
            request.question,
            document_candidates,
            limit=5,
            minimum_score=float(settings.rag_similarity_threshold),
        )
        if not ranked_results:
            raise HTTPException(
                status_code=404,
                detail=(
                    "No relevant document chunks found. Upload a PDF or "
                    "ingest a licensed public source."
                ),
            )

        # 3. Build context for the LLM
        context_parts: list[str] = []
        sources: list[dict[str, Any]] = []

        for index, (
            chunk,
            document,
            hybrid_score,
            semantic_score,
            lexical_score,
        ) in enumerate(
            ranked_results, start=1
        ):
            page_number = chunk.chunk_metadata.get("page_number")

            context_parts.append(
                f"""
[Source {index}, Page {page_number}]
Title: {document.filename}
Content:
{chunk.content}
"""
            )

            sources.append({
                "source": index,
                "filename": document.filename,
                "page_number": page_number,
                "similarity": round(hybrid_score, 4),
                "semantic_similarity": round(semantic_score, 4),
                "keyword_relevance": round(lexical_score, 4),
                "url": document.source_url,
                "license": document.source_license,
                "license_url": document.source_license_url,
                "attribution": document.source_attribution,
                "is_public": document.is_public,
            })

        context = "\n\n".join(context_parts)

        # 4. Generate an answer using the retrieved context
        prompt = (
            f"Question: {request.question}\n\n"
            "Answer using only the document excerpts below. "
            "Cite factual statements with the matching [Source N, Page P] "
            "label. If the excerpts do not contain enough information, say so "
            "instead of guessing.\n\n"
            f"{context}"
        )
        answer = generate_answer(prompt=prompt)
        if not answer or not answer.strip():
            raise HTTPException(
                status_code=502,
                detail="The answer service returned no content.",
            )

        # 5. Return answer and source information
        return {
            "question": request.question,
            "answer": answer,
            "sources": sources,
            "chunks_used": len(sources),
        }

    except HTTPException:
        raise

    except Exception as exc:
        print(f"RAG error: {exc}")
        raise HTTPException(
            status_code=500,
            detail="Unable to generate an answer. Check the backend logs.",
        )