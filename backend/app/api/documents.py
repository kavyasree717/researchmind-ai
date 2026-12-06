
import uuid
import logging
from pathlib import Path

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    UploadFile,
    Form,
    status,
)
from sqlalchemy import select
from sqlalchemy.orm import Session

from fastapi import Query

from app.services.embeddings import embed_texts
from app.database import get_db
from app.models.document import Document, DocumentChunk
from app.models.evidence import Evidence
from app.models.research import ResearchSession
from app.models.user import User
from app.core.security import get_current_user
from app.services.pdf_processor import (
    extract_text_from_pdf,
    create_chunks,
    hash_extracted_content,
)
from app.services.document_scope import (
    document_access_scope,
    document_session_scope,
)
from app.config import settings
from app.services.document_retrieval import (
    document_query_terms,
    hybrid_rank_document_candidates,
)
from sqlalchemy import or_
from sqlalchemy.exc import IntegrityError


router = APIRouter(prefix="/documents", tags=["Documents"])
logger = logging.getLogger(__name__)

# Store uploaded PDFs inside the backend folder
UPLOAD_DIR = Path(__file__).resolve().parents[2] / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB


@router.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    session_id: uuid.UUID | None = Form(default=None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    # Validate filename
    if not file.filename or Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed",
        )

    # If a research session is supplied, verify ownership
    if session_id is not None:
        research_session = db.scalar(
            select(ResearchSession).where(
                ResearchSession.id == session_id,
                ResearchSession.user_id == current_user.id,
            )
        )

        if research_session is None:
            raise HTTPException(
                status_code=404,
                detail="Research session not found",
            )

    # Read the uploaded file
    file_bytes = await file.read(MAX_FILE_SIZE + 1)

    if not file_bytes:
        raise HTTPException(status_code=400, detail="Empty PDF file")

    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="PDF must be 20 MB or smaller",
        )

    # Check PDF signature; do not trust only the extension or MIME type
    if not file_bytes.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail="Invalid PDF file",
        )

    # Extract text and create chunks
    try:
       pages = extract_text_from_pdf(file_bytes)
       chunks = create_chunks(pages)
       content_hash = hash_extracted_content(pages)

       duplicate = db.scalar(
           select(Document).where(
               Document.user_id == current_user.id,
               Document.content_hash == content_hash,
           )
       )
       if duplicate is not None:
           raise HTTPException(
               status_code=409,
               detail={
                   "message": "This document's extracted text has already been uploaded.",
                   "document_id": str(duplicate.id),
                   "filename": duplicate.filename,
               },
           )

# Generate one embedding for each chunk
       vectors = embed_texts([
              chunk["content"] for chunk in chunks
])
       if len(vectors) != len(chunks):
           raise ValueError("Embedding count does not match document chunk count.")

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not process PDF: {str(exc)}",
        )

    # Create a unique storage filename
    document_id = uuid.uuid4()
    safe_original_name = Path(file.filename).name
    stored_filename = f"{document_id}.pdf"
    storage_path = UPLOAD_DIR / stored_filename

    # Save the PDF locally
    storage_path.write_bytes(file_bytes)

    try:
        document = Document(
            id=document_id,
            user_id=current_user.id,
            session_id=session_id,
            filename=safe_original_name,
            storage_path=str(storage_path),
            mime_type="application/pdf",
            file_size=len(file_bytes),
            status="processed",
            content_hash=content_hash,
            document_metadata={
                "pages_extracted": len(pages),
                "chunks_created": len(chunks),
                "index_version": 1,
            },
        )

        db.add(document)

        # Save extracted chunks
        for chunk, vector in zip(chunks, vectors):
           db.add(
             DocumentChunk(
               document_id=document_id,
               chunk_index=chunk["chunk_index"],
               content=chunk["content"],
               chunk_metadata={
                "page_number": chunk["page_number"]
            },
            embedding=vector,
        )
    )

        db.commit()

    except Exception as exc:
        db.rollback()

        if storage_path.exists():
            storage_path.unlink()

        if isinstance(exc, IntegrityError):
            raise HTTPException(
                status_code=409,
                detail="This document's extracted text has already been uploaded.",
            ) from exc

        raise HTTPException(
            status_code=500,
            detail="Could not save document to database",
        ) from exc

    return {
        "message": "PDF uploaded and processed successfully",
        "document_id": str(document_id),
        "filename": safe_original_name,
        "pages_extracted": len(pages),
        "chunks_created": len(chunks),
        "status": "processed",
    }


@router.delete("/{document_id}")
def delete_document(
    document_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    document = db.scalar(
        select(Document).where(
            Document.id == document_id,
            Document.user_id == current_user.id,
        )
    )
    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found",
        )

    storage_path = Path(document.storage_path)
    staged_path = storage_path.with_name(
        f"{storage_path.name}.{uuid.uuid4().hex}.deleting"
    )
    staged = False
    try:
        if storage_path.exists():
            storage_path.replace(staged_path)
            staged = True
        db.query(Evidence).filter(
            Evidence.document_chunk_id.in_(
                select(DocumentChunk.id).where(
                    DocumentChunk.document_id == document.id
                )
            )
        ).delete(synchronize_session=False)
        db.query(DocumentChunk).filter(
            DocumentChunk.document_id == document.id
        ).delete(synchronize_session=False)
        db.delete(document)
        db.commit()
    except Exception:
        db.rollback()
        if staged and staged_path.exists():
            staged_path.replace(storage_path)
        raise HTTPException(
            status_code=500,
            detail="Could not delete document",
        )

    cleanup_pending = False
    if staged:
        try:
            staged_path.unlink()
        except OSError:
            cleanup_pending = True
            logger.exception(
                "Document database records deleted but staged file cleanup failed: %s",
                staged_path,
            )

    return {
        "message": "Document deleted successfully",
        "document_id": str(document_id),
        "cleanup_pending": cleanup_pending,
    }


@router.post("/{document_id}/reindex", status_code=status.HTTP_200_OK)
def reindex_document(
    document_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    document = db.scalar(
        select(Document).where(
            Document.id == document_id,
            Document.user_id == current_user.id,
        )
    )
    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found",
        )

    storage_path = Path(document.storage_path)
    if not storage_path.exists():
        raise HTTPException(
            status_code=409,
            detail="The stored PDF is unavailable for reindexing",
        )

    try:
        file_bytes = storage_path.read_bytes()
        pages = extract_text_from_pdf(file_bytes)
        chunks = create_chunks(pages)
        vectors = embed_texts([
            chunk["content"] for chunk in chunks
        ])
        if len(vectors) != len(chunks):
            raise ValueError("Embedding count does not match document chunk count.")

        content_hash = hash_extracted_content(pages)
        duplicate = db.scalar(
            select(Document).where(
                Document.user_id == current_user.id,
                Document.content_hash == content_hash,
                Document.id != document.id,
            )
        )
        if duplicate is not None:
            raise HTTPException(
                status_code=409,
                detail={
                    "message": "Reindexing would duplicate another uploaded document.",
                    "document_id": str(duplicate.id),
                },
            )

        document_chunk_ids = select(DocumentChunk.id).where(
            DocumentChunk.document_id == document.id
        )
        referenced_chunk_ids = select(
            Evidence.document_chunk_id
        ).where(
            Evidence.document_chunk_id.in_(document_chunk_ids)
        )
        db.query(DocumentChunk).filter(
            DocumentChunk.document_id == document.id,
            DocumentChunk.id.in_(referenced_chunk_ids),
        ).update(
            {DocumentChunk.embedding: None},
            synchronize_session=False,
        )
        db.query(DocumentChunk).filter(
            DocumentChunk.document_id == document.id,
            DocumentChunk.id.not_in(referenced_chunk_ids),
        ).delete(synchronize_session=False)

        for chunk, vector in zip(chunks, vectors):
            db.add(DocumentChunk(
                document_id=document.id,
                chunk_index=chunk["chunk_index"],
                content=chunk["content"],
                chunk_metadata={
                    "page_number": chunk["page_number"],
                },
                embedding=vector,
            ))

        document.status = "processed"
        document.content_hash = content_hash
        document.file_size = len(file_bytes)
        document.document_metadata = {
            "pages_extracted": len(pages),
            "chunks_created": len(chunks),
            "index_version": int(
                (document.document_metadata or {}).get("index_version", 1)
            ) + 1,
        }
        db.commit()
    except HTTPException:
        raise
    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Could not reindex document",
        )

    return {
        "message": "Document reindexed successfully",
        "document_id": str(document_id),
        "pages_extracted": len(pages),
        "chunks_created": len(chunks),
        "status": "processed",
    }


@router.get("/search")
def search_documents(
    q: str = Query(min_length=2, max_length=1000),
    session_id: uuid.UUID | None = None,
    limit: int = Query(default=5, ge=1, le=20),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    # Convert the question into an embedding
    query_vector = embed_texts([q])[0]

    # Calculate cosine distance between query and document chunks
    distance = DocumentChunk.embedding.cosine_distance(
        query_vector
    ).label("distance")

    statement = (
        select(DocumentChunk, Document, distance)
        .join(
            Document,
            Document.id == DocumentChunk.document_id
        )
        .where(
            document_access_scope(current_user.id),
            DocumentChunk.embedding.is_not(None),
        )
    )

    # Optionally search only within one research session
    session_scope = document_session_scope(session_id)
    if session_scope is not None:
        statement = statement.where(session_scope)

    max_distance = 1.0 - float(settings.rag_similarity_threshold)
    lexical_terms = document_query_terms(q)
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

    results = db.execute(
        statement.order_by(distance).limit(min(100, max(25, limit * 5)))
    ).all()
    document_candidates = [
        (chunk, document, float(chunk_distance))
        for chunk, document, chunk_distance in results
    ]

    matches = []

    ranked_results = hybrid_rank_document_candidates(
        q,
        document_candidates,
        limit=limit,
        minimum_score=float(settings.rag_similarity_threshold),
    )
    for chunk, document, hybrid_score, semantic_score, lexical_score in ranked_results:
        matches.append({
            "filename": document.filename,
            "chunk_index": chunk.chunk_index,
            "page_number": chunk.chunk_metadata.get("page_number"),
            "content": chunk.content,
            "similarity": round(hybrid_score, 4),
            "semantic_similarity": round(semantic_score, 4),
            "keyword_relevance": round(lexical_score, 4),
            "url": document.source_url,
            "license": document.source_license,
            "license_url": document.source_license_url,
            "attribution": document.source_attribution,
            "is_public": document.is_public,
        })

    return {
        "query": q,
        "results_count": len(matches),
        "results": matches,
    }
