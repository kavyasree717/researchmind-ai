
import uuid
from datetime import datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    JSON,
    String,
    Text,
    Uuid,
    UniqueConstraint,
    Integer,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column
from pgvector.sqlalchemy import Vector

from app.database import Base


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint(
            "user_id",
            "content_hash",
            name="uq_documents_user_content_hash",
        ),
        UniqueConstraint(
            "source_key",
            name="uq_documents_source_key",
        ),
        CheckConstraint(
            "("
            "is_public = false AND user_id IS NOT NULL AND source_key IS NULL "
            "AND source_url IS NULL AND source_license IS NULL "
            "AND source_license_url IS NULL AND source_attribution IS NULL "
            "AND source_license_verified_at IS NULL"
            ") OR ("
            "is_public = true AND user_id IS NULL AND session_id IS NULL "
            "AND source_key IS NOT NULL AND source_url IS NOT NULL "
            "AND source_license IS NOT NULL AND source_license_url IS NOT NULL "
            "AND source_attribution IS NOT NULL "
            "AND source_license_verified_at IS NOT NULL"
            ")",
            name="ck_documents_public_corpus_provenance",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        primary_key=True,
        default=uuid.uuid4,
    )

    # Owner of the uploaded document.
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid,
        ForeignKey("users.id"),
        nullable=True,
        index=True,
    )

    # Optional research session associated with this document.
    session_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid,
        ForeignKey("research_sessions.id"),
        nullable=True,
        index=True,
    )

    filename: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    storage_path: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    mime_type: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    file_size: Mapped[int] = mapped_column(
        BigInteger,
        nullable=False,
    )

    status: Mapped[str] = mapped_column(
        String(50),
        default="uploaded",
        nullable=False,
    )

    content_hash: Mapped[str | None] = mapped_column(
        String(128),
        nullable=True,
    )

    is_public: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        nullable=False,
        index=True,
    )

    source_key: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
    )

    source_url: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    source_license: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )

    source_license_url: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    source_attribution: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    source_license_verified_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    document_metadata: Mapped[dict] = mapped_column(
        "metadata",
        JSON,
        default=dict,
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )


class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        primary_key=True,
        default=uuid.uuid4,
    )

    # Parent document from which this chunk was extracted.
    document_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        ForeignKey("documents.id"),
        nullable=False,
        index=True,
    )

    # Position of this chunk within the original document.
    chunk_index: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    content: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    # Page number and other extraction information.
    chunk_metadata: Mapped[dict] = mapped_column(
        "metadata",
        JSON,
        default=dict,
        nullable=False,
    )

    # Semantic embedding used for document retrieval.
    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(384),
        nullable=True,
    )
