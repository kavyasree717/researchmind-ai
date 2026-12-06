"""add shared, license-tracked public corpus documents

Revision ID: 91d5b6a2c3f4
Revises: 7a2c4d1e8f60
Create Date: 2026-12-03

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "91d5b6a2c3f4"
down_revision: Union[str, Sequence[str], None] = "7a2c4d1e8f60"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.alter_column(
        "documents",
        "user_id",
        existing_type=sa.Uuid(),
        nullable=True,
    )
    op.add_column(
        "documents",
        sa.Column(
            "is_public",
            sa.Boolean(),
            server_default=sa.false(),
            nullable=False,
        ),
    )
    op.add_column(
        "documents",
        sa.Column("source_key", sa.String(length=255), nullable=True),
    )
    op.add_column(
        "documents",
        sa.Column("source_url", sa.Text(), nullable=True),
    )
    op.add_column(
        "documents",
        sa.Column("source_license", sa.String(length=100), nullable=True),
    )
    op.add_column(
        "documents",
        sa.Column("source_license_url", sa.Text(), nullable=True),
    )
    op.add_column(
        "documents",
        sa.Column("source_attribution", sa.Text(), nullable=True),
    )
    op.add_column(
        "documents",
        sa.Column(
            "source_license_verified_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
    )
    op.alter_column("documents", "is_public", server_default=None)
    op.create_index("ix_documents_is_public", "documents", ["is_public"])
    op.create_unique_constraint(
        "uq_documents_source_key",
        "documents",
        ["source_key"],
    )
    op.create_check_constraint(
        "ck_documents_public_corpus_provenance",
        "documents",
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
    )


def downgrade() -> None:
    connection = op.get_bind()
    has_public_documents = connection.execute(
        sa.text("SELECT EXISTS (SELECT 1 FROM documents WHERE is_public)")
    ).scalar()
    if has_public_documents:
        raise RuntimeError(
            "Cannot downgrade while public corpus documents exist; remove "
            "them explicitly before downgrading."
        )

    op.drop_constraint(
        "ck_documents_public_corpus_provenance",
        "documents",
        type_="check",
    )
    op.drop_constraint(
        "uq_documents_source_key",
        "documents",
        type_="unique",
    )
    op.drop_index("ix_documents_is_public", table_name="documents")
    op.drop_column("documents", "source_license_verified_at")
    op.drop_column("documents", "source_attribution")
    op.drop_column("documents", "source_license_url")
    op.drop_column("documents", "source_license")
    op.drop_column("documents", "source_url")
    op.drop_column("documents", "source_key")
    op.drop_column("documents", "is_public")
    op.alter_column(
        "documents",
        "user_id",
        existing_type=sa.Uuid(),
        nullable=False,
    )
