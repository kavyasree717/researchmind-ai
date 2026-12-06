"""add document lifecycle metadata

Revision ID: 7a2c4d1e8f60
Revises: 41223c25b882
Create Date: 2026-12-02

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "7a2c4d1e8f60"
down_revision: Union[str, Sequence[str], None] = "41223c25b882"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "documents",
        sa.Column("content_hash", sa.String(length=128), nullable=True),
    )
    op.create_index(
        "uq_documents_user_content_hash",
        "documents",
        ["user_id", "content_hash"],
        unique=True,
    )
    op.add_column(
        "documents",
        sa.Column(
            "metadata",
            sa.JSON(),
            nullable=False,
            server_default=sa.text("'{}'::json"),
        ),
    )
    op.alter_column(
        "documents",
        "metadata",
        server_default=None,
    )


def downgrade() -> None:
    op.drop_column("documents", "metadata")
    op.drop_index("uq_documents_user_content_hash", table_name="documents")
    op.drop_column("documents", "content_hash")
