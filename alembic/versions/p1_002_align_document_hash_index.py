"""align document content hash index

Revision ID: p1_002
Revises: p1_001
Create Date: 2026-07-18 00:00:00.000000
"""

from collections.abc import Sequence

from alembic import op

revision: str = "p1_002"
down_revision: str | Sequence[str] | None = "p1_001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.drop_constraint("documents_content_hash_key", "documents", type_="unique")
    op.drop_index(op.f("ix_documents_content_hash"), table_name="documents")
    op.create_index(op.f("ix_documents_content_hash"), "documents", ["content_hash"], unique=True)


def downgrade() -> None:
    op.drop_index(op.f("ix_documents_content_hash"), table_name="documents")
    op.create_unique_constraint("documents_content_hash_key", "documents", ["content_hash"])
    op.create_index(op.f("ix_documents_content_hash"), "documents", ["content_hash"], unique=False)
