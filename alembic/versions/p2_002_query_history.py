"""save query and answer history"""

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

from alembic import op

revision = "p2_002"
down_revision = "p2_001"


def upgrade() -> None:
    op.create_table(
        "conversations",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
    )
    op.create_table(
        "queries",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "conversation_id",
            sa.Uuid(),
            sa.ForeignKey("conversations.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("prompt_version", sa.String(50), nullable=False),
        sa.Column("pipeline_config", JSONB(), nullable=False),
        sa.Column("evidence_signals", JSONB(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
    )
    op.create_index("ix_queries_conversation_id", "queries", ["conversation_id"])
    op.create_table(
        "answers",
        sa.Column(
            "query_id", sa.Uuid(), sa.ForeignKey("queries.id", ondelete="CASCADE"), primary_key=True
        ),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("abstained", sa.Boolean(), nullable=False),
        sa.Column("claims", JSONB(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("answers")
    op.drop_table("queries")
    op.drop_table("conversations")
