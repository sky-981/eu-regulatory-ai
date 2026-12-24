"""save evaluation runs and question results"""

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

from alembic import op

revision = "p5_001"
down_revision = "p4_002"


def upgrade() -> None:
    op.create_table(
        "eval_runs",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("config", JSONB(), nullable=False),
        sa.Column("summary", JSONB(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
    )
    op.create_table(
        "eval_results",
        sa.Column(
            "run_id", sa.Uuid(), sa.ForeignKey("eval_runs.id", ondelete="CASCADE"), primary_key=True
        ),
        sa.Column("question_id", sa.String(32), primary_key=True),
        sa.Column("metrics", JSONB(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("eval_results")
    op.drop_table("eval_runs")
