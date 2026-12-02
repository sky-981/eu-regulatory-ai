"""save rewritten search questions"""

import sqlalchemy as sa

from alembic import op

revision = "p3_002"
down_revision = "p3_001"


def upgrade() -> None:
    op.add_column("queries", sa.Column("rewritten_question", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column("queries", "rewritten_question")
