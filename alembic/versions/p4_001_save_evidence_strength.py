"""save answer evidence strength"""

import sqlalchemy as sa

from alembic import op

revision = "p4_001"
down_revision = "p3_002"


def upgrade() -> None:
    op.add_column("queries", sa.Column("evidence_strength", sa.Float(), nullable=True))
    op.add_column("queries", sa.Column("citation_support", sa.Boolean(), nullable=True))


def downgrade() -> None:
    op.drop_column("queries", "citation_support")
    op.drop_column("queries", "evidence_strength")
