"""retain source bytes for ingestion"""

import sqlalchemy as sa

from alembic import op

revision = "p1_003"
down_revision = "p1_002"


def upgrade() -> None:
    op.add_column("documents", sa.Column("source_bytes", sa.LargeBinary(), nullable=True))


def downgrade() -> None:
    op.drop_column("documents", "source_bytes")
