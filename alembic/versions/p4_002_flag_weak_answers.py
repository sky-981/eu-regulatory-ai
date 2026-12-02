"""flag queries with weak evidence"""

import sqlalchemy as sa

from alembic import op

revision = "p4_002"
down_revision = "p4_001"


def upgrade() -> None:
    op.add_column("queries", sa.Column("escalated", sa.Boolean(), nullable=True))


def downgrade() -> None:
    op.drop_column("queries", "escalated")
