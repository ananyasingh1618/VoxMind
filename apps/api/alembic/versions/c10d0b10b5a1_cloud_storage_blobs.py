"""cloud mode: storage_blobs table

Revision ID: c10d0b10b5a1
Revises: 64108f28672a
Create Date: 2026-12-22 14:00:00
"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "c10d0b10b5a1"
down_revision: str | None = "64108f28672a"
branch_labels: Sequence[str] | None = None
depends_on: Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "storage_blobs",
        sa.Column("key", sa.String(length=600), primary_key=True),
        sa.Column("data", sa.LargeBinary(), nullable=False),
        sa.Column("content_type", sa.String(length=100), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("storage_blobs")
