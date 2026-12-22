"""Storage backend that keeps files in Postgres (table `storage_blobs`).

Serverless hosts have no persistent disk and each request may land on a new
instance, so audio and documents are kept in the database the app already
has. Meant for small files (a few MB); use S3 for anything bigger.
"""
from __future__ import annotations

from sqlalchemy import text

from voxmind.core.exceptions import NotFoundError


class PostgresBlobStorage:
    async def upload(self, key: str, data: bytes, *, content_type: str | None = None) -> None:
        from voxmind.db.session import AsyncSessionLocal

        async with AsyncSessionLocal() as session:
            await session.execute(
                text(
                    "INSERT INTO storage_blobs (key, data, content_type) VALUES (:k, :d, :c) "
                    "ON CONFLICT (key) DO UPDATE SET data = EXCLUDED.data, content_type = EXCLUDED.content_type"
                ),
                {"k": key, "d": data, "c": content_type},
            )
            await session.commit()

    async def download(self, key: str) -> bytes:
        from voxmind.db.session import AsyncSessionLocal

        async with AsyncSessionLocal() as session:
            row = (
                await session.execute(text("SELECT data FROM storage_blobs WHERE key = :k"), {"k": key})
            ).first()
        if row is None:
            raise NotFoundError("Stored file not found.")
        return bytes(row[0])

    async def delete(self, key: str) -> None:
        from voxmind.db.session import AsyncSessionLocal

        async with AsyncSessionLocal() as session:
            await session.execute(text("DELETE FROM storage_blobs WHERE key = :k"), {"k": key})
            await session.commit()

    async def exists(self, key: str) -> bool:
        from voxmind.db.session import AsyncSessionLocal

        async with AsyncSessionLocal() as session:
            row = (
                await session.execute(text("SELECT 1 FROM storage_blobs WHERE key = :k"), {"k": key})
            ).first()
        return row is not None
