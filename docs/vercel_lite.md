# Lite deployment on Vercel

The full VoxMind backend needs several GB of ML libraries (PyTorch, Whisper,
wav2vec2, sentence-transformers), Redis, Celery and a worker, which do not fit
a serverless function. For a free live demo, `apps/api/voxmind/lite.py` serves
only the routers that need no ML:

| Included | Left out (full Docker stack only) |
|---|---|
| auth, users, conversations, models, memory, analytics, insights, evaluation, health | audio, voice, emotion, NLP, incongruence, knowledge/RAG |

## Environment variables (Vercel project settings)

| Name | Value |
|---|---|
| `DATABASE_URL` | `postgresql+asyncpg://...` (Neon or any Postgres with pgvector) |
| `JWT_SECRET_KEY` | a long random string |
| `ENV` | `prod` |
| `COOKIE_SECURE` | `true` |
| `COOKIE_SAMESITE` | `lax` |
| `RATE_LIMIT_FAIL_OPEN` | `true` |
| `CORS_ALLOWED_ORIGINS` | `["https://<your-project>.vercel.app"]` |

Run migrations once from a machine that can reach the database:
`cd apps/api && alembic upgrade head`.
