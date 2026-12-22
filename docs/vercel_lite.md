# Lite deployment on Vercel

> Set `CLOUD_MODE=false` to get only the model-free routers described here. By default Vercel now runs [cloud mode](cloud_mode.md), which serves every feature through hosted APIs.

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

Tables are created automatically on the first request after deploy (set `RUN_MIGRATIONS=false` to disable).

`DATABASE_URL` may be given exactly as Neon/Vercel provides it (`postgres://...?sslmode=require`); the lite app converts it for the async driver.

The base `dependencies` in `apps/api/pyproject.toml` are the lite set (~150 MB). The ML libraries live in the `ml` extra (`pip install -e ".[ml]"`), which `.[dev]` includes. Vercel installs only the base set. Docker and CI install from `docker-constraints.txt` and are unaffected.
