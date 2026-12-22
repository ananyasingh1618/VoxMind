# Cloud mode (full VoxMind on Vercel, free tiers)

`CLOUD_MODE=true` is the default on Vercel (`apps/api/index.py`). Every router is served, and the models that need a GPU or several GB of libraries are replaced by hosted APIs behind the same provider interfaces.

| Feature | Local / Docker | Cloud mode |
|---|---|---|
| Speech to text | faster-whisper | Groq `whisper-large-v3-turbo` |
| Answers (chat, voice, RAG) | Anthropic / OpenAI | Groq `llama-3.3-70b-versatile` |
| Document embeddings | MiniLM (384-d) | Gemini `gemini-embedding-001`, cut to 384-d |
| NLP (sentiment, entities) | HF models | the same Groq LLM, JSON mode (intent and topics stay rule-based) |
| Emotion | wav2vec2 / emotion2vec on the audio | **text-based**: the Groq LLM reads each transcribed turn. Recorded as `cloud-text-*`, not as an acoustic model |
| Incongruence | text sentiment vs acoustic emotion | text sentiment vs the text-based emotion above |
| Speaker diarization | pyannote | not available (reported as `unavailable`) |
| Reranking | cross-encoder | off |
| Spoken replies | local VITS TTS | the browser's `speechSynthesis` |
| File storage | disk / S3 | Postgres table `storage_blobs` |
| Jobs | Celery | run inline in the request |

Limits to know: Vercel request bodies are capped at about 4.5 MB (a few minutes of speech, a mid-sized PDF), and no acoustic emotion or speaker separation runs in this mode. The full pipeline is still available through Docker.

## Environment variables

Everything from [vercel_lite.md](vercel_lite.md) plus:

| Name | Value |
|---|---|
| `GROQ_API_KEY` | free key from console.groq.com (speech to text and answers) |
| `GEMINI_API_KEY` | free key from aistudio.google.com (document embeddings) |

Optional: `GROQ_LLM_MODEL`, `GROQ_STT_MODEL`, `GEMINI_EMBED_MODEL`. Without the keys the app still runs; the features that need them say so instead of inventing output.
