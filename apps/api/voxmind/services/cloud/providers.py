"""Cloud providers behind the existing provider interfaces.

* Groq   - Whisper speech-to-text and the chat LLM (OpenAI-compatible API).
* Gemini - text embeddings, truncated to the 384 dimensions the pgvector
           column was created with.

Everything goes through plain `httpx`, so the serverless bundle stays small
(no torch, no transformers, no openai SDK). Secrets are never logged; only
the exception type and HTTP status are.
"""
from __future__ import annotations

import asyncio
import json
import math

import httpx
import structlog

from voxmind.core.config import Settings
from voxmind.core.exceptions import AudioProcessingError, PipelineProcessingError
from voxmind.services.llm.interfaces import ConversationContext, LlmResponse
from voxmind.services.llm.parsing import parse_structured_response
from voxmind.services.llm.prompt import render_context
from voxmind.services.llm.schema import (
    STRUCTURED_RESPONSE_SCHEMA,
    STRUCTURED_RESPONSE_TOOL_NAME,
    SYSTEM_INSTRUCTIONS,
)
from voxmind.services.nlp.interfaces import Entity
from voxmind.services.speech.interfaces import TranscriptionResult, TranscriptSegment

logger = structlog.get_logger(__name__)

_TIMEOUT = httpx.Timeout(55.0, connect=10.0)


async def _post(
    url: str,
    *,
    headers: dict[str, str],
    retries: int = 3,
    **kwargs,
) -> httpx.Response:
    """POST with a small backoff on 429/5xx (free tiers rate-limit)."""
    last: httpx.Response | None = None
    async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
        for attempt in range(retries):
            last = await client.post(url, headers=headers, **kwargs)
            if last.status_code not in (429, 500, 502, 503, 504):
                break
            await asyncio.sleep(min(2 ** attempt, 6))
    assert last is not None
    return last


_PREFERRED_CHAT = [
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "llama-3.1-8b-instant",
]
_PREFERRED_STT = ["whisper-large-v3-turbo", "whisper-large-v3"]
_resolved: dict[str, str] = {}


def _error_text(resp: httpx.Response) -> str:
    try:
        return str(resp.json().get("error", {}).get("message", ""))[:200]
    except Exception:  # noqa: BLE001
        return ""


async def _available_groq_models(settings: Settings) -> list[str]:
    async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
        r = await client.get(
            f"{settings.GROQ_BASE_URL}/models",
            headers={"Authorization": f"Bearer {settings.GROQ_API_KEY}"},
        )
    if r.status_code != 200:
        return []
    return [m.get("id", "") for m in r.json().get("data", [])]


async def _fallback_model(settings: Settings, kind: str, failed: str) -> str | None:
    """When Groq says the configured model is unknown (404), pick one this key can use."""
    try:
        available = await _available_groq_models(settings)
    except httpx.HTTPError:
        return None
    if kind == "stt":
        pool = [m for m in _PREFERRED_STT if m in available] or [m for m in available if "whisper" in m]
    else:
        pool = [m for m in _PREFERRED_CHAT if m in available] or [
            m for m in available if not any(x in m for x in ("whisper", "guard", "tts", "playai", "orpheus"))
        ]
    pool = [m for m in pool if m != failed]
    if pool:
        _resolved[kind] = pool[0]
        logger.info("groq_model_fallback", kind=kind, failed=failed, chosen=pool[0])
        return pool[0]
    return None


def _model(settings: Settings, kind: str) -> str:
    return _resolved.get(kind) or (settings.GROQ_STT_MODEL if kind == "stt" else settings.GROQ_LLM_MODEL)


def sniff_audio(data: bytes) -> tuple[str, str]:
    """(file extension, mime) from magic bytes; Groq wants a sensible filename."""
    head = data[:16]
    if head.startswith(b"RIFF"):
        return "wav", "audio/wav"
    if head.startswith(b"OggS"):
        return "ogg", "audio/ogg"
    if head.startswith(b"fLaC"):
        return "flac", "audio/flac"
    if head.startswith(b"\x1a\x45\xdf\xa3"):
        return "webm", "audio/webm"
    if head[4:8] == b"ftyp":
        return "m4a", "audio/mp4"
    if head.startswith(b"ID3") or head[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"):
        return "mp3", "audio/mpeg"
    return "webm", "audio/webm"


class GroqWhisperProvider:
    """`SpeechToTextProvider` backed by Groq's hosted Whisper."""

    def __init__(self, settings: Settings) -> None:
        self._s = settings

    async def transcribe(
        self, audio_bytes: bytes, *, sample_rate: int = 16000, language: str | None = None
    ) -> TranscriptionResult:
        if not self._s.GROQ_API_KEY:
            raise AudioProcessingError("Speech-to-text is not configured (GROQ_API_KEY is missing).")
        ext, mime = sniff_audio(audio_bytes)
        data = {"model": _model(self._s, "stt"), "response_format": "verbose_json"}
        if language or self._s.WHISPER_LANGUAGE:
            data["language"] = language or self._s.WHISPER_LANGUAGE  # type: ignore[assignment]
        try:
            resp = await _post(
                f"{self._s.GROQ_BASE_URL}/audio/transcriptions",
                headers={"Authorization": f"Bearer {self._s.GROQ_API_KEY}"},
                data=data,
                files={"file": (f"audio.{ext}", audio_bytes, mime)},
            )
        except httpx.HTTPError as exc:
            logger.warning("groq_stt_network_error", error_type=type(exc).__name__)
            raise AudioProcessingError("Speech-to-text service could not be reached.") from exc
        if resp.status_code == 404:
            alt = await _fallback_model(self._s, "stt", data["model"])
            if alt:
                data["model"] = alt
                resp = await _post(
                    f"{self._s.GROQ_BASE_URL}/audio/transcriptions",
                    headers={"Authorization": f"Bearer {self._s.GROQ_API_KEY}"},
                    data=data,
                    files={"file": (f"audio.{ext}", audio_bytes, mime)},
                )
        if resp.status_code != 200:
            logger.warning("groq_stt_failed", status=resp.status_code, detail=_error_text(resp))
            raise AudioProcessingError(f"Speech-to-text failed (HTTP {resp.status_code}).")
        body = resp.json()
        segments = [
            TranscriptSegment(
                start_ms=round(float(seg.get("start", 0)) * 1000),
                end_ms=round(float(seg.get("end", 0)) * 1000),
                text=str(seg.get("text", "")).strip(),
                confidence=(
                    math.exp(seg["avg_logprob"]) if seg.get("avg_logprob") is not None else None
                ),
            )
            for seg in body.get("segments", [])
            if str(seg.get("text", "")).strip()
        ]
        text = str(body.get("text", "")).strip()
        if not segments and text:
            segments = [
                TranscriptSegment(
                    start_ms=0, end_ms=round(float(body.get("duration", 0)) * 1000), text=text
                )
            ]
        return TranscriptionResult(
            text=text,
            segments=segments,
            language=str(body.get("language", language or "en")),
            language_probability=None,
            model_version=f"groq:{_model(self._s, 'stt')}",
        )


class GroqLlmProvider:
    """`LlmProvider` using Groq's OpenAI-compatible chat API with a forced
    function call, so the answer has exactly the same structured shape
    (answer, citations, confidence, evidence_summary) as the other providers."""

    provider_name = "groq"

    def __init__(self, settings: Settings) -> None:
        self._s = settings

    @property
    def model_name(self) -> str:
        return _model(self._s, "llm")

    async def generate(self, context: ConversationContext) -> LlmResponse:
        payload = {
            "model": _model(self._s, "llm"),
            "max_tokens": self._s.LLM_MAX_OUTPUT_TOKENS,
            "messages": [
                {"role": "system", "content": context.system_instructions or SYSTEM_INSTRUCTIONS},
                {"role": "user", "content": render_context(context)},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": STRUCTURED_RESPONSE_TOOL_NAME,
                        "description": "Emit the final structured response.",
                        "parameters": STRUCTURED_RESPONSE_SCHEMA,
                    },
                }
            ],
            "tool_choice": {"type": "function", "function": {"name": STRUCTURED_RESPONSE_TOOL_NAME}},
        }
        try:
            resp = await _post(
                f"{self._s.GROQ_BASE_URL}/chat/completions",
                headers={"Authorization": f"Bearer {self._s.GROQ_API_KEY}"},
                json=payload,
            )
        except httpx.HTTPError as exc:
            logger.warning("groq_llm_network_error", error_type=type(exc).__name__)
            raise PipelineProcessingError("LLM generation failed (network).") from exc
        if resp.status_code == 404:
            alt = await _fallback_model(self._s, "llm", payload["model"])
            if alt:
                payload["model"] = alt
                resp = await _post(
                    f"{self._s.GROQ_BASE_URL}/chat/completions",
                    headers={"Authorization": f"Bearer {self._s.GROQ_API_KEY}"},
                    json=payload,
                )
        if resp.status_code != 200:
            logger.warning("groq_llm_failed", status=resp.status_code, detail=_error_text(resp))
            raise PipelineProcessingError(f"LLM generation failed (Groq HTTP {resp.status_code}).")
        try:
            message = resp.json()["choices"][0]["message"]
            call = message["tool_calls"][0]
            data = json.loads(call["function"]["arguments"])
        except (KeyError, IndexError, ValueError, TypeError) as exc:
            raise PipelineProcessingError("LLM response did not include the expected tool call.") from exc
        return parse_structured_response(data)


async def groq_json(settings: Settings, system: str, user: str) -> dict:
    """One small JSON-mode chat call (used for text emotion and NLP)."""
    if not settings.GROQ_API_KEY:
        raise PipelineProcessingError("LLM is not configured (GROQ_API_KEY is missing).")
    payload = {
        "model": _model(settings, "llm"),
        "temperature": 0,
        "max_tokens": 600,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    try:
        resp = await _post(
            f"{settings.GROQ_BASE_URL}/chat/completions",
            headers={"Authorization": f"Bearer {settings.GROQ_API_KEY}"},
            json=payload,
        )
        if resp.status_code == 404:
            alt = await _fallback_model(settings, "llm", payload["model"])
            if alt:
                payload["model"] = alt
                resp = await _post(
                    f"{settings.GROQ_BASE_URL}/chat/completions",
                    headers={"Authorization": f"Bearer {settings.GROQ_API_KEY}"},
                    json=payload,
                )
    except httpx.HTTPError as exc:
        raise PipelineProcessingError("LLM request failed (network).") from exc
    if resp.status_code != 200:
        logger.warning("groq_json_failed", status=resp.status_code, detail=_error_text(resp))
        raise PipelineProcessingError(f"LLM request failed (Groq HTTP {resp.status_code}).")
    try:
        return json.loads(resp.json()["choices"][0]["message"]["content"])
    except (KeyError, IndexError, ValueError, TypeError) as exc:
        raise PipelineProcessingError("LLM returned unreadable JSON.") from exc


class GeminiEmbeddingProvider:
    """Embeddings from Gemini, cut to EMBEDDING_DIM (384) and L2-normalised so
    cosine search against the existing pgvector column works unchanged."""

    def __init__(self, settings: Settings) -> None:
        self._s = settings

    @property
    def model_id(self) -> str:
        return f"gemini:{self._s.GEMINI_EMBED_MODEL}@{self._s.EMBEDDING_DIM}"

    async def embed_query(self, text: str) -> list[float]:
        return await self.embed(text, task="RETRIEVAL_QUERY")

    async def embed(self, text: str, task: str = "RETRIEVAL_DOCUMENT") -> list[float]:
        if not text.strip():
            raise PipelineProcessingError("Cannot embed empty text.")
        if not self._s.GEMINI_API_KEY:
            raise PipelineProcessingError("Embeddings are not configured (GEMINI_API_KEY is missing).")
        model = self._s.GEMINI_EMBED_MODEL
        try:
            resp = await _post(
                f"{self._s.GEMINI_BASE_URL}/models/{model}:embedContent",
                headers={"x-goog-api-key": self._s.GEMINI_API_KEY},
                json={
                    "model": f"models/{model}",
                    "content": {"parts": [{"text": text[:8000]}]},
                    "outputDimensionality": self._s.EMBEDDING_DIM,
                    "taskType": task,
                },
                retries=4,
            )
        except httpx.HTTPError as exc:
            raise PipelineProcessingError("Embedding request failed (network).") from exc
        if resp.status_code != 200:
            logger.warning("gemini_embed_failed", status=resp.status_code)
            raise PipelineProcessingError(f"Embedding failed (Gemini HTTP {resp.status_code}).")
        values = resp.json().get("embedding", {}).get("values")
        if not values or len(values) != self._s.EMBEDDING_DIM:
            raise PipelineProcessingError("Embedding response had an unexpected size.")
        norm = math.sqrt(sum(v * v for v in values)) or 1.0
        return [v / norm for v in values]


_SENTIMENT_SYSTEM = (
    "You analyse a short text. Reply with JSON only: "
    '{"sentiment_label": "positive"|"neutral"|"negative", "sentiment_score": number 0-1 '
    "(confidence in the label), "
    '"entities": [{"text": string, "label": "PER"|"ORG"|"LOC"|"MISC"}]}. '
    "List only entities that literally appear in the text."
)


class CloudSentiment:
    def __init__(self, label: str, score: float) -> None:
        self.label = label
        self.score = score


class CloudNlpProviders:
    """LLM-based stand-ins for the HF sentiment and NER providers. One call
    serves both, then is cached for the second."""

    def __init__(self, settings: Settings) -> None:
        self._s = settings
        self._last: tuple[str, dict] | None = None

    @property
    def model_id(self) -> str:
        return f"groq:{_model(self._s, 'llm')}"

    async def _run(self, text: str) -> dict:
        if self._last and self._last[0] == text:
            return self._last[1]
        data = await groq_json(self._s, _SENTIMENT_SYSTEM, text[:4000])
        self._last = (text, data)
        return data

    async def analyze(self, text: str) -> CloudSentiment:
        data = await self._run(text)
        label = str(data.get("sentiment_label", "neutral")).lower()
        if label not in {"positive", "neutral", "negative"}:
            label = "neutral"
        try:
            score = min(1.0, max(0.0, float(data.get("sentiment_score", 0.5))))
        except (TypeError, ValueError):
            score = 0.5
        return CloudSentiment(label, score)

    async def extract(self, text: str) -> list[Entity]:
        data = await self._run(text)
        out: list[Entity] = []
        for ent in data.get("entities", []) or []:
            surface = str(ent.get("text", "")).strip()
            start = text.find(surface) if surface else -1
            if start < 0:
                continue  # drop anything the model invented
            out.append(
                Entity(text=surface, label=str(ent.get("label", "MISC"))[:10], start_char=start, end_char=start + len(surface))
            )
        return out


EMOTIONS = ["neutral", "happy", "sad", "angry", "fearful", "surprised", "disgusted"]
_EMOTION_SYSTEM = (
    "You label the emotion expressed by a speaker from the TEXT of what they said (no audio is available). "
    "Reply with JSON only: an object mapping each of these labels to a probability, summing to 1: "
    + ", ".join(EMOTIONS)
    + "."
)


async def text_emotion(settings: Settings, text: str) -> dict[str, float]:
    data = await groq_json(settings, _EMOTION_SYSTEM, text[:2000])
    probs = {}
    for label in EMOTIONS:
        try:
            probs[label] = max(0.0, float(data.get(label, 0.0)))
        except (TypeError, ValueError):
            probs[label] = 0.0
    total = sum(probs.values())
    if total <= 0:
        probs = {l: (1.0 if l == "neutral" else 0.0) for l in EMOTIONS}
        total = 1.0
    return {k: v / total for k, v in probs.items()}
