"""The Sarvam APIs the interview uses, on aiohttp only (no SDK). Ported from AICoach/sarvam_interview/sarvam_clients.py.

    Stt         realtime speech to text  wss://api.sarvam.ai/speech-to-text-realtime/ws
                saaras:v4, stream_type=fast, endpointing=vad; 16 kHz mono linear16 in base64 JSON frames (<= 16,000 B)
    Tts         streaming text to speech  wss://api.sarvam.ai/text-to-speech/ws?model=bulbul:v4-flash
                config, then text (<= 500 characters a message) + flush; base64 PCM back; a "final" event per flush
    chat_stream the live interviewer: sarvam-105b-conversations streamed (or GPT with llm="openai"), reasoning off
    chat_json   the report: one JSON object (json_object mode, the schema in the instructions), checked with Pydantic

SARVAM_API_KEY goes only to api.sarvam.ai, OPENAI_API_KEY only to api.openai.com. Nothing anyone says is logged.
"""

from __future__ import annotations

import base64
import contextlib
import dataclasses
import json
import os
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, TypeVar
from urllib.parse import urlencode

import aiohttp
from pydantic import BaseModel, ValidationError

STT_URL = "wss://api.sarvam.ai/speech-to-text-realtime/ws"
TTS_URL = "wss://api.sarvam.ai/text-to-speech/ws"
CHAT_URL = "https://api.sarvam.ai/v1/chat/completions"
OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"
SAMPLE_RATE = 16000  # both directions: mic in, voice out
STT_MAX_FRAME = 16000  # bytes per audio_input frame on stream_type=fast (500 ms)
TTS_MAX_TEXT = 500  # characters per text message
JSON_TIMEOUT = aiohttp.ClientTimeout(total=120)

M = TypeVar("M", bound=BaseModel)


class SarvamError(Exception):
    pass


def api_key() -> str:
    key = os.environ.get("SARVAM_API_KEY", "")
    if not key:
        raise SarvamError("SARVAM_API_KEY is not set (AiInterview/.env)")
    return key


def _env(name: str, default: str) -> str:
    return os.environ.get(f"SARVAM_IV_{name}") or default


@dataclass(frozen=True)
class Settings:
    # speech to text
    stt_model: str = "saaras:v4"
    language: str = "en-IN"  # what the candidate speaks: en-IN, hi-IN, ... or auto
    stt_mode: str = "transcribe"  # transcribe | codemix | translit | verbatim | translate
    silence_ms: int = 800  # VAD: this much silence ends an utterance (Sarvam's default is 1000)
    vad_threshold: float = 0.3
    stt_prompt: str = ""
    keyterms: tuple[str, ...] = field(default_factory=tuple)
    # LLM
    llm: str = "sarvam"  # sarvam | openai
    llm_model: str = "sarvam-105b-conversations"
    openai_model: str = "gpt-6-luna"
    top_p: float = 0.5
    temperature: float | None = None  # None: the provider's default
    max_tokens: int = 400
    # text to speech
    tts_model: str = "bulbul:v4-flash"
    tts_language: str = "en-IN"  # the interviewer speaks English
    speaker: str = "simran_enhi_customer"
    min_buffer_size: int = 50
    max_chunk_length: int = 500
    pace: float = 1.0

    @classmethod
    def from_env(cls) -> Settings:
        d = cls()
        temperature = _env("TEMPERATURE", "")
        return dataclasses.replace(
            d, stt_model=_env("STT_MODEL", d.stt_model), language=_env("LANGUAGE", d.language),
            stt_mode=_env("STT_MODE", d.stt_mode), silence_ms=int(_env("SILENCE_MS", str(d.silence_ms))),
            vad_threshold=float(_env("VAD_THRESHOLD", str(d.vad_threshold))),
            llm=_env("LLM", d.llm), llm_model=_env("LLM_MODEL", d.llm_model),
            openai_model=_env("OPENAI_MODEL", d.openai_model), top_p=float(_env("TOP_P", str(d.top_p))),
            temperature=float(temperature) if temperature else None,
            max_tokens=int(_env("MAX_TOKENS", str(d.max_tokens))), tts_model=_env("TTS_MODEL", d.tts_model),
            speaker=_env("SPEAKER", d.speaker), min_buffer_size=int(_env("MIN_BUFFER", str(d.min_buffer_size))),
            max_chunk_length=int(_env("MAX_CHUNK", str(d.max_chunk_length))), pace=float(_env("PACE", str(d.pace))))

    @property
    def chat_model(self) -> str:
        return f"openai/{self.openai_model}" if self.llm == "openai" else self.llm_model


def _headers() -> dict[str, str]:
    return {"api-subscription-key": api_key()}


# ---- speech to text ------------------------------------------------------------------------------------------------

class Stt:
    """One realtime connection for the whole interview. Sarvam's VAD splits the audio into utterances."""

    def __init__(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        self.ws = ws
        self.bytes_sent = 0

    @classmethod
    async def open(cls, http: aiohttp.ClientSession, s: Settings) -> Stt:
        query: dict[str, Any] = {
            "model": s.stt_model, "language_code": s.language, "mode": s.stt_mode, "stream_type": "fast",
            "endpointing": "vad", "encoding": "linear16", "sample_rate": SAMPLE_RATE,
            "silence_duration_ms": s.silence_ms, "threshold": s.vad_threshold}
        if s.stt_prompt:
            query["prompt"] = s.stt_prompt
        if s.keyterms:
            query["keyterms"] = json.dumps(list(s.keyterms)[:50])
        try:
            ws = await http.ws_connect(f"{STT_URL}?{urlencode(query)}", headers=_headers(), max_msg_size=0)
        except aiohttp.WSServerHandshakeError as exc:
            raise SarvamError(f"speech to text: handshake refused (HTTP {exc.status})") from None
        return cls(ws)

    async def audio(self, pcm: bytes) -> None:
        if self.ws.closed:
            return
        pcm = pcm[: len(pcm) - len(pcm) % 2]
        for i in range(0, len(pcm), STT_MAX_FRAME):
            piece = pcm[i:i + STT_MAX_FRAME]
            await self.ws.send_str(json.dumps({"event": "audio_input", "audio": base64.b64encode(piece).decode()}))
            self.bytes_sent += len(piece)

    async def events(self) -> AsyncIterator[dict[str, Any]]:
        """session.begin, vad.speech_start, vad.speech_end, transcript.partial, transcript.final, session.end, error."""
        async for msg in self.ws:
            if msg.type == aiohttp.WSMsgType.TEXT:
                try:
                    yield json.loads(msg.data)
                except ValueError:
                    continue
            elif msg.type in (aiohttp.WSMsgType.ERROR, aiohttp.WSMsgType.CLOSED):
                break

    async def close(self) -> None:
        if not self.ws.closed:
            with contextlib.suppress(ConnectionError, RuntimeError):
                await self.ws.send_str('{"event": "end"}')
            await self.ws.close()


# ---- text to speech ------------------------------------------------------------------------------------------------

def _pcm(data: bytes) -> bytes:
    """linear16 audio as raw PCM: a WAV header, if Sarvam sends one, is dropped."""
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return data
    i = 12
    while i + 8 <= len(data):
        size = int.from_bytes(data[i + 4:i + 8], "little")
        if data[i:i + 4] == b"data":
            return data[i + 8:i + 8 + size] if size else data[i + 8:]
        i += 8 + size + (size & 1)
    return b""


def text_pieces(text: str, limit: int = TTS_MAX_TEXT) -> list[str]:
    """Text in messages of at most `limit` characters, cut at spaces."""
    pieces = []
    while len(text) > limit:
        cut = text.rfind(" ", 0, limit)
        cut = cut if cut > 0 else limit
        pieces.append(text[:cut])
        text = text[cut:].lstrip()
    if text:
        pieces.append(text)
    return pieces


class Tts:
    """One connection, many replies: text + flush per piece; a "final" event closes each flush."""

    def __init__(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        self.ws = ws
        self._carry = b""

    @classmethod
    async def open(cls, http: aiohttp.ClientSession, s: Settings) -> Tts:
        query = urlencode({"model": s.tts_model, "send_completion_event": "true"})
        try:
            ws = await http.ws_connect(f"{TTS_URL}?{query}", headers=_headers(), max_msg_size=0)
        except aiohttp.WSServerHandshakeError as exc:
            raise SarvamError(f"text to speech: handshake refused (HTTP {exc.status})") from None
        config: dict[str, Any] = {"language_code": s.tts_language, "speaker": s.speaker,
                                  "min_buffer_size": s.min_buffer_size, "max_chunk_length": s.max_chunk_length,
                                  "speech_sample_rate": str(SAMPLE_RATE), "output_audio_codec": "linear16"}
        if s.pace != 1.0:
            config["pace"] = s.pace
        await ws.send_str(json.dumps({"type": "config", "data": config}))
        return cls(ws)

    async def speak(self, text: str) -> None:
        for piece in text_pieces(text):
            await self.ws.send_str(json.dumps({"type": "text", "data": {"text": piece}}))
        await self.ws.send_str('{"type": "flush"}')

    async def ping(self) -> None:
        if not self.ws.closed:
            await self.ws.send_str('{"type": "ping"}')

    async def events(self) -> AsyncIterator[tuple[str, Any]]:
        """("audio", pcm bytes, whole 16-bit samples) | ("final", None) per flush | ("error", data)."""
        async for msg in self.ws:
            if msg.type != aiohttp.WSMsgType.TEXT:
                if msg.type in (aiohttp.WSMsgType.ERROR, aiohttp.WSMsgType.CLOSED):
                    break
                continue
            try:
                m = json.loads(msg.data)
            except ValueError:
                continue
            kind, data = m.get("type"), m.get("data") or {}
            if kind == "audio" and data.get("audio"):
                pcm = self._carry + _pcm(base64.b64decode(data["audio"]))
                cut = len(pcm) - len(pcm) % 2
                self._carry = pcm[cut:]
                if cut:
                    yield "audio", pcm[:cut]
            elif kind == "event" and data.get("event_type") == "final":
                yield "final", None
            elif kind == "error":
                yield "error", data

    async def close(self) -> None:
        if not self.ws.closed:
            await self.ws.close()


# ---- chat: the live interviewer ------------------------------------------------------------------------------------

_REJECTED: dict[str, set[str]] = {}  # per OpenAI model: optional parameters it refused (not sent again)
_OPTIONAL = ("top_p", "reasoning_effort", "temperature")


def _openai_key() -> str:
    key = os.environ.get("OPENAI_API_KEY", "")
    if not key:
        raise SarvamError("OPENAI_API_KEY is not set (AiInterview/.env)")
    return key


def _chat_request(s: Settings, messages: list[dict[str, str]]) -> tuple[str, dict[str, str], dict[str, Any]]:
    if s.llm == "openai":
        body: dict[str, Any] = {"model": s.openai_model, "messages": messages, "stream": True, "top_p": s.top_p,
                                "reasoning_effort": "none", "max_completion_tokens": s.max_tokens,
                                "stream_options": {"include_usage": True}}
        if s.temperature is not None:
            body["temperature"] = s.temperature
        for name in _REJECTED.get(s.openai_model, ()):
            body.pop(name, None)
        return OPENAI_CHAT_URL, {"Authorization": f"Bearer {_openai_key()}"}, body
    body = {"model": s.llm_model, "messages": messages, "stream": True, "top_p": s.top_p,
            "reasoning_effort": None, "max_tokens": s.max_tokens}
    if s.temperature is not None:
        body["temperature"] = s.temperature
    return CHAT_URL, _headers(), body


async def chat_stream(http: aiohttp.ClientSession, s: Settings,
                      messages: list[dict[str, str]]) -> AsyncIterator[tuple[str, Any]]:
    """("content", text delta) | ("reasoning", text) | ("usage", dict) | ("dropped", parameter name)."""
    for _ in range(len(_OPTIONAL) + 1):
        url, headers, body = _chat_request(s, messages)
        r = await http.post(url, json=body, headers=headers)
        if r.status == 400 and s.llm == "openai":
            text = await r.text()
            r.release()
            refused = next((p for p in _OPTIONAL if p in body and (f"'{p}'" in text or f'"{p}"' in text)), None)
            if refused is None:
                raise SarvamError(f"chat ({s.chat_model}): HTTP 400: {text[:300]}")
            _REJECTED.setdefault(s.openai_model, set()).add(refused)
            yield "dropped", refused
            continue
        break
    async with r:
        if r.status != 200:
            raise SarvamError(f"chat ({s.chat_model}): HTTP {r.status}: {(await r.text())[:300]}")
        async for raw in r.content:
            line = raw.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                return
            try:
                chunk = json.loads(data)
            except ValueError:
                continue
            if chunk.get("usage"):
                yield "usage", chunk["usage"]
            choices = chunk.get("choices") or []
            delta = (choices[0].get("delta") or {}) if choices else {}
            if delta.get("reasoning_content"):
                yield "reasoning", delta["reasoning_content"]
            if delta.get("content"):
                yield "content", delta["content"]


# ---- chat: structured answers for the report -----------------------------------------------------------------------

@dataclass
class JsonUsage:
    calls: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0  # the part of prompt_tokens the provider served from its cache (billed lower)
    completion_tokens: int = 0
    failures: int = 0


def _json_object(text: str) -> Any:
    text = (text or "").strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    try:
        return json.loads(text)
    except ValueError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


async def chat_json(http: aiohttp.ClientSession, instructions: str, payload: dict[str, Any], model: type[M], *,
                    llm: str = "sarvam", sarvam_model: str = "sarvam-105b", openai_model: str = "gpt-6-luna",
                    max_tokens: int = 3000, usage: JsonUsage | None = None, attempts: int = 2) -> M:
    """One JSON answer matching `model`. Plain JSON mode with the schema in the instructions (on Sarvam 105B that
    is the mode that never runs away; AICoach/standalone/ai/providers/litellm.py), reasoning off; a reply that
    doesn't validate is asked once more with the error. Raises SarvamError when no valid answer came back."""
    schema = json.dumps(model.model_json_schema(), ensure_ascii=False)
    system = (f"{instructions}\n\nAnswer with one JSON object only, no other text, that matches this JSON schema:"
              f"\n{schema}")
    messages: list[dict[str, str]] = [{"role": "system", "content": system},
                                      {"role": "user", "content": json.dumps(payload, ensure_ascii=False, default=str)}]
    usage = usage if usage is not None else JsonUsage()
    last_error = ""
    for _ in range(max(1, attempts)):
        if llm == "openai":
            url, headers = OPENAI_CHAT_URL, {"Authorization": f"Bearer {_openai_key()}"}
            body: dict[str, Any] = {"model": openai_model, "messages": messages, "max_completion_tokens": max_tokens,
                                    "response_format": {"type": "json_object"}, "reasoning_effort": "low"}
        else:
            url, headers = CHAT_URL, _headers()
            body = {"model": sarvam_model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.2,
                    "reasoning_effort": None, "response_format": {"type": "json_object"}}
        usage.calls += 1
        try:
            async with http.post(url, json=body, headers=headers, timeout=JSON_TIMEOUT) as r:
                if r.status != 200:
                    last_error = f"HTTP {r.status}: {(await r.text())[:200]}"
                    continue
                data = await r.json()
        except (aiohttp.ClientError, TimeoutError) as exc:
            last_error = type(exc).__name__
            continue
        u = data.get("usage") or {}
        usage.prompt_tokens += u.get("prompt_tokens") or 0
        usage.cached_tokens += (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        usage.completion_tokens += u.get("completion_tokens") or 0
        content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        try:
            return model.model_validate(_json_object(content))
        except (ValueError, ValidationError) as exc:
            last_error = f"invalid answer: {str(exc)[:300]}"
            messages = [*messages[:2], {"role": "assistant", "content": content[:4000]},
                        {"role": "user", "content": f"That answer was not valid ({last_error}). Answer again with "
                                                    "one JSON object that matches the schema exactly."}]
    usage.failures += 1
    raise SarvamError(f"chat_json ({model.__name__}): {last_error}")
