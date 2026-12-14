"""Settings for the service, read from the environment.

The service has its own env file, AiInterview/.env (SARVAM_API_KEY, OPENAI_API_KEY and the AI_INTERVIEW_* settings;
.env.example lists them all). It never overrides a variable already set in the real environment.
AI_INTERVIEW_ENV_FILE (paths separated by the OS path separator) replaces it.
"""

from __future__ import annotations

import logging
import os
import re
import secrets
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # AiInterview/
DEFAULT_ENV_FILES = (ROOT / ".env",)
log = logging.getLogger("ai_interview")


def env_files() -> list[Path]:
    custom = os.environ.get("AI_INTERVIEW_ENV_FILE", "")
    return [Path(p) for p in custom.split(os.pathsep) if p] if custom else list(DEFAULT_ENV_FILES)


def load_env() -> list[Path]:
    """KEY=value lines (comments on their own line). Returns the files read."""
    read = []
    for path in env_files():
        if not path.exists():
            continue
        read.append(path)
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                value = value.strip()
                if value[:1] in ('"', "'"):
                    value = value[1:].split(value[0], 1)[0]  # quoted: taken as written
                else:
                    value = re.split(r"(?:^|\s)#", value, maxsplit=1)[0].strip()  # a trailing comment
                os.environ.setdefault(key.strip(), value)
    return read


def _get(name: str, default: str = "") -> str:
    return os.environ.get(name, "").strip() or default


def _flag(name: str) -> bool:
    return _get(name).lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class ServiceConfig:
    host: str = "127.0.0.1"
    port: int = 8770
    public_url: str = "http://127.0.0.1:8770"  # where candidates open the interview (join links)
    api_key: str = ""  # hosts send it as "Authorization: Bearer <key>"
    webhook_secret: str = ""  # signs webhooks (HMAC-SHA256)
    signing_key: str = ""  # signs file links
    # storage: a GCS bucket; a local folder only for tests and offline runs
    bucket: str = ""
    prefix: str = "ai-interview"
    gcs_project: str = ""
    local_store: str = ""
    # interviews
    join_ttl_hours: int = 72
    recording_grace_s: int = 60  # after the interview, how long to wait for the browser's last recording piece
    # the report's LLM (the live interviewer's is set per interview)
    report_llm: str = "sarvam"  # sarvam | openai
    report_model: str = "sarvam-105b"
    report_openai_model: str = "gpt-6-luna"
    webhook_allow_http: bool = False
    webhook_allow_private: bool = False

    @classmethod
    def from_env(cls) -> ServiceConfig:
        d = cls()
        port = int(_get("AI_INTERVIEW_PORT", str(d.port)))
        host = _get("AI_INTERVIEW_HOST", d.host)
        api_key = _get("AI_INTERVIEW_API_KEY")
        if not api_key:
            api_key = "dev_" + secrets.token_urlsafe(24)
            log.warning("AI_INTERVIEW_API_KEY is not set: using a temporary key for this run: %s", api_key)
        model = _get("AI_INTERVIEW_REPORT_MODEL", d.report_model)
        if model.startswith("sarvam/"):
            model = model.split("/", 1)[1]
        if not model.startswith("sarvam"):
            model = d.report_model  # the report runs on Sarvam
        return cls(
            host=host, port=port, public_url=_get("AI_INTERVIEW_PUBLIC_URL", f"http://{host}:{port}").rstrip("/"),
            api_key=api_key, webhook_secret=_get("AI_INTERVIEW_WEBHOOK_SECRET", api_key),
            signing_key=_get("AI_INTERVIEW_SIGNING_KEY", api_key),
            bucket=_get("AI_INTERVIEW_BUCKET"),
            prefix=_get("AI_INTERVIEW_GCS_PREFIX", d.prefix).strip("/"), gcs_project=_get("AI_INTERVIEW_GCS_PROJECT"),
            local_store=_get("AI_INTERVIEW_LOCAL_STORE"),
            join_ttl_hours=int(_get("AI_INTERVIEW_JOIN_TTL_HOURS", str(d.join_ttl_hours))),
            recording_grace_s=int(_get("AI_INTERVIEW_RECORDING_GRACE_S", str(d.recording_grace_s))),
            report_llm=_get("AI_INTERVIEW_REPORT_LLM", d.report_llm), report_model=model,
            report_openai_model=_get("AI_INTERVIEW_REPORT_OPENAI_MODEL", d.report_openai_model),
            webhook_allow_http=_flag("AI_INTERVIEW_WEBHOOK_ALLOW_HTTP"),
            webhook_allow_private=_flag("AI_INTERVIEW_WEBHOOK_ALLOW_PRIVATE"))
