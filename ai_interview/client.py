"""The plug-in for a host written in Python (Django, FastAPI, a script, a Celery task...). Standard library only, so
it can be copied into any project on its own.

    from ai_interview.client import AiInterviewClient

    client = AiInterviewClient("https://interview.example.com", api_key="...")
    launch = client.start_interview(role="Python Backend Developer", level="mid-level",
                                    candidate={"ref": "user-42", "name": "Ravi"},
                                    resume_text=resume, webhook_url="https://host.example.com/hooks/ai-interview")
    # send the candidate to launch["join_url"]: a new tab, or
    # <iframe allow="camera; microphone; autoplay; fullscreen">

    client.status(launch["interview_id"])        # {"status": "created" | "in_progress" | "completed" ...}
    client.report(launch["interview_id"])        # the output, once status is "completed"
    client.wait_for_report(launch["interview_id"])   # poll instead of a webhook

    # in the webhook handler:
    event = verify_webhook(raw_body, request.headers["X-AI-Interview-Signature"], secret)
"""

from __future__ import annotations

import hashlib
import hmac
import json
import time
import urllib.error
import urllib.request
from typing import Any


class AiInterviewError(RuntimeError):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(f"{status} {code}: {message}")
        self.status, self.code = status, code


class AiInterviewClient:
    def __init__(self, base_url: str, api_key: str, timeout_s: float = 30) -> None:
        self.base_url, self.api_key, self.timeout_s = base_url.rstrip("/"), api_key, timeout_s

    def _call(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(f"{self.base_url}{path}", data=data, method=method,  # noqa: S310
                                     headers={"Authorization": f"Bearer {self.api_key}",
                                              "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:  # noqa: S310 (the host's own config)
                return json.loads(r.read() or b"null")
        except urllib.error.HTTPError as exc:
            try:
                err = json.loads(exc.read())["error"]
            except (ValueError, KeyError, TypeError):
                err = {"code": "http_error", "message": exc.reason}
            raise AiInterviewError(exc.code, err.get("code", ""), err.get("message", "")) from None

    def start_interview(self, role: str, **options: Any) -> dict[str, Any]:
        """Start an interview. `options`: any field of InterviewRequest (README.md "Input"). Returns the Launch:
        {interview_id, join_url, status, expires_at, status_url, report_url}."""
        return self._call("POST", "/v1/interviews", {"role": role, **options})  # type: ignore[no-any-return]

    def status(self, interview_id: str) -> dict[str, Any]:
        return self._call("GET", f"/v1/interviews/{interview_id}")  # type: ignore[no-any-return]

    def report(self, interview_id: str) -> dict[str, Any]:
        return self._call("GET", f"/v1/interviews/{interview_id}/report")  # type: ignore[no-any-return]

    def cancel(self, interview_id: str) -> dict[str, Any]:
        return self._call("POST", f"/v1/interviews/{interview_id}/cancel")  # type: ignore[no-any-return]

    def wait_for_report(self, interview_id: str, timeout_s: float = 3600, every_s: float = 10) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            status = self.status(interview_id)["status"]
            if status == "completed":
                return self.report(interview_id)
            if status in ("failed", "cancelled", "expired"):
                raise AiInterviewError(409, status, f"The interview is {status}.")
            time.sleep(every_s)
        raise TimeoutError(f"No report for {interview_id} within {timeout_s} s")


def verify_webhook(body: bytes, signature: str, secret: str, tolerance_s: int = 300) -> dict[str, Any]:
    """The webhook's event, after checking its signature (X-AI-Interview-Signature: t=...,v1=...). Raises
    ValueError when it doesn't match or is older than `tolerance_s`."""
    parts = dict(p.split("=", 1) for p in signature.split(",") if "=" in p)
    try:
        ts = int(parts["t"])
    except (KeyError, ValueError):
        raise ValueError("bad signature header") from None
    good = hmac.new(secret.encode(), f"{ts}.".encode() + body, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(good, parts.get("v1", "")):
        raise ValueError("signature mismatch")
    if abs(time.time() - ts) > tolerance_s:
        raise ValueError("signature too old")
    return json.loads(body)  # type: ignore[no-any-return]
