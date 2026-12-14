"""Webhooks to the host: signed, retried, and only to public https addresses (unless allowed for development).

    POST <webhook_url>
    X-AI-Interview-Event: interview.completed
    X-AI-Interview-Signature: t=<unix seconds>,v1=<hex HMAC-SHA256 of "<t>.<raw body>" with the webhook secret>
    {"event": "...", "interview_id": "...", "sent_at": "...", "metadata": {...}, "data": {...}}

Events: interview.started, interview.ended (the call is over; processing starts), interview.completed (the output is
ready: data is the whole output, as GET /v1/interviews/{id}/report returns it), interview.failed.
Hosts check the signature with ai_interview.client.verify_webhook.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import ipaddress
import json
import logging
import socket
import time
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlparse

import aiohttp

log = logging.getLogger("ai_interview.webhooks")
RETRY_DELAYS_S = (0, 2, 10, 30)
TIMEOUT = aiohttp.ClientTimeout(total=15)


class WebhookError(ValueError):
    pass


def sign(secret: str, body: bytes, ts: int | None = None) -> str:
    ts = int(time.time()) if ts is None else ts
    mac = hmac.new(secret.encode(), f"{ts}.".encode() + body, hashlib.sha256).hexdigest()
    return f"t={ts},v1={mac}"


def check_url(url: str, allow_http: bool = False, allow_private: bool = False) -> str:
    """Refuse URLs a webhook must never reach (another scheme, plain http, this machine, private networks)."""
    if not url:
        return url
    p = urlparse(url)
    if p.scheme not in ("https", "http") or not p.hostname:
        raise WebhookError("webhook_url must be an http(s) URL")
    if p.scheme == "http" and not allow_http:
        raise WebhookError("webhook_url must use https (AI_INTERVIEW_WEBHOOK_ALLOW_HTTP=1 allows http in development)")
    if not allow_private:
        try:
            infos = socket.getaddrinfo(p.hostname, p.port or (443 if p.scheme == "https" else 80))
        except OSError:
            raise WebhookError("webhook_url: the host name doesn't resolve") from None
        for info in infos:
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                raise WebhookError("webhook_url points at a private address (AI_INTERVIEW_WEBHOOK_ALLOW_PRIVATE=1 "
                                   "allows it in development)")
    return url


async def send(http: aiohttp.ClientSession, url: str, secret: str, event: str, interview_id: str,
               data: dict[str, Any], metadata: dict[str, str] | None = None) -> bool:
    """Deliver one event; True once the host answered 2xx. Never raises."""
    if not url:
        return False
    body = json.dumps({"event": event, "interview_id": interview_id, "sent_at": datetime.now(UTC).isoformat(),
                       "metadata": metadata or {}, "data": data}, default=str).encode()
    for attempt, delay in enumerate(RETRY_DELAYS_S, start=1):
        if delay:
            await asyncio.sleep(delay)
        headers = {"Content-Type": "application/json", "X-AI-Interview-Event": event,
                   "X-AI-Interview-Signature": sign(secret, body), "User-Agent": "ai-interview-webhooks/1"}
        try:
            async with http.post(url, data=body, headers=headers, timeout=TIMEOUT, allow_redirects=False) as r:
                if 200 <= r.status < 300:
                    log.info("webhook delivered event=%s interview=%s attempt=%s", event, interview_id, attempt)
                    return True
                log.warning("webhook refused event=%s interview=%s status=%s", event, interview_id, r.status)
                if 400 <= r.status < 500 and r.status not in (408, 429):
                    return False
        except (aiohttp.ClientError, TimeoutError) as exc:
            log.warning("webhook failed event=%s interview=%s: %s", event, interview_id, type(exc).__name__)
    return False
