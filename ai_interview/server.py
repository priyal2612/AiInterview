"""The HTTP service (aiohttp).

Host API (server to server, "Authorization: Bearer <AI_INTERVIEW_API_KEY>"):
    POST /v1/interviews                         start one: InterviewRequest -> Launch (201)
    GET  /v1/interviews/{id}                    status
    GET  /v1/interviews/{id}/report             the output (409 not_ready until it is)
    GET  /v1/interviews/{id}/report.pdf         the report as a PDF
    POST /v1/interviews/{id}/cancel             before the candidate joined
    POST /v1/interviews/{id}/reprocess          build the report again from the stored transcript
    GET  /v1/files/{signed token}               a stored file (the links in the output; no API key, they expire)

The candidate (the join link /i/{token} is their only credential):
    GET  /i/{token}                             the interview page
    GET  /i/{token}/info                        what the page needs
    POST /i/{token}/consent                     {"proctoring": bool, "recording": bool, "terms": bool}
    GET  /i/{token}/net?bytes=N, POST           the network check (download N bytes; upload a body)
    GET  /i/{token}/companion                   the phone camera: its link, connected, camera on
    GET  /i/{token}/companion.svg | .jpg        the link as a QR code | the phone's latest picture
    POST /i/{token}/resume                      multipart "file": PDF, DOCX or TXT
    GET  /i/{token}/ws                          the live call (16 kHz PCM up, voice + events down)
    POST /i/{token}/recording?seq=N             the next recording piece (raw body)
    POST /i/{token}/recording/finish
    POST /i/{token}/proctoring                  {"events": [{"kind", "at", "duration_ms"}]}
    GET  /i/{token}/report                      the report, only when the host set candidate_sees_report

The candidate's phone, as a second camera (recruiter interviews with proctoring; its own link, from the QR code):
    GET  /c/{token}                             the phone's page
    POST /c/{token}/hello                       {"camera": bool} every 3 s -> {"status", "end", "snapshot_every_s"}
    POST /c/{token}/snapshot                    a JPEG (raw body)

    python -m ai_interview                      runs it (AI_INTERVIEW_HOST / AI_INTERVIEW_PORT, default 127.0.0.1:8770)
"""

from __future__ import annotations

import argparse
import contextlib
import hmac
import io
import json
import logging
import os
from pathlib import Path
from typing import Any

import aiohttp
import segno
from aiohttp import web
from pydantic import ValidationError

from ai_interview import config, resume, webhooks
from ai_interview import sarvam as sc
from ai_interview.models import InterviewRequest
from ai_interview.service import MAX_PHONE_SHOT_BYTES, InterviewService, NotFound, ServiceError
from ai_interview.storage import make_store

log = logging.getLogger("ai_interview.server")
STATIC = Path(__file__).resolve().parent.parent / "static"
SERVICE = web.AppKey("service", InterviewService)
CONTENT_TYPES = {".webm": "video/webm", ".json": "application/json", ".pdf": "application/pdf",
                 ".txt": "text/plain; charset=utf-8", ".jpg": "image/jpeg"}
NET_MAX_BYTES = 2 * 1024 * 1024
NET_BLOB = os.urandom(NET_MAX_BYTES)  # random, so nothing on the way can compress it
NO_STORE = {"Cache-Control": "no-store"}


def problem(status: int, code: str, message: str, **extra: Any) -> web.Response:
    return web.json_response({"error": {"code": code, "message": message, **extra}}, status=status)


@web.middleware
async def errors(request: web.Request, handler: Any) -> web.StreamResponse:
    try:
        return await handler(request)
    except ServiceError as exc:
        return problem(exc.status, exc.code, str(exc))
    except ValidationError as exc:
        return problem(422, "invalid", "The request isn't valid.",
                       details=[{"field": ".".join(str(p) for p in e["loc"]), "message": e["msg"]}
                                for e in exc.errors()])
    except (resume.ResumeError, webhooks.WebhookError) as exc:
        return problem(400, "bad_request", str(exc))
    except json.JSONDecodeError:
        return problem(400, "bad_json", "The body isn't valid JSON.")
    except web.HTTPException:
        raise
    except Exception:
        log.exception("unhandled error on %s %s", request.method, request.path)
        return problem(500, "internal", "Something went wrong on our side.")


@web.middleware
async def headers(request: web.Request, handler: Any) -> web.StreamResponse:
    response = await handler(request)
    response.headers["X-Content-Type-Options"] = "nosniff"  # a file is only ever what its content type says
    if request.path == "/":  # the console: never framed, never leaks its address
        response.headers["Content-Security-Policy"] = "frame-ancestors 'none'"
        response.headers["Referrer-Policy"] = "no-referrer"
    if request.path.startswith(("/i/", "/c/")) and response.content_type == "text/html":
        # where the page may be embedded (an <iframe> in the host's own site)
        response.headers["Content-Security-Policy"] = (
            f"frame-ancestors {os.environ.get('AI_INTERVIEW_FRAME_ANCESTORS', '*')}")
        response.headers["Referrer-Policy"] = "no-referrer"  # the join link carries the token
    return response


def svc(request: web.Request) -> InterviewService:
    return request.app[SERVICE]


def host_only(request: web.Request) -> None:
    auth = request.headers.get("Authorization", "")
    key = auth[7:] if auth.startswith("Bearer ") else ""
    if not key or not hmac.compare_digest(key, svc(request).cfg.api_key):
        raise ServiceError("A valid API key is needed (Authorization: Bearer ...).", "unauthorized", 401)


# ---- host API ------------------------------------------------------------------------------------------------------

async def create_interview(request: web.Request) -> web.Response:
    host_only(request)
    body = await request.json()
    launch = await svc(request).create(InterviewRequest.model_validate(body))
    return web.json_response(launch.model_dump(), status=201)


async def list_interviews(request: web.Request) -> web.Response:
    host_only(request)
    try:
        limit = max(1, min(int(request.query.get("limit", "100")), 500))
    except ValueError:
        raise ServiceError("limit must be a number.") from None
    return web.json_response({"interviews": await svc(request).list_interviews(limit)}, dumps=_dumps)


async def console(_: web.Request) -> web.FileResponse:
    """The host's console: start interviews, follow them, read reports. It asks for the API key in the browser."""
    return web.FileResponse(STATIC / "console.html", headers={"Cache-Control": "no-store"})


async def interview_status(request: web.Request) -> web.Response:
    host_only(request)
    s = svc(request)
    return web.json_response(s.status_view(await s.get(request.match_info["id"])))


async def interview_report(request: web.Request) -> web.Response:
    host_only(request)
    return web.json_response(await svc(request).output(request.match_info["id"]), dumps=_dumps)


async def interview_report_pdf(request: web.Request) -> web.Response:
    host_only(request)
    s = svc(request)
    record = await s.get(request.match_info["id"])
    if record["status"] != "completed":
        raise ServiceError("The report isn't ready.", "not_ready", 409)
    data = await s.read_file(s.keys(record["id"]).report_pdf)
    return web.Response(body=data, content_type="application/pdf",
                        headers={"Content-Disposition": f'inline; filename="{record["id"]}_report.pdf"'})


async def cancel_interview(request: web.Request) -> web.Response:
    host_only(request)
    return web.json_response(await svc(request).cancel(request.match_info["id"]))


async def reprocess_interview(request: web.Request) -> web.Response:
    host_only(request)
    return web.json_response(await svc(request).reprocess(request.match_info["id"]), status=202)


async def file_download(request: web.Request) -> web.Response:
    s = svc(request)
    key = s.file_key(request.match_info["token"])
    data = await s.read_file(key)
    name = key.rsplit("/", 1)[-1]
    kind = CONTENT_TYPES.get("." + name.rsplit(".", 1)[-1], "application/octet-stream")
    return web.Response(body=data, content_type=kind.split(";")[0],
                        charset="utf-8" if "charset" in kind else None,
                        headers={"Content-Disposition": f'inline; filename="{name}"', "Cache-Control": "private"})


async def health(_: web.Request) -> web.Response:
    return web.json_response({"ok": True})


# ---- the candidate -------------------------------------------------------------------------------------------------

async def page(request: web.Request) -> web.FileResponse:
    await svc(request).by_token(request.match_info["token"])  # 404 for a wrong link
    return web.FileResponse(STATIC / "interview.html", headers={"Cache-Control": "no-store"})


async def page_info(request: web.Request) -> web.Response:
    s = svc(request)
    return web.json_response(s.page_view(await s.by_token(request.match_info["token"])))


async def page_consent(request: web.Request) -> web.Response:
    s = svc(request)
    record = await s.by_token(request.match_info["token"])
    body = await request.json()
    return web.json_response(await s.consent(record, bool(body.get("proctoring")), bool(body.get("recording")),
                                             bool(body.get("terms"))))


async def page_net(request: web.Request) -> web.Response:
    """The network check: a GET downloads `bytes` random bytes (none: a ping); a POST uploads a body."""
    await svc(request).by_token(request.match_info["token"])
    if request.method == "POST":
        size = len(await _read_capped(request, NET_MAX_BYTES))
        return web.json_response({"received": size}, headers=NO_STORE)
    try:
        n = max(0, min(int(request.query.get("bytes", "0")), NET_MAX_BYTES))
    except ValueError:
        n = 0
    return web.Response(body=NET_BLOB[:n], content_type="application/octet-stream", headers=NO_STORE)


async def page_companion(request: web.Request) -> web.Response:
    s = svc(request)
    record = await s.by_token(request.match_info["token"])
    if not s.phone_offered(record):
        raise NotFound("This interview doesn't use a phone camera.")
    return web.json_response(s.phone_view(record), headers=NO_STORE)


async def page_companion_qr(request: web.Request) -> web.Response:
    s = svc(request)
    record = await s.by_token(request.match_info["token"])
    if not s.phone_offered(record):
        raise NotFound("This interview doesn't use a phone camera.")
    buf = io.BytesIO()
    segno.make(s.phone_view(record)["url"], error="m").save(buf, kind="svg", scale=6, border=2, dark="#101418",
                                                           light="#ffffff", xmldecl=False)
    return web.Response(body=buf.getvalue(), content_type="image/svg+xml", headers=NO_STORE)


async def page_companion_picture(request: web.Request) -> web.Response:
    s = svc(request)
    record = await s.by_token(request.match_info["token"])
    return web.Response(body=s.phone_picture(record), content_type="image/jpeg", headers=NO_STORE)


# ---- the candidate's phone ------------------------------------------------------------------------------------------

async def phone_page(request: web.Request) -> web.FileResponse:
    await svc(request).by_companion(request.match_info["token"])  # 404 for a wrong link
    return web.FileResponse(STATIC / "companion.html", headers=NO_STORE)


async def phone_hello(request: web.Request) -> web.Response:
    s = svc(request)
    record = await s.by_companion(request.match_info["token"])
    body = await request.json()
    camera = bool(body.get("camera")) if isinstance(body, dict) else False
    return web.json_response(await s.phone_hello(record, camera), headers=NO_STORE)


async def phone_snapshot(request: web.Request) -> web.Response:
    s = svc(request)
    record = await s.by_companion(request.match_info["token"])
    return web.json_response(await s.phone_snapshot(record, await _read_capped(request, MAX_PHONE_SHOT_BYTES)))


async def _read_capped(request: web.Request, limit: int) -> bytes:
    """The body, refused (413) as soon as it passes `limit` bytes."""
    buf = bytearray()
    async for chunk in request.content.iter_chunked(64 * 1024):
        buf += chunk
        if len(buf) > limit:
            raise ServiceError("Too much data.", "too_large", 413)
    return bytes(buf)


async def page_resume(request: web.Request) -> web.Response:
    s = svc(request)
    record = await s.by_token(request.match_info["token"])
    form = await request.post()
    file = form.get("file")
    if not isinstance(file, web.FileField):
        raise ServiceError("No file received.")
    return web.json_response(await s.upload_resume(record, file.filename, file.file.read()))


async def page_recording(request: web.Request) -> web.Response:
    s = svc(request)
    record = await s.by_token(request.match_info["token"])
    try:
        seq = int(request.query.get("seq", ""))
    except ValueError:
        raise ServiceError("seq (the piece number) is required.") from None
    data = await request.read()
    return web.json_response(await s.put_recording_part(record, seq, data, request.headers.get("Content-Type", "")))


async def page_recording_finish(request: web.Request) -> web.Response:
    s = svc(request)
    return web.json_response(await s.finish_recording(await s.by_token(request.match_info["token"])))


async def page_proctoring(request: web.Request) -> web.Response:
    s = svc(request)
    record = await s.by_token(request.match_info["token"])
    body = await request.json()
    events = body.get("events") if isinstance(body, dict) else None
    if not isinstance(events, list):
        raise ServiceError("events must be a list.")
    return web.json_response(await s.add_proctoring_events(record, events[:200]))


async def page_report(request: web.Request) -> web.Response:
    s = svc(request)
    record = await s.by_token(request.match_info["token"])
    if not record["request"]["candidate_sees_report"]:
        raise NotFound("Your results go to the organisation that invited you.")
    if record["status"] != "completed":
        return web.json_response({"status": record["status"]}, status=202)
    out = await s.output(record["id"])
    keep = ("overall", "readiness", "confidence", "dimensions", "summary", "strengths", "improvements",
            "practice_topics", "recommendation", "improvement_plan", "per_question")
    return web.json_response({"status": "completed", "report": {k: out["report"].get(k) for k in keep},
                              "pdf_url": out["files"].get("report_pdf", {}).get("url")}, dumps=_dumps)


async def page_ws(request: web.Request) -> web.WebSocketResponse:
    s = svc(request)
    record = await s.by_token(request.match_info["token"])
    ws = web.WebSocketResponse(heartbeat=20, max_msg_size=0)
    await ws.prepare(request)
    session = None
    try:
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.BINARY:
                if session is not None:
                    await session.on_audio(msg.data)
            elif msg.type == aiohttp.WSMsgType.TEXT:
                with contextlib.suppress(ValueError):
                    data = json.loads(msg.data)
                    kind = data.get("type")
                    if kind == "start" and session is None:
                        try:
                            session = await s.open_live(record, ws)
                        except ServiceError as exc:
                            await ws.send_json({"type": "error", "message": str(exc), "code": exc.code})
                            await ws.send_json({"type": "end", "reason": exc.code})
                            break
                        session.spawn(session.start(data))
                    elif kind == "playback" and session is not None:
                        await session.on_playback(data)
                    elif kind == "stop" and session is not None:
                        await session.finish("stopped")
    finally:
        if session is not None:
            await session.finish("disconnected")  # a no-op once it has ended; else held for a rejoin
    return ws


def _dumps(obj: Any) -> str:
    return json.dumps(obj, default=str, ensure_ascii=False)


# ---- the app -------------------------------------------------------------------------------------------------------

def make_app(service: InterviewService | None = None, cfg: config.ServiceConfig | None = None) -> web.Application:
    """The service as an aiohttp app. Run it alone (main), or mount it in another aiohttp app:
    parent.add_subapp("/interview", make_app()) with AI_INTERVIEW_PUBLIC_URL ending in /interview."""
    from ai_interview.resume import MAX_BYTES

    app = web.Application(client_max_size=max(MAX_BYTES, 8 * 1024 * 1024) + 1024 * 1024,
                          middlewares=[errors, headers])
    if service is None:
        cfg = cfg or config.ServiceConfig.from_env()
        service = InterviewService(cfg, make_store(cfg.bucket, cfg.gcs_project, cfg.local_store))
    app[SERVICE] = service
    own_http = service.http is None

    async def startup(_: web.Application) -> None:
        if own_http:
            service.http = aiohttp.ClientSession(connector=aiohttp.TCPConnector(keepalive_timeout=120))

    async def cleanup(_: web.Application) -> None:
        for task in list(service.background):
            task.cancel()
        if own_http and service.http is not None:
            await service.http.close()

    app.on_startup.append(startup)
    app.on_cleanup.append(cleanup)
    r = app.router
    r.add_get("/", console)
    r.add_post("/v1/interviews", create_interview)
    r.add_get("/v1/interviews", list_interviews)
    r.add_get("/v1/interviews/{id}", interview_status)
    r.add_get("/v1/interviews/{id}/report", interview_report)
    r.add_get("/v1/interviews/{id}/report.pdf", interview_report_pdf)
    r.add_post("/v1/interviews/{id}/cancel", cancel_interview)
    r.add_post("/v1/interviews/{id}/reprocess", reprocess_interview)
    r.add_get("/v1/files/{token}", file_download)
    r.add_get("/healthz", health)
    r.add_get("/i/{token}", page)
    r.add_get("/i/{token}/info", page_info)
    r.add_post("/i/{token}/consent", page_consent)
    r.add_post("/i/{token}/resume", page_resume)
    r.add_get("/i/{token}/ws", page_ws)
    r.add_post("/i/{token}/recording", page_recording)
    r.add_post("/i/{token}/recording/finish", page_recording_finish)
    r.add_post("/i/{token}/proctoring", page_proctoring)
    r.add_get("/i/{token}/report", page_report)
    r.add_get("/i/{token}/net", page_net)
    r.add_post("/i/{token}/net", page_net)
    r.add_get("/i/{token}/companion", page_companion)
    r.add_get("/i/{token}/companion.svg", page_companion_qr)
    r.add_get("/i/{token}/companion.jpg", page_companion_picture)
    r.add_get("/c/{token}", phone_page)
    r.add_post("/c/{token}/hello", phone_hello)
    r.add_post("/c/{token}/snapshot", phone_snapshot)
    r.add_static("/static", STATIC)
    return app


def main() -> None:
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    files = config.load_env()
    cfg = config.ServiceConfig.from_env()
    p = argparse.ArgumentParser(description="AI Interview service")
    p.add_argument("--host", default=cfg.host)
    p.add_argument("--port", type=int, default=cfg.port)
    a = p.parse_args()
    sc.api_key()  # fail now, not at the first interview
    store = make_store(cfg.bucket, cfg.gcs_project, cfg.local_store)
    log.info("env files: %s", ", ".join(str(f) for f in files) or "none")
    log.info("storage: %s", store.uri(f"{cfg.prefix}/interviews/"))
    try:  # a read-only probe: bad credentials show up now, not at the first interview
        store.exists(f"{cfg.prefix}/interviews/.probe")
    except Exception as exc:
        log.error("storage is not reachable (%s: %s). For GCS run `gcloud auth application-default login`, or set "
                  "AI_INTERVIEW_LOCAL_STORE to a folder.", type(exc).__name__, str(exc)[:200])
    print(f"AI Interview service on http://{a.host}:{a.port}\n"
          f"  console:    http://{a.host}:{a.port}/   (API key: AI_INTERVIEW_API_KEY in AiInterview/.env)\n"
          f"  join links: {cfg.public_url}/i/...")
    web.run_app(make_app(InterviewService(cfg, store)), host=a.host, port=a.port, print=None)


if __name__ == "__main__":
    main()
