"""InterviewService: the interviews this service runs, from the host's request to the finished output.

    create(request)            -> Launch (interview_id, join_url, ...)   the plug-in point (POST /v1/interviews)
    join(token)                -> the record, for the candidate's page
    consent / upload_resume / put_recording_part / finish_recording / add_proctoring_events   from the page
    live_ended(session)        the call is over: the pipeline runs in the background:
        transcript.json/.txt -> proctoring.json/.pdf -> report (LLM) -> report.json/.pdf -> recording.webm (composed)
        -> webhook interview.completed with the output
    output(id)                 report.json with fresh signed links to every file

Status: created -> in_progress (-> interrupted while a dropped candidate may rejoin) -> processing -> completed
(or failed, cancelled, expired). The record (interview.json) is saved to the bucket at every change, so a restart
keeps every interview; only a call in progress is lost with the process.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import secrets
import time
from datetime import UTC, datetime, timedelta
from typing import Any

import aiohttp

from ai_interview import costs, proctoring, webhooks
from ai_interview import resume as resume_mod
from ai_interview.config import ServiceConfig
from ai_interview.live import LiveSession
from ai_interview.live import averages as live_averages
from ai_interview.models import InterviewRequest, Launch
from ai_interview.report import pdf as report_pdf
from ai_interview.report import pipeline
from ai_interview.storage import Keys, Store, folder_name

log = logging.getLogger("ai_interview.service")
RESUME_GRACE_S = 120  # a dropped candidate may rejoin within this
MAX_PART_BYTES = 8 * 1024 * 1024
MAX_RECORDING_BYTES = 600 * 1024 * 1024
RECORDING_TYPES = ("video/webm", "video/mp4")  # a piece's content type is only ever one of these
MAX_RESUME_UPLOADS = 5
# the phone as a second camera (recruiter interviews with proctoring): it checks in every few seconds and sends a
# picture of the laptop and hands, kept only while the interview runs
PHONE_SEEN_S = 10  # counts as connected when it checked in this recently (it does every 3 s)
PHONE_GAP_S = 15  # a longer silence while the interview runs is a "second_camera_off" proctoring signal
PHONE_SHOT_EVERY_S = 10  # during the interview: one stored picture per this
PHONE_PREVIEW_EVERY_S = 2  # before it: a preview for the laptop, never stored
MAX_PHONE_SHOT_BYTES = 400 * 1024
MAX_PHONE_SHOTS = 600
FILE_LINK_S = 3600
OUTPUT_VERSION = "ai-interview-output/1"


class ServiceError(Exception):
    status = 400

    def __init__(self, message: str, code: str = "bad_request", status: int | None = None) -> None:
        super().__init__(message)
        self.code = code
        if status is not None:
            self.status = status


class NotFound(ServiceError):
    status = 404

    def __init__(self, message: str = "No such interview.") -> None:
        super().__init__(message, "not_found")


class Conflict(ServiceError):
    status = 409


def utcnow() -> datetime:
    return datetime.now(UTC)


def iso(dt: datetime | None) -> str | None:
    return dt.isoformat(timespec="seconds") if dt else None


def _hash(secret: str) -> str:
    return hashlib.sha256(secret.encode()).hexdigest()


class InterviewService:
    def __init__(self, cfg: ServiceConfig, store: Store, http: aiohttp.ClientSession | None = None) -> None:
        self.cfg, self.store = cfg, store
        self.http: aiohttp.ClientSession | None = http
        self.records: dict[str, dict[str, Any]] = {}
        self.folders: dict[str, str] = {}  # interview id -> its folder's name
        self.locks: dict[str, asyncio.Lock] = {}
        self.live: dict[str, LiveSession] = {}  # interview id -> the connected (or dropped, held) session
        self.drop_timers: dict[str, asyncio.Task[None]] = {}
        self.events: dict[str, list[dict[str, Any]]] = {}  # proctoring events, saved with the record's changes
        self.background: set[asyncio.Task[Any]] = set()
        self.phones: dict[str, dict[str, Any]] = {}  # interview id -> the phone camera's state (in memory)
        self.now = time.monotonic  # replaceable in tests

    # ---- plumbing ---------------------------------------------------------------------------------------------------

    def keys(self, interview_id: str) -> Keys:
        return Keys(self.cfg.prefix, self.folders.get(interview_id, interview_id))

    def _pointer(self, interview_id: str) -> str:
        """A small object naming the interview's folder, so an id (from a link or the API) finds it."""
        return f"{self.cfg.prefix}/ids/{interview_id}" if self.cfg.prefix else f"ids/{interview_id}"

    async def _folder(self, interview_id: str) -> None:
        if interview_id in self.folders:
            return
        try:
            folder = (await asyncio.to_thread(self.store.read, self._pointer(interview_id))).decode().strip()
        except FileNotFoundError:
            folder = interview_id  # made before folders had names
        self.folders[interview_id] = folder

    def lock(self, interview_id: str) -> asyncio.Lock:
        return self.locks.setdefault(interview_id, asyncio.Lock())

    def spawn(self, coro: Any) -> asyncio.Task[Any]:
        task = asyncio.create_task(coro)
        self.background.add(task)
        task.add_done_callback(self.background.discard)
        return task

    async def _write(self, key: str, data: bytes, content_type: str) -> None:
        await asyncio.to_thread(self.store.write, key, data, content_type)

    async def _write_json(self, key: str, obj: Any) -> None:
        await self._write(key, json.dumps(obj, indent=2, default=str, ensure_ascii=False).encode(), "application/json")

    async def _read_json(self, key: str) -> Any:
        return json.loads(await asyncio.to_thread(self.store.read, key))

    async def save(self, record: dict[str, Any]) -> None:
        record["updated_at"] = iso(utcnow())
        self.records[record["id"]] = record
        await self._write_json(self.keys(record["id"]).record, record)

    async def get(self, interview_id: str) -> dict[str, Any]:
        if not interview_id.startswith("iv_") or not interview_id[3:].isalnum():
            raise NotFound()
        record = self.records.get(interview_id)
        if record is None:
            await self._folder(interview_id)
            try:
                record = await self._read_json(self.keys(interview_id).record)
            except FileNotFoundError:
                raise NotFound() from None
            self.records[interview_id] = record
        if record["status"] == "created" and record["expires_at"] < iso(utcnow()):
            record["status"] = "expired"
            await self.save(record)
        return record

    async def list_interviews(self, limit: int = 100) -> list[dict[str, Any]]:
        """The newest interviews first, as status views. Reads one small pointer per interview (ids/), then the
        records it hasn't cached yet."""
        keys = await asyncio.to_thread(self.store.list, self._pointer(""))
        sem = asyncio.Semaphore(8)

        async def one(interview_id: str) -> dict[str, Any] | None:
            async with sem:
                try:
                    return await self.get(interview_id)
                except NotFound:
                    return None

        found = await asyncio.gather(*(one(k.rsplit("/", 1)[-1]) for k in keys))
        records = sorted((r for r in found if r), key=lambda r: (r["created_at"], r.get("created_ts", 0)), reverse=True)
        return [self.status_view(r) for r in records[:limit]]

    # ---- the plug-in point ------------------------------------------------------------------------------------------

    async def create(self, request: InterviewRequest) -> Launch:
        webhooks.check_url(request.webhook_url, self.cfg.webhook_allow_http, self.cfg.webhook_allow_private)
        interview_id = "iv_" + secrets.token_hex(8)
        secret = secrets.token_urlsafe(24)
        created = utcnow()
        req = request.model_dump()
        resume_text, removed = resume_mod.prepare(req.pop("resume_text", "")) if request.resume_text else ("", 0)
        folder = folder_name(interview_id, request.candidate.name, request.company, request.mock,
                             created.strftime("%Y-%m-%d"))
        self.folders[interview_id] = folder
        await self._write(self._pointer(interview_id), folder.encode(), "text/plain")
        record: dict[str, Any] = {
            "id": interview_id, "folder": folder, "version": OUTPUT_VERSION, "status": "created",
            "created_at": iso(created), "created_ts": created.timestamp(),
            "expires_at": iso(created + timedelta(hours=self.cfg.join_ttl_hours)), "token_hash": _hash(secret),
            "request": req, "resume": {"source": "host" if resume_text else None,
                                       "words": len(resume_text.split()), "instructions_removed": removed},
            "consents": {"proctoring": None, "recording": None, "at": None},
            "started_at": None, "ended_at": None, "end_reason": None, "joins": 0,
            "recording": {"status": "off", "parts": 0, "bytes": 0, "mime": ""},
            "proctoring_events": 0, "usage": {}, "latency": {}, "files": {}, "webhooks": {}, "error": None}
        if resume_text:
            await self._write(self.keys(interview_id).resume, resume_text.encode(), "text/plain; charset=utf-8")
        await self.save(record)
        log.info("interview created id=%s role_words=%s resume_words=%s proctoring=%s recording=%s", interview_id,
                 len(request.role.split()), record["resume"]["words"], request.proctoring, request.recording)
        base = self.cfg.public_url
        return Launch(interview_id=interview_id, join_url=f"{base}/i/{interview_id}.{secret}", status="created",
                      expires_at=record["expires_at"], status_url=f"{base}/v1/interviews/{interview_id}",
                      report_url=f"{base}/v1/interviews/{interview_id}/report")

    async def by_token(self, token: str) -> dict[str, Any]:
        interview_id, _, secret = token.partition(".")
        record = await self.get(interview_id)
        if not secret or not hmac.compare_digest(record["token_hash"], _hash(secret)):
            raise NotFound("This interview link isn't valid.")
        return record

    async def cancel(self, interview_id: str) -> dict[str, Any]:
        async with self.lock(interview_id):
            record = await self.get(interview_id)
            if record["status"] != "created":
                raise Conflict(f"The interview is {record['status']}; only one not yet started can be cancelled.",
                               "not_cancellable")
            record["status"] = "cancelled"
            await self.save(record)
        return self.status_view(record)

    # ---- what the host and the page see -----------------------------------------------------------------------------

    def status_view(self, record: dict[str, Any]) -> dict[str, Any]:
        req = record["request"]
        return {"interview_id": record["id"], "status": record["status"], "role": req["role"], "level": req["level"],
                "candidate": req["candidate"], "company": req.get("company", ""), "mock": req.get("mock", False),
                "folder": record.get("folder", record["id"]), "metadata": req["metadata"],
                "created_at": record["created_at"],
                "expires_at": record["expires_at"], "started_at": record["started_at"],
                "ended_at": record["ended_at"], "end_reason": record["end_reason"],
                "consents": record["consents"], "recording": record["recording"]["status"],
                "report_ready": record["status"] == "completed", "result": record.get("result"),
                "error": record["error"]}

    def page_view(self, record: dict[str, Any]) -> dict[str, Any]:
        req = record["request"]
        return {"interview_id": record["id"], "status": record["status"], "role": req["role"], "level": req["level"],
                "name": req["candidate"]["name"], "questions": len(req["custom_questions"]) or req["questions"],
                "max_minutes": req["max_minutes"], "proctoring": req["proctoring"], "recording": req["recording"],
                "require_consent": req["require_consent"], "consents": record["consents"],
                "has_resume": bool(record["resume"]["source"]),
                "allow_resume_upload": req["allow_resume_upload"] and record["status"] == "created",
                "voice": req["voice"] or "simran_enhi_customer", "candidate_sees_report": req["candidate_sees_report"],
                "return_url": req["return_url"], "can_rejoin": record["id"] in self.live
                and self.live[record["id"]].dropped,
                "guided": not req.get("mock", False), "company": req.get("company", ""),
                "terms_url": req.get("terms_url", ""), "privacy_url": req.get("privacy_url", ""),
                "second_camera": self.phone_offered(record)}

    # ---- the page, before the interview -----------------------------------------------------------------------------

    async def consent(self, record: dict[str, Any], proctoring_ok: bool, recording_ok: bool,
                      terms_ok: bool = False) -> dict[str, Any]:
        async with self.lock(record["id"]):
            if record["status"] not in ("created", "interrupted"):
                raise Conflict("The interview has already started.", "already_started")
            req = record["request"]
            guided = not req.get("mock", False)
            if guided and not terms_ok:
                raise Conflict("Please agree to the terms and the privacy policy to continue.", "terms_required")
            if req["require_consent"] and ((req["proctoring"] and not proctoring_ok)
                                           or (req["recording"] and not recording_ok)):
                raise Conflict("This interview needs your consent to proctoring and recording to go ahead.",
                               "consent_required")
            record["consents"] = {"proctoring": bool(proctoring_ok and req["proctoring"]),
                                  "recording": bool(recording_ok and req["recording"]),
                                  "terms": True if guided else None, "at": iso(utcnow())}
            await self.save(record)
        return record["consents"]

    async def upload_resume(self, record: dict[str, Any], filename: str, data: bytes) -> dict[str, Any]:
        if record["status"] != "created" or not record["request"]["allow_resume_upload"]:
            raise Conflict("A resume can't be added to this interview now.", "resume_closed")
        uploads = record["resume"].get("uploads", 0)
        if uploads >= MAX_RESUME_UPLOADS:  # each upload costs a model call
            raise Conflict("That's the most resumes this interview takes.", "too_many_uploads")
        record["resume"]["uploads"] = uploads + 1
        text, removed = await resume_mod.parse_upload(filename, data)  # its own process; raises ResumeError (400)
        info = await resume_mod.profile(self._http(), text)
        async with self.lock(record["id"]):
            await self._write(self.keys(record["id"]).resume, text.encode(), "text/plain; charset=utf-8")
            record["resume"] = {"source": "upload", "words": len(text.split()), "instructions_removed": removed,
                                "uploads": uploads + 1}
            if not record["request"]["keyterms"] and info["keyterms"]:
                record["request"]["keyterms"] = info["keyterms"]
            await self.save(record)
        return {"words": len(text.split()), "keyterms": len(record["request"]["keyterms"]),
                "truncated": len(text) > resume_mod.MAX_PROMPT_CHARS}

    async def resume_text(self, record: dict[str, Any]) -> str:
        if not record["resume"]["source"]:
            return ""
        try:
            return (await asyncio.to_thread(self.store.read, self.keys(record["id"]).resume)).decode("utf-8", "replace")
        except FileNotFoundError:
            return ""

    def _http(self) -> aiohttp.ClientSession:
        if self.http is None:
            raise RuntimeError("the service's HTTP session isn't open")
        return self.http

    # ---- the live call ----------------------------------------------------------------------------------------------

    async def open_live(self, record: dict[str, Any], ws: Any) -> LiveSession:
        """A LiveSession for this connection: a new interview, or a rejoin of a dropped one within the grace."""
        interview_id = record["id"]
        async with self.lock(interview_id):
            held = self.live.get(interview_id)
            if held is not None and not held.dropped:
                raise Conflict("This interview is already open in another window.", "already_open")
            if held is None and record["status"] != "created":
                raise Conflict(f"This interview is {record['status'].replace('_', ' ')}.", "not_joinable")
            req = record["request"]
            if (req["proctoring"] or req["recording"]) and not record["consents"]["at"]:
                raise Conflict("Answer the consent questions before starting.", "consent_needed")
            if not req.get("mock", False) and not record["consents"].get("terms"):
                raise Conflict("Agree to the terms before starting.", "consent_needed")
            if held is None and self.needs_phone(record) and not self.phone_camera_on(interview_id):
                raise Conflict("Connect your phone camera before starting: scan the QR code with your phone.",
                               "second_camera_needed")
            if held is not None:
                timer = self.drop_timers.pop(interview_id, None)
                if timer:
                    timer.cancel()
            session = LiveSession(ws, self._http(), record["request"], await self.resume_text(record),
                                  on_end=self.live_ended, on_drop=self.live_dropped, previous=held)
            session.interview_id = interview_id  # type: ignore[attr-defined]
            self.live[interview_id] = session
            record["joins"] += 1
            if record["status"] == "created":
                record["status"], record["started_at"] = "in_progress", iso(utcnow())
                if self.needs_phone(record):
                    self._phone(interview_id)["started"] = self.now()
                if record["consents"]["recording"]:
                    record["recording"]["status"] = "recording"
                self.spawn(self._webhook(record, "interview.started", self.status_view(record)))
            else:
                record["status"] = "in_progress"
            await self.save(record)
        return session

    async def live_dropped(self, session: LiveSession, reason: str) -> None:
        interview_id = session.interview_id  # type: ignore[attr-defined]
        record = await self.get(interview_id)
        record["status"] = "interrupted"
        await self.save(record)

        async def expire() -> None:
            await asyncio.sleep(RESUME_GRACE_S)
            if self.live.get(interview_id) is session:
                await self.live_ended(session, "disconnected")

        self.drop_timers[interview_id] = self.spawn(expire())

    async def live_ended(self, session: LiveSession, reason: str) -> None:
        interview_id = session.interview_id  # type: ignore[attr-defined]
        async with self.lock(interview_id):
            if self.live.get(interview_id) is session:
                del self.live[interview_id]
            record = await self.get(interview_id)
            if record["status"] not in ("in_progress", "interrupted"):
                return
            transcript = session.transcript()
            if reason == "error" and not any(t["speaker"] == "candidate" for t in transcript):
                record["status"] = "created"  # it failed before anything was said: the candidate can try again
                for i in range(record["recording"]["parts"]):
                    await asyncio.to_thread(self.store.delete, self.keys(interview_id).part(i))
                record["recording"] = {"status": "off", "parts": 0, "bytes": 0, "mime": ""}
                await self.save(record)
                return
            record.update(status="processing", ended_at=iso(utcnow()), end_reason=reason,
                          duration_s=session.elapsed_s(), usage=session.usage,
                          latency={"averages": live_averages(session.turns), "turns": session.turns})
            await self._phone_finish(record)
            await self._save_transcript(record, transcript)
            await self.save(record)
        self.spawn(self._webhook(record, "interview.ended", self.status_view(record)))
        self.spawn(self.process(interview_id))

    async def _save_transcript(self, record: dict[str, Any], transcript: list[dict[str, Any]]) -> None:
        k = self.keys(record["id"])
        await self._write_json(k.transcript_json, transcript)
        lines = [f"Interview transcript - {record['request']['role']} ({record['request']['level']})",
                 f"Started {record['started_at']}", ""]
        for t in transcript:
            at = int(t["at_s"] or 0)
            who = "Interviewer" if t["speaker"] == "interviewer" else "Candidate"
            cut_off = " (interrupted)" if t["interrupted"] else ""
            lines.append(f"[{at // 60:02d}:{at % 60:02d}] {who}: {t['text']}{cut_off}")
        await self._write(k.transcript_txt, ("\n".join(lines) + "\n").encode(), "text/plain; charset=utf-8")
        record["files"].update(transcript_json=k.transcript_json, transcript_txt=k.transcript_txt)

    # ---- recording --------------------------------------------------------------------------------------------------

    async def put_recording_part(self, record: dict[str, Any], seq: int, data: bytes, mime: str) -> dict[str, Any]:
        if len(data) > MAX_PART_BYTES:
            raise ServiceError("That recording piece is too large.", "too_large", 413)
        async with self.lock(record["id"]):
            rec = record["recording"]
            if not record["consents"]["recording"]:
                raise Conflict("This interview isn't being recorded (no recording consent).", "no_consent")
            ended = record["ended_at"] and (utcnow() - datetime.fromisoformat(record["ended_at"])).total_seconds()
            if rec["status"] != "recording" or (ended and ended > self.cfg.recording_grace_s + 60):
                raise Conflict("The recording is closed.", "recording_closed")
            if seq < rec["parts"]:
                return {"parts": rec["parts"]}  # a retried piece we already have
            if seq != rec["parts"]:
                raise Conflict(f"Expected piece {rec['parts']}, got {seq}.", "out_of_order")
            if rec["bytes"] + len(data) > MAX_RECORDING_BYTES:
                raise ServiceError("The recording is too long.", "too_large", 413)
            mime = mime if mime.split(";")[0].strip().lower() in RECORDING_TYPES else "video/webm"  # the browser's word
            await self._write(self.keys(record["id"]).part(seq), data, mime)
            rec["parts"] += 1
            rec["bytes"] += len(data)
            rec["mime"] = rec["mime"] or mime.split(";")[0]
            if rec["parts"] % 12 == 1:  # every minute or so, not on every piece
                await self.save(record)
        return {"parts": rec["parts"]}

    async def finish_recording(self, record: dict[str, Any]) -> dict[str, Any]:
        async with self.lock(record["id"]):
            rec = record["recording"]
            if rec["status"] == "recording":
                rec["status"] = "uploaded"
                await self.save(record)
        return {"status": record["recording"]["status"], "parts": record["recording"]["parts"]}

    async def _compose_recording(self, record: dict[str, Any]) -> None:
        """Wait for the browser's last piece (or the grace), then join the pieces into recording.webm."""
        rec = record["recording"]
        if rec["status"] == "off":
            return
        deadline = time.monotonic() + self.cfg.recording_grace_s
        while rec["status"] == "recording" and time.monotonic() < deadline:
            await asyncio.sleep(1)
        async with self.lock(record["id"]):
            k = self.keys(record["id"])
            if not rec["parts"]:
                rec["status"] = "empty"
                return
            parts = [k.part(i) for i in range(rec["parts"])]
            try:
                await asyncio.to_thread(self.store.compose, parts, k.recording, rec["mime"] or "video/webm")
                for key in parts:
                    await asyncio.to_thread(self.store.delete, key)
                rec["status"] = "ready"
                record["files"]["recording"] = k.recording
            except Exception as exc:
                log.exception("recording compose failed id=%s", record["id"])
                rec["status"], rec["error"] = "failed", type(exc).__name__

    # ---- proctoring -------------------------------------------------------------------------------------------------

    async def add_proctoring_events(self, record: dict[str, Any], events: list[dict[str, Any]]) -> dict[str, int]:
        if not record["consents"]["proctoring"]:
            return {"stored": 0}
        ended = record["ended_at"] and (utcnow() - datetime.fromisoformat(record["ended_at"])).total_seconds()
        if record["status"] not in ("in_progress", "interrupted", "processing") or (ended and ended > 120):
            return {"stored": 0}
        async with self.lock(record["id"]):
            new = await self._store_events(record, events, proctoring.BROWSER_KINDS)
        return {"stored": len(new)}

    async def _store_events(self, record: dict[str, Any], events: list[dict[str, Any]],
                            kinds: set[str]) -> list[dict[str, Any]]:
        """Adds events to proctoring.json. The caller holds the record's lock."""
        stored = await self._events(record["id"])
        started = datetime.fromisoformat(record["started_at"]) if record["started_at"] else None
        new = proctoring.clean(events, proctoring.MAX_EVENTS - len(stored), started, kinds)
        stored += new
        record["proctoring_events"] = len(stored)
        await self._write_json(self.keys(record["id"]).proctoring_json,
                               {"events": stored, "flags": proctoring.evaluate(stored)})
        return new

    async def _events(self, interview_id: str) -> list[dict[str, Any]]:
        if interview_id not in self.events:
            try:
                self.events[interview_id] = (await self._read_json(self.keys(interview_id).proctoring_json))["events"]
            except FileNotFoundError:
                self.events[interview_id] = []
        return self.events[interview_id]

    # ---- the phone: a second camera on the laptop screen and the candidate's hands ---------------------------------

    def phone_offered(self, record: dict[str, Any]) -> bool:
        req = record["request"]
        return not req.get("mock", False) and req.get("second_camera", True) and bool(req["proctoring"])

    def needs_phone(self, record: dict[str, Any]) -> bool:
        """Offered, and the candidate agreed to proctoring (the phone is part of it)."""
        return self.phone_offered(record) and bool(record["consents"]["proctoring"])

    def companion_token(self, interview_id: str) -> str:
        mac = hmac.new(self.cfg.signing_key.encode(), f"companion:{interview_id}".encode(), hashlib.sha256)
        return f"{interview_id}.{mac.hexdigest()[:24]}"

    async def by_companion(self, token: str) -> dict[str, Any]:
        """The record for the phone's link (/c/{token}): it opens only the phone's page, nothing else."""
        interview_id = token.partition(".")[0]
        if not hmac.compare_digest(self.companion_token(interview_id), token):
            raise NotFound("This phone link isn't valid.")
        record = await self.get(interview_id)
        if not self.phone_offered(record):
            raise NotFound("This interview doesn't use a phone camera.")
        return record

    def _phone(self, interview_id: str) -> dict[str, Any]:
        return self.phones.setdefault(interview_id, {
            "contact": None, "seen": None, "started": None, "picture": None, "stored_at": None, "shots": [],
            "gaps": []})

    def _recent(self, t: float | None) -> bool:
        return t is not None and self.now() - t <= PHONE_SEEN_S

    def phone_camera_on(self, interview_id: str) -> bool:
        return self._recent(self._phone(interview_id)["seen"])

    def phone_view(self, record: dict[str, Any]) -> dict[str, Any]:
        p = self._phone(record["id"])
        return {"url": f"{self.cfg.public_url}/c/{self.companion_token(record['id'])}",
                "connected": self._recent(p["contact"]), "camera": self._recent(p["seen"]),
                "has_picture": p["picture"] is not None}

    def phone_picture(self, record: dict[str, Any]) -> bytes:
        picture = self._phone(record["id"])["picture"]
        if picture is None:
            raise NotFound("No picture from the phone yet.")
        return bytes(picture)

    async def _phone_seen(self, record: dict[str, Any], camera: bool) -> dict[str, Any]:
        """A check-in from the phone. While the interview runs, a long silence before it becomes a signal."""
        p, now = self._phone(record["id"]), self.now()
        p["contact"] = now
        if not camera:
            return p
        if p["started"] is not None and record["status"] in ("in_progress", "interrupted"):
            since = max(p["seen"] or p["started"], p["started"])
            if now - since > PHONE_GAP_S:
                async with self.lock(record["id"]):
                    await self._phone_gap(record, p, now - since)
        p["seen"] = now
        return p

    async def _phone_gap(self, record: dict[str, Any], p: dict[str, Any], seconds: float) -> None:
        p["gaps"].append(round(seconds, 1))
        if record["consents"]["proctoring"]:
            at = utcnow() - timedelta(seconds=seconds)
            await self._store_events(record, [{"kind": "second_camera_off", "at": at.isoformat(),
                                               "duration_ms": int(seconds * 1000)}], set(proctoring.LABELS))

    async def phone_hello(self, record: dict[str, Any], camera: bool) -> dict[str, Any]:
        await self._phone_seen(record, camera)
        live = record["status"] in ("in_progress", "interrupted")
        return {"status": record["status"], "end": record["status"] not in ("created", "in_progress", "interrupted"),
                "snapshot_every_s": PHONE_SHOT_EVERY_S if live else PHONE_PREVIEW_EVERY_S}

    async def phone_snapshot(self, record: dict[str, Any], data: bytes) -> dict[str, bool]:
        """The phone's latest picture: the laptop's preview, and stored (one per PHONE_SHOT_EVERY_S) while the
        interview runs."""
        if len(data) > MAX_PHONE_SHOT_BYTES:
            raise ServiceError("The picture is too large.", "too_large", 413)
        if not data.startswith(b"\xff\xd8\xff"):
            raise ServiceError("A JPEG picture is expected.")
        p = await self._phone_seen(record, True)
        now = self.now()
        p["picture"] = data
        if (record["status"] != "in_progress" or not record["consents"]["proctoring"] or not record["started_at"]
                or len(p["shots"]) >= MAX_PHONE_SHOTS
                or (p["stored_at"] is not None and now - p["stored_at"] < PHONE_SHOT_EVERY_S - 0.5)):
            return {"stored": False}
        p["stored_at"] = now
        offset = max(0.0, (utcnow() - datetime.fromisoformat(record["started_at"])).total_seconds())
        key = self.keys(record["id"]).phone_shot(len(p["shots"]), offset)
        await self._write(key, data, "image/jpeg")
        p["shots"].append({"path": key, "offset_s": round(offset, 1)})
        return {"stored": True}

    async def _phone_finish(self, record: dict[str, Any]) -> None:
        """The interview is over (the caller holds the lock): a silence at the end counts, and the record keeps the
        pictures' list. The phone sees "end" at its next check-in and closes."""
        if not self.needs_phone(record):
            return
        p = self._phone(record["id"])
        if p["started"] is not None:
            since = max(p["seen"] or p["started"], p["started"])
            if self.now() - since > PHONE_GAP_S:
                await self._phone_gap(record, p, self.now() - since)
        record["second_camera"] = {"used": bool(p["shots"]) or p["seen"] is not None, "snapshots": list(p["shots"]),
                                   "gaps": len(p["gaps"]), "disconnected_s": round(sum(p["gaps"]), 1)}
        p["picture"], p["started"] = None, None

    # ---- after the call: the outputs --------------------------------------------------------------------------------

    async def process(self, interview_id: str) -> None:
        """transcript -> report -> PDFs -> recording -> report.json -> webhook. Safe to run again."""
        record = await self.get(interview_id)
        k = self.keys(interview_id)
        try:
            await asyncio.sleep(2)  # the page's last proctoring batch
            recording = self.spawn(self._compose_recording(record))
            transcript = await self._read_json(k.transcript_json)
            req = record["request"]
            report = await pipeline.generate(self._http(), req, transcript, await self.resume_text(record),
                                             llm=self.cfg.report_llm, sarvam_model=self.cfg.report_model,
                                             openai_model=self.cfg.report_openai_model,
                                             resume_instructions_removed=record["resume"].get("instructions_removed",
                                                                                              0))
            llm_steps = report.pop("llm_steps", {})  # internal: for the cost log only, never in the output
            events = await self._events(interview_id) if req["proctoring"] else []
            proc = proctoring.summary(events, record["consents"]["proctoring"], req["proctoring"])
            if proc is not None and record["consents"]["proctoring"]:
                await self._write_json(k.proctoring_json, {"events": events, "flags": proc["flags"]})
                await self._write(k.proctoring_pdf, await asyncio.to_thread(proctoring.pdf, record, events),
                                  "application/pdf")
                record["files"].update(proctoring_json=k.proctoring_json, proctoring_pdf=k.proctoring_pdf)
            await recording
            output = self._output(record, transcript, report, proc)
            record["files"].update(report_json=k.report_json, report_pdf=k.report_pdf)
            output["files"] = self._files(record)
            await self._write(k.report_pdf, await asyncio.to_thread(report_pdf.build, output), "application/pdf")
            await self._write_json(k.report_json, output)
            record["status"], record["error"] = "completed", None
            record["result"] = {"overall": report["overall"], "readiness": report["readiness"],
                                "flags": len((proc or {}).get("flags") or [])}
            await self.save(record)
            log.info("interview completed id=%s overall=%s answers=%s llm_calls=%s recording=%s flags=%s",
                     interview_id, report["overall"], len(report["per_question"]), report["llm"]["calls"],
                     record["recording"]["status"], len((proc or {}).get("flags") or []))
            await self._log_cost(record, {**report["llm"], "steps": llm_steps})
            await self._webhook(record, "interview.completed", await self.output(interview_id))
        except Exception as exc:
            log.exception("processing failed id=%s", interview_id)
            record["status"], record["error"] = "failed", f"{type(exc).__name__}: {str(exc)[:200]}"
            await self.save(record)
            await self._webhook(record, "interview.failed", self.status_view(record))

    async def _log_cost(self, record: dict[str, Any], report_llm: dict[str, Any]) -> None:
        """cost.json in the interview's folder and a log line: for us, never in the output or a webhook. A report
        built again adds its LLM run to the earlier ones. A failure here never fails the interview."""
        k = self.keys(record["id"])
        try:
            try:
                earlier = await self._read_json(k.cost_json)
            except FileNotFoundError:
                earlier = None
            cost = costs.for_record(record, report_llm, earlier)
            await self._write_json(k.cost_json, cost)
            log.info(costs.log_line(cost))
        except Exception:
            log.exception("cost log failed id=%s", record["id"])

    async def reprocess(self, interview_id: str) -> dict[str, Any]:
        record = await self.get(interview_id)
        if record["status"] not in ("completed", "failed") or "transcript_json" not in record["files"]:
            raise Conflict("Only a finished interview's report can be made again.", "not_finished")
        record["status"] = "processing"
        await self.save(record)
        self.spawn(self.process(interview_id))
        return self.status_view(record)

    def _output(self, record: dict[str, Any], transcript: list[dict[str, Any]], report: dict[str, Any],
                proc: dict[str, Any] | None) -> dict[str, Any]:
        req = record["request"]
        return {
            "version": OUTPUT_VERSION, "interview_id": record["id"], "status": "completed",
            "candidate": req["candidate"], "company": req.get("company", ""), "mock": req.get("mock", False),
            "role": req["role"], "level": req["level"], "metadata": req["metadata"],
            "folder": self.store.uri(self.keys(record["id"]).folder),
            "started_at": record["started_at"], "ended_at": record["ended_at"],
            "duration_s": record.get("duration_s"), "end_reason": record["end_reason"],
            "consents": record["consents"], "report": report, "proctoring": proc, "transcript": transcript,
            "recording": {k: v for k, v in record["recording"].items() if k != "error"},
            "usage": {"live": record["usage"], "report_llm": report["llm"]},
            "latency": record["latency"].get("averages", {}), "generated_at": iso(utcnow()),
            "second_camera": record.get("second_camera")}

    def _files(self, record: dict[str, Any]) -> dict[str, Any]:
        return {name: {"uri": self.store.uri(key), "path": key} for name, key in record["files"].items()}

    async def output(self, interview_id: str) -> dict[str, Any]:
        """report.json with signed links (valid FILE_LINK_S) to every file."""
        record = await self.get(interview_id)
        if record["status"] != "completed":
            raise Conflict(f"The report isn't ready (the interview is {record['status']}).", "not_ready")
        out = await self._read_json(self.keys(interview_id).report_json)
        out["files"] = self._files(record)
        for name, f in out["files"].items():
            f["url"] = self.file_url(f["path"])
            f["expires_in_s"] = FILE_LINK_S
            out["files"][name] = f
        for shot in (out.get("second_camera") or {}).get("snapshots", []):
            shot["url"] = self.file_url(shot["path"])
        return out

    # ---- signed file links ------------------------------------------------------------------------------------------

    def file_url(self, key: str, ttl_s: int = FILE_LINK_S) -> str:
        claim = json.dumps({"k": key, "e": int(time.time()) + ttl_s}, separators=(",", ":")).encode()
        body = base64.urlsafe_b64encode(claim).decode().rstrip("=")
        mac = hmac.new(self.cfg.signing_key.encode(), body.encode(), hashlib.sha256).hexdigest()[:32]
        return f"{self.cfg.public_url}/v1/files/{body}.{mac}"

    def file_key(self, token: str) -> str:
        body, _, mac = token.partition(".")
        good = hmac.new(self.cfg.signing_key.encode(), body.encode(), hashlib.sha256).hexdigest()[:32]
        if not mac or not hmac.compare_digest(mac, good):
            raise NotFound("This link isn't valid.")
        claim = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
        if claim["e"] < time.time():
            raise NotFound("This link has expired.")
        return str(claim["k"])

    async def read_file(self, key: str) -> bytes:
        try:
            return await asyncio.to_thread(self.store.read, key)
        except FileNotFoundError:
            raise NotFound("The file is gone.") from None

    # ---- webhooks ---------------------------------------------------------------------------------------------------

    async def _webhook(self, record: dict[str, Any], event: str, data: dict[str, Any]) -> None:
        url = record["request"]["webhook_url"]
        if not url:
            return
        ok = await webhooks.send(self._http(), url, self.cfg.webhook_secret, event, record["id"], data,
                                 record["request"]["metadata"])
        record["webhooks"][event] = {"delivered": ok, "at": iso(utcnow())}
        await self.save(record)
