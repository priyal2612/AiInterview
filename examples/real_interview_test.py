"""Run from AiInterview/: `uv run python examples/real_interview_test.py` (costs a few Sarvam calls; writes
one test interview to GCS and its files to ./e2e-output/).

A real interview without a browser: real GCS, real Sarvam STT/LLM/TTS, real report.

The candidate's answers are spoken by Sarvam TTS and streamed into /ws as 16 kHz PCM in 100 ms frames, exactly like
static/mic-worklet.js. Interviewer audio is "played" in real time and acknowledged like interview.js. Both voices are
mixed into a WAV recording uploaded in 5 s pieces. A few proctoring signals are sent (simulated).
"""

from __future__ import annotations

import array
import asyncio
import json
import os
import secrets
import struct
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

import aiohttp
from aiohttp import web

OUT = Path.cwd() / "e2e-output"
OUT.mkdir(exist_ok=True)
PORT, HOOK_PORT = 8794, 8795
HOOK_SECRET = "e2e-hook-secret"  # noqa: S105 (a local test value)
os.environ["AI_INTERVIEW_API_KEY"] = "e2e_" + secrets.token_urlsafe(16)
os.environ["AI_INTERVIEW_PUBLIC_URL"] = f"http://127.0.0.1:{PORT}"
os.environ["AI_INTERVIEW_WEBHOOK_ALLOW_HTTP"] = "1"
os.environ["AI_INTERVIEW_WEBHOOK_ALLOW_PRIVATE"] = "1"
os.environ["AI_INTERVIEW_WEBHOOK_SECRET"] = HOOK_SECRET
os.environ.pop("AI_INTERVIEW_LOCAL_STORE", None)

from ai_interview import config  # noqa: E402

config.load_env()
os.environ.pop("AI_INTERVIEW_LOCAL_STORE", None)

from ai_interview import sarvam as sc  # noqa: E402
from ai_interview.client import verify_webhook  # noqa: E402
from ai_interview.server import make_app  # noqa: E402
from ai_interview.service import InterviewService  # noqa: E402
from ai_interview.storage import make_store  # noqa: E402

FRAME = 3200  # 100 ms of 16 kHz 16-bit mono
SILENCE = bytes(FRAME)
RESUME = """Ravi Kumar - Backend Engineer, 4 years.
Acme Payments (2022-now): built the payouts service in Django and Celery on PostgreSQL and Redis; cut payout
failures from 3% to 0.4% with idempotency keys and retries; moved reports to read replicas.
ShopKart (2020-2022): REST APIs in Django REST Framework, Docker, GitHub Actions, AWS ECS.
Skills: Python, Django, DRF, Celery, Redis, PostgreSQL, Docker, Kubernetes basics, pytest."""
JD = """Python Backend Developer (mid-level). Build and run Django/DRF services. Async jobs with Celery.
PostgreSQL performance and schema design. Docker and Kubernetes. Testing with pytest. Production on-call."""
ANSWERS = [
    "Sure. I'm Ravi, a backend engineer with about four years of experience. At Acme Payments I own the payouts "
    "service, which is Django and Celery on Postgres and Redis. The biggest thing I did there was bring payout "
    "failures down from about three percent to under half a percent by adding idempotency keys and safe retries.",
    "Each payout request carries an idempotency key that we store with a unique constraint in Postgres. The Celery "
    "task first checks that key inside a transaction, so if the task is retried after a timeout it sees the earlier "
    "result and doesn't pay twice. For the bank call itself we retry with exponential backoff, only on errors the "
    "bank documents as safe to retry, and anything else goes to a dead letter queue that someone on call reviews.",
    "Our monthly reports were slowing down the primary database. I looked at the slow query log and explain "
    "analyze, added a composite index on merchant id and created at, and moved the report queries to a read "
    "replica. The p95 for the payouts API went from around nine hundred milliseconds to about two hundred.",
    "Once a Celery queue backed up during a bank outage and the workers kept retrying. I paused the consumer for "
    "that bank, drained the queue into the dead letter queue, and after the outage replayed them in batches. "
    "Afterwards we added a circuit breaker and an alert on queue length so it can't silently pile up again.",
    "For Kubernetes I've mostly worked on the application side: writing the deployment, readiness and liveness "
    "probes, and resource limits. Honestly, I haven't run a cluster myself, our platform team does that, but I "
    "debug pods with kubectl logs and describe and I've tuned the worker autoscaling for Celery.",
    "No questions from my side right now. Thank you, I enjoyed the conversation.",
]


def wav_header() -> bytes:
    big = 0x7FFFFFF0  # a streaming WAV: the length isn't known up front
    return (b"RIFF" + struct.pack("<I", big) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16)
            + b"data" + struct.pack("<I", big - 36))


def mix(a: bytes, b: bytes) -> bytes:
    x, y = array.array("h", a), array.array("h", b)
    return array.array("h", (max(-32768, min(32767, p + q)) for p, q in zip(x, y, strict=True))).tobytes()


async def speak(http: aiohttp.ClientSession, text: str) -> bytes:
    tts = await sc.Tts.open(http, sc.Settings.from_env())
    try:
        await tts.speak(text)
        pcm = bytearray()
        async for kind, value in tts.events():
            if kind == "audio":
                pcm += value
            elif kind in ("final", "error"):
                if kind == "error":
                    raise RuntimeError(f"tts error {value}")
                break
        return bytes(pcm)
    finally:
        await tts.ws.close()


def log(*a: object) -> None:
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


async def main() -> int:
    hooks: list[dict] = []

    async def receive(request: web.Request) -> web.Response:
        hooks.append({"headers": dict(request.headers), "body": await request.read()})
        log("webhook", request.headers.get("X-AI-Interview-Event"))
        return web.json_response({"ok": True})

    hook_app = web.Application()
    hook_app.router.add_post("/hook", receive)
    hook_runner = web.AppRunner(hook_app)
    await hook_runner.setup()
    await web.TCPSite(hook_runner, "127.0.0.1", HOOK_PORT).start()

    cfg = config.ServiceConfig.from_env()
    store = make_store(cfg.bucket, cfg.gcs_project, "")
    service = InterviewService(cfg, store)
    runner = web.AppRunner(make_app(service))
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", PORT).start()
    log("service up; storage", store.uri(f"{cfg.prefix}/interviews/"), "report model", cfg.report_model)

    base = f"http://127.0.0.1:{PORT}"
    auth = {"Authorization": f"Bearer {cfg.api_key}"}
    async with aiohttp.ClientSession() as http:
        log("synthesising", len(ANSWERS), "candidate answers with Sarvam TTS")
        answers = list(await asyncio.gather(*(speak(http, a) for a in ANSWERS)))
        log("answer audio seconds:", [round(len(a) / 32000, 1) for a in answers])

        r = await http.post(f"{base}/v1/interviews", headers=auth, json={
            "role": "Python Backend Developer", "level": "mid-level",
            "candidate": {"ref": "e2e-test", "name": "Ravi Kumar"}, "company": "Acme Payments",
            "questions": 3, "max_minutes": 8,
            "resume_text": RESUME, "job_description": JD, "keyterms": ["Celery", "Django", "Postgres", "idempotency"],
            "webhook_url": f"http://127.0.0.1:{HOOK_PORT}/hook", "metadata": {"run": "e2e-real"}})
        launch = await r.json()
        assert r.status == 201, launch
        iid, page = launch["interview_id"], urlparse(launch["join_url"]).path
        log("created", iid)
        r = await http.post(f"{base}{page}/consent", json={"proctoring": True, "recording": True})
        log("consent", await r.json())

        rec_buf, seq = bytearray(wav_header()), 0
        playq = bytearray()
        state = {"playing": False, "audio_done": False, "turn": 0, "last": False, "ended": None,
                 "answer": 0, "speak": bytearray(), "wait_until": 0.0}
        transcript: list[str] = []

        async def upload(final: bool = False) -> None:
            nonlocal seq
            if not rec_buf and not final:
                return
            if rec_buf:
                r = await http.post(f"{base}{page}/recording?seq={seq}", data=bytes(rec_buf),
                                    headers={"Content-Type": "audio/wav"})
                assert r.status == 200, await r.text()
                seq += 1
                rec_buf.clear()

        ws = await http.ws_connect(f"ws://127.0.0.1:{PORT}{page}/ws", max_msg_size=0)
        await ws.send_str(json.dumps({"type": "start", "barge_in": False}))
        started = time.monotonic()

        async def reader() -> None:
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.BINARY:
                    playq.extend(msg.data)
                    if not state["playing"]:
                        state["playing"] = True
                        await ws.send_str(json.dumps({"type": "playback", "state": "started", "turn": state["turn"]}))
                    continue
                if msg.type != aiohttp.WSMsgType.TEXT:
                    break
                m = json.loads(msg.data)
                t = m["type"]
                if t == "reply_start":
                    state["turn"], state["audio_done"] = m["turn"], False
                elif t == "reply_done":
                    state["last"] = bool(m.get("last"))
                    transcript.append(f"INTERVIEWER: {m['text']}")
                    log("INTERVIEWER:", m["text"])
                elif t == "final" and m.get("text"):
                    transcript.append(f"CANDIDATE (heard): {m['text']}")
                    log("  heard:", m["text"])
                elif t == "reply_audio_done" and m["turn"] == state["turn"]:
                    state["audio_done"] = True
                elif t == "stop_audio":
                    playq.clear()
                elif t == "reply_cancelled":
                    log("  reply cancelled:", m.get("why"))
                elif t in ("error", "notice"):
                    log(t.upper(), m.get("message"))
                elif t == "metrics":
                    log("  metrics", {k: v for k, v in m.items() if k.endswith("_ms") and v is not None})
                elif t == "end":
                    state["ended"] = m.get("reason")
                    log("END", m.get("reason"))
                    return

        read_task = asyncio.create_task(reader())
        proctor_sent = False
        tick, next_t = 0, time.monotonic()
        while state["ended"] is None and time.monotonic() - started < 9 * 60:
            # the mic
            if state["speak"]:
                frame = bytes(state["speak"][:FRAME]).ljust(FRAME, b"\0")
                del state["speak"][:FRAME]
            else:
                frame = SILENCE
            await ws.send_bytes(frame)
            # the speaker
            out = bytes(playq[:FRAME]).ljust(FRAME, b"\0")
            del playq[:FRAME]
            rec_buf.extend(mix(frame, out))
            if state["playing"] and state["audio_done"] and not playq:
                state["playing"] = False
                await ws.send_str(json.dumps({"type": "playback", "state": "ended", "turn": state["turn"]}))
                if not state["last"]:
                    state["wait_until"] = time.monotonic() + 0.8  # the candidate thinks for a moment
            if state["wait_until"] and time.monotonic() >= state["wait_until"] and not state["playing"]:
                state["wait_until"] = 0.0
                if state["answer"] < len(answers):
                    log(f"CANDIDATE says answer {state['answer'] + 1}")
                    state["speak"].extend(answers[state["answer"]])
                    state["answer"] += 1
                else:
                    log("out of answers: ending the interview")
                    await ws.send_str(json.dumps({"type": "stop"}))
            tick += 1
            if tick % 50 == 0:
                await upload()
            if not proctor_sent and tick == 300:  # 30 s in
                now = datetime.now(UTC).isoformat()
                r = await http.post(f"{base}{page}/proctoring", json={"events": [
                    {"kind": "tab_hidden", "at": now, "duration_ms": 4000},
                    {"kind": "looking_away", "at": now, "duration_ms": 2500},
                    {"kind": "phone_visible", "at": now, "duration_ms": 1800}]})
                log("proctoring (simulated)", await r.json())
                proctor_sent = True
            next_t += 0.1
            await asyncio.sleep(max(0, next_t - time.monotonic()))
        if state["ended"] is None:
            log("timeout: stopping")
            await ws.send_str(json.dumps({"type": "stop"}))
            await asyncio.wait_for(read_task, 30)
        await upload(final=True)
        r = await http.post(f"{base}{page}/recording/finish")
        log("recording finish", await r.json(), "pieces sent", seq)
        await ws.close()

        log("waiting for the report (real sarvam-105b)…")
        t0 = time.monotonic()
        while True:
            st = await (await http.get(f"{base}/v1/interviews/{iid}", headers=auth)).json()
            if st["status"] in ("completed", "failed"):
                break
            await asyncio.sleep(3)
        log("status", st["status"], "after", round(time.monotonic() - t0), "s", st.get("error") or "")
        if st["status"] != "completed":
            return 1
        out = await (await http.get(f"{base}/v1/interviews/{iid}/report", headers=auth)).json()
        (OUT / "output.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        (OUT / "live_transcript.txt").write_text("\n".join(transcript), encoding="utf-8")

        # the files, through the signed links
        sizes = {}
        for name, f in out["files"].items():
            r = await http.get(f["url"])
            body = await r.read()
            sizes[name] = (r.status, len(body), r.content_type)
            if name in ("report_pdf", "proctoring_pdf", "recording"):
                (OUT / Path(f["path"]).name).write_bytes(body)
        pdf = await http.get(f"{base}/v1/interviews/{iid}/report.pdf", headers=auth)
        pdf_ok = (await pdf.read())[:4] == b"%PDF"
        for _ in range(40):
            if any(h["headers"].get("X-AI-Interview-Event") == "interview.completed" for h in hooks):
                break
            await asyncio.sleep(0.5)
        done = next((h for h in hooks if h["headers"].get("X-AI-Interview-Event") == "interview.completed"), None)
        hook_ok = bool(done) and verify_webhook(done["body"], done["headers"]["X-AI-Interview-Signature"],
                                               HOOK_SECRET)["data"]["report"]["overall"] == out["report"]["overall"]
        gcs = store.list(f"{cfg.prefix}/interviews/{iid}/")

    print(json.dumps({
        "interview_id": iid, "end_reason": out["end_reason"], "duration_s": out["duration_s"],
        "turns": len(out["transcript"]), "overall": out["report"]["overall"], "readiness": out["report"]["readiness"],
        "confidence": out["report"]["confidence"], "dimensions": out["report"]["dimensions"],
        "per_question": [(q["n"], q["score"], q["verdict"]) for q in out["report"]["per_question"]],
        "jd_coverage": [(c["requirement"], c["status"]) for c in out["report"]["jd_coverage"]],
        "proctoring_flags": [f["rule"] for f in out["proctoring"]["flags"]],
        "recording": out["recording"], "usage": out["usage"], "latency": out["latency"],
        "files_via_signed_links": sizes, "report_pdf_api": pdf_ok,
        "webhooks": [h["headers"].get("X-AI-Interview-Event") for h in hooks], "webhook_signature_ok": hook_ok,
        "gcs_objects": [store.uri(k) for k in gcs]}, indent=1, default=str))
    await runner.cleanup()
    await hook_runner.cleanup()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
