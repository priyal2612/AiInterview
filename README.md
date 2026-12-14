# AI Interview service

A live voice interview as a stand-alone service. It is built from `AICoach/sarvam_interview`, the Sarvam STT, LLM and TTS bench, and adds GCS storage, proctoring, recording and the AICoach v3 report.

A host (KonnectNXT, a careers site, a script) makes one HTTP call and gets back a **join link**. The candidate opens the link in a browser and talks to the AI interviewer. When the call ends, the service does four things:

* writes the transcript;
* builds the report (scores, per-question review, JD coverage, an improvement plan, a PDF);
* summarises the proctoring and saves the recording;
* puts every file in GCS and sends the whole output to the host's webhook.

```
host ──POST /v1/interviews──▶ service ──join_url──▶ candidate's browser (mic, camera, voice call)
                                                          │ audio ⇄ Sarvam STT / LLM / TTS
                                                          │ recording pieces, proctoring signals
host ◀──webhook interview.completed (+ GET /report)── service ──▶ gs://<bucket>/ai-interview/interviews/<id>/
```

## Run it

```bash
cd AiInterview
uv sync
uv run ai-interview                    # http://127.0.0.1:8770 (the console is at /)
uv run pytest                          # offline: no Sarvam calls, a local folder stands in for GCS
```

Settings live in the service's own `AiInterview/.env`: the Sarvam key, the API key hosts use, the GCS bucket and the rest. It is not committed. To set one up, copy `.env.example` to `.env` and fill it in. Real environment variables beat the file, and `AI_INTERVIEW_ENV_FILE` points the service at another file.

GCS uses Application Default Credentials: run `gcloud auth application-default login` locally, or use the service account on GCP. Set `AI_INTERVIEW_LOCAL_STORE=./data` to keep everything on disk instead.

Hosts authenticate with `AI_INTERVIEW_API_KEY` from `.env`. Without it, each run makes a temporary key and prints it in the log.

## The console

Open `http://127.0.0.1:8770/` and enter `AI_INTERVIEW_API_KEY` from `.env` at the top right. The key is kept only in that browser. From the console you can:

* create an interview (candidate, role, company or mock, JD, resume and options) and open or copy its join link;
* follow every interview's status and score; the list refreshes on its own;
* read a report: scores, each question with its expected points, JD coverage, proctoring flags, the recording, and file links;
* cancel an interview that hasn't started, or retry a failed report.

The console uses the same API as any host. It is for operators: the API key must never reach a candidate.

## Plug-in points

Pick whichever fits the host. All of them end in the same `join_url`.

### 1. HTTP (any language)

```http
POST /v1/interviews
Authorization: Bearer <AI_INTERVIEW_API_KEY>
Content-Type: application/json

{"role": "Python Backend Developer", "level": "mid-level",
 "candidate": {"ref": "user-42", "name": "Ravi"},
 "job_description": "...", "resume_text": "...",
 "webhook_url": "https://host.example.com/hooks/ai-interview",
 "metadata": {"application_id": "app-7"}}
```

```json
201 {"interview_id": "…", "join_url": "https://…/i/iv_<id>.<secret>", "status": "created",
     "expires_at": "…", "status_url": "…/v1/interviews/<id>", "report_url": "…/v1/interviews/<id>/report"}
```

### 2. Python: `ai_interview.client`

It uses only the standard library, so you can copy the one file into any project.

```python
from ai_interview.client import AiInterviewClient, verify_webhook

client = AiInterviewClient("https://interview.example.com", api_key=KEY)
launch = client.start_interview(role="Python Backend Developer", candidate={"ref": "user-42", "name": "Ravi"},
                                resume_text=resume, webhook_url="https://host.example.com/hooks/ai-interview")
redirect(launch["join_url"])

# later: from the webhook…
event = verify_webhook(raw_body, headers["X-AI-Interview-Signature"], WEBHOOK_SECRET)
# …or by polling
output = client.wait_for_report(launch["interview_id"])
```

### 3. Mounted inside another aiohttp app

```python
from ai_interview.server import make_app
parent.add_subapp("/interview", make_app())   # set AI_INTERVIEW_PUBLIC_URL=https://host/interview
```

### 4. Embedding the candidate page

Open `join_url` in a new tab, or put it in an iframe:

```html
<iframe src="{{ join_url }}" allow="camera; microphone; autoplay; fullscreen" style="width:100%;height:100vh;border:0"></iframe>
```

`AI_INTERVIEW_FRAME_ANCESTORS` limits which sites can frame the page (default `*`). See `examples/embed.html` and `examples/start_interview.py`.

## Input: `POST /v1/interviews`

Only `role` is required. The full list is in `ai_interview/models.py`.

| Field | Default | What it does |
| --- | --- | --- |
| `role`, `level` | -, `mid-level` | `fresher`, `junior`, `mid-level` or `senior` |
| `candidate` | `{}` | `{ref, name}`. `ref` is your id and comes back in the output; `name` is what the interviewer calls them |
| `company`, `mock` | `""`, false | The company the interview is for; true for a mock (practice) interview. With the candidate's name they name the interview's folder in GCS. A recruiter interview (false) opens with the guided start below; a mock one skips it |
| `second_camera` | true | Recruiter interviews with proctoring: the candidate's phone becomes a second camera (see below) |
| `terms_url`, `privacy_url` | `""` | http(s) links shown on the welcome step |
| `questions`, `custom_questions` | 4, `[]` | Your own questions are asked in order instead of AI-chosen ones |
| `focus`, `job_description`, `resume_text` | `""` | The interview and the report use them |
| `allow_resume_upload` | true | Without `resume_text`, the page offers a PDF/DOCX/TXT upload |
| `language`, `stt_mode`, `keyterms` | `en-IN`, `transcribe`, `[]` | Sarvam `saaras:v4` speech-to-text settings |
| `voice`, `pace`, `silence_ms` | Simran, 1.0, 800 | Sarvam `bulbul:v4` voice and the end-of-turn pause |
| `llm` | `sarvam` | Live interviewer model: `sarvam` (`sarvam-105b-conversations`) or `openai` |
| `max_minutes` | 30 | Hard limit. The interviewer starts wrapping up a minute before |
| `proctoring`, `recording` | true, true | Each one runs only if the candidate consents on the page |
| `require_consent` | false | true: the interview can't start without consent to both |
| `candidate_sees_report` | false | true (practice mode): the candidate sees the report at the end |
| `webhook_url`, `return_url` | `""` | Where the results go; a "Back" link on the finished page |
| `metadata` | `{}` | Up to 20 string pairs, echoed in the output and every webhook |

Other host routes, all with the Bearer key:

* `GET /v1/interviews/{id}`: the status. It is `created`, `in_progress`, `interrupted` (the candidate dropped; they can rejoin within 2 min), `processing`, `completed`, `failed`, `cancelled` or `expired`.
* `GET /v1/interviews/{id}/report`: the output.
* `GET /v1/interviews/{id}/report.pdf`: the report as a PDF.
* `POST /v1/interviews/{id}/cancel`: cancels an interview that hasn't started.
* `POST /v1/interviews/{id}/reprocess`: builds the report again from the stored transcript.

Errors come back as `{"error": {"code", "message"}}`.

### The guided start (recruiter interviews)

With `mock: false` the candidate's page walks through five steps before the call:

1. **Welcome**: "Hello {name}, thank you for applying for the {role} role at {company}", what the AI interview is, the recording notice, the consents and the terms. Nothing goes ahead until they agree (the service refuses with `terms_required`).
2. **Camera and microphone**: a preview and a level meter.
3. **Network**: response time, then a 1 MB download and a 512 KB upload against the service, rated good, weak or poor. Poor still lets them continue, with a warning.
4. **Phone camera** (with `second_camera` and the candidate's consent to proctoring): a QR code opens `/c/{token}` on their phone. They stand the phone so it shows the laptop screen, keyboard and hands, and see its picture on the laptop. The interview can't start until the phone's camera is on (`second_camera_needed`).
5. **Get ready**: the resume, the headphones choice, and Start.

During the call the phone checks in every 3 s and sends a picture every 10 s, stored in the interview's folder. If it goes quiet for over 15 s, the service records a `second_camera_off` proctoring signal with its length, and the laptop shows a warning with the QR code. Over 30 s in total raises a flag. When the interview ends the phone's camera turns off and the page closes itself where the phone allows it (otherwise it says the page can be closed).

The phone's camera works only over HTTPS: set `AI_INTERVIEW_PUBLIC_URL` to the service's https address. On a laptop, `http://127.0.0.1` can't be opened from a phone at all; use an HTTPS tunnel or a deployment to test it.

## Output

When the status turns `completed`, the output is in three places:

* the `interview.completed` webhook (`data`);
* `GET /v1/interviews/{id}/report`;
* `report.json` in GCS.

```jsonc
{
  "version": "ai-interview-output/1",
  "interview_id": "…", "status": "completed",
  "candidate": {"ref": "user-42", "name": "Ravi"}, "company": "Acme Payments", "mock": false,
  "role": "…", "level": "mid-level", "folder": "gs://…/interviews/ravi_acme-payments_2026-12-10_iv_…/",
  "metadata": {"application_id": "app-7"},
  "started_at": "…", "ended_at": "…", "duration_s": 912, "end_reason": "complete",   // or "time limit", "stopped" (candidate ended it), "disconnected" (no rejoin)
  "consents": {"proctoring": true, "recording": true, "at": "…"},

  "report": {
    "rubric_version": "conversational-v3",
    "overall": 72.5,                                   // 0-100
    "readiness": "Ready with polish",                  // a band
    "confidence": "medium",                            // how much evidence the score rests on
    "dimensions": {"technical_depth": 74, "problem_solving": 70, "communication": 68,
                   "evidence": 61, "relevance": 80, "role_fit": 75},
    "summary": "…", "strengths": ["…"], "improvements": ["…"], "practice_topics": ["…"], "recommendation": "…",
    "jd_coverage": [{"requirement": "Kubernetes", "status": "shown|partly|not_shown",
                     "questions": [2], "evidence": "…"}],
    "checks": {"answered": 4, "skipped": 0, "avg_words": 96, "metrics_share": 0.5, "avg_filler_rate": 0.02,
               "median_seconds_to_answer": 2, "expected_points_covered_share": 0.66, "red_flags": 0, "…": "…"},
    "score_notes": ["Communication -5: many answers were too short"],
    "per_question": [{
      "n": 1, "question": "…", "answer": "…", "asked_at_s": 3.1, "answered_at_s": 9.8,
      "score": 71, "verdict": "…", "addressed": "fully|partly|not", "kind": "technical|behavioural|…",
      "scores": {"correctness": 75, "depth": 70, "reasoning": 72, "structure": 68, "evidence": 60, "clarity": 74},
      "expected_points": [{"point": "…", "core": true, "status": "covered|partly|missed", "quote": "…"}],
      "key_points_covered": ["…"], "key_points_missed": ["…"], "red_flags": [], "stronger_answer": "…",
      "adjustments": ["Depth capped at 77: …"], "checks": {"words": 120, "has_metrics": true, "filler_rate": 0.01, "…": "…"}
    }],
    "improvement_plan": {"horizon_weeks": 4, "next_mock": "…", "basis": "…",
                         "focus_areas": [{"area": "Evidence and examples", "priority": 1, "current": 61, "target": 70,
                                          "weeks": "Week 1-2", "why": "…", "actions": ["…"], "practice": "…",
                                          "success_measure": "…", "evidence": ["…"]}]},
    "llm": {"model": "sarvam-105b", "calls": 7, "prompt_tokens": 0, "completion_tokens": 0, "failures": 0}
  },

  "proctoring": {                                      // null when proctoring was off
    "consented": true, "events": 14, "times_away": 2, "time_away_ms": 6400, "flagged": true,
    "signals": [{"kind": "tab_hidden", "label": "Switched to another tab or minimised the window", "count": 2, "total_ms": 6400, "longest_ms": 4100}],
    "flags": [{"rule": "phone_in_view", "summary": "…", "status": "open", "events": 1, "total_ms": 1500, "first_at": "…"}],
    "note": "…signals for a person to review, not a verdict…"
  },

  "transcript": [{"speaker": "interviewer|candidate", "text": "…", "at_s": 3.1, "interrupted": false}],
  "recording": {"status": "ready|off|empty|failed", "parts": 183, "bytes": 48213344, "mime": "video/webm"},
  "second_camera": {                                    // null when the phone wasn't used
    "used": true, "gaps": 1, "disconnected_s": 42.0,
    "snapshots": [{"path": "…/second_camera/0000_00012s.jpg", "offset_s": 12.4, "url": "https://…/v1/files/…"}]
  },
  "usage": {"live": {"…": "STT/LLM/TTS usage of the call"}, "report_llm": {"…": "same as report.llm"}},
  "latency": {"stt_final_ms": 310, "llm_first_ms": 620, "tts_first_audio_ms": 280, "speech_end_to_audio_ms": 1350},
  "generated_at": "…",

  "files": {                                            // signed links, valid 1 hour; the API gives fresh ones each call
    "report_json":     {"uri": "gs://…/report.json",     "path": "…", "url": "https://…/v1/files/…", "expires_in_s": 3600},
    "report_pdf":      {"…": "…"}, "transcript_json": {"…": "…"}, "transcript_txt": {"…": "…"},
    "proctoring_json": {"…": "…"}, "proctoring_pdf":  {"…": "…"}, "recording":       {"…": "…"}
  }
}
```

### Files in GCS

Each interview gets one folder, named after the candidate and the company, or marked `mock`:

```
gs://<bucket>/ai-interview/interviews/ravi-kumar_acme-payments_2026-12-10_iv_b9f508d0f79cc208/
gs://<bucket>/ai-interview/interviews/ravi-kumar_mock_2026-12-10_iv_4cc7bb612db492e4/
```

Names become lowercase with hyphens. A name with no Latin letters becomes `candidate`. The interview id at the end keeps every folder unique. `ai-interview/ids/<interview_id>` holds the folder's name, so the API and join links find it from the id. The folder holds:

| File | What it is |
| --- | --- |
| `interview.json` | The record: request, status, consents, usage. The join secret is stored only as a hash |
| `resume.txt` | The resume, sent by the host or uploaded on the page |
| `transcript.json`, `transcript.txt` | The conversation |
| `recording.webm` | Camera video plus both voices. The browser sends a piece every 5 s and the service joins them with GCS `compose` |
| `proctoring.json`, `proctoring.pdf` | Raw signals with their summary, and a one-page report for a recruiter |
| `second_camera/NNNN_SSSSSs.jpg` | Pictures from the phone (the laptop screen and hands), one every 10 s, named by their time into the interview |
| `report.json`, `report.pdf` | The output above, and the report as a PDF |
| `cost.json` | **Internal.** What the interview cost us (speech to text, voice, live LLM, report LLM; rupees, GST excluded). Never in the output, the files list or a webhook. `uv run python -m ai_interview.costs` lists every interview's cost; `--backfill` fills in older ones. Rates and settings: `ai_interview/costs.py` |

## Webhooks

Every event is a `POST` to `webhook_url`:

```json
{"event": "interview.completed", "interview_id": "…", "sent_at": "…", "metadata": {…}, "data": {…}}
```

| Event | `data` |
| --- | --- |
| `interview.started` | The status view |
| `interview.ended` | The status view. Processing has started |
| `interview.completed` | The full output, as above |
| `interview.failed` | The status view, with `error` |

Each request carries two headers:

* `X-AI-Interview-Event`;
* `X-AI-Interview-Signature: t=<unix>,v1=<hex>`, where `v1 = HMAC-SHA256(secret, "<t>." + raw body)`.

The secret is `AI_INTERVIEW_WEBHOOK_SECRET`, or the API key when that isn't set. Check it with `verify_webhook()`. Any 2xx answer counts as delivered. Anything else is retried after 2, 10 and 30 s. The service only sends to https URLs that are not on a private address.

## What runs where

| Part | Where | What |
| --- | --- | --- |
| Live call | `ai_interview/live.py`, `sarvam.py` | Ported from the bench. Mic → `saaras:v4` → `sarvam-105b-conversations` (streamed) → `bulbul:v4` voice; barge-in; the time limit; rejoin after a dropped connection |
| Proctoring | `static/proctoring.js`, `ai_interview/proctoring.py` | The browser watches tab and window focus, fullscreen and paste, and runs MediaPipe for faces, gaze and a phone in view. The AICoach rules turn those signals into flags |
| Phone camera | `static/companion.html`, `service.phone_*` | The phone's page: its camera, a check-in every 3 s, a picture every 10 s; gaps become proctoring signals |
| Recording | `static/recorder.js`, `service.put_recording_part` | MediaRecorder on the camera with the candidate's and interviewer's audio mixed. Pieces go up in order and are composed into `recording.webm` |
| Report | `ai_interview/report/` | AICoach conversational v3. One `sarvam-105b` review per answer against expected points, with quotes checked. Code-side checks and caps, JD coverage, code-computed dimension scores and readiness, then the summary and improvement plan |
| Storage | `ai_interview/storage.py` | `GcsStore` (or `LocalStore`) |
| API and page | `ai_interview/server.py`, `static/interview.*` | Host routes, the candidate page, signed file links |
