"""Proctoring: browser and camera signals measured in the candidate's own browser (with their consent), turned into
flags for a person to review. Ported from AICoach/backend/ai_interview/proctoring/ (same signals, same rules).

What is observed (static/proctoring.js): the page hidden or out of focus, fullscreen left, paste/copy, camera off,
microphone muted, and from the camera picture (MediaPipe, in the browser; no image leaves it for this) how many faces,
whether the head or eyes point away, and whether a phone, a book or a second person is in frame.

Never: recognising who a face belongs to, or inferring honesty, emotion, personality or ability. A flag only says
"a person should look at this", with the raw events as evidence; it never changes the interview score.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

LABELS = {
    "tab_hidden": "Switched to another tab or minimised the window",
    "window_blur": "Switched to another window or app",
    "fullscreen_exit": "Left fullscreen",
    "paste": "Pasted text",
    "copy": "Copied text",
    "camera_off": "Camera off",
    "mic_muted": "Microphone muted",
    "no_face_visible": "No face visible in the camera",
    "multiple_faces": "More than one face in the camera",
    "looking_away": "Looked away from the screen",
    "phone_visible": "A phone in the camera",
    "book_visible": "A book or notes in the camera",
    "another_person": "Another person in the camera",
    "second_camera_off": "Phone camera disconnected",  # noted by the server, from the phone's check-ins
}
TIMED = {"tab_hidden", "window_blur", "camera_off", "mic_muted", "no_face_visible", "multiple_faces", "looking_away",
         "phone_visible", "book_visible", "another_person", "second_camera_off"}
BROWSER_KINDS = set(LABELS) - {"second_camera_off"}  # what the candidate's page may report
MAX_EVENTS = 2000
MAX_DURATION_MS = 3 * 60 * 60 * 1000
NOTE = ("These are signals measured by the candidate's own browser during the interview, with their consent. "
        "A flag means a person should look at it; it is not a finding of misconduct and does not change the "
        "interview score. Faces were counted and their direction measured, never identified.")


@dataclass(frozen=True)
class Rule:
    name: str
    kinds: tuple[str, ...]
    min_count: int = 0  # flag when at least this many events...
    min_total_ms: int = 0  # ...or this much time in total
    summary: str = ""


RULES = (
    Rule("left_the_page", ("tab_hidden", "window_blur"), min_count=4, min_total_ms=60_000,
         summary="The interview page was hidden or out of focus several times or for a long time."),
    Rule("left_fullscreen", ("fullscreen_exit",), min_count=3, summary="Fullscreen was left several times."),
    Rule("clipboard_use", ("paste",), min_count=2, summary="Text was pasted during the interview."),
    Rule("camera_off", ("camera_off", "no_face_visible"), min_total_ms=60_000,
         summary="The camera was off, or no one was in frame, for over a minute."),
    Rule("another_person", ("multiple_faces", "another_person"), min_count=2,
         summary="More than one face or person was in frame more than once."),
    Rule("looking_away", ("looking_away",), min_count=8, min_total_ms=90_000,
         summary="The candidate looked away from the screen often or for long stretches."),
    Rule("phone_in_view", ("phone_visible",), min_count=1, summary="A phone was seen in the camera."),
    Rule("book_in_view", ("book_visible",), min_count=2,
         summary="A book or notes came into the camera more than once."),
    Rule("second_camera_off", ("second_camera_off",), min_total_ms=30_000,
         summary="The phone camera (laptop and hands) was disconnected for over 30 seconds."),
)


def _when(value: Any, now: datetime) -> datetime:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return now
    if parsed.tzinfo is None or abs((now - parsed).total_seconds()) > 3600:  # a wildly wrong client clock
        return now
    return parsed


def clean(events: list[dict[str, Any]], room: int, started_at: datetime | None,
          kinds: set[str] = BROWSER_KINDS) -> list[dict[str, Any]]:
    """Known kinds only, durations bounded, times checked; each with its offset from the interview's start.
    `kinds`: what this source may report (the page: BROWSER_KINDS; the server itself: any kind)."""
    now = datetime.now(UTC)
    out = []
    for e in events[: max(0, room)]:
        kind = str(e.get("kind") or "")
        if kind not in kinds:
            continue
        at = _when(e.get("at"), now)
        try:
            duration = int(e.get("duration_ms") or 0)
        except (TypeError, ValueError):
            duration = 0
        duration = max(0, min(duration, MAX_DURATION_MS)) if kind in TIMED else 0
        offset = round((at - started_at).total_seconds(), 1) if started_at else None
        out.append({"kind": kind, "at": at.isoformat(), "offset_s": offset, "duration_ms": duration})
    return out


def evaluate(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The rules applied to all events so far. Deterministic: the same events give the same flags."""
    flags = []
    for rule in RULES:
        hits = [e for e in events if e["kind"] in rule.kinds]
        total = sum(e["duration_ms"] for e in hits)
        if (rule.min_count and len(hits) >= rule.min_count) or (rule.min_total_ms and total >= rule.min_total_ms):
            flags.append({"rule": rule.name, "summary": rule.summary, "status": "open", "events": len(hits),
                          "total_ms": total, "first_at": hits[0]["at"] if hits else None})
    return flags


def summary(events: list[dict[str, Any]], consented: bool | None, enabled: bool) -> dict[str, Any] | None:
    """The proctoring section of the output. None when proctoring was off for this interview."""
    if not enabled:
        return None
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for e in events:
        by_kind.setdefault(e["kind"], []).append(e)
    signals = []
    for kind in sorted(by_kind):
        rows = by_kind[kind]
        timed = kind in TIMED
        signals.append({"kind": kind, "label": LABELS[kind], "count": len(rows),
                        "total_ms": sum(r["duration_ms"] for r in rows) if timed else None,
                        "longest_ms": max(r["duration_ms"] for r in rows) if timed else None})
    away = [s for s in signals if s["kind"] in ("tab_hidden", "window_blur")]
    flags = evaluate(events)
    return {"consented": bool(consented), "signals": signals, "events": len(events),
            "times_away": sum(s["count"] for s in away), "time_away_ms": sum(s["total_ms"] or 0 for s in away),
            "flags": flags, "flagged": bool(flags), "note": NOTE}


# ---- the PDF a recruiter downloads ---------------------------------------------------------------------------------

def _dur(ms: int | None) -> str:
    if not ms:
        return "-"
    s = round(ms / 1000)
    return f"{s // 60}m {s % 60:02d}s" if s >= 60 else f"{s}s"


def _offset(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    s = max(0, int(seconds))
    return f"{s // 60:02d}:{s % 60:02d}"


def pdf(record: dict[str, Any], events: list[dict[str, Any]], max_timeline: int = 300) -> bytes:
    from xml.sax.saxutils import escape

    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    styles = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=9.5, leading=13)
    small = ParagraphStyle("small", parent=body, fontSize=8.5, textColor=colors.HexColor("#475569"))
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=12.5, spaceBefore=10, spaceAfter=4)
    cell = ParagraphStyle("cell", parent=body, fontSize=9, leading=11.5)

    def table(rows: list[list[Any]], widths: list[float]) -> Table:
        t = Table(rows, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([
            ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 9), ("FONT", (0, 1), (-1, -1), "Helvetica", 9),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef2ff")),
            ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#cbd5e1")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")])]))
        return t

    req = record["request"]
    s = summary(events, record.get("consents", {}).get("proctoring"), True) or {}
    cand = req.get("candidate") or {}
    who = " ".join(filter(None, [cand.get("name"), f"({cand['ref']})" if cand.get("ref") else ""])) or "-"
    facts = [["Candidate", who], ["Interview", escape(f"{req['role']} ({req['level']})")],
             ["Started / ended", f"{record.get('started_at') or '-'}  to  {record.get('ended_at') or '-'}"],
             ["Interview id", record["id"]],
             ["Proctoring consent", "given" if record.get("consents", {}).get("proctoring") else
              "not given - nothing was collected"],
             ["Generated", datetime.now(UTC).strftime("%d %b %Y, %H:%M UTC")]]
    out: list[Any] = [Paragraph("Proctoring report", styles["Title"])]
    details = Table([[k, Paragraph(v if k == "Interview" else escape(str(v)), cell)] for k, v in facts],
                    colWidths=[38 * mm, 132 * mm])  # the candidate's name and ref come from outside: escaped
    details.setStyle(TableStyle([("FONT", (0, 0), (0, -1), "Helvetica-Bold", 9), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                 ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#e2e8f0"))]))
    out.append(details)
    flags = s.get("flags") or []
    out += [Paragraph("Outcome", h2),
            Paragraph(f"{len(flags)} item(s) flagged for review." if flags else "Nothing was flagged for review.",
                      body)]
    out.append(Paragraph("Flags for review", h2))
    if flags:
        rows: list[list[Any]] = [["Rule", "What was seen", "Events", "Total time"]]
        rows += [[f["rule"].replace("_", " "), Paragraph(escape(f["summary"]), cell), str(f["events"]),
                  _dur(f["total_ms"])] for f in flags]
        out.append(table(rows, [32 * mm, 88 * mm, 20 * mm, 30 * mm]))
    else:
        out.append(Paragraph("None.", body))
    out.append(Paragraph("Everything observed", h2))
    if s.get("signals"):
        rows = [["Signal", "Times", "Total time", "Longest"]]
        rows += [[Paragraph(x["label"], cell), str(x["count"]), _dur(x["total_ms"]), _dur(x["longest_ms"])]
                 for x in s["signals"]]
        out.append(table(rows, [85 * mm, 20 * mm, 32 * mm, 33 * mm]))
    else:
        out.append(Paragraph("No signals were recorded.", body))
    out.append(Paragraph("Timeline", h2))
    if events:
        rows = [["At (mm:ss)", "Signal", "Lasted"]]
        rows += [[_offset(e.get("offset_s")), LABELS.get(e["kind"], e["kind"]), _dur(e["duration_ms"])]
                 for e in events[:max_timeline]]
        out.append(table(rows, [28 * mm, 110 * mm, 32 * mm]))
        if len(events) > max_timeline:
            out.append(Paragraph(f"Only the first {max_timeline} signals are listed.", small))
    else:
        out.append(Paragraph("No signals were recorded.", body))
    out += [Spacer(1, 4 * mm), Paragraph(NOTE, small)]
    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm,
                      bottomMargin=18 * mm, title="Proctoring report", author="KonnectNXT AI Interview").build(out)
    return buf.getvalue()
