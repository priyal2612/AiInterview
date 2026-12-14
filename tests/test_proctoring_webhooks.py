from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from ai_interview import proctoring, webhooks
from ai_interview.client import verify_webhook


def _events(kind: str, n: int, ms: int = 0) -> list[dict]:
    now = datetime.now(UTC)
    return proctoring.clean([{"kind": kind, "at": now.isoformat(), "duration_ms": ms}] * n, 1000,
                            now - timedelta(minutes=5))


def test_clean_keeps_known_kinds_and_bounds_values() -> None:
    now = datetime.now(UTC)
    out = proctoring.clean([{"kind": "paste", "at": "garbage", "duration_ms": 5000},
                            {"kind": "unknown", "at": now.isoformat()},
                            {"kind": "tab_hidden", "at": now.isoformat(), "duration_ms": 10**12}], 10, now)
    assert [e["kind"] for e in out] == ["paste", "tab_hidden"]
    assert out[0]["duration_ms"] == 0  # paste isn't timed
    assert out[1]["duration_ms"] == proctoring.MAX_DURATION_MS


def test_rules_raise_flags_only_past_their_thresholds() -> None:
    assert proctoring.evaluate(_events("tab_hidden", 3, 1000)) == []
    assert [f["rule"] for f in proctoring.evaluate(_events("tab_hidden", 4, 1000))] == ["left_the_page"]
    assert [f["rule"] for f in proctoring.evaluate(_events("phone_visible", 1, 1500))] == ["phone_in_view"]
    assert [f["rule"] for f in proctoring.evaluate(_events("no_face_visible", 1, 61_000))] == ["camera_off"]


def test_summary_and_pdf() -> None:
    events = _events("window_blur", 2, 4000) + _events("phone_visible", 1, 2000)
    s = proctoring.summary(events, True, True)
    assert s is not None and s["times_away"] == 2 and s["time_away_ms"] == 8000 and s["flagged"]
    assert proctoring.summary(events, True, False) is None
    record = {"id": "iv_x", "request": {"role": "Dev", "level": "junior", "candidate": {"name": "A", "ref": "u1"}},
              "consents": {"proctoring": True}, "started_at": None, "ended_at": None}
    assert proctoring.pdf(record, events)[:4] == b"%PDF"


def test_webhook_signature_round_trip() -> None:
    body = json.dumps({"event": "interview.completed"}).encode()
    header = webhooks.sign("s3cret", body)
    assert verify_webhook(body, header, "s3cret")["event"] == "interview.completed"
    with pytest.raises(ValueError):
        verify_webhook(body + b" ", header, "s3cret")
    with pytest.raises(ValueError):
        verify_webhook(body, webhooks.sign("s3cret", body, ts=1), "s3cret")


def test_webhook_urls_are_checked() -> None:
    with pytest.raises(webhooks.WebhookError):
        webhooks.check_url("ftp://example.com/x")
    with pytest.raises(webhooks.WebhookError):
        webhooks.check_url("http://example.com/x")
    with pytest.raises(webhooks.WebhookError):
        webhooks.check_url("https://127.0.0.1/x")
    assert webhooks.check_url("http://127.0.0.1/x", allow_http=True, allow_private=True)


def test_env_file_comments(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from ai_interview import config

    f = tmp_path / "x.env"
    f.write_text("# a comment\nA_KEY=    # required\nB_KEY=* # where\nC_KEY='a # b'\nD_KEY=x#y\n", encoding="utf-8")
    for k in ("A_KEY", "B_KEY", "C_KEY", "D_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("AI_INTERVIEW_ENV_FILE", str(f))
    config.load_env()
    import os
    assert [os.environ[k] for k in ("A_KEY", "B_KEY", "C_KEY", "D_KEY")] == ["", "*", "a # b", "x#y"]
    for k in ("A_KEY", "B_KEY", "C_KEY", "D_KEY"):
        monkeypatch.delenv(k)
