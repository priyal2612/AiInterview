"""Turn-taking: the interviewer must not answer while the candidate is still talking.

Sarvam's streaming STT closes an utterance after ~18.4 s of continuous speech. Measured on a 28 s answer:

    20.07s  vad.speech_end      speech_end_s 18.432           <- although the speaker hasn't stopped
    20.52s  transcript.final    speech_start_s 0.128 -> speech_end_s 18.432
    20.78s  vad.speech_start    (the next utterance, starting at 18.432)
    30.84s  vad.speech_end
    31.10s  transcript.final    18.432 -> 27.84

In two real runs before this fix the interviewer cut in at that point ("...we retry with exponential").
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from ai_interview import live
from ai_interview.live import LiveSession
from ai_interview.models import InterviewRequest


class _Ws:
    closed = False

    async def send_json(self, obj: Any) -> None:
        pass


async def _noop(*_: Any) -> None:
    pass


@pytest.fixture
def fast(monkeypatch: Any) -> None:
    monkeypatch.setattr(live, "CUT_GRACE_MS", 200)
    monkeypatch.setattr(live, "FINAL_WAIT_MS", 300)
    monkeypatch.setattr(live, "HOLD_QUIET_MS", 1000)


def _session() -> tuple[LiveSession, list[str]]:
    s = LiveSession(_Ws(), None, InterviewRequest(role="Dev").model_dump(), "", _noop)  # type: ignore[arg-type]
    s.opening = False
    replies: list[str] = []

    async def start_reply(answer: str | None) -> None:
        replies.append(answer or "")
        s.state = "thinking"

    s.start_reply = start_reply  # type: ignore[method-assign]
    return s, replies


async def test_a_normal_turn_answers_at_once(fast: None) -> None:
    s, replies = _session()
    await s.on_speech_start()
    await s.on_speech_end()
    assert replies == []
    await s.on_final("I used Django.", 3.2)
    assert replies == ["I used Django."]  # no added wait


async def test_a_cut_utterance_waits_for_the_rest(fast: None) -> None:
    s, replies = _session()
    await s.on_speech_start()
    await s.on_speech_end()  # the cut
    await s.on_final("For the bank call we retry with exponential", 18.3)
    await asyncio.sleep(0.05)
    await s.on_speech_start()  # speech goes on
    await asyncio.sleep(0.5)  # longer than the grace: still talking, so still no reply
    assert replies == []
    await s.on_speech_end()
    await s.on_final("backoff, only on safe errors.", 9.4)
    assert replies == ["For the bank call we retry with exponential backoff, only on safe errors."]


async def test_a_long_utterance_that_really_ended_gets_its_reply(fast: None) -> None:
    s, replies = _session()
    await s.on_speech_start()
    await s.on_speech_end()
    await s.on_final("A long answer that happened to stop at eighteen seconds.", 18.1)
    assert replies == []
    await asyncio.sleep(0.4)
    assert replies == ["A long answer that happened to stop at eighteen seconds."]


async def test_a_lost_final_does_not_freeze_the_call(fast: None) -> None:
    s, replies = _session()
    await s.on_speech_start()
    await s.on_speech_end()
    await s.on_final("First part", 18.4)
    await s.on_speech_start()
    await s.on_speech_end()  # its final never comes
    await asyncio.sleep(0.6)
    assert replies == ["First part"]


async def test_a_lost_speech_end_does_not_freeze_the_call(fast: None) -> None:
    s, replies = _session()
    await s.on_speech_start()
    await s.on_speech_end()
    await s.on_final("First part", 18.4)
    await s.on_speech_start()  # and then nothing: no speech end, no final
    await asyncio.sleep(0.5)
    assert replies == []  # within the quiet time it still counts as talking
    await asyncio.sleep(0.8)
    assert replies == ["First part"]


async def test_resuming_after_a_pause_still_cancels_a_reply_being_written(fast: None) -> None:
    s, replies = _session()
    cancelled: list[str] = []

    async def cancel_reply(why: str) -> None:
        cancelled.append(why)
        s.state = "idle"

    s.cancel_reply = cancel_reply  # type: ignore[method-assign]
    await s.on_speech_start()
    await s.on_speech_end()
    await s.on_final("I think", 1.0)
    assert replies == ["I think"]
    await s.on_speech_start()
    assert cancelled == ["candidate kept talking"]


# ---- main-question tags --------------------------------------------------------------------------------------------

def test_the_question_tag_is_never_spoken() -> None:
    assert live.speakable("[[Q2]] Now, tell me about caching.") == "Now, tell me about caching."
    assert live.speakable("Thanks. [[ q3 ]] How did you scale it?") == "Thanks. How did you scale it?"
    assert live.question_tag("Thanks. [[Q3]] How did you scale it?") == 3
    assert live.question_tag("Could you say more?") is None


def test_the_prompt_asks_for_tags_and_the_transcript_keeps_the_number() -> None:
    s, _ = _session()
    assert "[[Q1]]" in live.system_prompt(InterviewRequest(role="Dev").model_dump())
    s.marks = [{"who": "interviewer", "text": "Tell me about X.", "q": 1, "at_s": 1.0},
               {"who": "candidate", "text": "I did X.", "at_s": 5.0},
               {"who": "interviewer", "text": "Why?", "at_s": 6.0}]
    t = s.transcript()
    assert t[0]["q"] == 1 and "q" not in t[2]


def test_the_interviewer_is_told_not_to_answer_the_candidates_questions() -> None:
    prompt = live.system_prompt(InterviewRequest(role="Dev").model_dump())
    assert "You ask the questions; you never answer them" in prompt
    assert "three plus two" in prompt and "focus on the interview" in prompt
    assert "runs up to 30 minutes" in prompt  # it has no clock: it never guesses the time left
