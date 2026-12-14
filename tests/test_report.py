from __future__ import annotations

from typing import Any

import pytest

from ai_interview import sarvam as sc
from ai_interview.report import pdf, pipeline, scoring
from tests.conftest import TRANSCRIPT, failing_chat_json

REQUEST = {"role": "Python Backend Developer", "level": "mid-level", "job_description": "Python, Kubernetes"}


def test_pair_turns_joins_answer_pieces_and_drops_the_closing_turn() -> None:
    pairs, unanswered = pipeline.pair_turns(TRANSCRIPT)
    assert [p["n"] for p in pairs] == [1, 2]
    assert pairs[1]["answer"] == "We used idempotency keys stored in Postgres so a retried request returned the first result"
    assert pairs[1]["asked_at_s"] == 22.0 and pairs[1]["answered_at_s"] == 34.0
    assert unanswered == 0


def test_pair_turns_counts_a_question_left_unanswered() -> None:
    t = [{"speaker": "interviewer", "text": "Q1", "q": 1}, {"speaker": "interviewer", "text": "Q2", "q": 2},
         {"speaker": "candidate", "text": "answer"}, {"speaker": "interviewer", "text": "Bye"}]
    pairs, unanswered = pipeline.pair_turns(t)
    assert [p["question"] for p in pairs] == ["Q2"] and unanswered == 1


def test_tagged_turns_group_follow_ups_and_small_talk_with_their_main_question() -> None:
    t = [{"speaker": "interviewer", "text": "Hi. Tell me about the payments service.", "q": 1, "at_s": 1.0},
         {"speaker": "candidate", "text": "Can you hear me?", "at_s": 4.0},
         {"speaker": "interviewer", "text": "Yes, clearly. Go ahead.", "at_s": 5.0},
         {"speaker": "candidate", "text": "I built it in Django with Celery workers.", "at_s": 12.0},
         {"speaker": "interviewer", "text": "How did you make retries safe?", "at_s": 13.0},
         {"speaker": "candidate", "text": "Idempotency keys in Postgres.", "at_s": 20.0},
         {"speaker": "interviewer", "text": "Thanks. Next, how do you test it?", "q": 2, "at_s": 21.0},
         {"speaker": "candidate", "text": "Pytest with a fake gateway and contract tests.", "at_s": 30.0},
         {"speaker": "interviewer", "text": "Thank you, that's the end.", "at_s": 31.0}]
    pairs, unanswered = pipeline.pair_turns(t)
    assert [p["question"] for p in pairs] == ["Hi. Tell me about the payments service.",
                                              "Thanks. Next, how do you test it?"]
    assert pairs[0]["answer"] == ("Can you hear me? I built it in Django with Celery workers. "
                                  "Idempotency keys in Postgres.")
    assert len(pairs[0]["exchange"]) == 6 and pairs[0]["exchange"][4] == {
        "speaker": "interviewer", "text": "How did you make retries safe?"}
    assert pairs[0]["asked_at_s"] == 1.0 and pairs[0]["answered_at_s"] == 20.0 and unanswered == 0


def test_without_tags_small_talk_joins_the_question_until_a_real_answer() -> None:
    t = [{"speaker": "interviewer", "text": "Tell me about your work at Greenfin."},
         {"speaker": "candidate", "text": "Yeah, okay."},
         {"speaker": "interviewer", "text": "Sure, take your time."},
         {"speaker": "candidate", "text": "Are you able to hear?"},
         {"speaker": "interviewer", "text": "Yes, I can hear you clearly."},
         {"speaker": "candidate", "text": "I led the data pipeline team and moved our jobs to Airflow last year."},
         {"speaker": "interviewer", "text": "What was the hardest part?"},
         {"speaker": "candidate", "text": "Backfills."}]
    pairs, _ = pipeline.pair_turns(t)
    assert [p["question"] for p in pairs] == ["Tell me about your work at Greenfin.", "What was the hardest part?"]


def test_verify_downgrades_a_quote_that_was_not_said() -> None:
    from ai_interview.report.schemas import AnswerReview

    out = AnswerReview.model_validate({
        "addressed": "fully", "kind": "behavioral", "correctness": 90, "depth": 80, "reasoning": 80, "structure": 80,
        "evidence": 80, "clarity": 80,
        "expected_points": [{"point": "A", "core": True, "status": "covered", "quote": "we shipped it"},
                            {"point": "B", "core": False, "status": "covered", "quote": "invented words"}]})
    r = scoring.verify(out, "Honestly, we shipped it on time.")
    assert [p["status"] for p in r["expected_points"]] == ["covered", "partly"]
    assert r["unverified"] == ["B"] and r["correctness"] is None  # not technical
    assert r["coverage"] == round((2 * 1.0 + 1 * 0.5) / 3, 2)


async def test_generate_scores_with_code_and_checks_the_model(fake_llm: None) -> None:
    report = await pipeline.generate(None, REQUEST, TRANSCRIPT, "resume text")  # type: ignore[arg-type]
    assert report["overall"] is not None and 0 <= report["overall"] <= 100
    assert report["readiness"] in {"Strong", "Ready with polish", "Getting there", "Not ready yet"}
    assert set(report["dimensions"]) == set(scoring.rubric()["dimensions"])
    q1 = report["per_question"][0]
    assert q1["key_points_covered"] == ["Names the approach"]  # the invented quote was downgraded
    assert any("capped" in a for a in q1["adjustments"])  # depth 90 capped by coverage
    # question 99 wasn't asked; Kubernetes had no real question, so it is lowered
    jd = {c["requirement"]: c for c in report["jd_coverage"]}
    assert jd["Python"]["questions"] == [1] and jd["Kubernetes"]["status"] == "partly"
    assert report["confidence"] == "low"  # only two answers
    assert report["improvement_plan"]["focus_areas"][0]["written_by"] == "ai"
    assert report["llm"]["calls"] == 0  # the fake doesn't count; real calls are counted in chat_json


async def test_generate_survives_the_llm_being_down(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sc, "chat_json", failing_chat_json)
    report = await pipeline.generate(None, REQUEST, TRANSCRIPT)  # type: ignore[arg-type]
    assert report["overall"] is None and report["readiness"] == "Not enough to assess"
    assert report["checks"]["reviews_missing"] == 2
    assert "isn't enough for a score" in report["summary"]


async def test_generate_with_no_answers_makes_no_model_call(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Any] = []

    async def spy(*a: Any, **k: Any) -> Any:
        calls.append(a)
        raise AssertionError("no call expected")

    monkeypatch.setattr(sc, "chat_json", spy)
    report = await pipeline.generate(None, REQUEST, TRANSCRIPT[:1])  # type: ignore[arg-type]
    assert calls == [] and report["per_question"] == [] and report["overall"] is None


async def test_a_very_short_answer_is_scored_by_code_without_a_model_call(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.conftest import fake_chat_json

    seen: list[str] = []

    async def counting(http: Any, instructions: str, payload: dict[str, Any], model: Any, **kw: Any) -> Any:
        seen.append(model.__name__)
        kw["usage"].calls += 1
        kw["usage"].prompt_tokens += 100
        return await fake_chat_json(http, instructions, payload, model)

    monkeypatch.setattr(sc, "chat_json", counting)
    t = [*TRANSCRIPT[:-1], {"speaker": "interviewer", "text": "Last one: how would you shard it?", "at_s": 40.0},
         {"speaker": "candidate", "text": "I don't know.", "at_s": 44.0},
         {"speaker": "interviewer", "text": "Thank you, the interview is complete.", "at_s": 46.0}]
    report = await pipeline.generate(None, {**REQUEST, "job_description": ""}, t)  # type: ignore[arg-type]
    short = report["per_question"][-1]
    assert short["addressed"] == "not" and short["score"] == 0 and "too short" in short["verdict"].lower()
    assert seen.count("AnswerReview") == 2 and "JdCoverageOut" not in seen  # the short answer made no call
    steps = report["llm_steps"]
    assert steps["answer_review"]["calls"] == 2 and steps["report"]["calls"] == 1
    assert steps["jd_coverage"]["calls"] == 0 and report["llm"]["calls"] == 3


async def test_report_pdf_builds(fake_llm: None) -> None:
    report = await pipeline.generate(None, REQUEST, TRANSCRIPT)  # type: ignore[arg-type]
    data = pdf.build({"interview_id": "iv_1", "role": "Dev", "level": "junior", "candidate": {"name": "Ravi"},
                      "report": report, "proctoring": {"flags": [], "note": "n"}})
    assert data[:4] == b"%PDF" and len(data) > 2000
