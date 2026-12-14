"""Offline tests: a folder in place of the bucket, a fake LLM in place of Sarvam, a local webhook receiver."""

from __future__ import annotations

from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer

from ai_interview import sarvam as sc
from ai_interview.config import ServiceConfig
from ai_interview.report.schemas import AnswerReview, JdCoverageOut, ReportOut

API_KEY = "test-key"


@pytest.fixture
def cfg(tmp_path: Any) -> ServiceConfig:
    return ServiceConfig(api_key=API_KEY, webhook_secret="hook-secret", signing_key="sign-key",
                         local_store=str(tmp_path / "bucket"), public_url="http://testserver",
                         recording_grace_s=1, webhook_allow_http=True, webhook_allow_private=True)


@pytest.fixture
async def env(cfg: ServiceConfig) -> Any:
    """The service over HTTP: (client, service)."""
    from ai_interview.server import make_app
    from ai_interview.service import InterviewService
    from ai_interview.storage import LocalStore

    service = InterviewService(cfg, LocalStore(cfg.local_store))
    client = TestClient(TestServer(make_app(service)))
    await client.start_server()
    yield client, service
    await client.close()


def _first_words(text: str, n: int = 5) -> str:
    return " ".join(text.split()[:n])


async def fake_chat_json(http: Any, instructions: str, payload: dict[str, Any], model: Any, **kw: Any) -> Any:
    """What the model would return, built from the payload so quotes can be checked."""
    if model is AnswerReview:
        return AnswerReview.model_validate({
            "addressed": "fully", "kind": "technical",
            "expected_points": [
                {"point": "Names the approach", "core": True, "status": "covered", "quote": _first_words(payload["answer"])},
                {"point": "Gives a number", "core": False, "status": "covered", "quote": "a sentence never said"},
                {"point": "Explains a trade-off", "core": False, "status": "missed", "quote": ""}],
            "correctness": 80, "depth": 90, "reasoning": 70, "structure": 70, "evidence": 60, "clarity": 75,
            "red_flags": [], "evidence_quote": _first_words(payload["answer"], 3), "stronger_answer": "Add a number.",
            "verdict": "Clear but thin."})
    if model is JdCoverageOut:
        return JdCoverageOut.model_validate({"requirements": [
            {"requirement": "Python", "status": "shown", "questions": [1, 99], "evidence": "Q1"},
            {"requirement": "Kubernetes", "status": "shown", "questions": [42], "evidence": "never asked"}]})
    if model is ReportOut:
        focus = payload["focus_areas"]
        return ReportOut.model_validate({
            "summary": f"Overall {payload['scores']['overall']}.", "strengths": ["Question 1: clear"],
            "improvements": ["Add numbers"], "practice_topics": ["metrics"], "recommendation": "Practise.",
            "plan": [{"id": f["id"], "why": "Because.", "actions": ["Do this."], "practice": "Daily.",
                      "success_measure": "Score 70."} for f in focus]})
    raise AssertionError(model)


async def failing_chat_json(*args: Any, **kw: Any) -> Any:
    raise sc.SarvamError("down")


@pytest.fixture
def fake_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sc, "chat_json", fake_chat_json)


TRANSCRIPT = [
    {"speaker": "interviewer", "text": "Hi Ravi. Tell me about the payments service you built.", "at_s": 1.0,
     "interrupted": False},
    {"speaker": "candidate", "text": "I built the payments service in Django with Celery workers and it handled "
                                    "about two thousand requests a second after we added caching with Redis",
     "at_s": 20.0, "interrupted": False},
    {"speaker": "interviewer", "text": "How did you make retries safe?", "at_s": 22.0, "interrupted": False},
    {"speaker": "candidate", "text": "We used idempotency keys stored in Postgres", "at_s": 30.0, "interrupted": False},
    {"speaker": "candidate", "text": "so a retried request returned the first result", "at_s": 34.0,
     "interrupted": False},
    {"speaker": "interviewer", "text": "Thank you, the interview is complete.", "at_s": 36.0, "interrupted": False},
]
