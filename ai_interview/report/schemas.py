"""What the model returns at each report step (AICoach/backend/ai_interview/evaluation/schemas.py, v3)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ExpectedPoint(BaseModel):
    """One thing a strong answer to this question covers - the fixed basis the answer is compared against."""

    point: str = Field(max_length=200)
    core: bool = False  # among the most important points (weighs double in the coverage)
    status: Literal["covered", "partly", "missed"]
    quote: str = Field(default="", max_length=300)  # word for word from the answer; verified by code


class RedFlag(BaseModel):
    kind: Literal["factual_error", "contradiction", "unsupported_claim", "blame", "other"]
    detail: str = Field(max_length=300)


class AnswerReview(BaseModel):
    addressed: Literal["fully", "partly", "not"]
    kind: Literal["technical", "behavioral", "situational", "other"]
    expected_points: list[ExpectedPoint] = Field(min_length=1, max_length=8)
    correctness: float | None = Field(default=None, ge=0, le=100)
    depth: float = Field(ge=0, le=100)
    reasoning: float = Field(ge=0, le=100)
    structure: float = Field(ge=0, le=100)
    evidence: float = Field(ge=0, le=100)
    clarity: float = Field(ge=0, le=100)
    red_flags: list[RedFlag] = Field(default=[], max_length=5)
    evidence_quote: str = Field(default="", max_length=400)
    stronger_answer: str = Field(default="", max_length=1000)
    verdict: str = Field(default="", max_length=500)


class Coverage(BaseModel):
    requirement: str = Field(max_length=200)
    status: Literal["shown", "partly", "not_shown"]
    questions: list[int] = Field(default=[], max_length=10)
    evidence: str = Field(default="", max_length=400)


class JdCoverageOut(BaseModel):
    requirements: list[Coverage] = Field(default=[], max_length=12)


class PlanItemOut(BaseModel):
    id: str = Field(max_length=40)
    why: str = Field(default="", max_length=600)
    actions: list[str] = Field(default=[], max_length=5)
    practice: str = Field(default="", max_length=600)
    success_measure: str = Field(default="", max_length=400)


class ReportOut(BaseModel):
    summary: str
    strengths: list[str] = Field(default=[], max_length=5)
    improvements: list[str] = Field(default=[], max_length=5)
    practice_topics: list[str] = Field(default=[], max_length=6)
    recommendation: str = Field(default="", max_length=800)
    plan: list[PlanItemOut] = Field(default=[], max_length=4)
