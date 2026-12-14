"""The plug-in contract: what a host sends to start an interview (InterviewRequest) and what it gets back (Launch).
The finished interview's output is described in README.md ("Output") and built by report/pipeline.py."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Level = Literal["fresher", "junior", "mid-level", "senior"]


class Candidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ref: str = Field(default="", max_length=120, description="The host's own id for the candidate (echoed back).")
    name: str = Field(default="", max_length=80, description="What the interviewer calls them (first name is enough).")


class InterviewRequest(BaseModel):
    """POST /v1/interviews. Only `role` is required; everything else has a default."""

    model_config = ConfigDict(extra="forbid")

    role: str = Field(min_length=1, max_length=120)
    level: Level = "mid-level"
    candidate: Candidate = Candidate()
    company: str = Field(default="", max_length=120, description="The company the interview is for.")
    mock: bool = Field(default=False, description="A mock (practice) interview, not a hiring one.")
    questions: int = Field(default=4, ge=1, le=10, description="Main questions (follow-ups come on top).")
    custom_questions: list[str] = Field(default=[], max_length=10,
                                        description="Asked in this order instead of AI-chosen questions.")
    focus: str = Field(default="", max_length=300, description="Topics to focus on, e.g. 'Django, SQL'.")
    job_description: str = Field(default="", max_length=8000)
    resume_text: str = Field(default="", max_length=60000)
    allow_resume_upload: bool = True  # the page offers an upload when no resume_text was sent
    # speech
    language: Literal["en-IN", "hi-IN", "auto"] = "en-IN"  # what the candidate speaks; the interviewer speaks English
    stt_mode: Literal["transcribe", "codemix", "translit", "verbatim"] = "transcribe"
    keyterms: list[str] = Field(default=[], max_length=50)
    voice: str = Field(default="", max_length=60, description="A bulbul:v4 persona, e.g. simran_enhi_customer.")
    pace: float = Field(default=1.0, ge=0.5, le=2.0)
    silence_ms: int = Field(default=800, ge=300, le=3000)
    llm: Literal["sarvam", "openai"] = "sarvam"
    max_minutes: int = Field(default=30, ge=3, le=90)
    # proctoring and recording: each runs only with the candidate's consent, given on the page
    proctoring: bool = True
    recording: bool = True
    require_consent: bool = False  # True: the interview can't start unless the candidate consents to both
    candidate_sees_report: bool = False  # True (practice): the page shows the report when it is ready
    # a recruiter interview (mock: false) opens with a guided start: a welcome with the terms, the camera and
    # microphone, a network check and, with proctoring, the candidate's phone as a second camera
    second_camera: bool = Field(default=True, description="The phone as a second camera, showing the laptop and "
                                "hands (recruiter interviews with proctoring only).")
    terms_url: str = Field(default="", max_length=500, description="Linked from the welcome step.")
    privacy_url: str = Field(default="", max_length=500, description="Linked from the welcome step.")
    # where results go
    webhook_url: str = Field(default="", max_length=500)
    return_url: str = Field(default="", max_length=500, description="A 'Back' link on the page when it is over.")
    metadata: dict[str, str] = Field(default={}, description="Echoed back in the output and every webhook.")

    @field_validator("custom_questions", "keyterms")
    @classmethod
    def _clean(cls, v: list[str]) -> list[str]:
        return [s.strip()[:500] for s in v if s and s.strip()]

    @field_validator("terms_url", "privacy_url")
    @classmethod
    def _web_link(cls, v: str) -> str:
        v = v.strip()
        if v and not v.lower().startswith(("https://", "http://")):
            raise ValueError("must be an http(s):// link")
        return v

    @field_validator("metadata")
    @classmethod
    def _small(cls, v: dict[str, str]) -> dict[str, str]:
        if len(v) > 20 or any(len(k) > 64 or len(str(x)) > 500 for k, x in v.items()):
            raise ValueError("metadata: at most 20 keys, keys up to 64 and values up to 500 characters")
        return v


class Launch(BaseModel):
    """What POST /v1/interviews returns."""

    interview_id: str
    join_url: str  # open in a tab, or <iframe allow="camera; microphone; autoplay; fullscreen">
    status: str
    expires_at: str
    status_url: str
    report_url: str
