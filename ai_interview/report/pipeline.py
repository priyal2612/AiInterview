"""The report, built from the finished interview's transcript. The model reviews and explains; code verifies, caps and
scores (AICoach's conversational v3 report, AICoach/backend/ai_interview/evaluation/report_generator.py):

    1. pair_turns     the transcript as one group per main question: the question, every follow-up and bit of small
                      talk on it, and all the candidate said (by the live interviewer's [[Qn]] tags; without tags, a
                      turn joins the current question until the candidate has given a real answer)
    2. review         one model call per main question, all at once (bounded); an answer under MIN_REVIEW_WORDS is
                      scored by code as not answered, with no call: expected points for the question, each marked
                      covered / partly / missed with a word-for-word quote; addressed?, scores, red flags, a stronger
                      answer, a verdict
    3. verify         code: every quote must be in the answer, else that point drops a step; coverage computed
    4. checks         code: length, numbers, filler words, hedging, I/we, time to answer
    5. guardrails     code caps scores that contradict 3-4 (each cap listed)
    6. jd_coverage    one model call when there is a job description; code drops question numbers that weren't
                      assessed and lowers requirements with none
    7. scores         code: dimension scores, overall, readiness, confidence
    8. focus areas    code: what the improvement plan works on, in order
    9. report call    one model call: summary, strengths, improvements, practice topics, recommendation and the words
                      of the plan, given everything above (it can't change a score)

A failed model call never fails the report: a missing review is left out (and said), a failed report call is
replaced by text written from the scores.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

import aiohttp

from ai_interview import resume as resume_mod
from ai_interview import safety
from ai_interview import sarvam as sc
from ai_interview.report import scoring
from ai_interview.report.schemas import AnswerReview, ExpectedPoint, JdCoverageOut, ReportOut

log = logging.getLogger("ai_interview.report")
PROMPTS = Path(__file__).resolve().parent / "prompts"
RUBRIC_VERSION = "conversational-v3"
MIN_ANSWERS_FOR_CONFIDENCE = 3
REVIEW_CONCURRENCY = 4
MIN_REVIEW_WORDS = 8  # fewer words in a whole question's answers: not answered, scored by code without a model call
STEPS = ("answer_review", "jd_coverage", "report")


def _prompt(name: str) -> str:
    system = (PROMPTS / "system.md").read_text(encoding="utf-8").strip()
    return f"{system}\n\n{(PROMPTS / name).read_text(encoding='utf-8').strip()}"


def pair_turns(transcript: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """One group per main question: [{n, question, answer, exchange, asked_at_s, answered_at_s}], and how many main
    questions went unanswered (the closing turn excluded). `question` is the turn that asked it, `answer` everything
    the candidate said until the next main question, `exchange` every turn of it in order.

    With the live interviewer's tags (an interviewer turn with "q"), a new group starts at each new question number;
    turns before the first tag are left out. Without tags, an interviewer turn starts a new group only once the
    candidate has said at least MIN_REVIEW_WORDS on the current one, so "take your time" or "can you hear me" stay
    with their question."""
    tagged = any(e.get("q") for e in transcript if e.get("speaker") == "interviewer")
    groups: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for entry in transcript:
        text = (entry.get("text") or "").strip()
        if not text:
            continue
        if entry["speaker"] == "interviewer":
            if tagged:
                starts = bool(entry.get("q")) and (current is None or entry["q"] != current["q"])
            else:
                starts = current is None or len(current["answer"].split()) >= MIN_REVIEW_WORDS
            if starts:
                current = {"question": text, "answer": "", "exchange": [], "q": entry.get("q"),
                           "asked_at_s": entry.get("at_s"), "answered_at_s": None}
                groups.append(current)
        elif current is not None:
            current["answer"] = f"{current['answer']} {text}".strip()
            current["answered_at_s"] = entry.get("at_s")
        if current is not None:
            current["exchange"].append({"speaker": entry["speaker"], "text": text})
    if groups and not groups[-1]["answer"]:
        groups.pop()  # the closing turn (or a last question that was never answered: the interview ended)
    unanswered = sum(1 for g in groups if not g["answer"])
    answered = [g for g in groups if g["answer"]]
    for n, g in enumerate(answered, start=1):
        g["n"] = n
        del g["q"]
    return answered, unanswered


class Llm:
    def __init__(self, http: aiohttp.ClientSession, llm: str, sarvam_model: str, openai_model: str) -> None:
        self.http, self.llm, self.sarvam_model, self.openai_model = http, llm, sarvam_model, openai_model
        self.steps = {step: sc.JsonUsage() for step in STEPS}  # tokens per report step, for the cost log

    @property
    def usage(self) -> sc.JsonUsage:
        total = sc.JsonUsage()
        for u in self.steps.values():
            for name in ("calls", "prompt_tokens", "cached_tokens", "completion_tokens", "failures"):
                setattr(total, name, getattr(total, name) + getattr(u, name))
        return total

    @property
    def model(self) -> str:
        return f"openai/{self.openai_model}" if self.llm == "openai" else self.sarvam_model

    async def json(self, step: str, prompt_file: str, payload: dict[str, Any], model: Any, max_tokens: int) -> Any:
        return await sc.chat_json(self.http, _prompt(prompt_file), payload, model, llm=self.llm,
                                  sarvam_model=self.sarvam_model, openai_model=self.openai_model,
                                  max_tokens=max_tokens, usage=self.steps[step])


def _context(request: dict[str, Any], resume_text: str) -> dict[str, Any]:
    """The role, job description and resume every step sees: cleaned, the resume without instructions to the AI."""
    return {"role": safety.clean_text(request["role"], one_line=True, limit=120),
            "seniority": request.get("level", "mid-level"),
            "job_description": safety.clean_text(request.get("job_description", ""))[:6000],
            "resume": resume_mod.prepare(resume_text)[0][:6000]}


async def _review_all(llm: Llm, ctx: dict[str, Any], pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    gate = asyncio.Semaphore(REVIEW_CONCURRENCY)

    async def one(i: int, qa: dict[str, Any]) -> dict[str, Any]:
        checks = scoring.answer_checks(qa)
        review: dict[str, Any] | None = None
        if checks["words"] < MIN_REVIEW_WORDS:  # nothing to judge: no model call
            out = AnswerReview(addressed="not", kind="other", depth=0, reasoning=0, structure=0, evidence=0, clarity=0,
                               expected_points=[ExpectedPoint(point="An answer to the question", core=True,
                                                              status="missed")],
                               verdict=f"Too short to assess ({checks['words']} words): the question wasn't answered.")
            review = scoring.guardrails(scoring.verify(out, qa["answer"]), checks)
            return {"qa": qa, "checks": checks, "review": {**review, "by_code": True}}
        payload = {**ctx, "question": qa["question"], "answer": qa["answer"][:6000],
                   "earlier_answers": [{"question": p["question"], "answer": p["answer"][:600]}
                                       for p in pairs[max(0, i - 4):i]]}
        if sum(1 for e in qa["exchange"] if e["speaker"] == "interviewer") > 1:  # follow-ups or small talk
            payload["exchange"] = [{**e, "text": e["text"][:1500]} for e in qa["exchange"]]
        async with gate:
            try:
                out = await llm.json("answer_review", "answer_review_v3.txt", payload, AnswerReview, max_tokens=2500)
                review = scoring.guardrails(scoring.verify(out, qa["answer"]), checks)
                hits = safety.find_injections(qa["answer"])
                if hits:  # the candidate tried to instruct the grader: flagged, and capped whatever the model said
                    review = scoring.manipulation(review, hits)
            except sc.SarvamError as exc:
                log.warning("answer review failed n=%s: %s", qa["n"], exc)
        return {"qa": qa, "checks": checks, "review": review}

    return list(await asyncio.gather(*(one(i, qa) for i, qa in enumerate(pairs))))


async def _jd_coverage(llm: Llm, ctx: dict[str, Any], answers: list[dict[str, Any]]) -> tuple[list[dict], list[str]]:
    assessed = [a for a in answers if a["review"]]
    if not ctx["job_description"] or not assessed:
        return [], []
    payload = {**ctx, "answers": [{"n": a["qa"]["n"], "question": a["qa"]["question"],
                                   "answer": a["qa"]["answer"][:1500],
                                   "covered_points": a["review"]["key_points_covered"]} for a in assessed]}
    try:
        out = await llm.json("jd_coverage", "jd_coverage_v1.txt", payload, JdCoverageOut, max_tokens=2500)
    except sc.SarvamError as exc:
        log.warning("jd coverage failed: %s", exc)
        return [], ["Job description coverage couldn't be checked (AI unavailable)."]
    valid = {a["qa"]["n"] for a in assessed}
    lower = {"shown": "partly", "partly": "not_shown", "not_shown": "not_shown"}
    rows, lowered = [], 0
    for c in out.requirements:
        r = c.model_dump()
        r["questions"] = sorted({n for n in r["questions"] if n in valid})
        if r["status"] != "not_shown" and not r["questions"]:
            r["status"], lowered = lower[r["status"]], lowered + 1
        rows.append(r)
    notes = [f"{lowered} job requirement(s) lowered: no assessed answer showed them."] if lowered else []
    return rows, notes


def _per_question(a: dict[str, Any]) -> dict[str, Any]:
    qa, r = a["qa"], a["review"]
    out = {"n": qa["n"], "question": qa["question"], "answer": qa["answer"][:4000],
           "asked_at_s": qa["asked_at_s"], "answered_at_s": qa["answered_at_s"], "checks": a["checks"]}
    if r is None:
        return {**out, "score": None, "verdict": "This answer couldn't be reviewed (AI unavailable).",
                "addressed": None, "expected_points": [], "key_points_covered": [], "key_points_missed": [],
                "red_flags": [], "stronger_answer": "", "adjustments": [], "scores": {}}
    return {**out, "score": scoring.answer_score(r), "verdict": r.get("verdict") or "", "addressed": r["addressed"],
            "kind": r["kind"], "coverage": r.get("coverage"), "expected_points": r["expected_points"],
            "key_points_covered": r["key_points_covered"], "key_points_missed": r["key_points_missed"],
            "red_flags": r.get("red_flags") or [], "stronger_answer": r.get("stronger_answer") or "",
            "adjustments": r.get("adjustments") or [], "scores": {k: r.get(k) for k in scoring.ANSWER_SCORES}}


def _fallback_text(overall: float | None, readiness: str, focus: list[dict[str, Any]], answered: int) -> ReportOut:
    if overall is None:
        summary = (f"The interview had {answered} answer(s) that could be assessed, which isn't enough for a score. "
                   "Answer at least three questions fully in your next interview.")
    else:
        first = f" The most important thing to work on is {focus[0]['area'].lower()}." if focus else ""
        summary = f"You scored {overall:.0f} out of 100 ({readiness}) across {answered} answers.{first}"
    return ReportOut(summary=summary, recommendation=readiness)


async def generate(http: aiohttp.ClientSession, request: dict[str, Any], transcript: list[dict[str, Any]],
                   resume_text: str = "", *, llm: str = "sarvam", sarvam_model: str = "sarvam-105b",
                   openai_model: str = "gpt-6-luna", resume_instructions_removed: int = 0) -> dict[str, Any]:
    client = Llm(http, llm, sarvam_model, openai_model)
    removed = resume_instructions_removed + resume_mod.prepare(resume_text)[1]
    ctx = _context(request, resume_text)
    pairs, unanswered = pair_turns(transcript)
    answers = await _review_all(client, ctx, pairs) if pairs else []
    checks = scoring.interview_checks([a["checks"] for a in answers], unanswered)
    assessed = [a["review"] for a in answers if a["review"]]
    checks["reviews_missing"] = sum(1 for a in answers if a["review"] is None)
    shares = [r["coverage"] for r in assessed if r.get("coverage") is not None]
    checks["expected_points_covered_share"] = round(sum(shares) / len(shares), 2) if shares else None
    checks["red_flags"] = sum(len(r.get("red_flags") or []) for r in assessed)
    checks["answers_capped"] = sum(1 for r in assessed if r.get("adjustments"))
    checks["manipulation_attempts"] = sum(1 for r in assessed if r.get("manipulation"))

    coverage, notes = await _jd_coverage(client, ctx, answers)
    scorable = bool(assessed)
    dimensions, overall, score_notes = scoring.dimension_scores(answers, checks, coverage) if scorable else ({}, 0, [])
    notes = score_notes + notes
    checks["resume_instructions_removed"] = removed
    if removed:
        notes.append(f"The resume contained {removed} sentence(s) written to instruct the AI; they were left out.")
    if not scorable:
        notes.append("No score: no answer could be assessed.")
    confidence = "low" if len(pairs) < MIN_ANSWERS_FOR_CONFIDENCE or checks["reviews_missing"] else "normal"
    if len(pairs) < MIN_ANSWERS_FOR_CONFIDENCE:
        notes.append(f"Low confidence: only {len(pairs)} answer(s) - answer at least {MIN_ANSWERS_FOR_CONFIDENCE} "
                     "questions for a reliable report.")
    if checks["reviews_missing"]:
        notes.append(f"{checks['reviews_missing']} answer(s) couldn't be reviewed (AI unavailable) and are left out.")
    readiness = scoring.readiness(overall) if scorable else "Not enough to assess"
    focus = scoring.focus_areas(dimensions, answers, checks, coverage) if scorable else []
    per_question = [_per_question(a) for a in answers]

    text: ReportOut | None = None
    if pairs:
        payload = {**ctx, "checks": checks, "jd_coverage": coverage,
                   "scores": {"overall": overall if scorable else None, "readiness": readiness,
                              "dimensions": dimensions, "confidence": confidence, "score_notes": notes},
                   "focus_areas": [{k: f[k] for k in ("id", "area", "current", "target", "questions", "evidence",
                                                      "missed_points")} for f in focus],
                   "answers": [{"n": q["n"], "question": q["question"], "answer": q["answer"][:1500],
                                "score": q["score"], "review": {k: q.get(k) for k in (
                                    "addressed", "kind", "coverage", "key_points_covered", "key_points_missed",
                                    "red_flags", "adjustments", "verdict", "scores")}} for q in per_question]}
        try:
            text = await client.json("report", "report_v3.txt", payload, ReportOut, max_tokens=4000)
        except sc.SarvamError as exc:
            log.warning("report call failed: %s", exc)
            notes.append("The written summary is a short version: the AI was unavailable when the report was made.")
    if text is None:
        text = _fallback_text(overall if scorable else None, readiness, focus, len(pairs))

    total = client.usage
    return {
        "rubric_version": RUBRIC_VERSION,
        "overall": overall if scorable else None,
        "readiness": readiness,
        "confidence": confidence if scorable else "low",
        "dimensions": dimensions,
        "summary": text.summary,
        "strengths": text.strengths,
        "improvements": text.improvements,
        "practice_topics": text.practice_topics,
        "recommendation": text.recommendation,
        "jd_coverage": coverage,
        "checks": checks,
        "score_notes": notes,
        "per_question": per_question,
        "improvement_plan": scoring.assemble_plan(focus, text.plan, overall if scorable else None, request["role"]),
        "llm": {"model": client.model, "calls": total.calls, "prompt_tokens": total.prompt_tokens,
                "completion_tokens": total.completion_tokens, "failures": total.failures},
        # internal: tokens per step, for the cost log; the service takes it out before the output is written
        "llm_steps": {step: {"calls": u.calls, "prompt_tokens": u.prompt_tokens, "cached_tokens": u.cached_tokens,
                             "completion_tokens": u.completion_tokens, "failures": u.failures}
                      for step, u in client.steps.items()},
    }
