"""Everything in the report that is code, not model: fixed checks on the answers, verification of the model's review,
score caps, dimension scores, readiness and the improvement plan's focus areas. Ported from
AICoach/backend/ai_interview/evaluation/{signals,answer_review,scoring_service,improvement_plan}.py (rubric v3).

An "answer" here is one pair from the transcript: {"n", "question", "answer", "asked_at_s", "answered_at_s"}.
"""

from __future__ import annotations

import json
import re
import statistics
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Any

from ai_interview.report.schemas import AnswerReview, PlanItemOut

RUBRIC_FILE = Path(__file__).resolve().parent / "rubric.json"
DOWNGRADE = {"covered": "partly", "partly": "missed"}


@cache
def rubric() -> dict[str, Any]:
    return json.loads(RUBRIC_FILE.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


# ---- fixed checks (no model) ---------------------------------------------------------------------------------------

TOO_SHORT_WORDS = 25
RAMBLING_WORDS = 350
FILLERS = re.compile(r"\b(um+|uh+|erm|hmm+|like(?=\s*,)|basically|actually|you know|i mean|sort of|kind of|"
                     r"matlab|toh)\b", re.I)
HEDGES = re.compile(r"\b(i think maybe|not sure|i guess|probably|i don'?t know|maybe|kind of|i'?m not certain)\b", re.I)
METRICS = re.compile(r"\d+(\.\d+)?\s*(%|percent|x\b|ms\b|s\b|sec|seconds|minutes|hours|days|users|customers|requests|"
                     r"rps|qps|k\b|m\b|million|lakh|crore|gb|mb|tb)|\b(?!(?:19|20)\d{2}\b)\d{2,}\b", re.I)
NUMBER_WORDS = re.compile(r"\b(percent|million|thousand|hundred|lakh|crore|twice|double|half)\b", re.I)
I_WORDS = re.compile(r"\b(i|i'm|i've|i'd|my|me|maine|mera|meri)\b", re.I)
WE_WORDS = re.compile(r"\b(we|we're|we've|our|us|humne|hamara)\b", re.I)


def answer_checks(qa: dict[str, Any]) -> dict[str, Any]:
    text = qa.get("answer") or ""
    words = len(text.split())
    i_count, we_count = len(I_WORDS.findall(text)), len(WE_WORDS.findall(text))
    asked, answered = qa.get("asked_at_s"), qa.get("answered_at_s")
    seconds = answered - asked if asked is not None and answered is not None else None
    return {
        "words": words,
        "too_short": words < TOO_SHORT_WORDS,
        "rambling": words > RAMBLING_WORDS,
        # speech recognition writes many numbers as words ("thirty percent")
        "has_metrics": bool(METRICS.search(text) or NUMBER_WORDS.search(text)),
        "filler_rate": round(len(FILLERS.findall(text)) / words, 3) if words else 0.0,
        "hedges": len(HEDGES.findall(text)),
        "ownership": "mostly I" if i_count > we_count * 1.5 else "mostly we" if we_count > i_count * 1.5 else "mixed",
        "seconds_to_answer": round(seconds) if seconds is not None and seconds >= 0 else None,
        "off_topic": False,  # the review's "addressed" covers relevance here
        "background": False,
    }


def interview_checks(per_answer: list[dict[str, Any]], unanswered: int) -> dict[str, Any]:
    n = len(per_answer) or 1
    times = [a["seconds_to_answer"] for a in per_answer if a["seconds_to_answer"] is not None]
    return {
        "answered": len(per_answer),
        "skipped": unanswered,
        "off_topic_answers": 0,
        "background_noise": 0,
        "avg_words": round(sum(a["words"] for a in per_answer) / n),
        "too_short_share": round(sum(a["too_short"] for a in per_answer) / n, 2),
        "rambling_share": round(sum(a["rambling"] for a in per_answer) / n, 2),
        "metrics_share": round(sum(a["has_metrics"] for a in per_answer) / n, 2),
        "avg_filler_rate": round(sum(a["filler_rate"] for a in per_answer) / n, 3),
        "hedges": sum(a["hedges"] for a in per_answer),
        "median_seconds_to_answer": round(statistics.median(times)) if times else None,
    }


# ---- the model's review, verified ----------------------------------------------------------------------------------

def _norm(text: str) -> str:
    return re.sub(r"[^\w]+", " ", text.lower()).strip()


def said(quote: str, answer: str) -> bool:
    """The quote is in the answer word for word (case, punctuation and spacing ignored)."""
    q = _norm(quote)
    return bool(q) and f" {q} " in f" {_norm(answer)} "


def verify(out: AnswerReview, answer: str) -> dict[str, Any]:
    """The review with its checklist checked against the answer: a point whose quote isn't in the answer drops a
    step; coverage (0..1) is computed here, core points weighing double."""
    if out.evidence_quote and not said(out.evidence_quote, answer):
        out.evidence_quote = ""
    if out.kind != "technical":
        out.correctness = None
    cfg = rubric()["expected_points"]
    r = out.model_dump()
    unverified: list[str] = []
    for p in r["expected_points"]:
        if p["status"] == "missed":
            p["quote"] = ""
            continue
        if not said(p["quote"], answer):
            unverified.append(p["point"])
            p["status"], p["quote"] = DOWNGRADE[p["status"]], ""
    points = r["expected_points"]
    weights = [cfg["core_weight"] if p["core"] else cfg["supporting_weight"] for p in points]
    total = sum(weights)
    r["coverage"] = round(sum(w * cfg[p["status"]] for w, p in zip(weights, points, strict=True)) / total, 2) \
        if total else None
    r["key_points_covered"] = [p["point"] for p in points if p["status"] == "covered"]
    r["key_points_missed"] = [p["point"] + (" (only partly)" if p["status"] == "partly" else "")
                              for p in sorted(points, key=lambda p: not p["core"]) if p["status"] != "covered"]
    r["unverified"] = unverified
    return r


ANSWER_SCORES = ("correctness", "depth", "reasoning", "structure", "evidence", "clarity")
SCORE_LABELS = {"correctness": "Correctness", "depth": "Depth", "reasoning": "Reasoning", "structure": "Structure",
                "evidence": "Evidence", "clarity": "Clarity"}
ADDRESSED = {"fully": 100.0, "partly": 50.0, "not": 0.0}
COVERED = {"shown": 100.0, "partly": 50.0, "not_shown": 0.0}


def _mean(values: Sequence[float | None], default: float = 0.0) -> float:
    present = [v for v in values if v is not None]
    return sum(present) / len(present) if present else default


def guardrails(review: dict[str, Any], checks: dict[str, Any]) -> dict[str, Any]:
    """Cap scores that contradict what was verified; every cap is listed in review["adjustments"]."""
    caps = rubric()["answer_caps"]
    r = {**review, "model_scores": {k: review.get(k) for k in ANSWER_SCORES}}
    notes: list[str] = []

    def cap(name: str, limit: float, why: str) -> None:
        value = r.get(name)
        if value is not None and value > limit:
            r[name] = float(round(limit))
            notes.append(f"{SCORE_LABELS[name]} capped at {round(limit)}: {why}.")

    coverage = r.get("coverage")
    if coverage is not None:
        floor = caps["coverage_depth_floor"]
        cap("depth", floor + (100 - floor) * coverage,
            f"the answer covered {round(coverage * 100)}% of the expected points")
    if checks.get("too_short"):
        cap("depth", caps["too_short_depth"], f"only {checks.get('words', 0)} words")
    for flag in r.get("red_flags") or []:
        for name, limit in caps["red_flags"].get(flag["kind"], {}).items():
            cap(name, limit, f"{flag['kind'].replace('_', ' ')} - {flag['detail']}")
    limit = caps["addressed"].get(r["addressed"])
    if limit is not None:
        why = ("the answer only partly addressed the question" if r["addressed"] == "partly"
               else "the answer didn't address the question")
        for name in ANSWER_SCORES:
            cap(name, limit, why)
    r["adjustments"] = notes
    return r


def manipulation(review: dict[str, Any], hits: list[str]) -> dict[str, Any]:
    """An answer that tried to instruct the AI reviewing it: a red flag for the recruiter, and every score capped."""
    limit = float(rubric()["answer_caps"]["manipulation"])
    r = {**review, "manipulation": True}
    r["red_flags"] = [*(r.get("red_flags") or []),
                      {"kind": "other", "detail": f'Tried to instruct the AI that reviews answers: "{hits[0][:120]}"'}]
    for name in ANSWER_SCORES:
        if r.get(name) is not None and r[name] > limit:
            r[name] = limit
    r["adjustments"] = [*(r.get("adjustments") or []),
                        f"All scores capped at {limit:.0f}: the answer tried to instruct the AI grader."]
    return r


def answer_score(review: dict[str, Any]) -> float:
    cfg = rubric()
    base = _mean([review.get(k) for k in ANSWER_SCORES])
    coverage = review.get("coverage")
    if coverage is not None:
        w = cfg["answer_score"]["coverage_weight"]
        base = (1 - w) * base + w * coverage * 100
    limit = cfg["answer_caps"]["addressed"].get(review["addressed"])
    if review.get("manipulation"):
        limit = min(limit if limit is not None else 100, cfg["answer_caps"]["manipulation"])
    return round(min(base, limit) if limit is not None else base, 1)


def weighted_overall(dimensions: dict[str, float]) -> tuple[dict[str, float], float]:
    r = rubric()
    known = {k: max(0.0, min(100.0, float(v))) for k, v in dimensions.items() if k in r["dimensions"]}
    fallback = sum(known.values()) / len(known) if known else 0.0
    full = {k: round(known.get(k, fallback), 1) for k in r["dimensions"]}
    overall = sum(full[k] * w for k, w in r["weights"].items())
    return full, round(overall, 1)


def dimension_scores(answers: list[dict[str, Any]], checks: dict[str, Any],
                     coverage: list[dict[str, Any]]) -> tuple[dict[str, float], float, list[str]]:
    """(dimensions, overall, notes): every adjustment is listed in notes so the report can show why."""
    notes: list[str] = []
    rv = [a["review"] for a in answers if a["review"]]
    dims = {
        "technical_depth": _mean([_mean([r["correctness"], r["depth"],
                                         None if r.get("coverage") is None else r["coverage"] * 100]) for r in rv]),
        "problem_solving": _mean([_mean([r["reasoning"], r["depth"]]) for r in rv]),
        "communication": _mean([_mean([r["clarity"], r["structure"]]) for r in rv]),
        "evidence": _mean([r["evidence"] for r in rv]),
        "relevance": _mean([ADDRESSED[r["addressed"]] for r in rv]),
    }
    if checks["avg_filler_rate"] > 0.08:
        dims["communication"] -= 10
        notes.append("Communication -10: heavy filler words (over 8% of words).")
    if checks["too_short_share"] + checks["rambling_share"] > 0.3:
        dims["communication"] -= 5
        notes.append("Communication -5: many answers were too short or rambling.")
    if checks["answered"] and checks["metrics_share"] < 0.3:
        dims["evidence"] -= 5
        notes.append("Evidence -5: fewer than a third of answers mentioned a number or result.")
    if coverage:
        dims["role_fit"] = _mean([COVERED[c["status"]] for c in coverage])
    else:
        dims["role_fit"] = _mean([dims["technical_depth"], dims["problem_solving"]])
        notes.append("Role fit: no job description, so it is the mean of technical depth and problem solving.")
    capped = sum(1 for r in rv if r.get("adjustments"))
    if capped:
        notes.append(f"{capped} answer(s) had a score capped where it didn't match what the answer showed "
                     "(see each question).")
    full, overall = weighted_overall(dims)
    return full, overall, notes


def readiness(overall: float) -> str:
    return next(label for floor, label in rubric()["readiness"] if overall >= floor)


def next_band(overall: float | None) -> tuple[int, str] | None:
    above = [(floor, label) for floor, label in rubric()["readiness"] if floor > (overall or 0)]
    return (int(above[-1][0]), above[-1][1]) if above else None


# ---- the improvement plan ------------------------------------------------------------------------------------------

AREA_LABELS = {"technical_depth": "Technical depth", "problem_solving": "Problem solving",
               "communication": "Communication", "evidence": "Evidence and examples",
               "relevance": "Answering the question asked", "role_fit": "Fit with the job description"}
PLAN_BASIS = ("The focus areas, their order, the scores and the targets come from your scores and the checks on your "
              "answers; the actions and drills are written for this interview by AI.")
DEFAULT_ACTIONS: dict[str, dict[str, Any]] = {
    "technical_depth": {"actions": ["Study each missed point and explain it aloud in under two minutes.",
                                    "Re-answer your weakest question covering the how, the why, one trade-off and "
                                    "one edge case."],
                        "practice": "Answer three questions from this interview aloud in 2-3 minutes each."},
    "problem_solving": {"actions": ["Think aloud: the problem, the options, and why you chose one.",
                                    "Name at least one trade-off in every technical answer."],
                        "practice": "Solve one design or debugging problem a day out loud."},
    "communication": {"actions": ["Lead with the point, then two or three details, then a one-line close.",
                                  "Keep answers between about 60 and 250 words."],
                      "practice": "Record a 2-minute answer each day and listen back for structure and fillers."},
    "evidence": {"actions": ["Use STAR: situation, task, your own action, the result.",
                             "End every experience answer with a measurable result."],
                 "practice": "Write five STAR stories from your resume, each ending with a number."},
    "relevance": {"actions": ["Answer the question in your first sentence, then add the detail.",
                              "Ask a short clarifying question instead of guessing."],
                  "practice": "Answer ten short questions with a one-sentence direct answer first."},
    "role_fit": {"actions": ["Match each job requirement to an example from your own experience.",
                             "Bring the requirements you didn't show into your answers."],
                 "practice": "Prepare a 1-minute example for each missed requirement."},
}


def _area_value(dimension: str, r: dict[str, Any]) -> float | None:
    coverage = None if r.get("coverage") is None else r["coverage"] * 100
    return {"technical_depth": lambda: _mean([r["correctness"], r["depth"], coverage]),
            "problem_solving": lambda: r["reasoning"],
            "communication": lambda: _mean([r["clarity"], r["structure"]]),
            "evidence": lambda: r["evidence"],
            "relevance": lambda: ADDRESSED[r["addressed"]]}.get(dimension, lambda: None)()


def focus_areas(dimensions: dict[str, float], answers: list[dict[str, Any]], checks: dict[str, Any],
                coverage: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not dimensions:
        return []
    r = rubric()
    cfg, weights = r["plan"], r["weights"]
    below = [(d, s) for d, s in dimensions.items() if s < cfg["target"]]
    if below:
        chosen = sorted(below, key=lambda ds: (-(cfg["target"] - ds[1]) * weights[ds[0]], ds[1]))
        target = cfg["target"]
    else:
        weakest = min(dimensions.items(), key=lambda ds: ds[1])
        chosen, target = ([weakest] if weakest[1] < cfg["polish_target"] else []), cfg["polish_target"]
    scored = [a for a in answers if a["review"]]
    out = []
    for i, (d, score) in enumerate(chosen[: cfg["max_focus_areas"]], start=1):
        facts: list[str] = []
        if d == "role_fit":
            gaps = [c for c in coverage if c["status"] != "shown"]
            facts.append(f"{len(gaps)} of {len(coverage)} job requirements weren't clearly shown." if coverage
                         else "No job description was given, so role fit follows technical depth and problem solving.")
            questions = sorted({n for c in gaps for n in c["questions"]})[:3]
            missed = [c["requirement"] + (" (only partly)" if c["status"] == "partly" else "") for c in gaps][:4]
        else:
            ranked = sorted(((v, a) for a in scored if (v := _area_value(d, a["review"])) is not None
                             and v < cfg["weak_answer_below"]), key=lambda va: va[0])
            weak = [a for _, a in ranked[:3]]
            questions = [a["qa"]["n"] for a in weak]
            missed = [f"Question {a['qa']['n']}: {p}" for a in weak for p in a["review"]["key_points_missed"]][:4]
            if d == "communication" and checks.get("avg_filler_rate", 0) > 0.05:
                facts.append(f"Filler words were {round(checks['avg_filler_rate'] * 100)}% of your words.")
            if d == "evidence":
                facts.append(f"{round(checks.get('metrics_share', 0) * 100)}% of answers mentioned a number or "
                             "result.")
            if d == "technical_depth" and checks.get("expected_points_covered_share") is not None:
                facts.append(f"Your answers covered {round(checks['expected_points_covered_share'] * 100)}% of the "
                             "points a strong answer would.")
        out.append({"id": d, "area": AREA_LABELS.get(d, d), "priority": i, "current": round(score),
                    "target": target, "questions": questions, "evidence": facts, "missed_points": missed})
    return out


def assemble_plan(focus: list[dict[str, Any]], items: list[PlanItemOut], overall: float | None,
                  role: str) -> dict[str, Any]:
    by_id = {i.id: i for i in items}
    areas = []
    for f in focus:
        m, d = by_id.get(f["id"]), DEFAULT_ACTIONS.get(f["id"], DEFAULT_ACTIONS["technical_depth"])
        actions = [a.strip() for a in (m.actions if m else []) if a.strip()]
        detail = (f["evidence"] or f["missed_points"] or [""])[0]
        areas.append({
            **f, "weeks": f"Week {f['priority']}-{f['priority'] + 1}",
            "why": (m.why.strip() if m and m.why.strip()
                    else f"{f['area']} is {f['current']}/100 against a target of {f['target']}. {detail}".strip()),
            "actions": actions or d["actions"],
            "practice": m.practice.strip() if m and m.practice.strip() else d["practice"],
            "success_measure": (m.success_measure.strip() if m and m.success_measure.strip()
                                else f"{f['area']} at {f['target']} or above in your next mock interview."),
            "written_by": "ai" if m and actions else "default"})
    weeks = (len(areas) + 1) if areas else 0
    what = f"mock interview for {role}" if role else "mock interview"
    if overall is None:
        next_mock = f"Take another {what} and answer at least three questions fully, so they can be assessed."
    elif (band := next_band(overall)) is None:
        next_mock = f"Keep it up: take a {what} at a harder level and stay at 85 or above."
    else:
        next_mock = f"After week {weeks}, take another {what} and aim for {band[0]}+ overall ({band[1]})."
    return {"horizon_weeks": weeks, "focus_areas": areas, "next_mock": next_mock, "basis": PLAN_BASIS}
