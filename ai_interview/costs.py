"""What an interview cost us: an internal log, never part of the output, the report or a webhook.

When an interview is processed, `cost.json` is written to its folder (next to interview.json) and one line goes to
the log ("interview cost id=... total_inr=..."). It is priced from the usage the interview already records:

* speech to text (saaras): per minute, billed per second (stt_billed_s when Sarvam reports it, else the audio sent);
* text to speech (bulbul): per 1,000 characters;
* the live interviewer and the report's LLM: per 1M tokens in and out (Sarvam in rupees, OpenAI in dollars).

Rates exclude GST. Sarvam's are the ones in AICoach/backend/standalone/ai/pricing.py (docs.sarvam.ai/api/pricing,
read 19 Nov 2026); the plan is AI_INTERVIEW_SARVAM_PLAN (payg, pro, growth, business; default payg) and dollars
convert at AI_INTERVIEW_USD_INR (default 88). Change a rate here when the provider changes theirs.

    uv run python -m ai_interview.costs             # every interview's cost, newest first, and the total
    uv run python -m ai_interview.costs --backfill  # also writes cost.json for finished interviews that lack one
"""

from __future__ import annotations

import argparse
import asyncio
import math
from datetime import UTC, datetime
from typing import Any

from ai_interview import config

VERSION = "ai-interview-cost/1"
PRICES_AS_OF = "2026-11-19"
PLANS = ("payg", "pro", "growth", "business")
# rupees per minute of speech to text
STT_INR_PER_MIN = {"saaras:v4": (0.49, 0.45, 0.41, 0.38), "saaras:v3": (0.49, 0.45, 0.41, 0.38)}
# rupees per 1,000 characters of text to speech
TTS_INR_PER_1K = {"bulbul:v4-flash": (2.00, 1.85, 1.70, 1.60), "bulbul:v3": (3.00, 2.85, 2.70, 2.60)}
# per 1M tokens (currency, in, cached in, out): Sarvam 105B in rupees (introductory to the end of 2026), OpenAI in
# dollars. Cached input (the provider's prompt cache) where its price is known; None prices it as normal input.
# sarvam-105b-conversations' cached rate: Sarvam's price page as read in knxt-platform backend/knxt/ai/pricing.py
LLM_PER_1M: dict[str, tuple[str, float, float | None, float]] = {
    "sarvam-105b": ("INR", 10.0, None, 25.0),
    "sarvam-105b-conversations": ("INR", 10.0, 0.25, 25.0),
    "gpt-6-luna": ("USD", 0.10, None, 0.50),
}


def plan() -> str:
    chosen = config._get("AI_INTERVIEW_SARVAM_PLAN", "payg").lower()
    return chosen if chosen in PLANS else "payg"


def usd_inr() -> float:
    return float(config._get("AI_INTERVIEW_USD_INR", "88"))


def live_models(request: dict[str, Any]) -> dict[str, str]:
    """The models an interview's live call ran on: the service's settings, with the request's LLM choice."""
    from ai_interview import sarvam

    s = sarvam.Settings.from_env()
    live = s.openai_model if request.get("llm", s.llm) == "openai" else s.llm_model
    return {"stt": s.stt_model, "tts": s.tts_model, "live_llm": live}


def _bare(model: str) -> str:
    return model.split("/", 1)[1] if model.startswith(("openai/", "sarvam/")) else model


def llm_inr(model: str, tokens_in: int, cached: int, tokens_out: int, usd_inr: float) -> float | None:
    """Rupees for LLM tokens; cached input (part of tokens_in) at the cached rate where it is known."""
    if model not in LLM_PER_1M:
        return None
    currency, per_in, per_cached, per_out = LLM_PER_1M[model]
    cached = min(cached, tokens_in) if per_cached is not None else 0
    amount = (per_in * (tokens_in - cached) + (per_cached or 0) * cached + per_out * tokens_out) / 1_000_000
    return amount * (usd_inr if currency == "USD" else 1)


def estimate(interview_id: str, live: dict[str, Any], report_llm: dict[str, Any] | list[dict[str, Any]],
             models: dict[str, str], *, duration_s: float | None, plan: str, usd_inr: float) -> dict[str, Any]:
    """The cost of one interview. `report_llm` is the report's LLM usage, or a list of them when the report was
    built more than once (each build was paid for)."""
    tier = PLANS.index(plan)
    lines: list[dict[str, Any]] = []
    unpriced: list[str] = []

    def add(part: str, model: str, quantity: float, unit: str, inr: float, **extra: Any) -> None:
        lines.append({"part": part, "model": model, "quantity": quantity, "unit": unit, "inr": round(inr, 4), **extra})

    if live.get("stt_audio_s") or live.get("stt_billed_s"):
        seconds = live.get("stt_billed_s")
        seconds = seconds if seconds is not None else math.ceil(live.get("stt_audio_s") or 0)
        model = _bare(models["stt"])
        if model in STT_INR_PER_MIN:
            rate = STT_INR_PER_MIN[model][tier]
            add("speech_to_text", model, seconds, "seconds", rate * seconds / 60, rate_inr_per_minute=rate)
        else:
            unpriced.append(f"speech_to_text: {model}")
    if live.get("tts_chars"):
        model = _bare(models["tts"])
        if model in TTS_INR_PER_1K:
            rate = TTS_INR_PER_1K[model][tier]
            add("text_to_speech", model, live["tts_chars"], "characters", rate * live["tts_chars"] / 1000,
                rate_inr_per_1k_chars=rate)
        else:
            unpriced.append(f"text_to_speech: {model}")

    def llm(part: str, model: str, tokens_in: int, cached: int, tokens_out: int, **extra: Any) -> None:
        model = _bare(model)
        if not (tokens_in or tokens_out):
            return
        inr = llm_inr(model, tokens_in, cached, tokens_out, usd_inr)
        if inr is None:
            unpriced.append(f"{part}: {model}")
            return
        add(part, model, tokens_in + tokens_out, "tokens", inr, tokens_in=tokens_in, cached_tokens=cached,
            tokens_out=tokens_out, **extra)

    llm("live_llm", models["live_llm"], live.get("prompt_tokens") or 0, live.get("cached_tokens") or 0,
        live.get("completion_tokens") or 0, calls=live.get("llm_calls") or 0)
    runs = report_llm if isinstance(report_llm, list) else [report_llm]
    runs = [r for r in runs if r]
    if runs:
        model = runs[-1].get("model", "")
        steps: dict[str, dict[str, Any]] = {}
        for r in runs:  # tokens per report step (answer reviews, JD coverage, wording), when the run recorded them
            for step, u in (r.get("steps") or {}).items():
                if u.get("calls"):
                    s = steps.setdefault(step, {"calls": 0, "tokens_in": 0, "cached_tokens": 0, "tokens_out": 0})
                    s["calls"] += u.get("calls") or 0
                    s["tokens_in"] += u.get("prompt_tokens") or 0
                    s["cached_tokens"] += u.get("cached_tokens") or 0
                    s["tokens_out"] += u.get("completion_tokens") or 0
        for s in steps.values():
            inr = llm_inr(_bare(model), s["tokens_in"], s["cached_tokens"], s["tokens_out"], usd_inr)
            s["inr"] = round(inr, 4) if inr is not None else None
        cached = sum(s["cached_tokens"] for s in steps.values())
        llm("report_llm", model, sum(r.get("prompt_tokens") or 0 for r in runs), cached,
            sum(r.get("completion_tokens") or 0 for r in runs), calls=sum(r.get("calls") or 0 for r in runs),
            builds=len(runs), **({"steps": steps} if steps else {}))

    total = round(sum(line["inr"] for line in lines), 4)
    minutes = (duration_s or 0) / 60
    return {"version": VERSION, "interview_id": interview_id, "computed_at": datetime.now(UTC).isoformat(),
            "plan": plan, "usd_inr": usd_inr, "gst": "excluded", "prices_as_of": PRICES_AS_OF,
            "duration_s": duration_s, "lines": lines, "unpriced": unpriced, "total_inr": total,
            "total_usd": round(total / usd_inr, 4), "inr_per_minute": round(total / minutes, 2) if minutes else None,
            "report_llm_runs": runs}


def for_record(record: dict[str, Any], report_llm: dict[str, Any], earlier: dict[str, Any] | None) -> dict[str, Any]:
    """The cost of a processed interview. `earlier`: its previous cost.json, when the report is being built again."""
    runs = [*(earlier or {}).get("report_llm_runs", []), report_llm]
    return estimate(record["id"], record.get("usage") or {}, runs, live_models(record["request"]),
                    duration_s=record.get("duration_s"), plan=plan(), usd_inr=usd_inr())


def log_line(cost: dict[str, Any]) -> str:
    parts = " ".join(f"{line['part']}={line['inr']:.2f}" for line in cost["lines"])
    return (f"interview cost id={cost['interview_id']} total_inr={cost['total_inr']:.2f} "
            f"per_min={cost['inr_per_minute']} {parts} plan={cost['plan']} gst=excluded"
            + (f" unpriced={','.join(cost['unpriced'])}" if cost["unpriced"] else ""))


# ---- the command ----------------------------------------------------------------------------------------------------

async def _report(backfill: bool) -> None:
    from ai_interview.service import InterviewService, NotFound
    from ai_interview.storage import make_store

    cfg = config.ServiceConfig.from_env()
    service = InterviewService(cfg, make_store(cfg.bucket, cfg.gcs_project, cfg.local_store))
    pointers = await asyncio.to_thread(service.store.list, service._pointer(""))
    rows, total, missing = [], 0.0, 0
    for pointer in pointers:
        try:
            record = await service.get(pointer.rsplit("/", 1)[-1])
        except NotFound:
            continue
        k = service.keys(record["id"])
        try:
            cost = await service._read_json(k.cost_json)
        except FileNotFoundError:
            cost = None
            if backfill and record["status"] == "completed":
                report = await service._read_json(k.report_json)
                cost = for_record(record, report["report"]["llm"], None)
                await service._write_json(k.cost_json, cost)
        if cost is None:
            missing += 1
            continue
        total += cost["total_inr"]
        rows.append((record["created_at"], record["id"], record["request"]["role"], record.get("duration_s"), cost))
    print(f"{'created (UTC)':20} {'interview':22} {'role':24} {'min':>5} {'INR':>8} {'INR/min':>8}")
    for created, iid, role, duration, cost in sorted(rows, key=lambda r: r[0], reverse=True):
        minutes = f"{duration / 60:.1f}" if duration else "-"
        print(f"{created[:19]:20} {iid:22} {role[:24]:24} {minutes:>5} {cost['total_inr']:>8.2f} "
              f"{cost['inr_per_minute'] or '-':>8}")
    print(f"\n{len(rows)} interviews, total INR {total:.2f} (GST excluded, plan {plan()})")
    if missing:
        print(f"{missing} interviews have no cost yet (not finished, or run with --backfill)")


def main() -> None:
    p = argparse.ArgumentParser(description="What the interviews cost (internal).")
    p.add_argument("--backfill", action="store_true", help="write cost.json for finished interviews without one")
    a = p.parse_args()
    config.load_env()
    asyncio.run(_report(a.backfill))


if __name__ == "__main__":
    main()
