"""The internal cost log: what one interview cost us, priced from its usage."""

from __future__ import annotations

import pytest

from ai_interview import costs

# the usage of a real 2 min 22 s interview (iv_e2ede932c4c84476)
LIVE = {"llm_calls": 15, "prompt_tokens": 28008, "completion_tokens": 325, "reasoning_tokens": 0,
        "tts_chars": 1302, "tts_audio_s": 76.18, "stt_audio_s": 137.9, "stt_billed_s": None}
REPORT_LLM = {"model": "sarvam-105b", "calls": 15, "prompt_tokens": 51066, "completion_tokens": 8132, "failures": 0}
MODELS = {"stt": "saaras:v4", "tts": "bulbul:v4-flash", "live_llm": "sarvam-105b-conversations"}


def test_a_real_interview_is_priced_part_by_part() -> None:
    c = costs.estimate("iv_x", LIVE, REPORT_LLM, MODELS, duration_s=141.7, plan="payg", usd_inr=88)
    parts = {line["part"]: line["inr"] for line in c["lines"]}
    assert parts == {"speech_to_text": 1.127, "text_to_speech": 2.604, "live_llm": 0.2882, "report_llm": 0.7140}
    assert c["total_inr"] == pytest.approx(4.73, abs=0.01)
    assert c["total_usd"] == pytest.approx(4.7332 / 88, abs=1e-4)
    assert c["inr_per_minute"] == pytest.approx(2.0, abs=0.01)
    assert c["gst"] == "excluded" and c["plan"] == "payg" and c["unpriced"] == []


def test_a_cheaper_plan_and_billed_seconds() -> None:
    live = {**LIVE, "stt_billed_s": 120}
    c = costs.estimate("iv_x", live, REPORT_LLM, MODELS, duration_s=141.7, plan="business", usd_inr=88)
    stt = next(line for line in c["lines"] if line["part"] == "speech_to_text")
    assert stt["quantity"] == 120 and stt["inr"] == pytest.approx(0.38 * 2, abs=1e-4)


def test_an_unknown_model_is_listed_not_guessed() -> None:
    c = costs.estimate("iv_x", LIVE, REPORT_LLM, {**MODELS, "tts": "bulbul:v9"}, duration_s=60, plan="payg",
                       usd_inr=88)
    assert c["unpriced"] == ["text_to_speech: bulbul:v9"]
    assert "text_to_speech" not in {line["part"] for line in c["lines"]}


def test_openai_is_priced_in_dollars() -> None:
    report = {**REPORT_LLM, "model": "gpt-6-luna", "prompt_tokens": 1_000_000, "completion_tokens": 1_000_000}
    c = costs.estimate("iv_x", {}, report, MODELS, duration_s=0, plan="payg", usd_inr=88)
    line = next(line for line in c["lines"] if line["part"] == "report_llm")
    assert line["inr"] == pytest.approx((0.10 + 0.50) * 88, abs=1e-3)


def test_report_steps_are_broken_down_and_cached_input_is_cheaper() -> None:
    steps = {"answer_review": {"calls": 4, "prompt_tokens": 40000, "cached_tokens": 30000, "completion_tokens": 6000},
             "jd_coverage": {"calls": 0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0},
             "report": {"calls": 1, "prompt_tokens": 5000, "cached_tokens": 0, "completion_tokens": 2000}}
    report = {"model": "sarvam-105b-conversations", "calls": 5, "prompt_tokens": 45000, "completion_tokens": 8000,
              "steps": steps}
    c = costs.estimate("iv_x", {}, report, MODELS, duration_s=60, plan="payg", usd_inr=88)
    line = next(line for line in c["lines"] if line["part"] == "report_llm")
    # 15,000 fresh input at 10, 30,000 cached at 0.25, 8,000 output at 25 (rupees per 1M)
    assert line["inr"] == pytest.approx((15000 * 10 + 30000 * 0.25 + 8000 * 25) / 1e6, abs=1e-4)
    by_step = line["steps"]
    assert set(by_step) == {"answer_review", "report"}  # a step with no calls is left out
    assert by_step["answer_review"]["inr"] == pytest.approx((10000 * 10 + 30000 * 0.25 + 6000 * 25) / 1e6, abs=1e-4)
    assert by_step["answer_review"]["cached_tokens"] == 30000
