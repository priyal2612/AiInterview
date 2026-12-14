"""AI Interview: a live voice/video interview on Sarvam, with recording, proctoring, GCS storage and a scored report.

Plug-in points (README.md):
    HTTP      POST /v1/interviews  ->  {interview_id, join_url, ...}; the output by webhook or GET .../report
    Python    ai_interview.client.AiInterviewClient(base_url, api_key).start_interview(role=..., ...)
    aiohttp   parent.add_subapp("/interview", ai_interview.server.make_app())
    Run       python -m ai_interview
"""

from ai_interview.client import AiInterviewClient, AiInterviewError, verify_webhook

__all__ = ["AiInterviewClient", "AiInterviewError", "verify_webhook"]
