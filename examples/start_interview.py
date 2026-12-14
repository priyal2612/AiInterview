"""Start an interview from the command line and wait for the output.

    uv run python examples/start_interview.py --role "Python Backend Developer" --name "Ravi Kumar" \
        --company "Acme Payments" --resume resume.txt

The service's address and API key come from AiInterview/.env (--url and --key override them).

It prints the join link. Open it, do the interview, and this script prints the summary and saves output.json.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from ai_interview import config
from ai_interview.client import AiInterviewClient


def main() -> None:
    config.load_env()
    p = argparse.ArgumentParser()
    p.add_argument("--url", default=os.environ.get("AI_INTERVIEW_PUBLIC_URL") or "http://127.0.0.1:8770")
    p.add_argument("--key", default=os.environ.get("AI_INTERVIEW_API_KEY", ""), help="default: AiInterview/.env")
    p.add_argument("--role", required=True)
    p.add_argument("--level", default="mid-level")
    p.add_argument("--name", default="")
    p.add_argument("--company", default="")
    p.add_argument("--mock", action="store_true", help="a mock (practice) interview")
    p.add_argument("--resume", type=Path)
    p.add_argument("--jd", type=Path)
    p.add_argument("--practice", action="store_true", help="show the report to the candidate at the end")
    a = p.parse_args()
    if not a.key:
        p.error("no API key: set AI_INTERVIEW_API_KEY in AiInterview/.env or pass --key")

    client = AiInterviewClient(a.url, a.key)
    launch = client.start_interview(
        role=a.role, level=a.level, candidate={"ref": "cli", "name": a.name}, company=a.company, mock=a.mock,
        resume_text=a.resume.read_text(encoding="utf-8") if a.resume else "",
        job_description=a.jd.read_text(encoding="utf-8") if a.jd else "",
        candidate_sees_report=a.practice, metadata={"source": "examples/start_interview.py"})
    print("Open:", launch["join_url"])

    out = client.wait_for_report(launch["interview_id"], every_s=5)
    Path("output.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    r = out["report"]
    print(f"\nOverall {r['overall']}  ({r['readiness']}, confidence {r['confidence']})")
    print(r["summary"])
    if out["proctoring"]:
        print("Proctoring flags:", [f["rule"] for f in out["proctoring"]["flags"]] or "none")
    print("Recording:", out["recording"]["status"])
    for name, f in out["files"].items():
        print(f"  {name:16} {f['url']}")
    print("\nSaved output.json")


if __name__ == "__main__":
    main()
