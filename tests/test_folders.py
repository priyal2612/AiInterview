"""Interview folders are named after the candidate and the company (or "mock"), and an id still finds them."""

from __future__ import annotations

import json
from typing import Any

from ai_interview.models import Candidate, InterviewRequest
from ai_interview.service import InterviewService
from ai_interview.storage import LocalStore, folder_name, slug


def test_slug() -> None:
    assert slug("Ravi Kumar") == "ravi-kumar"
    assert slug("  Acme Payments Pvt. Ltd.  ") == "acme-payments-pvt-ltd"
    assert slug("José Núñez") == "jose-nunez"
    assert slug("रवि") == ""  # nothing Latin left
    assert slug("../../etc") == "etc"


def test_folder_names() -> None:
    day, iid = "2026-12-10", "iv_0123456789abcdef"
    assert folder_name(iid, "Ravi Kumar", "Acme Payments", False, day) == f"ravi-kumar_acme-payments_{day}_{iid}"
    assert folder_name(iid, "Ravi Kumar", "", True, day) == f"ravi-kumar_mock_{day}_{iid}"
    assert folder_name(iid, "Ravi Kumar", "Acme", True, day) == f"ravi-kumar_mock_acme_{day}_{iid}"
    assert folder_name(iid, "", "", False, day) == f"candidate_{day}_{iid}"
    assert folder_name(iid, "रवि", "Acme", False, day) == f"candidate_acme_{day}_{iid}"


async def test_files_go_to_the_named_folder_and_an_id_finds_it(cfg: Any) -> None:
    store = LocalStore(cfg.local_store)
    service = InterviewService(cfg, store)
    launch = await service.create(InterviewRequest(role="Dev", candidate=Candidate(name="Ravi Kumar"),
                                                   company="Acme Payments", resume_text="Django " * 30))
    iid = launch.interview_id
    folders = {k.split("/")[2] for k in store.list("ai-interview/interviews/")}
    assert len(folders) == 1
    folder = folders.pop()
    assert folder.startswith("ravi-kumar_acme-payments_") and folder.endswith(iid)
    assert store.exists(f"ai-interview/interviews/{folder}/resume.txt")

    fresh = InterviewService(cfg, store)  # a restart: nothing cached
    record = await fresh.get(iid)
    assert record["folder"] == folder and fresh.status_view(record)["company"] == "Acme Payments"
    assert fresh.keys(iid).record == f"ai-interview/interviews/{folder}/interview.json"


async def test_a_mock_interview(cfg: Any) -> None:
    store = LocalStore(cfg.local_store)
    launch = await InterviewService(cfg, store).create(
        InterviewRequest(role="Dev", candidate=Candidate(name="Ravi"), mock=True))
    record = await InterviewService(cfg, store).get(launch.interview_id)
    assert record["folder"].startswith("ravi_mock_")


async def test_an_interview_from_before_named_folders_still_loads(cfg: Any) -> None:
    store = LocalStore(cfg.local_store)
    service = InterviewService(cfg, store)
    launch = await service.create(InterviewRequest(role="Dev"))
    iid = launch.interview_id
    old = await service.get(iid)
    old.pop("folder")
    store.write(f"ai-interview/interviews/{iid}/interview.json", json.dumps(old).encode(), "")
    store.delete(f"ai-interview/ids/{iid}")
    assert (await InterviewService(cfg, store).get(iid))["id"] == iid
