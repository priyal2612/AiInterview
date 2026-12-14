"""The recruiter interview's guided start (terms, network check, the phone as a second camera) and the phone itself.
A mock interview keeps the short start: no terms, no phone."""

from __future__ import annotations

import json
from typing import Any

import pytest

from ai_interview.service import Conflict
from tests.test_service import AUTH, _create, _fill, _path, _until

JPEG = b"\xff\xd8\xff\xe0" + b"0" * 2000


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


async def _phone(client: Any, page: str) -> str:
    """The phone's page path, from the laptop's /companion."""
    d = await (await client.get(f"{page}/companion")).json()
    assert d["url"].startswith("http://testserver/c/iv_")
    return _path(d["url"])


async def test_a_mock_interview_keeps_the_short_start(env: Any) -> None:
    client, service = env
    mock = await _create(client, mock=True, company="Acme")
    info = await (await client.get(f"{_path(mock['join_url'])}/info")).json()
    assert info["guided"] is False and info["second_camera"] is False
    r = await client.post(f"{_path(mock['join_url'])}/consent", json={"proctoring": True, "recording": True})
    assert r.status == 200  # no terms to agree to
    await service.open_live(await service.get(mock["interview_id"]), None)  # and no phone needed

    r = await client.post("/v1/interviews", json={"role": "Dev", "terms_url": "javascript:alert(1)"}, headers=AUTH)
    assert r.status == 422
    hire = await _create(client, company="Acme", terms_url="https://acme.example/terms")
    info = await (await client.get(f"{_path(hire['join_url'])}/info")).json()
    assert info["guided"] is True and info["second_camera"] is True
    assert info["company"] == "Acme" and info["name"] == "Ravi" and info["terms_url"] == "https://acme.example/terms"


async def test_a_recruiter_interview_needs_the_terms(env: Any) -> None:
    client, service = env
    launch = await _create(client, proctoring=False, recording=False)
    page = _path(launch["join_url"])
    record = await service.get(launch["interview_id"])
    with pytest.raises(Conflict):
        await service.open_live(record, None)
    r = await client.post(f"{page}/consent", json={})
    assert r.status == 409 and (await r.json())["error"]["code"] == "terms_required"
    r = await client.post(f"{page}/consent", json={"terms": True})
    assert (await r.json())["terms"] is True
    await service.open_live(record, None)  # proctoring off: no phone either


async def test_the_phone_link_and_its_qr_code(env: Any) -> None:
    client, _ = env
    launch = await _create(client)
    page = _path(launch["join_url"])
    phone = await _phone(client, page)
    r = await client.get(f"{page}/companion.svg")
    assert r.status == 200 and r.content_type == "image/svg+xml" and b"<svg" in await r.read()
    assert (await client.get(phone)).status == 200  # the phone's page
    assert (await client.get(phone[:-3] + "xyz")).status == 404
    assert (await client.post(phone[:-3] + "xyz/hello", json={"camera": True})).status == 404
    assert (await client.get(f"{page}/companion.jpg")).status == 404  # nothing seen yet
    assert (await (await client.get(f"{page}/companion")).json())["connected"] is False
    hello = await (await client.post(f"{phone}/hello", json={"camera": True})).json()
    assert hello == {"status": "created", "end": False, "snapshot_every_s": 2}
    assert (await (await client.get(f"{page}/companion")).json())["connected"] is True


async def test_the_interview_waits_for_the_phone(env: Any) -> None:
    client, service = env
    launch = await _create(client)
    page = _path(launch["join_url"])
    phone = await _phone(client, page)
    await client.post(f"{page}/consent", json={"proctoring": True, "recording": False, "terms": True})
    record = await service.get(launch["interview_id"])
    with pytest.raises(Conflict) as exc:
        await service.open_live(record, None)
    assert exc.value.code == "second_camera_needed"
    await client.post(f"{phone}/hello", json={"camera": False})  # connected, but its camera is off
    with pytest.raises(Conflict):
        await service.open_live(record, None)
    await client.post(f"{phone}/hello", json={"camera": True})
    await service.open_live(record, None)

    other = await _create(client)  # a candidate who says no to proctoring has no phone step
    await client.post(f"{_path(other['join_url'])}/consent", json={"proctoring": False, "recording": True,
                                                                     "terms": True})
    await service.open_live(await service.get(other["interview_id"]), None)


async def test_phone_snapshots_are_kept_only_during_the_interview(env: Any, fake_llm: None) -> None:
    client, service = env
    clock = Clock()
    service.now = clock
    launch = await _create(client, recording=False)
    iid, page = launch["interview_id"], _path(launch["join_url"])
    phone = await _phone(client, page)
    await client.post(f"{page}/consent", json={"proctoring": True, "recording": False, "terms": True})

    # before the start: a preview for the laptop, nothing stored
    assert (await client.post(f"{phone}/snapshot", data=b"not a jpeg")).status == 400
    assert (await client.post(f"{phone}/snapshot", data=JPEG + b"0" * 500_000)).status == 413
    assert (await (await client.post(f"{phone}/snapshot", data=JPEG)).json()) == {"stored": False}
    r = await client.get(f"{page}/companion.jpg")
    assert r.status == 200 and r.content_type == "image/jpeg" and await r.read() == JPEG

    session = await service.open_live(await service.get(iid), None)
    hello = await (await client.post(f"{phone}/hello", json={"camera": True})).json()
    assert hello["status"] == "in_progress" and hello["snapshot_every_s"] == 10
    assert (await (await client.post(f"{phone}/snapshot", data=JPEG)).json()) == {"stored": True}
    assert (await (await client.post(f"{phone}/snapshot", data=JPEG)).json()) == {"stored": False}  # too soon
    clock.t += 10
    assert (await (await client.post(f"{phone}/snapshot", data=JPEG)).json()) == {"stored": True}

    _fill(session)
    await service.live_ended(session, "complete")
    assert (await (await client.post(f"{phone}/hello", json={"camera": True})).json())["end"] is True
    assert (await (await client.post(f"{phone}/snapshot", data=JPEG)).json()) == {"stored": False}
    await _until(service, iid, "completed")
    out = await (await client.get(f"/v1/interviews/{iid}/report", headers=AUTH)).json()
    shots = out["second_camera"]["snapshots"]
    assert out["second_camera"]["used"] is True and len(shots) == 2
    assert shots[1]["offset_s"] >= shots[0]["offset_s"] and "/v1/files/" in shots[0]["url"]
    assert await (await client.get(_path(shots[0]["url"]))).read() == JPEG


async def test_a_phone_gap_is_a_proctoring_signal(env: Any, fake_llm: None) -> None:
    client, service = env
    clock = Clock()
    service.now = clock
    launch = await _create(client, recording=False)
    iid, page = launch["interview_id"], _path(launch["join_url"])
    phone = await _phone(client, page)
    await client.post(f"{page}/consent", json={"proctoring": True, "recording": False, "terms": True})
    await client.post(f"{phone}/hello", json={"camera": True})
    session = await service.open_live(await service.get(iid), None)
    clock.t += 5
    await client.post(f"{phone}/hello", json={"camera": True})  # a short gap is nothing
    clock.t += 45
    assert (await (await client.get(f"{page}/companion")).json())["connected"] is False
    await client.post(f"{phone}/hello", json={"camera": True})  # back after 45 s
    clock.t += 20  # and gone again at the end
    _fill(session)
    await service.live_ended(session, "complete")
    record = await _until(service, iid, "completed")
    proc = json.loads(service.store.read(service.keys(iid).proctoring_json))
    gaps = [e for e in proc["events"] if e["kind"] == "second_camera_off"]
    assert [g["duration_ms"] for g in gaps] == [45_000, 20_000]
    assert any(f["rule"] == "second_camera_off" for f in proc["flags"])
    assert record["second_camera"]["gaps"] == 2


async def test_the_network_check(env: Any) -> None:
    client, _ = env
    page = _path((await _create(client))["join_url"])
    r = await client.get(f"{page}/net?bytes=1000")
    assert r.status == 200 and len(await r.read()) == 1000 and r.headers["Cache-Control"] == "no-store"
    assert len(await (await client.get(f"{page}/net?bytes=99999999")).read()) == 2 * 1024 * 1024
    assert len(await (await client.get(f"{page}/net")).read()) == 0  # a ping
    r = await client.post(f"{page}/net", data=b"x" * 50_000)
    assert (await r.json()) == {"received": 50_000}

