"""Where every file of an interview lives: a GCS bucket (AI_INTERVIEW_BUCKET in
AiInterview/.env), under one folder per interview, so a host can find, keep or erase it as a unit:

    gs://<bucket>/<prefix>/interviews/<candidate>_<company>_<date>_<interview_id>/   (folder_name: "mock" marks
                                                                                    a mock interview)
        interview.json          the record: request, status, consents, timings, usage, file keys
        resume.txt              the resume the interviewer saw (personal data)
        recording.webm          camera + both voices, from the candidate's browser (with consent)
        recording/parts/NNNNNN  the pieces while it uploads (composed into recording.webm, then deleted)
        transcript.json         every turn, with seconds from the start
        transcript.txt
        proctoring.json         every browser/camera signal and the flags raised (with consent)
        proctoring.pdf
        report.json             THE OUTPUT (see README)
        report.pdf
    gs://<bucket>/<prefix>/ids/<interview_id>   the folder's name, so an id from a link or the API finds it

Credentials: Application Default Credentials (`gcloud auth application-default login`, or
GOOGLE_APPLICATION_CREDENTIALS). AI_INTERVIEW_LOCAL_STORE=<folder> replaces the bucket for tests and offline runs.
The google-cloud-storage client is synchronous: callers run these methods in a thread (asyncio.to_thread).
"""

from __future__ import annotations

import contextlib
import re
import shutil
import unicodedata
from pathlib import Path
from typing import Any, Protocol

COMPOSE_MAX = 32  # GCS: sources per compose call


class StorageError(RuntimeError):
    pass


class Store(Protocol):
    def write(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> None: ...
    def read(self, key: str) -> bytes: ...
    def exists(self, key: str) -> bool: ...
    def delete(self, key: str) -> None: ...
    def list(self, prefix: str) -> list[str]: ...
    def compose(self, sources: list[str], target: str, content_type: str) -> None: ...
    def uri(self, key: str) -> str: ...


def _check(key: str) -> str:
    if not key or ".." in key or key.startswith("/") or "\\" in key:
        raise StorageError(f"bad storage key {key!r}")
    return key


class GcsStore:
    def __init__(self, bucket: str, project: str = "") -> None:
        from google.cloud import storage  # type: ignore[attr-defined]

        try:
            client = storage.Client(project=project or None)
        except OSError:  # no project in the environment: objects are addressed by bucket name anyway
            client = storage.Client(project="knxt-ai-interview")
        self.bucket_name = bucket
        self.bucket = client.bucket(bucket)

    def write(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        self.bucket.blob(_check(key)).upload_from_string(data, content_type=content_type)

    def read(self, key: str) -> bytes:
        from google.api_core.exceptions import NotFound

        try:
            return bytes(self.bucket.blob(_check(key)).download_as_bytes())
        except NotFound:
            raise FileNotFoundError(key) from None

    def exists(self, key: str) -> bool:
        return bool(self.bucket.blob(_check(key)).exists())

    def delete(self, key: str) -> None:
        from google.api_core.exceptions import NotFound

        with contextlib.suppress(NotFound):
            self.bucket.blob(_check(key)).delete()

    def list(self, prefix: str) -> list[str]:
        return sorted(b.name for b in self.bucket.list_blobs(prefix=_check(prefix)))

    def compose(self, sources: list[str], target: str, content_type: str) -> None:
        """Concatenate `sources` (in order) into `target`, 32 at a time (target may grow over several calls)."""
        if not sources:
            raise StorageError("nothing to compose")
        dest = self.bucket.blob(_check(target))
        dest.content_type = content_type
        first, rest = sources[:COMPOSE_MAX], sources[COMPOSE_MAX:]
        dest.compose([self.bucket.blob(_check(s)) for s in first])
        while rest:
            batch, rest = rest[:COMPOSE_MAX - 1], rest[COMPOSE_MAX - 1:]
            dest.compose([dest, *(self.bucket.blob(_check(s)) for s in batch)])

    def uri(self, key: str) -> str:
        return f"gs://{self.bucket_name}/{key}"


class LocalStore:
    """A folder in place of the bucket: tests and offline runs only (AI_INTERVIEW_LOCAL_STORE)."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _path(self, key: str) -> Path:
        return self.root / _check(key)

    def write(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)

    def read(self, key: str) -> bytes:
        p = self._path(key)
        if not p.exists():
            raise FileNotFoundError(key)
        return p.read_bytes()

    def exists(self, key: str) -> bool:
        return self._path(key).exists()

    def delete(self, key: str) -> None:
        p = self._path(key)
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        else:
            p.unlink(missing_ok=True)

    def list(self, prefix: str) -> list[str]:
        base = self.root / _check(prefix)
        folder = base if base.is_dir() else base.parent
        if not folder.exists():
            return []
        keys = [p.relative_to(self.root).as_posix() for p in folder.rglob("*") if p.is_file()]
        return sorted(k for k in keys if k.startswith(prefix))

    def compose(self, sources: list[str], target: str, content_type: str) -> None:
        if not sources:
            raise StorageError("nothing to compose")
        data = b"".join(self.read(s) for s in sources)
        self.write(target, data, content_type)

    def uri(self, key: str) -> str:
        return self._path(key).resolve().as_uri()


def make_store(bucket: str, project: str = "", local_dir: str = "") -> Any:
    if local_dir:  # asked for by name, so it wins over a bucket
        return LocalStore(local_dir)
    if not bucket:
        raise StorageError("No storage: set AI_INTERVIEW_BUCKET (AiInterview/.env) to a GCS "
                           "bucket (or AI_INTERVIEW_LOCAL_STORE to a folder for offline runs).")
    return GcsStore(bucket, project)


def slug(text: str, limit: int = 40) -> str:
    """ "Ravi Kumar" -> "ravi-kumar"; accents dropped; "" when nothing Latin is left."""
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")[:limit].strip("-")


def folder_name(interview_id: str, candidate: str, company: str, mock: bool, day: str) -> str:
    """An interview's folder: <candidate>_<company>_<date>_<id>, with "mock" for the company part of a mock
    interview (<candidate>_mock_<company>_... when it names one). The id at the end keeps it unique."""
    parts = [slug(candidate) or "candidate"]
    if mock:
        parts.append("mock")
    if slug(company):
        parts.append(slug(company))
    return "_".join([*parts, day, interview_id])


class Keys:
    """The keys of one interview's files. `folder`: its folder's name (folder_name), or the bare id for interviews
    made before folders had names."""

    def __init__(self, prefix: str, folder: str) -> None:
        self.folder = f"{prefix}/interviews/{folder}/" if prefix else f"interviews/{folder}/"

    def __getattr__(self, name: str) -> str:  # keys.report_json -> <folder>report.json
        names = {"record": "interview.json", "resume": "resume.txt", "recording": "recording.webm",
                 "recording_parts": "recording/parts/", "transcript_json": "transcript.json",
                 "transcript_txt": "transcript.txt", "proctoring_json": "proctoring.json",
                 "proctoring_pdf": "proctoring.pdf", "report_json": "report.json", "report_pdf": "report.pdf",
                 "cost_json": "cost.json"}  # cost.json: internal, never in the output (costs.py)
        if name not in names:
            raise AttributeError(name)
        return self.folder + names[name]

    def part(self, seq: int) -> str:
        return f"{self.recording_parts}{seq:06d}"

    def phone_shot(self, seq: int, offset_s: float) -> str:
        """A picture from the phone (the second camera), taken offset_s into the interview."""
        return f"{self.folder}second_camera/{seq:04d}_{int(offset_s):05d}s.jpg"
