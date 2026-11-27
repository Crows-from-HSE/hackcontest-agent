"""Запуск агента на задачах судьи и отправка подтверждённых контртестов."""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile

from hacker.contest import write_submission_zip
from hacker.contest_api import ContestAPI, ContestError
from hacker.task import SOURCE_SUFFIXES, Task


@dataclass(frozen=True)
class Target:
    group: str
    pair: str
    version: str
    suffix: str
    time_limit: float
    input_limit: int

    @classmethod
    def from_api(cls, row: dict) -> Target:
        group, pair, version = row["group"], row["id"], row["version"]
        if (
            not re.fullmatch(r"[0-9]+-[0-9]+", pair)
            or pair.split("-")[0] != group
            or row["input_filename"] != f"{pair}.in"
            or not isinstance(version, str)
            or not version
        ):
            raise ContestError(f"Invalid target in catalogue: {pair!r}")
        language = row["language"]
        suffix = {"python3": ".py", "c": ".c", "java": ".java"}.get(language)
        if re.fullmatch(r"cpp[0-9]*", language):
            suffix = ".cpp"
        if suffix is None:
            raise ContestError(f"{pair}: unsupported judge language {language!r}")
        time_limit, input_limit = float(row["time_limit_seconds"]), int(row["input_limit_bytes"])
        if not math.isfinite(time_limit) or time_limit <= 0 or input_limit <= 0:
            raise ContestError(f"{pair}: invalid runner limits")
        return cls(group, pair, version, suffix, time_limit, input_limit)

    @property
    def source_name(self) -> str:
        return f"wrong_{self.pair}{self.suffix}"


@dataclass(frozen=True)
class UploadLimits:
    files: int
    input_bytes: int
    uncompressed: int
    upload: int
    interval: float

    @classmethod
    def from_api(cls, raw: dict) -> UploadLimits:
        counts = [int(raw[key]) for key in (
            "archive_files", "input_bytes", "uncompressed_bytes", "upload_bytes"
        )]
        interval = float(raw["min_submit_interval_seconds"])
        if min(counts) <= 0 or not math.isfinite(interval) or interval < 0:
            raise ContestError("Invalid upload limits in catalogue")
        return cls(*counts, interval)


def read_catalogue(api: ContestAPI, out: Path) -> tuple[list[Target], UploadLimits, Path]:
    catalogue = api.catalogue()
    targets = sorted((Target.from_api(row) for row in catalogue["problems"]), key=lambda p: p.pair)
    if not targets or len({target.pair for target in targets}) != len(targets):
        raise ContestError("Judge returned an empty catalogue or duplicate target IDs")
    versions = [(target.pair, target.version) for target in targets]
    team = hashlib.sha256(api.token.encode()).hexdigest()
    version_key = hashlib.sha256(json.dumps([api.origin, team, versions]).encode()).hexdigest()
    return targets, UploadLimits.from_api(catalogue["limits"]), out / version_key[:16]


def _read_references(api: ContestAPI, groups: set[str]) -> dict[str, tuple[str, bytes]]:
    archive = api.reference_archive()
    if archive is None:
        return {}
    references: dict[str, tuple[str, bytes]] = {}
    try:
        with ZipFile(io.BytesIO(archive)) as files:
            for member in files.infolist():
                match = re.fullmatch(r"([0-9]+)/\1-correct(\.[a-z]+)", member.filename)
                if not match or match[1] not in groups or match[2] not in SOURCE_SUFFIXES:
                    continue
                if match[1] in references:
                    raise ContestError(f"Task {match[1]} has more than one reference")
                references[match[1]] = (match[2], files.read(member))
    except BadZipFile as exc:
        raise ContestError("/tasks/archive.zip: invalid reference archive") from exc
    return references


def _write_json(path: Path, payload: dict) -> None:
    file = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    staged = Path(file.name)
    try:
        with file:
            json.dump(payload, file, ensure_ascii=False)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def download_tasks(api: ContestAPI, targets: list[Target], root: Path) -> list[Task]:
    groups: dict[str, list[Target]] = defaultdict(list)
    for target in targets:
        groups[target.group].append(target)

    missing = {group for group in groups if not (root / group / "meta.json").is_file()}
    references = _read_references(api, missing) if missing else {}
    tasks = []
    for group, problems in groups.items():
        folder = root / group
        if group in missing:
            folder.mkdir(parents=True, exist_ok=True)
            statements = set()
            for target in problems:
                detail = api.problem(target.pair)
                if Target.from_api(detail) != target:
                    raise ContestError(f"{target.pair}: target changed since catalogue download")
                statements.add(detail["statement"])
                (folder / target.source_name).write_text(detail["source"], encoding="utf-8")
            limits = {target.time_limit for target in problems}
            if len(statements) != 1 or len(limits) != 1:
                raise ContestError(f"Task {group} has inconsistent statements or time limits")
            (folder / "statement.md").write_text(statements.pop(), encoding="utf-8")
            if group in references:
                suffix, source = references[group]
                (folder / f"ref{suffix}").write_bytes(source)
            _write_json(folder / "meta.json", {"time_limit": limits.pop()})
        tasks.append(Task.load(folder))
    return tasks


def _make_archives(entries: list[tuple[str, bytes]], limit: int) -> list[tuple[str, bytes]]:
    buffer = io.BytesIO()
    write_submission_zip(buffer, entries)
    body = buffer.getvalue()
    if len(body) <= limit:
        digest = hashlib.sha256(body).hexdigest()[:16]
        return [(f"tests-{digest}.zip", body)]
    if len(entries) == 1:
        filename, contents = entries[0]
        if len(contents) <= limit:
            return entries
        print(f"{filename}: exceeds judge upload limit, omitted from upload")
        return []
    mid = len(entries) // 2
    return _make_archives(entries[:mid], limit) + _make_archives(entries[mid:], limit)


def pack_answers(
    targets: list[Target], summary: dict, answers: Path, out: Path, limits: UploadLimits
) -> list[tuple[str, bytes]]:
    confirmed = {
        (row["task"], row["wrong"]) for row in summary["rows"] if row["status"] == "verified"
    }
    archives = []
    batch: list[tuple[str, bytes]] = []
    size = 0
    for target in targets:
        if (target.group, target.source_name) not in confirmed:
            continue
        source = answers / target.group / f"{Path(target.source_name).stem}.txt"
        contents = source.read_text(encoding="utf-8").encode("utf-8")
        filename = f"{target.pair}.in"
        (out / "inputs").mkdir(parents=True, exist_ok=True)
        (out / "inputs" / filename).write_bytes(contents)
        if len(contents) > min(target.input_limit, limits.input_bytes, limits.uncompressed):
            print(f"{filename}: exceeds judge input limit, omitted from upload")
            continue
        if len(batch) == limits.files or size + len(contents) > limits.uncompressed:
            archives.extend(_make_archives(batch, limits.upload))
            batch, size = [], 0
        batch.append((filename, contents))
        size += len(contents)
    if batch:
        archives.extend(_make_archives(batch, limits.upload))
    return archives


def submit_answers(
    api: ContestAPI, archives: list[tuple[str, bytes]], out: Path, interval: float, dry_run: bool
) -> None:
    if not archives:
        print("No verified tests to submit.")
        return
    uploads = out / "submissions"
    uploads.mkdir(parents=True, exist_ok=True)
    next_upload = 0.0
    for filename, body in archives:
        archive = uploads / filename
        archive.write_bytes(body)
        if dry_run:
            print(f"Prepared {archive}")
            continue
        digest = hashlib.sha256(body).hexdigest()
        receipt = uploads / f"{filename}.{digest[:16]}.json"
        if receipt.is_file():
            try:
                response = json.loads(receipt.read_text(encoding="utf-8"))
            except ValueError:
                pass  # Перезапрос с тем же ключом.
            else:
                print(f"Already submitted {archive}: {json.dumps(response, ensure_ascii=False)}")
                continue
        key = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{filename}:{digest}"))
        if (delay := next_upload - time.monotonic()) > 0:
            time.sleep(delay)
        for attempt in range(3):
            try:
                response = api.submit(filename, body, key)
                break
            except ContestError as exc:
                permanent = exc.status is not None and exc.status < 500 and exc.status != 429
                if permanent or attempt == 2:
                    raise ContestError(f"{archive}: {exc}. Restart with --resume to retry") from exc
                delay = max(interval if exc.status == 429 else 1 + attempt, exc.retry_after)
                print(f"{exc}. Retrying {filename} in {delay:g} s", flush=True)
                time.sleep(delay)
        next_upload = time.monotonic() + interval
        _write_json(receipt, response)
        print(f"Submitted {archive}: {json.dumps(response, ensure_ascii=False)}")
