"""Запуск агента на задачах судьи и отправка контртестов.

Раунды: в каждом атакуются только пары, которые судья ещё не засчитал (/api/v1/progress),
тесты задачи уходят сразу после неё. Отправленное записывается в `submitted.json`: тест,
уже отправленный на пару, второй раз не уходит, а если пара после проверки не взломана,
агент в следующем раунде его не предлагает и ищет другой (`Session.rejected`).
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import threading
import time
import uuid
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from hacker.analysis import normalize_test
from hacker.contest import _status, collect, format_summary, solve_all, write_submission_zip
from hacker.contest_api import ContestAPI, ContestError
from hacker.strategies.base import test_digest
from hacker.task import SOURCE_SUFFIXES, Task

# Guesses are unverified: a big one would burn the team's storage for a long shot.
GUESS_MAX_BYTES = 4 << 20  # 27.11, wrong_3-2: the slow test is 2 MB; storage is guarded separately
# Uploads kept for the operator's manual submissions, share of storage we may fill.
RESERVE_UPLOADS = 20
STORAGE_SHARE = 0.9


class UnsupportedLanguage(ContestError):
    """A pair in a language the local runner cannot build: skipped, not fatal."""


@dataclass(frozen=True)
class Target:
    group: str
    pair: str
    version: str
    suffix: str
    time_limit: float
    input_limit: int
    # The judge counts TL above this (catalogue 27.11: TL 2 s, threshold 4 s).
    tl_threshold: float = field(default=0.0, compare=False)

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
            raise UnsupportedLanguage(f"{pair}: unsupported judge language {language!r}")
        time_limit, input_limit = float(row["time_limit_seconds"]), int(row["input_limit_bytes"])
        if not math.isfinite(time_limit) or time_limit <= 0 or input_limit <= 0:
            raise ContestError(f"{pair}: invalid runner limits")
        threshold = float(row.get("tl_threshold_seconds") or 0)
        return cls(group, pair, version, suffix, time_limit, input_limit, threshold)

    @property
    def judge_time_limit(self) -> float:
        """The time limit the agent works with: TL only counts above the threshold."""
        return max(self.time_limit, self.tl_threshold)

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
    pending: int = 3
    total: int = 1000
    storage: int = 64 << 20

    @classmethod
    def from_api(cls, raw: dict) -> UploadLimits:
        counts = [
            int(raw[key])
            for key in ("archive_files", "input_bytes", "uncompressed_bytes", "upload_bytes")
        ]
        interval = float(raw["min_submit_interval_seconds"])
        if min(counts) <= 0 or not math.isfinite(interval) or interval < 0:
            raise ContestError("Invalid upload limits in catalogue")
        extra = (
            int(raw.get("pending_submissions") or 3),
            int(raw.get("total_submissions") or 1000),
            int(raw.get("participant_storage_bytes") or 64 << 20),
        )
        return cls(*counts, interval, *extra)


def read_catalogue(api: ContestAPI, out: Path) -> tuple[list[Target], UploadLimits, Path]:
    catalogue = api.catalogue()
    targets = []
    for row in catalogue["problems"]:
        try:
            targets.append(Target.from_api(row))
        except UnsupportedLanguage as exc:  # one pair lost, not the whole contest
            print(f"WARNING: {exc}: pair skipped, it cannot be run locally", flush=True)
    targets.sort(key=lambda p: p.pair)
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

    missing = {group for group in groups if not (root / group / "statement.md").is_file()}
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
            if len(statements) != 1:
                raise ContestError(f"Task {group} has inconsistent statements")
            if group in references:
                suffix, source = references[group]
                (folder / f"ref{suffix}").write_bytes(source)
            (folder / "statement.md").write_text(statements.pop(), encoding="utf-8")
        limits = {(t.judge_time_limit, t.time_limit, t.tl_threshold) for t in problems}
        if len(limits) != 1:
            raise ContestError(f"Task {group} has inconsistent time limits")
        judge_tl, nominal, threshold = limits.pop()
        # Rewritten every run: a workspace from an older version gets the threshold too.
        # The byte limit reaches the prompts (Analyzer): the slowest test often has the most
        # items that fit into it (28.11, wrong_9-3: 524k one-digit lines in 1 MiB).
        _write_json(
            folder / "meta.json",
            {
                "time_limit": judge_tl,
                "time_limit_nominal": nominal,
                "tl_threshold": threshold,
                "input_limit_bytes": min(t.input_limit for t in problems),
            },
        )
        task = Task.load(folder)
        _describe(task)
        tasks.append(task)
    return tasks


def _describe(task: Task) -> None:
    """What the operator must check before the run: as `hacker import` prints it."""
    from hacker.analysis import parse_samples

    samples = len(parse_samples(task.statement))
    ref = task.reference.name if task.reference is not None else "NONE"
    print(
        f"task {task.name}: {len(task.wrongs)} solutions, {samples} samples, "
        f"time limit {task.time_limit:g} s, reference {ref}",
        flush=True,
    )
    if task.reference is None:
        print(f"  WARNING: task {task.name}: no reference, the oracle falls back to brute forces")
    if not samples:
        print(f"  WARNING: task {task.name}: no samples found in statement.md")


def _archives(
    entries: list[tuple[str, bytes]], limit: int, prefix: str = "tests"
) -> list[tuple[str, bytes, list[str]]]:
    """(upload name, body, .in names inside): one ZIP, split in halves while too big."""
    buffer = io.BytesIO()
    write_submission_zip(buffer, entries)
    body = buffer.getvalue()
    if len(body) <= limit:
        digest = hashlib.sha256(body).hexdigest()[:16]
        return [(f"{prefix}-{digest}.zip", body, [name for name, _ in entries])]
    if len(entries) == 1:
        filename, contents = entries[0]
        if len(contents) <= limit:
            return [(filename, contents, [filename])]
        print(f"{filename}: exceeds judge upload limit, omitted from upload")
        return []
    mid = len(entries) // 2
    return _archives(entries[:mid], limit, prefix) + _archives(entries[mid:], limit, prefix)


def invalid_pairs(progress: dict) -> set[str]:
    """Pairs whose every verdict so far is INVALID_TEST (29.11, finals): each test sent there
    broke a constraint of the statement, so it teaches the validator, not the checker."""
    results = progress.get("results") or {}
    return {
        pair
        for pair, v in results.items()
        if isinstance(v, list) and v and all(str(x).upper() == "INVALID_TEST" for x in v)
    }


def hacked_pairs(progress: dict) -> set[str]:
    """Pairs the judge has credited to the team (`"HACKED"`; otherwise a list of attempts)."""
    results = progress.get("results") or {}
    return {pair for pair, v in results.items() if isinstance(v, str) and v.upper() == "HACKED"}


def spent_pairs(progress: dict) -> set[str]:
    """Pairs the judge already has a test of ours for and has not credited (attempts listed)."""
    results = progress.get("results") or {}
    return {pair for pair, v in results.items() if isinstance(v, list) and v}


class Ledger:
    """What this workspace uploaded: sha256 of every test per pair, uploads and bytes.

    Saved to `submitted.json` after each upload. A test already sent to a pair is never sent
    again (storage and the 1000-upload limit are per team); once the judge has checked it
    and the pair is still not hacked, the agent treats it as rejected. Several `hacker
    contest` processes may share a workspace (different tasks): every write re-reads the
    file under a lock and merges, and `refresh()` picks up the others' uploads.
    """

    def __init__(self, path: Path):
        self.path = path
        self.tests: dict[str, list[str]] = {}
        self.uploads = 0
        self.bytes = 0
        self.refresh()

    def refresh(self) -> None:
        data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.is_file() else {}
        self.tests = {pair: list(d) for pair, d in data.get("tests", {}).items()}
        self.uploads = int(data.get("uploads", 0))
        self.bytes = int(data.get("bytes", 0))

    def sent(self, pair: str, digest: str) -> bool:
        return digest in self.tests.get(pair, ())

    def digests(self, pair: str) -> frozenset[str]:
        return frozenset(self.tests.get(pair, ()))

    def record(self, tests: list[tuple[str, str]], size: int) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _locked(self.path.with_suffix(".lock")):
            self.refresh()
            for pair, digest in tests:
                if digest not in self.tests.setdefault(pair, []):
                    self.tests[pair].append(digest)
            self.uploads += 1
            self.bytes += size
            payload = {"tests": self.tests, "uploads": self.uploads, "bytes": self.bytes}
            _write_json(self.path, payload)


class _locked:
    """Exclusive lock on a file (POSIX); a no-op where fcntl is missing (Windows)."""

    def __init__(self, path: Path):
        self.path = path

    def __enter__(self):
        self.file = open(self.path, "a")  # noqa: SIM115 — closed in __exit__
        try:
            import fcntl

            fcntl.flock(self.file, fcntl.LOCK_EX)
        except ImportError:
            pass
        return self

    def __exit__(self, *exc):
        self.file.close()  # closing releases the lock


@dataclass
class Upload:
    name: str
    body: bytes
    tests: list[tuple[str, str]]  # (pair, sha256 of the test)
    size: int  # uncompressed bytes: what storage is charged for, at most


def task_uploads(
    targets: list[Target],
    results: list[dict],
    answers: Path,
    hacked: set[str],
    ledger: Ledger,
    limits: UploadLimits,
    verified_only: bool = False,
    log: Callable[[str], None] = print,
    inputs: Path | None = None,
    one_shot: bool = False,
) -> list[Upload]:
    """Uploads for one task: verified tests first, then guesses in their own archives.

    Skipped: pairs the judge already credited, tests already sent to that pair, inputs over
    the judge limit and guesses over GUESS_MAX_BYTES. Every packed test is also written to
    `inputs/<pair>.in` for a manual upload. `one_shot`: one test per pair ever (closed
    testing, 29.11), so a pair with any test sent is skipped and every archive holds one pair.
    """
    status = {r["wrong"]: r.get("status") or _status(r) for r in results}
    ledger.refresh()  # another process may have uploaded meanwhile
    uploads: list[Upload] = []
    for kind in ("verified",) if verified_only else ("verified", "guess"):
        batch: list[tuple[str, bytes]] = []
        digests: dict[str, tuple[str, str]] = {}
        for target in targets:
            if target.pair in hacked or status.get(target.source_name) != kind:
                continue
            path = answers / f"{Path(target.source_name).stem}.txt"
            if not path.is_file():
                continue
            test = normalize_test(path.read_text(encoding="utf-8"))
            digest = test_digest(test)
            if ledger.sent(target.pair, digest) or (one_shot and ledger.digests(target.pair)):
                continue
            contents = test.encode("utf-8")
            if len(contents) > min(target.input_limit, limits.input_bytes, limits.uncompressed):
                log(f"{target.pair}.in: exceeds judge input limit, not uploaded")
                continue
            if kind == "guess" and len(contents) > GUESS_MAX_BYTES:
                log(f"{target.pair}.in: guess of {len(contents)} bytes, not uploaded")
                continue
            batch.append((f"{target.pair}.in", contents))
            digests[f"{target.pair}.in"] = (target.pair, digest)
            if inputs is not None:
                inputs.mkdir(parents=True, exist_ok=True)
                (inputs / f"{target.pair}.in").write_bytes(contents)
        prefix = "tests" if kind == "verified" else "guesses"
        step = 1 if one_shot else limits.files
        for start in range(0, len(batch), step):
            part = batch[start : start + step]
            for name, body, files in _archives(part, limits.upload, prefix):
                size = sum(len(c) for f, c in part if f in files)
                uploads.append(Upload(name, body, [digests[f] for f in files], size))
    return uploads


class Submitter:
    """Uploads one archive at a time: interval, the judge queue, team limits, receipts.

    Thread-safe: tasks solved in parallel upload through one submitter.
    """

    def __init__(
        self,
        api: ContestAPI,
        limits: UploadLimits,
        run: Path,
        ledger: Ledger,
        dry_run: bool = False,
        log: Callable[[str], None] = print,
        one_shot: bool = False,
    ):
        self.one_shot = one_shot
        self.api, self.limits, self.ledger, self.dry_run, self.log = (
            api,
            limits,
            ledger,
            dry_run,
            log,
        )
        self.dir = run / "submissions"
        self._lock = threading.Lock()
        self._next = 0.0

    def upload(self, item: Upload) -> dict | None:
        with self._lock:
            if not self.one_shot:
                return self._upload(item)
            # One test per pair: check and upload under a lock shared by every process of
            # this workspace, so two of them never both send a test to one pair.
            with _locked(self.ledger.path.with_suffix(".send.lock")):
                self.ledger.refresh()
                taken = [pair for pair, _ in item.tests if self.ledger.digests(pair)]
                if taken:
                    self.log(f"NOT uploaded {item.name}: {', '.join(taken)} already has a test")
                    return None
                return self._upload(item)

    def _upload(self, item: Upload) -> dict | None:
        self.dir.mkdir(parents=True, exist_ok=True)
        archive = self.dir / item.name
        archive.write_bytes(item.body)
        pairs = ", ".join(pair for pair, _ in item.tests)
        if self.dry_run:
            self.log(f"Prepared {archive} ({pairs})")
            return None
        digest = hashlib.sha256(item.body).hexdigest()
        receipt = self.dir / f"{item.name}.{digest[:16]}.json"
        if receipt.is_file():
            try:
                response = json.loads(receipt.read_text(encoding="utf-8"))
            except ValueError:
                pass  # Перезапрос с тем же ключом.
            else:
                if not all(self.ledger.sent(p, d) for p, d in item.tests):
                    self.ledger.record(item.tests, item.size)
                self.log(f"Already submitted {archive}: {json.dumps(response, ensure_ascii=False)}")
                return response
        if self.ledger.uploads >= self.limits.total - RESERVE_UPLOADS:
            self.log(f"NOT uploaded {item.name} ({pairs}): team upload limit nearly reached")
            return None
        if self.ledger.bytes + item.size > self.limits.storage * STORAGE_SHARE:
            self.log(f"NOT uploaded {item.name} ({pairs}): team storage nearly full")
            return None
        self._wait_queue()
        key = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{item.name}:{digest}"))
        for attempt in range(3):
            try:
                response = self.api.submit(item.name, item.body, key)
                break
            except ContestError as exc:
                permanent = exc.status is not None and exc.status < 500 and exc.status != 429
                if permanent or attempt == 2:
                    raise ContestError(f"{archive}: {exc}. Restart with --resume to retry") from exc
                delay = max(
                    self.limits.interval if exc.status == 429 else 1 + attempt, exc.retry_after
                )
                self.log(f"{exc}. Retrying {item.name} in {delay:g} s")
                time.sleep(delay)
        self._next = time.monotonic() + self.limits.interval
        _write_json(receipt, response)
        self.ledger.record(item.tests, item.size)
        self.log(f"Submitted {archive} ({pairs}): {json.dumps(response, ensure_ascii=False)}")
        return response

    def _wait_queue(self, max_wait: float = 1800.0) -> None:
        """30 s between uploads and at most `limits.pending` of ours in the judge queue."""
        if (delay := self._next - time.monotonic()) > 0:
            time.sleep(delay)
        waited = 0.0
        while waited < max_wait:
            try:
                pending = len(self.api.progress().get("pending_submissions") or [])
            except ContestError:
                return  # the upload itself will report the problem
            if pending < self.limits.pending:
                return
            step = max(self.limits.interval, 5.0)
            self.log(f"judge queue: {pending} of our uploads pending, waiting {step:g} s")
            time.sleep(step)
            waited += step


def sent_tests(run: Path, ledger: Ledger) -> dict[tuple[str, str], str]:
    """(pair, sha256) → test text of every test this workspace really uploaded (the archives
    stay in `submissions/`; the ledger says which of them went out)."""
    found: dict[tuple[str, str], str] = {}
    for path in sorted((run / "submissions").glob("*")):
        try:
            if path.suffix == ".zip":
                with ZipFile(path) as files:
                    members = [(n, files.read(n)) for n in files.namelist()]
            elif path.suffix == ".in":
                members = [(path.name, path.read_bytes())]
            else:
                continue
        except (OSError, BadZipFile):
            continue
        for name, raw in members:
            pair, test = name[:-3], normalize_test(raw.decode("utf-8", "replace"))
            digest = test_digest(test)
            if ledger.sent(pair, digest):
                found[(pair, digest)] = test
    return found


def wait_verdicts(api: ContestAPI, timeout: float, log: Callable[[str], None] = print) -> dict:
    """Progress once none of our uploads is pending, or after `timeout` seconds."""
    started = time.monotonic()
    while True:
        progress = api.progress()
        pending = len(progress.get("pending_submissions") or [])
        if not pending or time.monotonic() - started > timeout:
            if pending:
                log(f"verdicts: {pending} uploads still pending after {timeout:g} s, going on")
            return progress
        log(f"verdicts: {pending} uploads pending, checking again in 15 s")
        time.sleep(15)


def run_rounds(
    api: ContestAPI,
    tasks: list[Task],
    targets: list[Target],
    limits: UploadLimits,
    run: Path,
    agent_for_round: Callable[[int], object],
    rounds: int = 2,
    task_parallel: int = 1,
    resume: bool = False,
    deadline: float | None = None,
    dry_run: bool = False,
    one_shot: bool = False,
    verified_only: bool = False,
    verdict_timeout: float = 1200.0,
    log: Callable[[str], None] = print,
    timebox=None,
    fresh: bool = False,
) -> None:
    """Solve and upload in rounds; each round attacks only the pairs the judge has not
    credited yet, and uploads a task's tests as soon as the task is finished.

    `agent_for_round(rnd, waves)`: `waves` = how many groups of `task_parallel` tasks the
    round runs one after another (a time-limited run splits its time by it). `timebox`
    (hacker.timebox.Timebox): no round starts without enough time left, the verdict wait and
    the start of new tasks are cut to it.

    `one_shot` (closed testing, 29.11: one test per pair, no second try): a pair that has
    any test of ours is never attacked or sent again, and guesses wait until the end of the
    run, so a proven test found later (another round or process) is not blocked by them."""
    ledger = Ledger(run / "submitted.json")
    submitter = Submitter(api, limits, run, ledger, dry_run, log, one_shot=one_shot)
    by_group: dict[str, list[Target]] = defaultdict(list)
    for target in targets:
        by_group[target.group].append(target)
    held: list[Upload] = []

    def send(item: Upload) -> None:
        if one_shot and item.name.startswith("guesses"):
            held.append(item)
        else:
            submitter.upload(item)

    try:
        for rnd in range(1, rounds + 1):
            if timebox is not None and rnd > 1 and not timebox.can_start_round():
                log(f"time limit: {max(0.0, timebox.left()):.0f} s left, no round {rnd}")
                return
            wait = verdict_timeout
            if timebox is not None:
                wait = max(0.0, min(verdict_timeout, timebox.left() - 120.0))
            progress = api.progress() if rnd == 1 else wait_verdicts(api, wait, log)
            if fresh:  # rehearsal (dry run): every pair as if nothing were hacked yet
                progress = {"results": {}}
            hacked = hacked_pairs(progress)
            skip = set(hacked)
            if one_shot and not fresh:  # sent and not credited: no second test is allowed
                ledger.refresh()  # the other process's uploads too
                spent = ({p for p, d in ledger.tests.items() if d} | spent_pairs(progress)) - hacked
                if spent:
                    log(f"one test per pair: {len(spent)} pairs already have one, not attacked")
                skip |= spent
            todo = {
                group: {t.source_name for t in ts if t.pair not in skip}
                for group, ts in by_group.items()
            }
            todo = {group: names for group, names in todo.items() if names}
            left = sum(len(names) for names in todo.values())
            log(f"\n=== round {rnd}: {left} pairs left, {len(hacked)} hacked (judge)")
            if not todo:
                log("all pairs are hacked")
                return
            from hacker.timebox import waves as _waves

            agent = agent_for_round(rnd, _waves(len(todo), task_parallel))
            agent.rejected = {
                f"{t.group}/{t.source_name}": ledger.digests(t.pair)
                for t in targets
                if t.pair not in hacked and ledger.digests(t.pair) and not fresh
            }
            # Sent and not credited: the judge accepted the wrong output there, so a generated
            # checker must accept it too (27.11: a checker that forgot the Alt key press
            # "verified" two false WA on wrong_3-4).
            roots = {task.name: task.root for task in tasks}
            invalid = invalid_pairs(progress)
            accepted: dict[str, list[tuple[str, Path]]] = defaultdict(list)
            rejected_inputs: dict[str, list[str]] = defaultdict(list)
            for (pair, _digest), test in sent_tests(run, ledger).items():
                target = next((t for t in targets if t.pair == pair), None)
                if target is None or pair in hacked or target.group not in roots:
                    continue
                if pair in invalid:  # an invalid input says nothing about the checker
                    rejected_inputs[target.group].append(test)
                else:
                    accepted[target.group].append((test, roots[target.group] / target.source_name))
            if hasattr(agent, "analyzer"):
                agent.analyzer.judge_accepted = dict(accepted)
                agent.analyzer.judge_invalid = dict(rejected_inputs)
            if invalid:
                names = ", ".join(sorted(invalid))
                log(f"judge: INVALID_TEST on {names} — validators must reject them")
            by_source = {(t.group, t.source_name): t for t in targets}

            def upload_pair(task: Task, res, hacked=hacked, by_source=by_source) -> None:
                target = by_source.get((task.name, res.wrong))
                if target is None or target.pair in hacked or res.test is None:
                    return
                results = [{"wrong": res.wrong, "found": True, "verified": res.verified}]
                with TemporaryDirectory() as tmp:
                    (Path(tmp) / f"{Path(res.wrong).stem}.txt").write_text(
                        res.test, encoding="utf-8"
                    )
                    items = task_uploads(
                        [target],
                        results,
                        Path(tmp),
                        hacked,
                        ledger,
                        limits,
                        verified_only,
                        log,
                        inputs=run / "inputs",
                        one_shot=one_shot,
                    )
                for item in items:
                    send(item)

            agent.on_pair = upload_pair
            answers = run / ("answers" if rnd == 1 else f"answers-r{rnd}")
            uploaded: set[str] = set()

            def upload_task(
                task: Task, results: list[dict], answers=answers, hacked=hacked, uploaded=uploaded
            ) -> None:
                uploaded.add(task.name)
                for item in task_uploads(
                    by_group[task.name],
                    results,
                    answers / task.name,
                    hacked,
                    ledger,
                    limits,
                    verified_only,
                    log,
                    inputs=run / "inputs",
                    one_shot=one_shot,
                ):
                    send(item)

            start_until = deadline
            if timebox is not None:  # a task started later could not finish in time
                room = max(0.0, timebox.left() - 90.0)
                start_until = room if start_until is None else min(start_until, room)
            summary = solve_all(
                agent,
                [task for task in tasks if task.name in todo],
                answers,
                task_parallel=task_parallel,
                resume=resume,
                deadline=start_until,
                log=log,
                only=todo,
                on_done=upload_task,
            )
            log("\n" + format_summary(summary))
            # Tasks finished by an earlier run (--resume) or whose upload failed: the ledger and
            # the receipts make this a no-op for everything already sent.
            rows = collect(answers, sorted(todo))["rows"]
            for task in tasks:
                mine = [r for r in rows if r["task"] == task.name]
                if mine and task.name not in uploaded:
                    upload_task(task, mine)
            if dry_run:
                log("dry run: no uploads, so no verdicts for another round")
                return

    finally:
        for item in held:  # guesses last: no round can find a proven test for them now
            try:
                submitter.upload(item)
            except ContestError as exc:
                log(f"guess {item.name}: {exc}")
