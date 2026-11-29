import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from zipfile import ZipFile

import pytest

from hacker.cli import main

STATEMENT = """## Input
One integer.

## Sample Input
```
3
```
## Sample Output
```
6
```
"""


@pytest.fixture
def judge(monkeypatch):
    reference = "print(2 * int(input()))\n"
    wrong = {"4-1": "print(input())\n", "4-2": reference}
    problems = [
        {
            "id": pair,
            "group": "4",
            "input_filename": f"{pair}.in",
            "input_limit_bytes": 2048,
            "language": "python3",
            "time_limit_seconds": 2,
            "tl_threshold_seconds": 4,
            "version": "stage-test-v1",
        }
        for pair in wrong
    ]
    credited = set()
    limits = {
        "archive_files": 128,
        "input_bytes": 2048,
        "min_submit_interval_seconds": 0,
        "uncompressed_bytes": 4096,
        "upload_bytes": 4096,
    }
    archive = io.BytesIO()
    with ZipFile(archive, "w") as files:
        files.writestr("4/4-correct.py", reference)
    uploads = []
    reads = []
    forced_upload_errors = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def reply(self, body, status=200, **headers):
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name.replace("_", "-"), value)
            self.end_headers()
            self.wfile.write(body if isinstance(body, bytes) else json.dumps(body).encode())

        def do_GET(self):
            reads.append(self.path)
            if self.path == "/login":
                self.reply(b'<input type="hidden" name="csrf" value="test-csrf">')
            elif self.path == "/tasks/archive.zip" and self.headers.get("Cookie") == "sid=test":
                self.reply(archive.getvalue())
            elif self.headers.get("Authorization") != "Bearer test-token":
                self.reply({}, status=401)
            elif self.path == "/api/v1/problems":
                self.reply({"problems": problems, "limits": limits})
            elif self.path == "/api/v1/progress":
                results = {p: ("HACKED" if p in credited else []) for p in wrong}
                self.reply({"pending_submissions": [], "results": results})
            elif self.path.startswith("/api/v1/problems/"):
                pair = self.path.rsplit("/", 1)[-1]
                problem = next(row for row in problems if row["id"] == pair)
                self.reply({**problem, "source": wrong[pair], "statement": STATEMENT})
            else:
                self.reply({}, status=404)

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/login" and body == b"csrf=test-csrf&key=test-token":
                self.reply(b"logged in", Set_Cookie="sid=test; Path=/")
            elif (
                self.path == "/api/v1/submissions"
                and self.headers.get("Authorization") == "Bearer test-token"
            ):
                uploads.append((dict(self.headers), body))
                if forced_upload_errors:
                    self.reply(
                        {"error": {"code": "RATE_LIMIT"}},
                        status=forced_upload_errors.pop(0),
                        Retry_After="0",
                    )
                else:
                    with ZipFile(io.BytesIO(body)) as files:  # 4-2 is the reference itself
                        credited.update(n[:-3] for n in files.namelist() if n != "4-2.in")
                    self.reply({"submission_id": "sub_test1", "status": "queued"}, status=202)
            else:
                self.reply({}, status=403)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        monkeypatch.setenv("HACK_SERVER", f"http://127.0.0.1:{server.server_port}")
        monkeypatch.setenv("HACK_TOKEN", "test-token")
        monkeypatch.setenv("LLM_OFFLINE", "1")
        try:
            yield reads, uploads, forced_upload_errors
        finally:
            server.shutdown()
            thread.join()


def test_contest_downloads_solves_and_submits(tmp_path, judge, capsys):
    reads, uploads, _ = judge
    command = ["contest", "--out", str(tmp_path), "--strategies", "samples", "--rounds", "1"]
    main([*command, "--dry-run"])
    meta = json.loads(next(tmp_path.rglob("4/meta.json")).read_text(encoding="utf-8"))
    assert meta["time_limit"] == 4 and meta["time_limit_nominal"] == 2  # TL counts above 4 s
    assert meta["input_limit_bytes"] == 2048  # reaches the prompts (Analyzer.build_spec)
    assert "/api/v1/problems/4-1" in reads and "/tasks/archive.zip" in reads
    assert next(tmp_path.rglob("4-1.in")).read_bytes() == b"3\n"
    assert not list(tmp_path.rglob("4-2.in"))
    assert uploads == []

    main([*command, "--resume"])
    [(headers, body)] = uploads
    assert headers["Authorization"] == "Bearer test-token"
    assert headers["Content-Type"] == "application/octet-stream"
    assert headers["X-Filename"].endswith(".zip")
    assert headers["Idempotency-Key"]
    with ZipFile(io.BytesIO(body)) as files:
        assert files.namelist() == ["4-1.in"]
        assert files.read("4-1.in") == b"3\n"
    assert "sub_test1" in capsys.readouterr().out

    main([*command, "--resume"])
    assert len(uploads) == 1


def test_contest_skips_empty_submission(tmp_path, judge):
    _, uploads, _ = judge
    main(
        [
            "contest",
            "--out",
            str(tmp_path),
            "--strategies",
            "samples",
            "--deadline",
            "-1",
            "--rounds",
            "1",
        ]
    )
    assert not list(tmp_path.rglob("*.in"))
    assert uploads == []


def test_contest_retries_with_the_same_idempotency_key(tmp_path, judge):
    _, uploads, errors = judge
    errors.append(429)
    main(["contest", "--out", str(tmp_path), "--strategies", "samples", "--rounds", "1"])
    [(first, initial), (retry, repeated)] = uploads
    assert first["Idempotency-Key"] == retry["Idempotency-Key"]
    assert initial == repeated


def _row(pair, language="python3"):
    return {
        "id": pair,
        "group": pair.split("-")[0],
        "input_filename": f"{pair}.in",
        "input_limit_bytes": 2048,
        "language": language,
        "time_limit_seconds": 1,
        "version": "v1",
    }


LIMITS = {
    "archive_files": 128,
    "input_bytes": 2048,
    "min_submit_interval_seconds": 0,
    "uncompressed_bytes": 4096,
    "upload_bytes": 4096,
}


def test_unsupported_language_skips_only_that_pair(tmp_path, capsys):
    from hacker.online import read_catalogue

    class Api:
        origin, token = "https://judge.example", "t"

        def catalogue(self):
            return {"problems": [_row("5-1"), _row("5-2", "kotlin")], "limits": LIMITS}

    targets, _, _ = read_catalogue(Api(), tmp_path)
    assert [t.pair for t in targets] == ["5-1"]
    assert "5-2: unsupported judge language 'kotlin'" in capsys.readouterr().out


def test_task_uploads_order_ledger_and_hacked(tmp_path):
    from hacker.online import Ledger, Target, UploadLimits, task_uploads

    targets = [Target.from_api(_row(p)) for p in ("6-1", "6-2", "6-3", "6-4")]
    answers = tmp_path / "answers" / "6"
    answers.mkdir(parents=True)
    for p in ("6-1", "6-2", "6-4"):
        (answers / f"wrong_{p}.txt").write_text(p + "  \n\n", encoding="utf-8")
    results = [
        {"wrong": "wrong_6-2.py", "found": True, "verified": False},
        {"wrong": "wrong_6-1.py", "found": True, "verified": True},
        {"wrong": "wrong_6-3.py", "found": False},
        {"wrong": "wrong_6-4.py", "found": True, "verified": True},
    ]
    limits = UploadLimits.from_api(LIMITS)
    ledger = Ledger(tmp_path / "submitted.json")

    ups = task_uploads(targets, results, answers, {"6-4"}, ledger, limits)
    assert [u.name.split("-")[0] for u in ups] == ["tests", "guesses"]
    assert [pair for pair, _ in ups[0].tests] == ["6-1"]  # 6-4 is hacked already
    with ZipFile(io.BytesIO(ups[0].body)) as files:
        assert files.read("6-1.in") == b"6-1\n"  # testlib: no trailing spaces or blank lines
    assert [pair for pair, _ in ups[1].tests] == ["6-2"]

    for up in ups:
        ledger.record(up.tests, up.size)
    assert task_uploads(targets, results, answers, set(), ledger, limits)[0].tests[0][0] == "6-4"
    assert Ledger(tmp_path / "submitted.json").uploads == 2  # saved to disk
    only = task_uploads(targets, results, answers, {"6-4"}, Ledger(tmp_path / "x"), limits, True)
    assert len(only) == 1 and only[0].name.startswith("tests-")


def test_rounds_attack_only_unhacked_pairs_and_skip_rejected_tests(tmp_path):
    from hacker.online import Target, UploadLimits, run_rounds
    from hacker.strategies.base import test_digest
    from hacker.task import Task

    root = tmp_path / "tasks" / "7"
    root.mkdir(parents=True)
    (root / "statement.md").write_text("x\n", encoding="utf-8")
    for p in ("7-1", "7-2"):
        (root / f"wrong_{p}.py").write_text("print(0)\n", encoding="utf-8")
    task = Task.load(root)
    targets = [Target.from_api(_row(p)) for p in ("7-1", "7-2")]

    class Api:
        def __init__(self):
            self.uploads, self.credited = [], set()

        def progress(self):
            return {
                "pending_submissions": [],
                "results": {p: "HACKED" if p in self.credited else [] for p in ("7-1", "7-2")},
            }

        def submit(self, name, body, key):
            with ZipFile(io.BytesIO(body)) as files:
                names = files.namelist()
            self.uploads.append(names)
            self.credited.update(n[:-3] for n in names if n == "7-1.in")  # 7-2's test fails
            return {"submission_id": f"s{len(self.uploads)}"}

    seen = []
    import types

    class Agent:
        rejected = {}

        def __init__(self):
            self.analyzer = types.SimpleNamespace(judge_accepted={})

        def solve(self, task, out_dir=None, only=None):
            seen.append((sorted(only), dict(self.rejected), self.analyzer.judge_accepted))
            d = out_dir / task.name
            d.mkdir(parents=True, exist_ok=True)
            results = []
            for w in sorted(only):
                (d / f"{w[:-3]}.txt").write_text(f"{len(seen)}\n", encoding="utf-8")
                results.append({"wrong": w, "found": True, "verified": True})
            (d / "report.json").write_text(json.dumps({"results": results}), encoding="utf-8")
            return [type("R", (), {"as_dict": lambda self, r=r: r})() for r in results]

    api = Api()
    limits = UploadLimits.from_api(LIMITS)
    run_rounds(
        api,
        [task],
        targets,
        limits,
        tmp_path,
        lambda rnd, waves=1: Agent(),
        rounds=2,
        verdict_timeout=0,
        log=lambda *_: None,
    )
    assert seen[0][0] == ["wrong_7-1.py", "wrong_7-2.py"] and seen[0][1] == {}
    # round 2: only 7-2, and the test the judge rejected is excluded from the search
    assert seen[1][0] == ["wrong_7-2.py"]
    assert seen[1][1] == {"7/wrong_7-2.py": frozenset({test_digest("1\n")})}
    # the judge did not credit 7-2 on "1": a checker must accept wrong_7-2's output there
    assert seen[0][2] == {} and seen[1][2] == {"7": [("1\n", root / "wrong_7-2.py")]}
    assert api.uploads == [["7-1.in", "7-2.in"], ["7-2.in"]]


def test_one_shot_sends_one_test_per_pair_and_guesses_last(tmp_path):
    """Closed testing (29.11): one test per pair. 7-2's rejected test is final, 7-3's guess
    waits for the end of the run and is dropped once round 2 proves a test for it."""
    import types

    from hacker.online import Target, UploadLimits, run_rounds
    from hacker.task import Task

    root = tmp_path / "tasks" / "7"
    root.mkdir(parents=True)
    (root / "statement.md").write_text("x\n", encoding="utf-8")
    pairs = ("7-1", "7-2", "7-3")
    for p in pairs:
        (root / f"wrong_{p}.py").write_text("print(0)\n", encoding="utf-8")
    task = Task.load(root)
    targets = [Target.from_api(_row(p)) for p in pairs]

    class Api:
        def __init__(self):
            self.uploads, self.tried = [], {}

        def progress(self):
            results = {p: self.tried.get(p, []) for p in pairs}
            results["7-1"] = "HACKED" if "7-1" in self.tried else []
            return {"pending_submissions": [], "results": results}

        def submit(self, name, body, key):
            with ZipFile(io.BytesIO(body)) as files:
                names = files.namelist()
            self.uploads.append(names)
            self.last = body
            for n in names:
                self.tried[n[:-3]] = [{"verdict": "OK"}]
            return {"submission_id": f"s{len(self.uploads)}"}

    seen = []

    class Agent:
        rejected = {}

        def __init__(self):
            self.analyzer = types.SimpleNamespace(judge_accepted={})

        def solve(self, task, out_dir=None, only=None):
            seen.append(sorted(only))
            d = out_dir / task.name
            d.mkdir(parents=True, exist_ok=True)
            results = []
            for w in sorted(only):
                (d / f"{w[:-3]}.txt").write_text(f"{len(seen)}\n", encoding="utf-8")
                guess = w == "wrong_7-3.py" and len(seen) == 1  # proven only in round 2
                results.append({"wrong": w, "found": True, "verified": not guess})
            (d / "report.json").write_text(json.dumps({"results": results}), encoding="utf-8")
            return [type("R", (), {"as_dict": lambda self, r=r: r})() for r in results]

    api = Api()
    run_rounds(
        api,
        [task],
        targets,
        UploadLimits.from_api(LIMITS),
        tmp_path,
        lambda rnd, waves=1: Agent(),
        rounds=2,
        verdict_timeout=0,
        log=lambda *_: None,
        one_shot=True,
    )
    assert seen == [["wrong_7-1.py", "wrong_7-2.py", "wrong_7-3.py"], ["wrong_7-3.py"]]
    assert api.uploads == [["7-1.in"], ["7-2.in"], ["7-3.in"]]  # one archive per pair
    assert ZipFile(io.BytesIO(api.last)).read("7-3.in") == b"2\n"  # round 2's proven test


def test_one_shot_submitter_refuses_a_second_test_for_a_pair(tmp_path):
    from hacker.online import Ledger, Submitter, Upload, UploadLimits

    class Api:
        sent = 0

        def progress(self):
            return {"pending_submissions": []}

        def submit(self, name, body, key):
            Api.sent += 1
            return {}

    ledger = Ledger(tmp_path / "submitted.json")
    sub = Submitter(Api(), UploadLimits.from_api(LIMITS), tmp_path, ledger, one_shot=True)
    sub.upload(Upload("tests-a.zip", b"a", [("8-1", "d1")], 1))
    # another process (its own ledger object on the same file) must not send 8-1 again
    other = Submitter(
        Api(), UploadLimits.from_api(LIMITS), tmp_path, Ledger(ledger.path), one_shot=True
    )
    assert other.upload(Upload("tests-b.zip", b"b", [("8-1", "d2")], 1)) is None
    assert Api.sent == 1


def test_watch_shows_the_local_run_per_pair():
    import re

    from hacker.watch import parse_log, render

    log = [
        "=== round 1: 3 pairs left, 1 hacked (judge)",
        "[2] validator: True trusted=True strict=True",
        "[2] checker: tokens",
        "[2] wrong_2-2.cpp: HACKED by stress:tiny (WA) — 2 candidates, 0 LLM calls, 0.79s",
        "[2] wrong_2-3.cpp: not hacked — 9 candidates, 1 LLM calls, 300.5s",
        "Submitted x/tests-1.zip (2-2): {}",
    ]
    progress = {
        "pending_submissions": [],
        "results": {"2-1": "HACKED", "2-2": [], "2-3": ["NOT_HACKED"], "2-4": [], "3-1": []},
    }
    screen = re.sub(r"\033\[[0-9;]*m", "", render(progress, {"2", "3"}, parse_log(log), None))
    assert "Раунд 1" in screen and "валидатор строгий, проверщик tokens" in screen
    assert "2-1  засчитан судьёй раньше" in screen
    assert "2-2  найден: stress:tiny (WA, 1 с)  → отправлено" in screen
    assert "2-3  не найден за 300 с  судья: не засчитан" in screen
    assert "2-4  ищет" in screen and "3-1  в очереди" in screen
    assert "Команда: 1 из 5   наши: 1 из 5" in screen


def test_contest_judges_many_candidates_offline_eval_keeps_400(monkeypatch):
    import hacker.cli as cli

    seen = {}
    monkeypatch.setattr(cli, "_cmd_contest", lambda a: seen.setdefault("contest", a.judge_runs))
    monkeypatch.setattr(cli, "_cmd_solve", lambda a: seen.setdefault("solve", a.judge_runs))
    monkeypatch.setattr("hacker.awake.keep_awake", lambda: "test")
    cli.main(["contest", "--dry-run"])
    cli.main(["solve", "tasks/example"])
    assert seen == {"contest": 50000, "solve": 400}


def test_two_ledgers_on_one_file_do_not_lose_uploads(tmp_path):
    from hacker.online import Ledger

    a, b = Ledger(tmp_path / "submitted.json"), Ledger(tmp_path / "submitted.json")
    a.record([("1-1", "x")], 10)
    b.record([("2-1", "y")], 20)  # b was loaded before a wrote
    merged = Ledger(tmp_path / "submitted.json")
    assert merged.sent("1-1", "x") and merged.sent("2-1", "y")
    assert (merged.uploads, merged.bytes) == (2, 30)


def test_a_found_test_is_uploaded_at_once_not_after_the_task(tmp_path):
    import types

    from hacker.online import Target, UploadLimits, run_rounds
    from hacker.task import Task

    root = tmp_path / "tasks" / "5"
    root.mkdir(parents=True)
    (root / "statement.md").write_text("x\n", encoding="utf-8")
    for p in ("5-1", "5-2"):
        (root / f"wrong_{p}.py").write_text("print(0)\n", encoding="utf-8")
    task = Task.load(root)
    targets = [Target.from_api(_row(p)) for p in ("5-1", "5-2")]
    uploads = []

    class Api:
        def progress(self):
            return {"pending_submissions": [], "results": {"5-1": [], "5-2": []}}

        def submit(self, name, body, key):
            with ZipFile(io.BytesIO(body)) as files:
                uploads.append(files.namelist())
            return {"submission_id": str(len(uploads))}

    class Agent:
        rejected = {}

        def __init__(self):
            self.analyzer = types.SimpleNamespace(judge_accepted={})

        def solve(self, task, out_dir=None, only=None):
            first = types.SimpleNamespace(wrong="wrong_5-1.py", test="7\n", verified=True)
            self.on_pair(task, first)
            assert uploads == [["5-1.in"]]  # before the task is over
            d = out_dir / task.name
            d.mkdir(parents=True, exist_ok=True)
            results = []
            for w, t in (("wrong_5-1.py", "7\n"), ("wrong_5-2.py", "8\n")):
                (d / f"{w[:-3]}.txt").write_text(t, encoding="utf-8")
                results.append({"wrong": w, "found": True, "verified": True})
            (d / "report.json").write_text(json.dumps({"results": results}), encoding="utf-8")
            return [types.SimpleNamespace(as_dict=lambda r=r: r) for r in results]

    run_rounds(
        Api(),
        [task],
        targets,
        UploadLimits.from_api(LIMITS),
        tmp_path,
        lambda rnd, waves=1: Agent(),
        rounds=1,
        log=lambda *_: None,
    )
    assert uploads == [["5-1.in"], ["5-2.in"]]  # 5-1 is not sent twice


def test_contest_model_comes_from_the_judge_or_from_env():
    """29.11: the finals model may be reachable through zveno.ai, not the judge."""
    from hacker.cli import contest_llm_config
    from hacker.llm import LLMConfig

    env = LLMConfig(
        base_url="https://api.zveno.ai/v1",
        api_key="sk-x",
        model="qwen/qwen3-coder-next",
        max_tokens=4096,
        extra_body={"a": 1},
    )
    judge = contest_llm_config(env, "https://judge.example", "hc_team", from_env=False)
    assert judge.base_url == "https://judge.example/v1" and judge.api_key == "hc_team"
    assert judge.extra_body is None and judge.max_tokens == 8192
    mine = contest_llm_config(env, "https://judge.example", "hc_team", from_env=True)
    assert mine.base_url == "https://api.zveno.ai/v1" and mine.api_key == "sk-x"
    assert mine.model == "qwen/qwen3-coder-next" and mine.max_tokens == 8192
    assert mine.rate_limit_retries >= 20


def test_invalid_test_verdicts_are_told_apart():
    """29.11, finals: INVALID_TEST teaches the validator, not the checker."""
    from hacker.online import hacked_pairs, invalid_pairs

    progress = {
        "results": {
            "4-1": ["INVALID_TEST"],
            "4-2": ["INVALID_TEST", "INVALID_TEST"],
            "2-1": ["NOT_HACKED"],
            "2-2": ["INVALID_TEST", "NOT_HACKED"],
            "1-1": "HACKED",
            "5-1": [],
        }
    }
    assert invalid_pairs(progress) == {"4-1", "4-2"}
    assert hacked_pairs(progress) == {"1-1"}


def test_submit_through_the_organizers_client(tmp_path):
    """Closed testing: submissions go through client.py (`submit FILE --key KEY`, JSON)."""
    import pytest

    from hacker.contest_api import ContestAPI, ContestError

    fake = tmp_path / "client.py"
    fake.write_text(
        "import json, sys, pathlib\n"
        "args = sys.argv[1:]\n"
        "f = pathlib.Path(args[args.index('submit') + 1])\n"
        "if f.name == 'busy.zip':\n"
        "    print(json.dumps({'error': {'code': 'RATE_LIMITED'}})); sys.exit(1)\n"
        "print(json.dumps({'submission_id': 'abc', 'state': 'PENDING', 'name': f.name,\n"
        "                  'size': f.stat().st_size, 'key': args[args.index('--key') + 1]}))\n",
        encoding="utf-8",
    )
    api = ContestAPI("https://judge.example", "hc_team")
    api.client = str(fake)
    res = api.submit("tests-1.zip", b"PK\x05\x06" + b"\0" * 18, "key-1")
    assert res["submission_id"] == "abc" and res["name"] == "tests-1.zip"
    assert res["size"] == 22 and res["key"] == "key-1"
    with pytest.raises(ContestError) as err:
        api.submit("busy.zip", b"x", "key-2")
    assert err.value.status == 429


def test_contest_only_takes_single_pairs(tmp_path, judge):
    """`--only 4-2`: one solution of a task (closed testing: a task, several or one pair)."""
    reads, _, _ = judge
    main(
        [
            "contest",
            "--out",
            str(tmp_path),
            "--strategies",
            "samples",
            "--rounds",
            "1",
            "--dry-run",
            "--only",
            "4-2",
        ]
    )
    assert "/api/v1/problems/4-2" in reads and "/api/v1/problems/4-1" not in reads
