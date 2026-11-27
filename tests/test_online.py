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
            "version": "stage-test-v1",
        }
        for pair in wrong
    ]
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
    command = ["contest", "--out", str(tmp_path), "--strategies", "samples"]
    main([*command, "--dry-run"])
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
    main(["contest", "--out", str(tmp_path), "--strategies", "samples", "--deadline", "-1"])
    assert not list(tmp_path.rglob("*.in"))
    assert uploads == []


def test_contest_retries_with_the_same_idempotency_key(tmp_path, judge):
    _, uploads, errors = judge
    errors.append(429)
    main(["contest", "--out", str(tmp_path), "--strategies", "samples"])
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


def test_guesses_go_in_their_own_archives_after_verified(tmp_path):
    from hacker.online import Target, UploadLimits, pack_answers

    targets = [Target.from_api(_row(p)) for p in ("6-1", "6-2", "6-3")]
    answers = tmp_path / "answers" / "6"
    answers.mkdir(parents=True)
    for p in ("6-1", "6-2"):
        (answers / f"wrong_{p}.txt").write_text(p + "\n", encoding="utf-8")
    summary = {
        "rows": [
            {"task": "6", "wrong": "wrong_6-2.py", "status": "guess"},
            {"task": "6", "wrong": "wrong_6-1.py", "status": "verified"},
            {"task": "6", "wrong": "wrong_6-3.py", "status": "empty"},
        ]
    }
    limits = UploadLimits.from_api(LIMITS)

    archives = pack_answers(targets, summary, tmp_path / "answers", tmp_path, limits)
    assert [name.split("-")[0] for name, _ in archives] == ["tests", "guesses"]
    with ZipFile(io.BytesIO(archives[0][1])) as files:
        assert files.namelist() == ["6-1.in"]
    with ZipFile(io.BytesIO(archives[1][1])) as files:
        assert files.namelist() == ["6-2.in"]

    only = pack_answers(targets, summary, tmp_path / "answers", tmp_path, limits, True)
    assert len(only) == 1 and only[0][0].startswith("tests-")
