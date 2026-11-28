"""`hacker solve` on contest day: parallel, resumable, honest summary."""

import json
import shutil
from pathlib import Path

from test_agent import EXAMPLE, fake

from hacker.agent import Agent
from hacker.contest import collect, format_summary, solve_all
from hacker.llm import FakeLLM
from hacker.task import load_tasks


def _two_tasks(tmp_path: Path) -> Path:
    root = tmp_path / "contest"
    for name in ("a", "b"):
        shutil.copytree(EXAMPLE, root / name)
    return root


def test_solve_all_summary_and_resume(tmp_path):
    tasks = load_tasks(_two_tasks(tmp_path))
    out = tmp_path / "answers"
    agent = Agent(FakeLLM(fake), strategies=["samples", "stress"], workdir=tmp_path / "w")
    lines = []
    summary = solve_all(agent, tasks, out, task_parallel=2, log=lines.append)
    assert summary["pairs"] == 2 and summary["verified"] == 2 and summary["empty"] == 0
    assert (out / "a" / "wrong_overflow.txt").exists()
    assert json.loads((out / "summary.json").read_text(encoding="utf-8"))["verified"] == 2
    assert any(line.startswith("a: verified 1, guesses 0, empty 0 of 1") for line in lines)

    calls = agent.llm.stats.calls
    again = solve_all(agent, tasks, out, resume=True, log=lines.append)
    assert agent.llm.stats.calls == calls  # nothing recomputed
    assert again["verified"] == 2 and "resume: 2 tasks already solved, 0 left" in lines


def test_summary_explains_pairs_without_a_verified_test(tmp_path):
    out = tmp_path / "answers"
    (out / "t").mkdir(parents=True)
    attempts = [{"origin": "stress", "result": "wrong solution passed"}] * 3 + [
        {"origin": "mutate", "result": "invalid input: constraints violated"}
    ]
    report = {
        "context": {"notes": ["validator accepts samples but is lenient on garbage input"]},
        "results": [
            {"wrong": "w1.cpp", "found": True, "verified": True, "strategy": "stress:tiny"},
            {"wrong": "w2.cpp", "found": True, "verified": False, "strategy": "fallback:naive"},
            {"wrong": "w3.cpp", "found": False, "verified": False, "attempts": attempts},
            {"wrong": "w4.kt", "found": False, "verdict": "unsupported language"},
        ],
    }
    (out / "t" / "report.json").write_text(json.dumps(report), encoding="utf-8")
    summary = collect(out, ["t", "not-solved-yet"])
    assert (summary["verified"], summary["guess"], summary["empty"]) == (1, 1, 2)
    text = format_summary(summary)
    assert "TOTAL" in text and "t/w3.cpp: empty — wrong solution passed ×3 of 4" in text
    assert "t/w4.kt: empty — unsupported language" in text and "t/w1.cpp" not in text
    assert "lenient on garbage" in text


def test_deadline_skips_tasks_not_started(tmp_path):
    tasks = load_tasks(_two_tasks(tmp_path))
    agent = Agent(FakeLLM(fake), strategies=["samples"], workdir=tmp_path / "w")
    summary = solve_all(agent, tasks, tmp_path / "out", deadline=-1, log=lambda _m: None)
    assert summary["pairs"] == 0 and summary["skipped_tasks"] == ["a", "b"]


def test_a_failing_task_does_not_stop_the_others(tmp_path):
    tasks = load_tasks(_two_tasks(tmp_path))
    agent = Agent(FakeLLM(fake), strategies=["samples", "stress"], workdir=tmp_path / "w")
    real_solve = agent.solve

    def solve(task, out_dir=None):
        if task.name == "a":
            raise RuntimeError("disk full")
        return real_solve(task, out_dir=out_dir)

    agent.solve = solve
    lines = []
    summary = solve_all(agent, tasks, tmp_path / "out", log=lines.append)
    assert summary["failed_tasks"] == ["a"] and summary["verified"] == 1
    assert any("a: FAILED" in line for line in lines)
    assert "FAILED (rerun with --only after a fix): a" in format_summary(summary)


def test_pack_answers_flat_zip(tmp_path):
    import zipfile

    from hacker.contest import pack_answers

    ans = tmp_path / "answers" / "2"
    ans.mkdir(parents=True)
    (ans / "wrong_2-1.txt").write_text("1 2\n", encoding="utf-8")
    (ans / "wrong_2-2.txt").write_text("3 4\n", encoding="utf-8")
    (ans / "report.json").write_text(
        json.dumps(
            {
                "results": [
                    {"wrong": "wrong_2-1.cpp", "verified": True},
                    {"wrong": "wrong_2-2.cpp", "verified": False},
                ]
            }
        ),
        encoding="utf-8",
    )
    out_zip = tmp_path / "submit.zip"
    packed, skipped = pack_answers(tmp_path / "answers", out_zip, verified_only=True)
    assert packed == ["2-1.in"] and skipped == []
    with zipfile.ZipFile(out_zip) as zf:
        assert zf.namelist() == ["2-1.in"]
        assert zf.read("2-1.in").decode("utf-8") == "1 2\n"


def test_pack_answers_skips_names_the_system_rejects(tmp_path):
    from hacker.contest import pack_answers

    (tmp_path / "answers" / "7").mkdir(parents=True)
    (tmp_path / "answers" / "7" / "wrong_3.txt").write_text("1\n", encoding="utf-8")
    (tmp_path / "answers" / "7" / "wrong_7-3.txt").write_text("2\n", encoding="utf-8")
    (tmp_path / "answers" / "gcd").mkdir()
    (tmp_path / "answers" / "gcd" / "wrong_1.txt").write_text("3\n", encoding="utf-8")

    packed, skipped = pack_answers(tmp_path / "answers", tmp_path / "s.zip")
    assert packed == ["7-3.in"]
    assert any("already packed" in w for w in skipped)
    assert any("gcd/wrong_1.txt" in w for w in skipped)


def test_solve_ladder_attacks_only_pairs_left_and_merges_answers(tmp_path):
    """`hacker solve` without --strategies: step 1 finds nothing (no time), step 2 finds
    the test; the answer folder has it with its step, as one pass would."""
    from hacker.contest import solve_ladder
    from hacker.strategies.base import Budget

    tasks_dir = tmp_path / "tasks"
    shutil.copytree(EXAMPLE, tasks_dir / "example")
    seen: list[int] = []

    def make_agent(i: int) -> Agent:
        seen.append(i)
        return Agent(
            FakeLLM(fake),
            strategies=["samples", "stress", "max"],
            budget=Budget(seconds=0.0 if i == 1 else 60.0),
            workdir=tmp_path / "w",
            fallback=False,
        )

    out = tmp_path / "answers"
    summary = solve_ladder(make_agent, 3, load_tasks(tasks_dir), out, log=lambda _m: None)
    assert seen == [1, 2]  # nothing left for step 3
    assert summary["verified"] == 1 and summary["by_step"] == {2: 1}
    assert (out / "example" / "wrong_overflow.txt").exists()
    report = json.loads((out / "example" / "report.json").read_text(encoding="utf-8"))
    assert report["results"][0]["step"] == 2
    assert (out / "steps" / "step1" / "example" / "report.json").exists()
