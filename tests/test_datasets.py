import json

from hacker.datasets import BuildConfig, build_problem
from hacker.task import Task, load_tasks

REF = "a, b = map(int, input().split())\nprint(a + b)\n"
WRONG_WA = "a, b = map(int, input().split())\nprint(a + b if a < 5 else a - b)\n"
WRONG_TL = "a, b = map(int, input().split())\nwhile a > 7:\n    pass\nprint(a + b)\n"
PASSES = "a, b = map(int, input().split())\nprint(b + a)\n"


def _row():
    tests = {
        "input": [f"{i} {i + 1}\n" for i in range(10)],
        "output": [f"{2 * i + 1}\n" for i in range(10)],
    }
    return {
        "name": "1A. Sum",
        "description": "Sum.\n\nExamples\n\nInput\n\n0 1\n\nOutput\n\n1\n",
        "public_tests": {"input": tests["input"][:1], "output": tests["output"][:1]},
        "private_tests": {"input": tests["input"][1:], "output": tests["output"][1:]},
        "generated_tests": {"input": [], "output": []},
        "solutions": {"language": [3], "solution": [REF]},
        "incorrect_solutions": {
            "language": [3, 3, 3, 1],
            "solution": [WRONG_WA, WRONG_TL, PASSES, "x"],
        },
        "time_limit": {"seconds": 1, "nanos": 0},
        "memory_limit_bytes": 256 << 20,
        "source": 2,
        "cf_contest_id": 1,
        "cf_index": "A",
        "cf_rating": 800,
        "cf_tags": ["math"],
        "input_file": "",
        "output_file": "",
    }


def test_build_problem_labels_wrong_solutions(tmp_path):
    stats = build_problem(_row(), tmp_path, BuildConfig(max_tests=10))
    assert stats["status"] == "ok" and stats["wrong"] == 2
    task = Task.load(tmp_path / "1A")
    assert task.reference is not None and len(task.wrongs) == 2
    assert len(task.known_tests()) == 10
    verdicts = {task.wrong_label(w)["verdict"] for w in task.wrongs}
    assert verdicts == {"WA", "TL"}
    meta = json.loads((tmp_path / "1A" / "meta.json").read_text(encoding="utf-8"))
    assert meta["time_limit"] == 1.0 and meta["cf_rating"] == 800


def test_load_tasks_folder_of_tasks(tmp_path):
    build_problem(_row(), tmp_path, BuildConfig(max_tests=10))
    [task] = load_tasks(tmp_path)
    assert task.name == "1A"


def test_largest_tests_are_always_included():
    from hacker.datasets import _tests

    row = _row()
    big = "1 " * 5000 + "\n"
    row["generated_tests"] = {"input": [big], "output": ["?\n"]}
    tests = _tests(row, BuildConfig(max_tests=3))
    assert len(tests) == 4 and tests[-1][1] == big  # 3 regular + the big one
