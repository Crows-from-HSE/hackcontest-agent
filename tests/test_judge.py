from pathlib import Path

from hacker.judge import judge
from hacker.runner import Solution

EXAMPLE = Path(__file__).parent.parent / "tasks" / "example"


def _write(tmp_path: Path, name: str, code: str) -> Solution:
    path = tmp_path / name
    path.write_text(code, encoding="utf-8")
    return Solution(path)


def test_finds_wrong_answer(tmp_path):
    ref = Solution(EXAMPLE / "ref.py")
    wrong = _write(tmp_path, "wrong.py", "a, b = map(int, input().split())\nprint(a - b)\n")
    res = judge("2 3\n", ref, wrong, validator=lambda _: True)
    assert res.is_counter_test and res.reason == "WA"


def test_correct_solution_is_not_hacked(tmp_path):
    ref = Solution(EXAMPLE / "ref.py")
    same = Solution(EXAMPLE / "ref.py")
    res = judge("2 3\n", ref, same, validator=lambda _: True)
    assert not res.is_counter_test


def test_runtime_error(tmp_path):
    ref = Solution(EXAMPLE / "ref.py")
    wrong = _write(tmp_path, "re.py", "raise SystemExit(1)\n")
    res = judge("2 3\n", ref, wrong, validator=lambda _: True)
    assert res.is_counter_test and res.reason == "RE"


def test_time_limit(tmp_path):
    ref = Solution(EXAMPLE / "ref.py")
    wrong = _write(tmp_path, "tl.py", "while True:\n    pass\n")
    res = judge("2 3\n", ref, wrong, validator=lambda _: True, time_limit=0.5)
    assert res.is_counter_test and res.reason == "TL"


def test_invalid_input_rejected():
    ref = Solution(EXAMPLE / "ref.py")
    res = judge("2 3\n", ref, ref, validator=lambda _: False)
    assert not res.is_counter_test
