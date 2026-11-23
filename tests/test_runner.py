import sys
from pathlib import Path

import pytest

from hacker.judge import ConsensusOracle, float_checker, judge, tokens_equal
from hacker.runner import Solution, Verdict

ACCEPT = lambda _: True  # noqa: E731


def py(code: str, name: str = "sol.py") -> Solution:
    return Solution.from_code(code, ".py", name=name)


def test_compile_error_is_ce():
    sol = Solution.from_code("int main( { return 0; }\n", ".cpp")
    assert sol.run("", 1.0).verdict == Verdict.CE


def test_bits_stdcpp_compiles():
    code = "#include <bits/stdc++.h>\nint main(){std::vector<int> v{1}; std::cout<<v[0];}\n"
    res = Solution.from_code(code, ".cpp").run("", 5.0)
    assert res.verdict == Verdict.OK and res.stdout.strip() == "1"


def test_c_solution_links_libm():
    code = '#include <stdio.h>\n#include <math.h>\nint main(){printf("%.0f", sqrt(16.0));}\n'
    res = Solution.from_code(code, ".c").run("", 5.0)
    assert res.verdict == Verdict.OK and res.stdout == "4"


def test_output_limit():
    res = py("import sys\nwhile True:\n    sys.stdout.write('x' * 65536)\n").run("", 3.0)
    assert res.verdict in (Verdict.OL, Verdict.TL)


def test_non_utf8_output_does_not_crash():
    res = py("import sys\nsys.stdout.buffer.write(b'\\xff\\xfe ok')\n").run("", 2.0)
    assert res.verdict == Verdict.OK and "ok" in res.stdout


def test_ce_wrong_solution_is_not_counter_test():
    ref = py("print(1)\n")
    wrong = Solution.from_code("this is not c++\n", ".cpp")
    res = judge("", ref, wrong, ACCEPT)
    assert not res.is_counter_test and "compile" in res.reason


def test_validator_crash_is_handled():
    def boom(_):
        raise RuntimeError("bad validator")

    res = judge("", py("print(1)\n"), py("print(2)\n"), boom)
    assert not res.is_counter_test and "validator crashed" in res.reason


def test_non_unique_answer_mismatch_not_counted():
    res = judge("", py("print(1, 2)\n"), py("print(2, 1)\n"), ACCEPT, answer_unique=False)
    assert not res.is_counter_test and "unverifiable" in res.reason


def test_non_unique_answer_runtime_error_still_counted():
    res = judge("", py("print(1)\n"), py("raise SystemExit(3)\n"), ACCEPT, answer_unique=False)
    assert res.is_counter_test and res.reason == "RE"


def test_float_checker():
    chk = float_checker(1e-6)
    assert chk("", "0.3333333", "0.33333331")
    assert not chk("", "0.3333", "0.3334")
    assert not chk("", "1 2", "1")


def test_consensus_oracle_agreement_and_disagreement():
    a = py("print(int(input()) * 2)\n", "a.py")
    b = py("x = int(input())\nprint(x + x)\n", "b.py")
    c = py("print(4)\n", "c.py")
    assert ConsensusOracle([a, b]).run("2\n", 2.0).stdout.strip() == "4"
    agree = ConsensusOracle([a, c], tokens_equal).run("2\n", 2.0)
    assert agree.ok
    disagree = ConsensusOracle([a, c]).run("3\n", 2.0)
    assert not disagree.ok and "disagreement" in disagree.stderr


def test_judge_with_consensus_oracle():
    a = py("print(int(input()) * 2)\n", "a.py")
    b = py("x = int(input())\nprint(x + x)\n", "b.py")
    wrong = py("x = int(input())\nprint(4 if x == 2 else x * 2 + (x == 7))\n")
    assert not judge("2\n", ConsensusOracle([a, b]), wrong, ACCEPT).is_counter_test
    assert judge("7\n", ConsensusOracle([a, b]), wrong, ACCEPT).is_counter_test


def test_judge_result_keeps_diagnostics():
    res = judge("2 3\n", py("print(5)\n"), py("print(6)\n"), ACCEPT)
    assert res.ref is not None and res.wrong is not None
    assert "wrong=OK" in res.summary()


def test_solution_runs_in_temp_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    res = py("open('output.txt', 'w').write('x')\nprint('ok')\n").run("", 5.0)
    assert res.ok and not (tmp_path / "output.txt").exists()


def test_relative_source_path_works_from_temp_cwd(tmp_path, monkeypatch):
    (tmp_path / "s.py").write_text("print(7)\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert Solution(Path("s.py")).run("", 5.0).stdout.strip() == "7"


def test_tokens_equal_yes_no_case_insensitive():
    assert tokens_equal("", "YES\nNO\n", "Yes no")
    assert not tokens_equal("", "abc", "ABC")
    assert not tokens_equal("", "YES", "NO")


@pytest.mark.skipif(sys.platform == "win32", reason="no ulimit on Windows")
def test_cpu_ulimit_kills_runaway_even_without_parent_timeout():
    import subprocess
    import sys
    import time

    from hacker.runner import _wrap_limits

    start = time.perf_counter()
    proc = subprocess.run(_wrap_limits([sys.executable, "-c", "while True: pass"], 0.0))
    assert proc.returncode != 0 and time.perf_counter() - start < 30  # killed by the kernel


def test_kill_all_children_stops_running_solutions():
    import threading
    import time

    from hacker.runner import kill_all_children

    sol = py("while True:\n    pass\n")
    sol.build()
    result = {}
    t = threading.Thread(target=lambda: result.setdefault("r", sol.run("", 60.0)))
    start = time.perf_counter()
    t.start()
    time.sleep(1.0)
    kill_all_children()
    t.join(10)
    assert not t.is_alive() and time.perf_counter() - start < 10
    assert result["r"].verdict != Verdict.OK


def test_python_child_prints_unicode():
    res = py("print('привет')\n").run("", 5.0)
    assert res.ok and res.stdout.strip() == "привет"
