import shutil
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


needs_javac = pytest.mark.skipif(shutil.which("javac") is None, reason="no JDK")


@needs_javac
def test_java_solution_runs():
    code = (
        "import java.util.*;\npublic class Sol {\n  public static void main(String[] a) {\n"
        "    Scanner s = new Scanner(System.in);\n    System.out.println(s.nextLong() * 2);\n"
        "  }\n}\n"
    )
    res = Solution.from_code(code, ".java").run("21\n", 10.0)
    assert res.verdict == Verdict.OK and res.stdout.strip() == "42"


@needs_javac
def test_java_entry_is_the_class_with_main_and_stack_is_big():
    # No public class, a helper class first, deep recursion: the default JVM stack (~1 MB)
    # would overflow at this depth, Codeforces' 64 MB does not.
    code = (
        "class Helper { static int depth(int n) { return n == 0 ? 0 : 1 + depth(n - 1); } }\n"
        "class Main {\n  public static void main(String[] args) {\n"
        "    System.out.println(Helper.depth(100000));\n  }\n}\n"
    )
    res = Solution.from_code(code, ".java").run("", 10.0)
    assert res.verdict == Verdict.OK and res.stdout.strip() == "100000"


@needs_javac
def test_java_compile_error_is_ce():
    assert Solution.from_code("class Main { oops }\n", ".java").run("", 5.0).verdict == Verdict.CE


def test_cpp20_solution_builds_with_fallback_standard():
    # Abbreviated function templates are C++20: an error under the default -std=c++17.
    code = "#include <iostream>\nauto twice(auto x) { return x * 2; }\n"
    code += "int main() { std::cout << twice(21); }\n"
    res = Solution.from_code(code, ".cpp").run("", 5.0)
    assert res.verdict == Verdict.OK and res.stdout == "42"


def test_c_gnu_extension_builds_with_fallback_standard():
    code = "#include <stdio.h>\nint main(void) { int x = 7; typeof(x) y = x * 6;\n"
    code += '  printf("%d", y); return 0; }\n'
    res = Solution.from_code(code, ".c").run("", 5.0)
    assert res.verdict == Verdict.OK and res.stdout == "42"


def test_compile_error_is_remembered(tmp_path, monkeypatch):
    import hacker.runner as runner

    monkeypatch.setattr(runner, "CACHE_DIR", tmp_path)
    code = "int main( { return 0; }\n"
    first = Solution.from_code(code, ".cpp")
    assert first.run("", 1.0).verdict == Verdict.CE
    assert len(list((tmp_path / "bin").glob("*.ce"))) == 2  # default and fallback standard
    calls = []
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: calls.append(a))
    second = Solution.from_code(code, ".cpp")  # a new object, as for every pair and peer
    assert second.run("", 1.0).verdict == Verdict.CE and second.compile_error
    assert calls == []  # no compiler run: the error came from the cache


def test_borderline_tl_is_not_claimed_with_a_margin():
    # Finishes in ~1.25 s with TL 1 s: a TL on a loaded laptop, a pass on a faster judge
    # (1554_B/wrong_4 and 1560_F1/wrong_5 were such "TL hacks"). The grader keeps × 1.
    ref = py("print(5)\n", "ref.py")
    slow = py("import time\ntime.sleep(1.25)\nprint(5)\n", "slow.py")
    agent = judge("1\n", ref, slow, ACCEPT, time_limit=1.0, confirm_all=True, tl_margin=1.5)
    assert not agent.is_counter_test and agent.reason.startswith("TL not robust")
    grader = judge("1\n", ref, slow, ACCEPT, time_limit=1.0)
    assert grader.is_counter_test and grader.reason == "TL"


def test_borderline_tl_with_a_wrong_answer_is_a_wa():
    ref = py("print(5)\n", "ref.py")
    slow_wrong = py("import time\ntime.sleep(1.25)\nprint(6)\n", "slow_wrong.py")
    res = judge("1\n", ref, slow_wrong, ACCEPT, time_limit=1.0, confirm_all=True, tl_margin=1.5)
    assert res.is_counter_test and res.reason == "WA"


def test_real_tl_survives_the_margin():
    ref = py("print(5)\n", "ref.py")
    hang = py("while True:\n    pass\n", "hang.py")
    res = judge("1\n", ref, hang, ACCEPT, time_limit=0.5, confirm_all=True, tl_margin=1.5)
    assert res.is_counter_test and res.reason == "TL"


def test_cpp_fallback_adds_common_includes(tmp_path, monkeypatch):
    from hacker import runner

    src = tmp_path / "a.cpp"
    src.write_text("int main(){int32_t x=INT_MAX;memset(&x,0,4);}\n", encoding="utf-8")
    seen = []

    def fake_compile(self, flags, libs=()):
        seen.append(list(flags))
        return len(seen) > 1

    monkeypatch.setattr(runner.Solution, "_compile", fake_compile)
    assert runner.Solution(src).build()
    assert "-include" not in seen[0]
    n = len(runner.CXX_FALLBACK_INCLUDES) + 1
    assert seen[1][-n - 2 : -2] == [runner.CXX_FALLBACK_STD, *runner.CXX_FALLBACK_INCLUDES]
    assert seen[1][-2] == "-include" and seen[1][-1].endswith("hacker_gnu_compat.h")


def test_python_solutions_read_numbers_longer_than_4300_digits(tmp_path):
    from hacker.runner import Solution

    # 27.11, wrong_9-3: Python 3.11+ raised ValueError locally, the judge has no such limit
    sol = Solution.from_code("print(len(str(int(input()))))\n", ".py", name="big.py")
    res = sol.run("7" * 5000 + "\n", 10.0)
    assert res.ok and res.stdout.strip() == "5000"


def test_speed_changing_python_variables_do_not_reach_solutions():
    """28.11: PYTHONUNBUFFERED=1 for a live log made the reference of task 9 6x slower."""
    import os
    import subprocess
    import sys

    code = "import hacker.runner as r; print(sorted(k for k in r._SPEED_VARS if k in r.CHILD_ENV))"
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONDEVMODE": "1"}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert out.stdout.strip() == "[]", out.stderr


def test_narrowing_in_braces_compiles_as_on_the_judge(tmp_path):
    """28.11, wrong_10-1: clang rejects long double → long long in {...}, GCC only warns."""
    from hacker.runner import Solution

    src = tmp_path / "w.cpp"
    src.write_text(
        "#include <iostream>\nstruct P { long long x, y; };\n"
        "P f(long double a) { return {a / 2, a / 3}; }\n"
        "int main() { long double a; std::cin >> a; P p = f(a); std::cout << p.x + p.y; }\n",
        encoding="utf-8",
    )
    sol = Solution(src)
    assert sol.build(), sol.compile_error
    assert sol.run("6\n", 5).stdout.strip() == "5"


def test_gnu_bit_width_compiles_as_on_the_judge(tmp_path):
    """29.11, finals wrong_5-5: libstdc++'s __bit_width, missing in libc++."""
    from hacker.runner import Solution

    src = tmp_path / "b.cpp"
    src.write_text(
        "#include <bits/stdc++.h>\nusing namespace std;\n"
        "int main() { long long n; cin >> n; cout << __bit_width((unsigned long long)n); }\n",
        encoding="utf-8",
    )
    sol = Solution(src)
    assert sol.build(), sol.compile_error
    assert sol.run("5\n", 5).stdout.strip() == "3"
