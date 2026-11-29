"""End-to-end pipeline on the example task with a scripted LLM (no network)."""

import json
import math
from pathlib import Path

from hacker.agent import Agent
from hacker.analysis import parse_samples
from hacker.evaluate import evaluate
from hacker.features import detect
from hacker.llm import FakeLLM
from hacker.task import Task

EXAMPLE = Path(__file__).parent.parent / "tasks" / "example"

SPEC = json.dumps(
    {
        "input_format": "one line: a b",
        "constraints": ["-10^18 <= a, b <= 10^18"],
        "multitest": False,
        "answer_unique": True,
        "float_output": False,
    }
)
VALIDATOR = """```python
import sys
t = sys.stdin.read().split()
if len(t) != 2:
    sys.exit(1)
try:
    a, b = map(int, t)
except ValueError:
    sys.exit(1)
if not all(-10**18 <= x <= 10**18 for x in (a, b)):
    print("out of range", file=sys.stderr)
    sys.exit(1)
```"""
BRUTE = "```python\na, b = map(int, input().split())\nprint(a + b)\n```"
GEN = """```python
import random, sys
random.seed(int(sys.argv[1]))
p = sys.argv[2]
if p == "tiny":
    print(random.randint(0, 3), random.randint(0, 3))
elif p == "small":
    print(random.randint(-10, 10), random.randint(-10, 10))
else:
    M = 10**18
    print(random.choice([M, -M, M - 1]), random.choice([M, -M, 1]))
```"""
DIRECT = "Overflow of int.\n```python\nprint(2147483647, 1)\n```"


def fake(messages):
    text = messages[-1]["content"]
    if "describe its INPUT" in text:
        return SPEC
    if "input validator" in text:
        return VALIDATOR
    if "random test generator" in text:
        return GEN
    if "solution for this problem" in text:
        return BRUTE
    return DIRECT


def test_parse_samples_russian_and_english():
    task = Task.load(EXAMPLE)
    assert parse_samples(task.statement) == [("2 3\n", "5\n")]
    en = (
        "Legend.\n\nInput\n\nThe first line...\n\nOutput\n\nPrint...\n\n"
        "Examples\n\nInput\n\n3\n1 2 3\n\n\nOutput\n\n6\n\nNote\n\nok"
    )
    assert parse_samples(en) == [("3\n1 2 3\n", "6\n")]


def test_features_detect_overflow():
    task = Task.load(EXAMPLE)
    names = {
        a.name for a in detect(task.wrongs[0].read_text(encoding="utf-8"), "cpp", task.statement)
    }
    assert "overflow" in names


def _agent(tmp_path, strategies):
    return Agent(FakeLLM(fake), strategies=strategies, workdir=tmp_path / "work", parallel=1)


def test_stress_finds_overflow_without_reference(tmp_path):
    agent = _agent(tmp_path, ["samples", "stress"])
    [res] = agent.solve(Task.load(EXAMPLE))
    assert res.found and res.strategy.startswith("stress") and res.verdict == "WA"
    assert agent.llm.stats.calls == 4  # spec, 2 brutes, generator (validator is human-written)


def test_direct_strategy(tmp_path):
    agent = _agent(tmp_path, ["direct"])
    [res] = agent.solve(Task.load(EXAMPLE))
    assert res.found and res.strategy == "direct" and res.test == "2147483647 1\n"


def test_evaluate_grades_with_reference(tmp_path):
    agent = _agent(tmp_path, ["direct"])
    summary = evaluate(agent, [Task.load(EXAMPLE)], "t", tmp_path / "runs")
    assert summary["hacked"] == 1 and summary["false_claims"] == 0
    assert (tmp_path / "runs" / "t" / "answers" / "example" / "wrong_overflow.txt").exists()


def test_allows_any_answer():
    from hacker.task import allows_any_answer

    assert allows_any_answer("If there are multiple optimal solutions, print any one.")
    assert allows_any_answer("Если ответов несколько, выведите любой.")
    assert not allows_any_answer("Print the minimum number of moves.")


def test_slow_brute_is_not_rejected_on_big_sample(tmp_path):
    from hacker.analysis import Analyzer, TaskContext

    slow = "```python\nn = int(input())\ns = 0\nfor i in range(n):\n    s += 1\nprint(s)\n```"
    wrong = "```python\nprint(int(input()) + 1)\n```"
    task = Task.load(EXAMPLE)
    for brute, expect in ((slow, True), (wrong, False)):
        ctx = TaskContext(task=task, workdir=tmp_path, samples=[("1000000000\n", "1000000000\n")])
        an = Analyzer(
            FakeLLM(lambda m, b=brute: b), sample_tl=3.0
        )  # Windows CI starts Python slowly
        assert (an._brute(ctx, 0, "brute-force", "x") is not None) == expect


def test_peer_oracle_unanimity():
    from hacker.judge import PeerOracle
    from hacker.runner import Solution

    def py(code, name):
        return Solution.from_code(code, ".py", name=name)

    good = [py(f"x = int(input())\nprint(x * 2)  # {i}\n", f"p{i}.py") for i in range(3)]
    crash = py("raise SystemExit(1)\n", "crash.py")
    odd = py("x = int(input())\nprint(x * 2 + (x == 5))\n", "odd.py")
    assert PeerOracle([*good, crash]).run("4\n", 2.0).stdout.strip() == "8"
    assert not PeerOracle([*good, odd]).run("5\n", 2.0).ok  # split → refuse
    assert not PeerOracle([good[0], crash, crash]).run("4\n", 2.0).ok  # too few finished


def test_peers_hack_without_brute_or_generator(tmp_path):
    """Weak-model scenario: no brute, no generator — mutate + peers still find the bug."""
    import shutil

    from hacker.strategies.basic import boundary_values

    task_dir = tmp_path / "task"
    shutil.copytree(EXAMPLE, task_dir)
    for i in range(3):
        (task_dir / f"wrong_peer{i}.py").write_text(
            f"a, b = map(int, input().split())\nprint(a + b)  # peer {i}\n", encoding="utf-8"
        )

    def weak(messages):
        text = messages[-1]["content"]
        if "describe its INPUT" in text:
            return SPEC
        return "I cannot do this."  # no code: no brute, no generator, no test programs

    agent = Agent(FakeLLM(weak), strategies=["mutate"], workdir=tmp_path / "w", parallel=1)
    task = Task.load(task_dir)
    ctx = agent.prepare(task)
    assert ctx.oracle is None and ctx.generator is None
    res = agent.hack(ctx, task_dir / "wrong_overflow.cpp")
    assert res.found and res.strategy == "mutate"
    assert all(a.oracle.startswith("peers") for a in res.attempts if a.counter)
    assert 10**18 in boundary_values(Task.load(task_dir).statement)


def test_naive_baseline_submits_without_checks(tmp_path):
    llm = FakeLLM(["```\n2147483647 1\n```"])
    agent = Agent(llm, strategies=["naive"], workdir=tmp_path / "w", parallel=1)
    summary = evaluate(agent, [Task.load(EXAMPLE)], "naive", tmp_path / "runs")
    assert llm.stats.calls == 1  # no analysis for the baseline
    assert summary["claimed"] == 1 and summary["hacked"] == 1


ANY_STATEMENT = """Given n (1 <= n <= 100), print any two integers a, b
with 0 <= a <= b and a + b = n. If there are several answers, print any.

Examples

Input

5

Output

2 3
"""
ANY_CHECKER = """```python
import sys
n = int(open(sys.argv[1], encoding="utf-8").read())
try:
    a, b = map(int, open(sys.argv[2], encoding="utf-8").read().split())
except Exception:
    sys.exit(1)
sys.exit(0 if 0 <= a <= b and a + b == n else 1)
```"""


def _any_task(tmp_path):
    d = tmp_path / "any"
    d.mkdir()
    (d / "statement.md").write_text(ANY_STATEMENT, encoding="utf-8")
    (d / "wrong_1.py").write_text(
        "n = int(input())\nprint(n // 2, n - n // 2 if n != 7 else 0)\n", encoding="utf-8"
    )
    for i in range(3):  # correct but different answers: peers
        a = f"({i} if n >= {2 * i} else 0)"
        (d / f"wrong_p{i}.py").write_text(
            f"n = int(input())\nprint({a}, n - {a})\n", encoding="utf-8"
        )
    return Task.load(d)


def test_llm_checker_makes_wa_provable_for_print_any(tmp_path):
    spec = json.dumps(
        {
            "input_format": "n",
            "constraints": ["1 <= n <= 100"],
            "multitest": False,
            "answer_unique": False,
            "float_output": False,
        }
    )

    def llm(messages):
        text = messages[-1]["content"]
        if "describe its INPUT" in text:
            return spec
        if "SEVERAL correct outputs" in text:
            return ANY_CHECKER
        if "input validator" in text:
            return (
                "```python\nimport sys\nn = int(sys.stdin.read())\n"
                "sys.exit(0 if 1 <= n <= 100 else 1)\n```"
            )
        return "no"

    agent = Agent(FakeLLM(llm), strategies=["mutate"], workdir=tmp_path / "w", parallel=1)
    task = _any_task(tmp_path)
    ctx = agent.prepare(task)
    assert ctx.answer_unique and type(ctx.checker).__name__ == "SafeChecker"
    res = agent.hack(ctx, task.root / "wrong_1.py")
    assert res.found and res.test == "7\n"
    peer = agent.hack(ctx, task.root / "wrong_p1.py")
    assert not peer.found  # a different but valid answer is not a hack


def test_safe_checker_ignores_broken_checker():
    from hacker.judge import SafeChecker

    broken = SafeChecker(lambda _i, _e, _a: False)  # rejects everything
    assert broken("1\n", "1\n", "2\n")  # cannot claim WA with a broken checker


def test_parse_samples_with_word_data():
    st = "Legend.\n\nExample\n\nInput\n\n2\nkzaaa\ncodeforces\n\nOutput\n\n2\n5\n\nNote\n\nText."
    assert parse_samples(st) == [("2\nkzaaa\ncodeforces\n", "2\n5\n")]


def test_report_table(tmp_path):
    from hacker.evaluate import report

    agent = _agent(tmp_path, ["direct"])
    evaluate(agent, [Task.load(EXAMPLE)], "e1", tmp_path / "runs")
    naive = Agent(FakeLLM(["```\n1 2\n```"]), strategies=["naive"], workdir=tmp_path / "w2")
    evaluate(naive, [Task.load(EXAMPLE)], "e0", tmp_path / "runs")
    table = report([tmp_path / "runs" / "e0", tmp_path / "runs" / "e1"])
    assert "| e1 | direct | да | 1 / 1 (100%) | +1 |" in table
    assert "Пропущено" not in table


def test_refine_alternates_fix_and_fresh_resample(tmp_path):
    from hacker.analysis import Analyzer

    bad, good = "```python\nprint('bad')\n```", "```python\nprint('good')\n```"
    llm = FakeLLM([bad, bad, good])
    an = Analyzer(llm)
    code, status = an.refine(
        "write it",
        "t",
        lambda c: ("ok", None) if "good" in c else ("fail", "prints bad"),
        attempts=4,
        fix=lambda problem, c: f"fix: {problem}",
    )
    assert status == "ok" and "good" in code
    second, third = llm.prompts[1], llm.prompts[2]
    assert second[-1]["content"] == "fix: prints bad" and len(second) > 2  # in conversation
    assert "IMPORTANT" in third[-1]["content"] and len(third) == 2  # system + fresh prompt


def test_crash_without_validator_is_not_trusted(tmp_path):
    from hacker.analysis import TaskContext
    from hacker.runner import Solution
    from hacker.strategies.base import Session

    task = Task.load(EXAMPLE)
    crash = Solution.from_code("raise SystemExit(1)\n", ".py", name="crash.py")
    ctx = TaskContext(task=task, workdir=tmp_path)  # no validator, no oracle
    s = Session(ctx=ctx, wrong=crash, llm=FakeLLM([]))
    res = s.check("1 2\n", "t")
    assert not res.is_counter_test and "not trusted" in res.reason


def test_crash_when_all_peers_crash_is_rejected(tmp_path):
    from hacker.analysis import TaskContext
    from hacker.runner import Solution
    from hacker.strategies.base import Session

    task = Task.load(EXAMPLE)
    crash = [Solution.from_code(f"raise SystemExit({i})\n", ".py") for i in range(1, 5)]
    ok = Solution.from_code("print(1)\n", ".py")
    ctx = TaskContext(task=task, workdir=tmp_path, validator_trusted=True)
    big = "1 " * 15000 + "\n"  # big test: crash is judged without an oracle
    s = Session(ctx=ctx, wrong=crash[0], llm=FakeLLM([]), peers=crash[1:])
    res = s.check(big, "t")
    assert not res.is_counter_test and "peers fail too" in res.reason
    # One survivor out of three is not enough any more (LOG №8): the majority must live.
    s2 = Session(ctx=ctx, wrong=crash[0], llm=FakeLLM([]), peers=[*crash[1:3], ok])
    assert not s2.check(big, "t").is_counter_test
    ok2 = Solution.from_code("print(2)\n", ".py")
    s3 = Session(ctx=ctx, wrong=crash[0], llm=FakeLLM([]), peers=[crash[1], ok, ok2])
    assert s3.check(big, "t").is_counter_test


def test_peer_veto_against_wrong_brute_consensus(tmp_path):
    from hacker.analysis import TaskContext
    from hacker.judge import ConsensusOracle
    from hacker.runner import Solution
    from hacker.strategies.base import Session

    def py(code):
        return Solution.from_code(code, ".py")

    task = Task.load(EXAMPLE)
    bad_brutes = [py(f"a, b = map(int, input().split())\nprint(a * b)  # {i}\n") for i in range(2)]
    right = [py(f"a, b = map(int, input().split())\nprint(a + b)  # {i}\n") for i in range(4)]
    ctx = TaskContext(
        task=task, workdir=tmp_path, validator_trusted=True, oracle=ConsensusOracle(bad_brutes)
    )
    s = Session(ctx=ctx, wrong=right[0], llm=FakeLLM([]), peers=right[1:])
    res = s.check("2 3\n", "t")
    assert not res.is_counter_test and "vetoed" in res.reason
    # A genuinely wrong solution still differs from the peers: no veto.
    s2 = Session(ctx=ctx, wrong=py("print(6)\n"), llm=FakeLLM([]), peers=right[1:])
    ctx.oracle = ConsensusOracle(right[:2])
    assert s2.check("2 3\n", "t").is_counter_test


def test_progress_lists_runs(tmp_path):
    from hacker.evaluate import progress

    agent = _agent(tmp_path, ["direct"])
    evaluate(agent, [Task.load(EXAMPLE)], "e1", tmp_path / "runs")
    log = "[example] wrong_overflow.cpp: HACKED by direct (WA)\n"
    (tmp_path / "runs" / "e1.log").write_text(log, encoding="utf-8")
    (tmp_path / "runs" / "e2.log").write_text("[example] samples: 1\n", encoding="utf-8")
    out = progress(tmp_path / "runs")
    assert "e1" in out and "1/1" in out and "ГОТОВО" in out
    assert "e2" in out and "идёт" in out


def test_peers_take_over_when_brute_times_out(tmp_path):
    from hacker.analysis import TaskContext
    from hacker.judge import ConsensusOracle
    from hacker.runner import Solution
    from hacker.strategies.base import Session

    def py(code):
        return Solution.from_code(code, ".py")

    task = Task.load(EXAMPLE)  # time_limit 1.0 → brute gets 3 s
    slow = [py(f"import time\ntime.sleep(5)  # {i}\n") for i in range(2)]
    peers = [py(f"a, b = map(int, input().split())\nprint(a + b)  # {i}\n") for i in range(3)]
    ctx = TaskContext(
        task=task, workdir=tmp_path, validator_trusted=True, oracle=ConsensusOracle(slow)
    )
    off = Session(ctx=ctx, wrong=py("print(0)\n"), llm=FakeLLM([]), peers=peers)
    assert not off.check("2 3\n", "t").is_counter_test  # off by default
    s = Session(ctx=ctx, wrong=py("print(0)\n"), llm=FakeLLM([]), peers=peers, peer_fallback=True)
    res = s.check("2 3\n", "t")
    assert res.is_counter_test and res.reason == "WA"
    assert s.attempts[-1].oracle.startswith("peers")


def test_evaluate_checkpoints_and_deadline(tmp_path):
    import shutil

    for i in range(2):
        shutil.copytree(EXAMPLE, tmp_path / "tasks" / f"t{i}")
    from hacker.task import load_tasks

    tasks = load_tasks(tmp_path / "tasks")
    agent = _agent(tmp_path, ["direct"])
    summary = evaluate(agent, tasks, "dl", tmp_path / "runs", deadline=0)
    assert summary["pairs"] == 0 and summary["skipped_tasks"] == ["t0", "t1"]
    summary = evaluate(agent, tasks, "full", tmp_path / "runs")
    data = json.loads((tmp_path / "runs" / "full" / "results.json").read_text(encoding="utf-8"))
    assert summary["hacked"] == 2 and not data["summary"].get("partial")


def test_strategy_presets():
    from hacker.strategies import resolve_strategies

    assert resolve_strategies("free") == [
        "samples",
        "max",
        "stress",
        "slow-probe",
        "mutate",
        "ref-values",
        "stress-more",
    ]
    assert resolve_strategies("a, b") == ["a", "b"]
    assert resolve_strategies("") is None


def test_wa_not_blocked_by_peers_that_disagree_with_everyone(tmp_path):
    from hacker.analysis import TaskContext
    from hacker.judge import ConsensusOracle
    from hacker.runner import Solution
    from hacker.strategies.base import Session

    def py(code):
        return Solution.from_code(code, ".py")

    task = Task.load(EXAMPLE)
    brutes = [py(f"a, b = map(int, input().split())\nprint(a + b)  # {i}\n") for i in range(2)]
    ctx = TaskContext(
        task=task, workdir=tmp_path, validator_trusted=True, oracle=ConsensusOracle(brutes)
    )
    target = py("a, b = map(int, input().split())\nprint(a * b)\n")
    # Peers are wrong in their own ways (as wrong solutions are): they confirm neither the
    # oracle nor the target. That is no reason to drop the WA (LOG №19–20).
    peers = [py("print(-1)\n"), py("print(0)\n"), py("raise SystemExit(1)\n")]
    res = Session(ctx=ctx, wrong=target, llm=FakeLLM([]), peers=peers).check("2 3\n", "t")
    assert res.is_counter_test and res.reason == "WA"


def test_peer_oracle_needs_every_peer(tmp_path):
    from hacker.analysis import TaskContext
    from hacker.runner import Solution
    from hacker.strategies.base import Session

    def py(code):
        return Solution.from_code(code, ".py")

    task = Task.load(EXAMPLE)
    ctx = TaskContext(task=task, workdir=tmp_path, validator_trusted=True)  # no brute oracle
    target = py("a, b = map(int, input().split())\nprint(a * b)\n")
    good = [py(f"a, b = map(int, input().split())\nprint(a + b)  # {i}\n") for i in range(3)]
    crash = py("raise SystemExit(1)\n")
    # 3 of 4 peers agree, one crashed: not enough any more.
    res = Session(ctx=ctx, wrong=target, llm=FakeLLM([]), peers=[*good, crash]).check("2 3\n", "t")
    assert not res.is_counter_test
    res = Session(ctx=ctx, wrong=target, llm=FakeLLM([]), peers=good).check("2 3\n", "t")
    assert res.is_counter_test and res.reason == "WA"


def test_agent_needs_every_run_to_fail_grader_majority(tmp_path):
    from hacker.judge import judge
    from hacker.runner import Solution

    # Fails on the 1st and 3rd run only (a counter file in a fixed place emulates flakiness).
    state = tmp_path / "n"
    flaky = Solution.from_code(
        f"import pathlib\np = pathlib.Path({str(state)!r})\n"
        "n = int(p.read_text()) if p.exists() else 0\np.write_text(str(n + 1))\n"
        "if n % 2 == 0:\n    raise SystemExit(1)\nprint(5)\n",
        ".py",
    )
    ok = Solution.from_code("print(5)\n", ".py")
    accept = lambda _: True  # noqa: E731
    assert judge("2 3\n", ok, flaky, accept).is_counter_test  # majority 2/3
    state.unlink()
    res = judge("2 3\n", ok, flaky, accept, confirm_all=True)
    assert not res.is_counter_test and "not reproducible" in res.reason


def test_second_opinion_fixes_overstrict_validator(tmp_path):
    from hacker.analysis import Analyzer

    strict = (
        "```python\nimport sys\na, b = map(int, sys.stdin.read().split())\n"
        "sys.exit(0 if a < 10 and b < 10 else 1)\n```"
    )
    fixed = (
        "```python\nimport sys\nt = sys.stdin.read().split()\n"
        "ok = len(t) == 2 and all(abs(int(x)) <= 10**18 for x in t)\nsys.exit(0 if ok else 1)\n```"
    )
    gen = "```python\nimport sys\nprint(10**17, 5)\n```"
    state = {"validators": 0}

    def llm(messages):
        text = messages[-1]["content"]
        if "describe its INPUT" in text:
            return SPEC
        if "input validator" in text or "validator is wrong" in text:
            state["validators"] += 1
            return strict if state["validators"] == 1 else fixed
        if "random test generator" in text or "generator is wrong" in text:
            return gen
        if "Decide who is right" in text:
            return '```json\n{"valid": true, "why": "10^17 is within 10^18"}\n```'
        return BRUTE

    task_dir = tmp_path / "task"
    import shutil

    shutil.copytree(EXAMPLE, task_dir)
    (task_dir / "validator.py").unlink()  # let the model write it
    ctx = Analyzer(FakeLLM(llm)).analyze(
        Task.load(task_dir), tmp_path / "w", progress=lambda _m: None
    )
    assert ctx.must_accept and ctx.generator is not None and ctx.validator_trusted
    assert any("second opinion" in n for n in ctx.notes)


def test_fallback_prefers_suspect_then_naive(tmp_path):
    from hacker.judge import JudgeResult
    from hacker.runner import Solution
    from hacker.strategies.base import Session

    task = Task.load(EXAMPLE)
    # Suspect: a TL that did not reproduce is remembered and submitted as the fallback.
    agent = Agent(FakeLLM(fake), strategies=["samples"], workdir=tmp_path / "w", parallel=1)
    ctx = agent.prepare(task)
    sess = Session(ctx=ctx, wrong=Solution(task.wrongs[0]), llm=agent.llm)
    sess._remember_suspect("7 8\n", JudgeResult(False, "WA vetoed: all 4 peers", valid=True))
    sess._remember_suspect("1 2\n", JudgeResult(False, "TL not reproducible", valid=True))
    assert sess.best_suspect()[0] == "1 2\n"  # stronger suspicion wins

    # Naive fallback: no strategy finds anything → one plain request, validated.
    def llm(messages):
        text = messages[-1]["content"]
        if "Find a test on which this solution is wrong" in text:
            return "```\n2147483647 1\n```"
        return fake(messages)

    agent = Agent(FakeLLM(llm), strategies=["samples"], workdir=tmp_path / "w2", parallel=1)
    [res] = agent.solve(task)
    assert res.found and not res.verified and res.strategy == "fallback:naive"
    summary = evaluate(agent, [task], "fb", tmp_path / "runs")
    assert summary["fallback_submitted"] == 1 and summary["fallback_hacked"] == 1

    off = Agent(FakeLLM(llm), strategies=["samples"], workdir=tmp_path / "w3", fallback=False)
    [res] = off.solve(task)
    assert not res.found


def test_fallback_skips_invalid_guess(tmp_path):
    def llm(messages):
        if "Find a test on which this solution is wrong" in messages[-1]["content"]:
            return "```\n1 2 3\n```"  # three numbers: the human validator rejects it
        return fake(messages)

    agent = Agent(FakeLLM(llm), strategies=["samples"], workdir=tmp_path / "w", parallel=1)
    [res] = agent.solve(Task.load(EXAMPLE))
    assert not res.found


def test_slow_probe_flags_slow_solution_and_moves_tl_forward(tmp_path):
    from hacker.analysis import TaskContext
    from hacker.runner import Solution
    from hacker.strategies.base import Session
    from hacker.strategies.basic import SlowProbe

    def py(code):
        return Solution.from_code(code, ".py")

    task = Task.load(EXAMPLE)  # time limit 1 s
    gen = py("import sys\nprint(5, 7)\n")
    slow = py("import time\ntime.sleep(0.6)\na, b = map(int, input().split())\nprint(a + b)\n")
    peers = [py(f"a, b = map(int, input().split())\nprint(a + b)  # {i}\n") for i in range(3)]
    ctx = TaskContext(
        task=task,
        workdir=tmp_path,
        validator_trusted=True,
        generator=gen,
        gen_profiles=["tiny", "max"],
    )
    s = Session(ctx=ctx, wrong=slow, llm=FakeLLM([]), peers=peers)
    SlowProbe(seeds=1, extra=0).run(s)
    assert s.slow_hint is not None and s.slow_hint[0] >= 0.5 > s.slow_hint[1]
    fast = Session(ctx=ctx, wrong=peers[0], llm=FakeLLM([]), peers=peers[1:])
    SlowProbe(seeds=1, extra=0).run(fast)
    assert fast.slow_hint is None

    # With a slow hint the TL attack prompt carries the measured times.
    calls = []

    def llm(messages):
        calls.append(messages[-1]["content"])
        return "no program"

    s2 = Session(ctx=ctx, wrong=slow, llm=FakeLLM(llm), peers=peers)
    from hacker.strategies.llm import TimeLimit

    s2.slow_hint = (0.6, 0.02, 4)
    TimeLimit().run(s2)
    assert "MEASURED" in calls[0] and "0.60 s" in calls[0]  # the first prompt; retries follow


def test_tl_moves_forward_after_slow_probe(tmp_path, monkeypatch):
    import hacker.agent as agent_mod

    ran = []

    def strategy(name, hint=False):
        class S:
            def run(self, s):
                ran.append(name)
                if hint:
                    s.slow_hint = (0.9, 0.05, 10)

        return S

    fake_all = {
        "slow-probe": strategy("slow-probe", hint=True),
        "targeted": strategy("targeted"),
        "direct": strategy("direct"),
        "tl": strategy("tl"),
    }
    monkeypatch.setattr(agent_mod, "ALL", fake_all)
    agent = Agent(FakeLLM(fake), strategies=["slow-probe"], workdir=tmp_path, fallback=False)
    agent.order = ["slow-probe", "targeted", "direct", "tl"]
    from hacker.analysis import TaskContext

    task = Task.load(EXAMPLE)
    agent.hack(TaskContext(task=task, workdir=tmp_path), task.wrongs[0])
    assert ran == ["slow-probe", "tl", "targeted", "direct"]


def test_mutate_line_keeps_length_and_values():
    import random

    from hacker.strategies.basic import mutate, mutate_line

    rng = random.Random(1)
    base = ["5", "1", "4", "2", "3"]
    seen = set()
    for _ in range(50):
        out = mutate_line(base, rng)
        assert len(out) == 5 and set(out) <= set(base)
        seen.add(tuple(out))
    assert ("1", "2", "3", "4", "5") in seen and ("5", "4", "3", "2", "1") in seen
    assert any(len(set(o)) == 1 for o in seen)  # all equal
    # The first line ("5") is a count and is never reordered; structure is preserved.
    for _ in range(30):
        m = mutate("5\n5 1 4 2 3\n", rng, [0, 1])
        assert len(m.split("\n")[1].split()) == 5


def test_run_cache_dedupes_concurrent_runs(tmp_path):
    import threading

    from hacker.runner import CachedSolution, RunCache, Solution

    counter = tmp_path / "count"
    sol = Solution.from_code(
        f"import pathlib, time\np = pathlib.Path({str(counter)!r})\n"
        "p.write_text(str(int(p.read_text()) + 1 if p.exists() else 1))\n"
        "time.sleep(0.3)\nprint(1)\n",
        ".py",
    )
    cache = RunCache()
    cached = CachedSolution(sol, cache)
    out = []
    threads = [
        threading.Thread(target=lambda: out.append(cached.run("x\n", 5.0))) for _ in range(5)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(out) == 5 and all(r.ok for r in out)
    assert counter.read_text() == "1" and cache.hits == 4  # ran once, four waited


def test_crash_first_catches_crash_when_brute_is_too_slow(tmp_path):
    from hacker.analysis import TaskContext
    from hacker.judge import ConsensusOracle
    from hacker.runner import Solution
    from hacker.strategies.base import Session

    def py(code):
        return Solution.from_code(code, ".py")

    task = Task.load(EXAMPLE)  # TL 1 s, brute gets 3 s
    slow_brute = [py(f"import time\ntime.sleep(5)  # {i}\n") for i in range(2)]
    ctx = TaskContext(
        task=task,
        workdir=tmp_path,
        validator_trusted=True,
        validator_strict=True,
        oracle=ConsensusOracle(slow_brute),
    )
    crash = py("raise SystemExit(3)\n")
    peers = [py(f"a, b = map(int, input().split())\nprint(a + b)  # {i}\n") for i in range(3)]
    res = Session(ctx=ctx, wrong=crash, llm=FakeLLM([]), peers=peers).check("2 3\n", "t")
    assert res.is_counter_test and res.reason == "RE"


def test_sibling_hack_is_tried_first(tmp_path):
    from hacker.analysis import TaskContext
    from hacker.judge import ConsensusOracle
    from hacker.runner import Solution
    from hacker.strategies.base import Session

    def py(code):
        return Solution.from_code(code, ".py")

    task = Task.load(EXAMPLE)
    brutes = [py(f"a, b = map(int, input().split())\nprint(a + b)  # {i}\n") for i in range(2)]
    ctx = TaskContext(
        task=task, workdir=tmp_path, validator_trusted=True, oracle=ConsensusOracle(brutes)
    )
    ctx.shared_hacks.append("7 7\n")  # a sibling's winning test
    wrong = py("a, b = map(int, input().split())\nprint(a + b + (a == 7))\n")
    s = Session(ctx=ctx, wrong=wrong, llm=FakeLLM([]))
    s.check("1 1\n", "stress")
    assert s.found is not None and s.found_by == "sibling" and s.found_test == "7 7\n"


def test_tl_rejected_when_peers_are_slow_too(tmp_path):
    from hacker.analysis import TaskContext
    from hacker.runner import Solution
    from hacker.strategies.base import Session

    def py(code):
        return Solution.from_code(code, ".py")

    task = Task.load(EXAMPLE)  # TL 1 s
    ctx = TaskContext(task=task, workdir=tmp_path, validator_trusted=True, validator_strict=True)
    slow = py("import time\ntime.sleep(3)\n")
    peers_slow = [py(f"import time\ntime.sleep(0.7)\nprint(5)  # {i}\n") for i in range(3)]
    big = "1 " * 15000 + "\n"
    res = Session(ctx=ctx, wrong=slow, llm=FakeLLM([]), peers=peers_slow).check(big, "t")
    assert not res.is_counter_test and "loaded machine" in res.reason


def test_evaluate_resume_skips_finished_tasks(tmp_path):
    import shutil

    for i in range(2):
        shutil.copytree(EXAMPLE, tmp_path / "tasks" / f"t{i}")
    from hacker.task import load_tasks

    tasks = load_tasks(tmp_path / "tasks")
    llm = FakeLLM(fake)
    agent = Agent(llm, strategies=["direct"], workdir=tmp_path / "w", parallel=1)
    evaluate(agent, tasks[:1], "r", tmp_path / "runs")  # "interrupted" after t0
    calls_before = llm.stats.calls
    summary = evaluate(agent, tasks, "r", tmp_path / "runs", resume=True)
    assert summary["pairs"] == 2 and summary["hacked"] == 2 and summary["tasks"] == 2
    data = json.loads((tmp_path / "runs" / "r" / "results.json").read_text(encoding="utf-8"))
    assert [r["task"] for r in data["rows"]] == ["t0", "t1"]
    assert llm.stats.calls - calls_before <= 5  # t0 was not redone


def test_keep_awake_can_be_disabled(monkeypatch):
    from hacker.awake import keep_awake

    monkeypatch.setenv("HACKER_NO_KEEP_AWAKE", "1")
    assert keep_awake() == "disabled"


def test_diff_gen_stresses_generator_against_brute(tmp_path):
    from hacker.analysis import TaskContext
    from hacker.judge import ConsensusOracle
    from hacker.runner import Solution
    from hacker.strategies.base import Session
    from hacker.strategies.llm import DiffGen

    def py(code):
        return Solution.from_code(code, ".py")

    task = Task.load(EXAMPLE)
    brutes = [py(f"a, b = map(int, input().split())\nprint(a + b)  # {i}\n") for i in range(2)]
    ctx = TaskContext(
        task=task,
        workdir=tmp_path,
        validator_trusted=True,
        brutes=brutes,
        oracle=ConsensusOracle(brutes),
    )
    wrong = py("a, b = map(int, input().split())\nprint(a + b + (a == b == 3))\n")
    prompts_seen = []

    def llm(messages):
        prompts_seen.append(messages[-1]["content"])
        # A family around the suspicion "equal small values": only some seeds hit a == b == 3.
        return (
            "B adds 1 when a == b.\n```python\nimport random, sys\n"
            "random.seed(int(sys.argv[1]))\nx = random.randint(0, 4)\nprint(x, x)\n```"
        )

    s = Session(ctx=ctx, wrong=wrong, llm=FakeLLM(llm))
    DiffGen(rounds=1, seeds=40).run(s)
    assert s.found is not None and s.found_test == "3 3\n" and s.found_by == "diff-gen"
    assert "PROGRAM A (correct, slow" in prompts_seen[0] and "print(a + b)" in prompts_seen[0]


class _Busy:
    """A free strategy that would use the whole budget (like mutate on 1561_D1)."""

    name = "busy"

    def run(self, s):
        import time

        while not s.out_of_budget():
            time.sleep(0.02)


class _Probe:
    """An LLM strategy that only records when it got its turn."""

    name = "probe"
    uses_llm = True
    started: list[float] = []

    def run(self, s):
        _Probe.started.append(s.elapsed())


def test_llm_reserve_keeps_time_for_llm_strategies(tmp_path, monkeypatch):
    from hacker.analysis import TaskContext
    from hacker.strategies import ALL
    from hacker.strategies.base import Budget

    monkeypatch.setitem(ALL, "busy", _Busy)
    monkeypatch.setitem(ALL, "probe", _Probe)
    _Probe.started.clear()
    task = Task.load(EXAMPLE)
    for reserve in (0.5, 0.0):
        agent = Agent(
            FakeLLM(fake),
            # The second free strategy is skipped (its share is used up): the LLM one must
            # still run — in the first version the skip left the limit on and ended the pair.
            strategies=["busy", "busy", "probe"],
            budget=Budget(seconds=1.0, llm_reserve=reserve),
            workdir=tmp_path,
            fallback=False,
        )
        agent.hack(TaskContext(task=task, workdir=tmp_path), task.wrongs[0])
    # With the reserve the LLM strategy starts about halfway; without it, never.
    assert len(_Probe.started) == 1 and 0.4 < _Probe.started[0] < 0.9
    # No LLM strategy ahead (the "free" preset) or an LLM strategy itself: no limit.
    assert agent._soft_limit(["busy"]) is None and agent._soft_limit(["probe", "busy"]) is None


def test_unsupported_language_is_reported_not_dropped(tmp_path):
    import shutil as sh

    task_dir = tmp_path / "t"
    sh.copytree(EXAMPLE, task_dir)
    (task_dir / "wrong_kotlin.kt").write_text("fun main() { println(1) }\n", encoding="utf-8")
    task = Task.load(task_dir)
    assert [p.name for p in task.unsupported] == ["wrong_kotlin.kt"]
    agent = Agent(FakeLLM(fake), strategies=["samples"], workdir=tmp_path / "w", fallback=False)
    results = agent.solve(task)
    assert [r.wrong for r in results] == ["wrong_overflow.cpp", "wrong_kotlin.kt"]
    assert not results[1].found and results[1].verdict == "unsupported language"


def test_uncompilable_wrong_solution_skips_the_search(tmp_path):
    from hacker.analysis import TaskContext

    task_dir = tmp_path / "t"
    task_dir.mkdir()
    (task_dir / "statement.md").write_text(Task.load(EXAMPLE).statement, encoding="utf-8")
    (task_dir / "wrong_1.cpp").write_text("this is not c++\n", encoding="utf-8")
    task = Task.load(task_dir)
    ctx = TaskContext(task=task, workdir=tmp_path, samples=[("2 3\n", "5\n")])
    agent = Agent(FakeLLM(fake), strategies=["samples"], workdir=tmp_path, fallback=False)
    res = agent.hack(ctx, task.wrongs[0])
    assert not res.found and res.candidates == 0
    assert any("does not compile locally" in n for n in ctx.notes)


def test_pair_llm_calls_stop_at_the_budget_but_fallback_still_asks(tmp_path):
    import time

    import pytest

    from hacker.analysis import TaskContext
    from hacker.llm import LLMError
    from hacker.runner import Solution
    from hacker.strategies.base import Session

    task = Task.load(EXAMPLE)
    ctx = TaskContext(task=task, workdir=tmp_path)
    llm = FakeLLM(lambda m: "```\n2147483647 1\n```")
    s = Session(ctx=ctx, wrong=Solution(task.wrongs[0]), llm=llm)
    s.started = time.perf_counter() - s.budget.seconds - s.LLM_GRACE - 5  # budget long gone
    with pytest.raises(LLMError, match="deadline"):
        s.chat([{"role": "user", "content": "x"}], tag="direct")
    agent = Agent(llm, strategies=["samples"], workdir=tmp_path)
    agent._fallback(s)  # runs after the budget by design: has its own deadline
    assert s.found_test == "2147483647 1\n" and s.found_by == "fallback:naive"


def test_eval_claims_on_a_task_without_reference_are_not_false(tmp_path):
    import shutil as sh

    task_dir = tmp_path / "t"
    sh.copytree(EXAMPLE, task_dir)
    (task_dir / "ref.py").unlink()  # like the organizers' sample: nothing to grade with
    agent = Agent(FakeLLM(fake), strategies=["samples", "stress"], workdir=tmp_path / "w")
    s = evaluate(agent, [Task.load(task_dir)], "e", tmp_path / "runs")
    assert s["claimed"] == 1 and s["ungradable"] == 1
    assert s["false_claims"] == 0 and s["false_verified"] == 0 and s["hacked"] == 0


def test_wa_from_a_single_brute_needs_a_peer_that_agrees(tmp_path):
    # 1558_E on GLM top-25: the model wrote one (wrong) brute force, nothing cross-checked it,
    # and 3 false WA were claimed; in every true single-brute hack some peer agreed (LOG №38).
    from hacker.analysis import TaskContext
    from hacker.judge import ConsensusOracle
    from hacker.runner import Solution
    from hacker.strategies.base import Session

    def py(code):
        return Solution.from_code(code, ".py")

    task = Task.load(EXAMPLE)
    target = py("print(5)\n")  # actually right on "2 3"
    wrong_brute = py("print(6)  # lone brute\n")

    def session(brutes, peers):
        ctx = TaskContext(
            task=task,
            workdir=tmp_path,
            validator_trusted=True,
            brutes=brutes,
            oracle=ConsensusOracle(brutes),
        )
        return Session(ctx=ctx, wrong=target, llm=FakeLLM([]), peers=peers)

    no_agree = [py("print(5)  # p1\n"), py("print(7)  # p2\n")]
    res = session([wrong_brute], no_agree).check("2 3\n", "t")
    assert not res.is_counter_test and res.reason.startswith("WA rejected: a single brute")
    one_agrees = [py("print(6)  # p3\n"), py("print(7)  # p4\n")]
    res = session([wrong_brute], one_agrees).check("2 3\n", "t")
    assert res.is_counter_test and res.reason == "WA"
    two = [wrong_brute, py("print(6)  # second brute\n")]
    res = session(two, [py("print(5)  # p5\n"), py("print(7)  # p6\n")]).check("2 3\n", "t")
    assert res.is_counter_test and res.reason == "WA"  # two brutes agree: the old rules apply


def test_tests_rejected_by_the_judge_are_never_offered_again(tmp_path):
    from hacker.analysis import TaskContext
    from hacker.runner import Solution
    from hacker.strategies.base import Session, test_digest

    task = Task.load(EXAMPLE)
    ref = Solution.from_code("a, b = map(int, input().split())\nprint(a + b)\n", ".py", "r.py")
    wrong = Solution.from_code("print(0)\n", ".py", name="w.py")
    ctx = TaskContext(task=task, workdir=tmp_path, oracle=ref, oracle_is_reference=True)
    s = Session(ctx=ctx, wrong=wrong, llm=FakeLLM([]), rejected=frozenset({test_digest("1 2 \n")}))
    assert s.check("1 2\n", "stress") is None  # same test after normalization
    assert s.attempts[-1].result == "rejected by the contest judge"
    assert s.check("2 3\n", "stress").is_counter_test and s.found_test == "2 3\n"

    s.suspects = [(0, 0, "1 2\n", "TL not robust"), (1, 1, "5 5\n", "WA unverifiable")]
    assert s.best_suspect() == ("5 5\n", "WA unverifiable")
    s.found_test = None
    s.submit_unverified("1 2", "fallback:naive")
    assert s.found_test is None


def test_parse_samples_fenced_example_sections():
    # contest 27.11: the output of "Пример 1" ran into "```" and the "### Пример 2" header
    st = (
        "## Примеры\n\n### Пример 1\n\n**Ввод**\n\n```\n1 2\n```\n\n**Вывод**\n\n```\n3\n```\n\n"
        "### Пример 2\n\n**Ввод**\n\n```\n5 5\n```\n\n**Вывод**\n\n```\n10\n```\n"
    )
    assert parse_samples(st) == [("1 2\n", "3\n"), ("5 5\n", "10\n")]


def _ref_session(tmp_path, wrong_code, ref_code="print(input())\n", time_limit=None):
    from hacker.analysis import TaskContext
    from hacker.runner import Solution
    from hacker.strategies.base import Budget, Session

    task = Task.load(EXAMPLE)
    if time_limit is not None:
        task.time_limit = time_limit
    ref = Solution.from_code(ref_code, ".py", name="ref.py")
    wrong = Solution.from_code(wrong_code, ".py", name="w.py")
    ctx = TaskContext(task=task, workdir=tmp_path, oracle=ref, oracle_is_reference=True)
    return Session(ctx=ctx, wrong=wrong, llm=FakeLLM([]), budget=Budget(seconds=120))


def test_stress_more_goes_past_the_first_60_seeds(tmp_path):
    from hacker.strategies.basic import Stress, StressMore

    # contest 27.11, wrong_6-1: the first failing test of the "small" profile was the 90th
    s = _ref_session(tmp_path, "x = input()\nprint(0 if x == '90' else x)\n")
    s.ctx.generator = object()
    s.ctx.generate = lambda seed, profile: f"{seed}\n"
    Stress(profiles=("small",)).run(s)
    assert s.found is None
    StressMore(profiles=("small",)).run(s)
    assert s.found is not None and s.found_test == "90\n" and s.found_by == "stress-more:small"


def test_much_slower_than_the_reference_is_a_fallback_suspect(tmp_path):
    slow = "import time\nx = input()\ntime.sleep(0.5)\nprint(x)\n"
    s = _ref_session(tmp_path, slow, time_limit=2.0)
    s.SLOW_RATIO = 3.0  # python start-up of the reference varies under a loaded test run
    res = s.check("7\n", "max")
    assert not res.is_counter_test and s.best_suspect()[1].startswith("slow: ")
    fast = _ref_session(tmp_path, "print(input())\n", time_limit=2.0)
    fast.SLOW_RATIO = 3.0
    fast.check("7\n", "max")
    assert fast.best_suspect() is None


def test_validator_must_reject_extra_data_after_the_input(tmp_path):
    from hacker.analysis import Analyzer, TaskContext
    from hacker.runner import Solution

    # checks the first line only, like task 7's validator: extra lines slip through
    lenient = (
        "import sys\n"
        "a, b = map(int, sys.stdin.read().split('\\n')[0].split())\n"
        "sys.exit(0 if abs(a) <= 10**18 and abs(b) <= 10**18 else 1)\n"
    )
    ctx = TaskContext(task=Task.load(EXAMPLE), workdir=tmp_path, samples=[("1 2\n", "3\n")])
    hard, problem = Analyzer(FakeLLM([]))._validator_problem(
        Solution.from_code(lenient, ".py", name="v.py"), ctx
    )
    assert not hard and "1 2 3" in problem


def test_judge_accepted_output_repairs_the_checker(tmp_path):
    from hacker.analysis import Analyzer, TaskContext
    from hacker.task import Task as T

    root = tmp_path / "t"
    root.mkdir()
    (root / "statement.md").write_text("Print any integer from 1 to 10.\n", encoding="utf-8")
    (root / "ref.py").write_text("input()\nprint(5)\n", encoding="utf-8")
    (root / "wrong_1.py").write_text("input()\nprint(7)\n", encoding="utf-8")
    task = T.load(root)
    strict = (  # compares with the jury answer: rejects the other correct answer 7
        "```python\nimport sys\nout, ans = open(sys.argv[2]).read().split(), "
        "open(sys.argv[3]).read().split()\nsys.exit(0 if out == ans else 1)\n```"
    )
    fixed = (
        "```python\nimport sys\nt = open(sys.argv[2]).read().split()\n"
        "sys.exit(0 if len(t) == 1 and t[0].isdigit() and 1 <= int(t[0]) <= 10 else 1)\n```"
    )
    llm = FakeLLM([strict, fixed])
    (tmp_path / "w").mkdir()
    ctx = TaskContext(task=task, workdir=tmp_path / "w", samples=[("1\n", "5\n")])
    ctx.answer_unique = False
    ctx.judge_accepted = [("1\n", root / "wrong_1.py")]
    Analyzer(llm).build_checker(ctx)
    assert ctx.answer_unique and ctx.checker("1\n", "5\n", "7\n")
    assert "official judge ACCEPTED" in llm.prompts[-1][-1]["content"]


def test_stress_more_uses_max_inputs_when_the_reference_is_the_oracle(tmp_path):
    from hacker.strategies.basic import StressMore

    s = _ref_session(tmp_path, "x = input()\nprint(0 if x.startswith('max') else x)\n")
    s.ctx.generator = object()
    s.ctx.generate = lambda seed, profile: f"{profile}{seed}\n"
    StressMore(profiles=("small",)).run(s)
    assert s.found is not None and s.found_by == "stress-more:max"


def test_close_to_the_limit_and_slower_than_the_reference_is_a_suspect(tmp_path):
    slow = "import time\nx = input()\ntime.sleep(0.6)\nprint(x)\n"
    s = _ref_session(tmp_path, slow, time_limit=1.0)
    s.SLOW_RATIO = 1000.0  # only the "near the limit" rule can fire
    res = s.check("7\n", "max")
    assert not res.is_counter_test and s.best_suspect()[1].startswith("slow: ")


def test_detects_a_polynomial_hash_with_a_small_modulus():
    # contest 27.11, wrong_3-4: prefixes compared by hash mod 99733
    code = "h.push_back(((7727 * hashes[i].back()) + s[j]) % 99733);"
    names = [a.name for a in detect("std::unordered_map<int,int> m; int x;\n" + code, "cpp")]
    assert names[0] == "hash_collision" and "anti_hash" in names
    assert "hash_collision" not in [a.name for a in detect("x = (a * b) % 1000000007;", "cpp")]


def test_any_answer_phrases_in_russian():
    from hacker.task import allows_any_answer

    assert allows_any_answer("Если таких таблиц несколько, выведите любую из них.")
    assert allows_any_answer(
        "Если существует несколько оптимальных способов, выведите любой из них"
    )
    assert not allows_any_answer("Выведите два числа. Если данные противоречивы, выведите -1.")


def test_spec_guess_of_several_answers_is_overruled_by_the_statement(tmp_path):
    from hacker.analysis import Analyzer, TaskContext
    from hacker.task import Task as T

    root = tmp_path / "t"
    root.mkdir()
    (root / "statement.md").write_text(
        "Print two numbers P and N; print 0 if it is ambiguous, -1 -1 if impossible.\n",
        encoding="utf-8",
    )
    (root / "wrong_1.py").write_text("print(1)\n", encoding="utf-8")
    spec = '{"input_format": "five numbers", "constraints": [], "answer_unique": false}'
    ctx = TaskContext(task=T.load(root), workdir=tmp_path)
    Analyzer(FakeLLM([spec])).build_spec(ctx)
    assert ctx.answer_unique is True and "compared exactly" in ctx.notes[-1]


def test_debug_sentences_around_a_generated_test_are_dropped():
    from hacker.analysis import strip_prose

    out = "Collision found: 'aea' and 'ian' both hash to 20663\n2\naeax\niany\n2\n1 2\n"
    assert strip_prose(out) == "2\naeax\niany\n2\n1 2\n"
    assert strip_prose("3\nhello world\n") == "3\nhello world\n"  # data stays


def test_tl_attack_gets_feedback_and_tries_again(tmp_path):
    from hacker.runner import Solution
    from hacker.strategies.llm import TimeLimit

    s = _ref_session(tmp_path, "print(input())\n", time_limit=1.0)
    s.ctx.validator = Solution.from_code(
        "import sys\nsys.exit(0 if sys.stdin.read().strip().isdigit() else 1)\n", ".py", "v.py"
    )
    s.ctx.validator_trusted = True
    s.llm = FakeLLM(["```python\nprint('abc')\n```", "```python\nprint(5)\n```", "x"])
    s.budget.llm_calls = 3
    TimeLimit(rounds=2).run(s)
    assert len(s.llm.prompts) == 2
    instruction = next(m["content"] for m in s.llm.prompts[0] if m["role"] == "user")
    assert "pruning guard" in instruction
    assert "fixed-seed" in instruction
    assert "ignored bits" in instruction
    assert "violates the constraints" in s.llm.prompts[1][-1]["content"]
    assert "The goal is time" in s.llm.prompts[1][-1]["content"]


def test_tl_search_reports_skipped_seeds_and_unmeasured_reference(tmp_path):
    from hacker.strategies.llm import TimeLimitSearch

    s = _ref_session(tmp_path, "print(input())\n", time_limit=2.0)
    s.ctx.oracle = None
    s.ctx.oracle_is_reference = False
    s.llm = FakeLLM(["```python\nprint(7)\n```", "```python\nprint(8)\n```"])

    TimeLimitSearch(rounds=2, seeds=3).run(s)

    feedback = s.llm.prompts[1][-1]["content"]
    assert "2 skipped before judging" in feedback
    timing = next(line for line in feedback.splitlines() if line.startswith("- seed 1:"))
    assert "reference not measured" in timing
    assert "×" not in timing
    assert "No successful reference timing" in feedback


def test_feedback_shows_why_the_test_program_failed(tmp_path):
    from hacker.strategies.llm import _try_program

    s = _ref_session(tmp_path, "print(input())\n")
    test, res = _try_program(s, "```python\nprint(r_star)\n```", "tl")
    assert test is None and "NameError" in s.feedback(res, test)


def test_input_byte_limit_reaches_the_prompts(tmp_path):
    """The judge's input limit is a constraint the model sees: the slowest test often has
    the most items that fit into it (28.11, wrong_9-3)."""
    from dataclasses import replace

    from hacker.analysis import Analyzer, TaskContext

    spec = json.dumps({"input_format": "n", "constraints": ["1 <= n <= 100"]})
    task = Task.load(EXAMPLE)
    for meta, expect in (({"input_limit_bytes": 1048576}, True), ({}, False)):
        ctx = TaskContext(task=replace(task, meta=meta), workdir=tmp_path)
        Analyzer(FakeLLM(lambda m: spec)).build_spec(ctx)
        assert "1 <= n <= 100" in ctx.spec_text
        assert ("at most 1048576 bytes" in ctx.spec_text) == expect


def test_oversized_generator_profile_is_reported_in_bytes(tmp_path):
    """A max test above the judge's input limit is refused with its size and the limit."""
    from dataclasses import replace

    from hacker.analysis import Analyzer, TaskContext
    from hacker.runner import Solution

    gen = Solution.from_code(
        "import sys\nprint(1)\nprint('7' * (300 if sys.argv[2] == 'max' else 1))\n", ".py"
    )
    task = replace(Task.load(EXAMPLE), meta={"input_limit_bytes": 100})
    ctx = TaskContext(task=task, workdir=tmp_path)
    working, problem = Analyzer(FakeLLM(lambda m: ""))._generator_profiles(gen, ctx)
    assert "max" not in working and "tiny" in working
    assert "printed 303 bytes, the judge limit is 100 bytes" in problem


def test_slowest_input_is_the_slow_guess(tmp_path):
    """28.11, wrong_9-3 at a 4 s threshold: 1 MiB of short lines (1.0 s, 8x the reference)
    must win over a tiny input that only pays the solution's fixed start-up cost."""
    from dataclasses import replace

    from hacker.analysis import TaskContext
    from hacker.judge import JudgeResult
    from hacker.runner import RunResult, Solution, Verdict
    from hacker.strategies.base import Session

    task = replace(Task.load(EXAMPLE), time_limit=4.0)
    ctx = TaskContext(task=task, workdir=tmp_path, oracle_is_reference=True)
    s = Session(ctx=ctx, wrong=Solution.from_code("print(0)\n", ".py"), llm=FakeLLM([]))

    def res(wrong, ref):
        ok = Verdict.OK
        return JudgeResult(
            False, "wrong solution passed", True, RunResult(ok, time=ref), RunResult(ok, time=wrong)
        )

    s._remember_slow("8\n1\n", res(0.75, 0.02))
    s._remember_slow("524272\n4\n", res(0.98, 0.13))
    assert s.best_suspect()[0] == "524272\n4\n"


def test_attempts_record_run_times(tmp_path):
    from hacker.analysis import TaskContext
    from hacker.runner import Solution
    from hacker.strategies.base import Session

    ref = Solution.from_code("a, b = map(int, input().split())\nprint(a + b)\n", ".py", "r.py")
    wrong = Solution.from_code("a, b = map(int, input().split())\nprint(a + b)\n", ".py", "w.py")
    ctx = TaskContext(
        task=Task.load(EXAMPLE), workdir=tmp_path, oracle=ref, oracle_is_reference=True
    )
    s = Session(ctx=ctx, wrong=wrong, llm=FakeLLM([]))
    s.check("1 2\n", "stress")
    assert s.attempts[-1].seconds is not None and s.attempts[-1].ref_seconds is not None
    s.submit_unverified("3 4\n", "fallback:suspect", why="slow: 1.0 s")
    assert s.attempts[-1].result == "unverified: slow: 1.0 s"


def test_mutate_sets_a_field_to_another_field_plus_one():
    """A relation between fields that the statement does not require (28.11, 1-5: N2 > M)."""
    import random

    from hacker.strategies.basic import mutate

    rng = random.Random(1)
    outs = [mutate("89 20 41 1 11\n", rng, [1, 10**6]).split() for _ in range(3000)]
    # N2 := M + 1 with M kept: the input that hacks wrong_1-5
    assert any(o[1] == "20" and o[4] == "21" for o in outs if len(o) == 5)


def test_candidates_above_the_input_limit_are_dropped(tmp_path):
    """The judge refuses them on upload; they must not become the slowest guess either."""
    from dataclasses import replace

    from hacker.analysis import TaskContext
    from hacker.runner import Solution
    from hacker.strategies.base import Session

    ref = Solution.from_code("print(sum(map(int, input().split())))\n", ".py", "r.py")
    wrong = Solution.from_code("print(0)\n", ".py", name="w.py")
    task = replace(Task.load(EXAMPLE), meta={"input_limit_bytes": 10})
    ctx = TaskContext(task=task, workdir=tmp_path, oracle=ref, oracle_is_reference=True)
    s = Session(ctx=ctx, wrong=wrong, llm=FakeLLM([]))
    assert s.check("1 2 3 4 5 6 7\n", "stress") is None
    assert s.attempts[-1].result.startswith("invalid input: larger than")
    assert s.check("1 2\n", "stress").is_counter_test


def test_ref_values_finds_a_value_only_the_reference_computes(tmp_path):
    """A wrong solution knows a table of small values; the reference computes them all."""
    from hacker.analysis import TaskContext
    from hacker.runner import Solution
    from hacker.strategies.base import Session
    from hacker.strategies.basic import RefValues

    task_dir = tmp_path / "t"
    task_dir.mkdir()
    (task_dir / "statement.md").write_text(
        "Is n a power of 3? 1 <= n <= 10^30.\n", encoding="utf-8"
    )
    # Like the reference of task 9: the whole table up to the constraint, then a lookup.
    ref = (
        "n = int(input())\npowers = set()\np = 1\nwhile p <= 10 ** 30:\n"
        "    powers.add(p)\n    p *= 3\nprint('YES' if n in powers else 'NO')\n"
    )
    (task_dir / "ref.py").write_text(ref, encoding="utf-8")
    wrong = "n = int(input())\nprint('YES' if n in {3 ** k for k in range(20)} else 'NO')\n"
    (task_dir / "wrong_1.py").write_text(wrong, encoding="utf-8")
    task = Task.load(task_dir)
    ctx = TaskContext(
        task=task,
        workdir=tmp_path,
        oracle=Solution(task.reference),
        oracle_is_reference=True,
        validator_trusted=True,
        samples=[("10\n", "NO\n")],
    )
    s = Session(ctx=ctx, wrong=Solution(task.wrongs[0]), llm=FakeLLM([]))
    RefValues().run(s)
    assert s.found is not None and s.found.reason == "WA"
    assert int(s.found_test) == 3 ** int(round(math.log(int(s.found_test), 3)))
    assert int(s.found_test) >= 3**20


def test_float_output_with_a_non_unique_part_gets_a_checker(tmp_path):
    """29.11, finals task 2: a radius with tolerance AND one of many colorings."""
    from hacker.analysis import Analyzer, TaskContext

    spec = json.dumps(
        {
            "input_format": "n points",
            "constraints": [],
            "answer_unique": False,
            "float_output": True,
        }
    )
    d = tmp_path / "radio"
    d.mkdir()
    (d / "statement.md").write_text(
        "Print the radius and a coloring. Абсолютная погрешность не должна превышать 1e-6.\n",
        encoding="utf-8",
    )
    task = Task.load(d)
    for out, unique in (("0.707106781186548\n1 2 2 1\n", False), ("0.5\n", True)):
        ctx = TaskContext(task=task, workdir=tmp_path, samples=[("4\n", out)])
        Analyzer(FakeLLM(lambda m: spec)).build_spec(ctx)
        assert ctx.answer_unique is unique  # False → build_checker writes a checker


def test_validator_must_reject_inputs_the_judge_called_invalid(tmp_path):
    from hacker.analysis import Analyzer, TaskContext
    from hacker.runner import Solution

    lenient = Solution.from_code("import sys\nsys.stdin.read()\n", ".py", name="v.py")
    ctx = TaskContext(task=Task.load(EXAMPLE), workdir=tmp_path, samples=[("2 3\n", "5\n")])
    ctx.must_reject = ["1 1\n"]
    hard, problem = Analyzer(FakeLLM([]))._validator_problem(lenient, ctx)
    assert not hard and problem is not None  # garbage first: the lenient one fails anyway
    strict = Solution.from_code(
        "import sys\na, b = map(int, sys.stdin.read().split())\n"
        "sys.exit(0 if a != b and abs(a) < 10**18 and abs(b) < 10**18 else 1)\n",
        ".py",
        name="s.py",
    )
    assert Analyzer(FakeLLM([]))._validator_problem(strict, ctx) == (False, None)
    ctx.must_reject = ["4 7\n"]
    hard, problem = Analyzer(FakeLLM([]))._validator_problem(strict, ctx)
    assert not hard and "INVALID" in problem


def test_capped_search_is_flagged():
    """29.11, finals: a window `i + 7500` (wrong_5-4) and the last 3 per key (wrong_5-5)."""
    names = lambda code: [a.name for a in detect(code, "cpp")]  # noqa: E731
    assert "capped_search" in names("for(int j=i+1;j<=min(n,i+7500);j++) s^=a[j];")
    assert "capped_search" in names("long long s[1000005][3];")
    assert "capped_search" not in names("for(int j=0;j<n;j++) s+=a[j];")
