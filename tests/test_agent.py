"""End-to-end pipeline on the example task with a scripted LLM (no network)."""

import json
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
    names = {a.name for a in detect(task.wrongs[0].read_text(), "cpp", task.statement)}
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
        an = Analyzer(FakeLLM(lambda m, b=brute: b), sample_tl=0.5)
        assert (an._brute(ctx, 0, "brute-force", "x") is not None) == expect
