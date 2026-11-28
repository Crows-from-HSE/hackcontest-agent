import argparse
import json
import types

from hacker.ladder import LADDER, step_args, step_for_round


def test_rounds_climb_the_ladder_and_stay_on_the_last_step():
    assert step_for_round(1) is LADDER[0] and "stress" in LADDER[0].strategies
    assert step_for_round(2) is LADDER[1] and "tl" in LADDER[1].strategies
    assert step_for_round(9) is LADDER[-1]
    args = step_args(argparse.Namespace(strategies=None, time_budget=300, llm_budget=12), LADDER[1])
    assert args.strategies == "tl,targeted,stress-more" and args.time_budget == 600


def test_contest_without_strategies_uses_the_ladder(monkeypatch):
    import hacker.cli as cli
    import hacker.online as online

    seen = {}

    def fake_run_rounds(api, tasks, targets, limits, run, agent_for_round, rounds, **kw):
        seen["rounds"] = rounds
        seen["strategies"] = [agent_for_round(r).order for r in (1, 2, 3)]

    monkeypatch.setattr(online, "read_catalogue", lambda api, out: ([], None, out))
    monkeypatch.setattr(online, "download_tasks", lambda api, targets, root: [])
    monkeypatch.setattr(online, "run_rounds", fake_run_rounds)
    monkeypatch.setattr("hacker.awake.keep_awake", lambda: "test")
    monkeypatch.setenv("HACK_TOKEN", "t")
    monkeypatch.setenv("LLM_OFFLINE", "1")
    cli.main(["contest", "--dry-run"])
    assert seen["rounds"] == 3
    assert seen["strategies"][1] == ["tl", "targeted", "stress-more"]


def test_eval_ladder_retries_only_what_the_grader_rejected(tmp_path, monkeypatch):
    import hacker.evaluate as ev
    from hacker.llm import FakeLLM
    from hacker.task import Task

    root = tmp_path / "t"
    root.mkdir()
    (root / "statement.md").write_text("x\n", encoding="utf-8")
    (root / "ref.py").write_text("print(0)\n", encoding="utf-8")
    for w in ("wrong_1.py", "wrong_2.py"):
        (root / w).write_text("print(0)\n", encoding="utf-8")
    task = Task.load(root)
    # the grader accepts "good" only
    monkeypatch.setattr(
        ev, "grade", lambda t, w, test: (test == "good\n", "WA" if test == "good\n" else "passed")
    )
    calls = []

    class Agent:
        llm = FakeLLM([])
        order = ["fake"]
        analyzer = types.SimpleNamespace(use_reference=True)
        use_peers = True

        def __init__(self, step):
            self.step = step

        def solve(self, task, out_dir=None, only=None):
            calls.append((self.step, sorted(only), dict(self.rejected)))
            out = []
            for w in sorted(only):
                test = "good\n" if (self.step == 2 or w == "wrong_1.py") else "bad\n"
                r = {
                    "task": task.name,
                    "wrong": w,
                    "found": True,
                    "test": test,
                    "strategy": "s",
                    "verdict": "WA",
                    "llm_calls": 0,
                    "candidates": 1,
                    "seconds": 0.0,
                    "attempts": [],
                    "verified": True,
                }
                out.append(types.SimpleNamespace(as_dict=lambda r=r: dict(r), **r))
            return out

    summary = ev.evaluate_ladder(Agent, (1, 2), [task], "lad", tmp_path, log=lambda *_: None)
    assert summary["hacked"] == 2 and summary["by_step"] == {1: 1, 2: 1}
    assert "ladder" in ev.log_row(summary)  # the LOG line is printed after the run
    assert calls[1][1] == ["wrong_2.py"] and "t/wrong_2.py" in calls[1][2]
    rows = json.loads((tmp_path / "lad" / "results.json").read_text())["rows"]
    assert {r["wrong"]: r["step"] for r in rows} == {"wrong_1.py": 1, "wrong_2.py": 2}


def test_later_ladder_steps_ask_for_another_generator(tmp_path):
    from hacker.analysis import Analyzer, TaskContext
    from hacker.ladder import new_generator_for_step
    from hacker.llm import FakeLLM
    from hacker.task import Task

    root = tmp_path / "t"
    root.mkdir()
    (root / "statement.md").write_text("Print a number.\n", encoding="utf-8")
    (root / "wrong_1.py").write_text("print(1)\n", encoding="utf-8")
    seen = []

    def llm(messages):
        seen.append(messages)
        return "```python\nimport sys\nprint(int(sys.argv[1]) % 7 + 1)\n```"

    agent = types.SimpleNamespace(analyzer=Analyzer(FakeLLM(llm)))
    new_generator_for_step(agent, 2)
    ctx = TaskContext(task=Task.load(root), workdir=tmp_path)
    agent.analyzer.build_generator(ctx)
    assert agent.analyzer.generator_variant == 1 and ctx.generator is not None


def test_free_step_tries_max_inputs_before_stress():
    """A slow wrong solution can use the whole budget on small stress tests (28.11, 9-3)."""
    free = LADDER[0].strategies
    assert free[0] == "samples" and free.index("max") < free.index("stress")
