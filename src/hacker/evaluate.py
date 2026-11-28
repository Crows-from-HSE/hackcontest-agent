"""Offline evaluation: run the agent on a task set and grade its tests independently.

Grading mirrors the contest: the test must pass the human validator (if the task has one),
the real reference must handle it, the wrong solution must fail. The agent never sees the
reference in the default (contest-like) mode.

    hacker eval data/cc --name e1-direct --strategies samples,direct --limit 10
"""

from __future__ import annotations

import datetime as dt
import json
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from hacker.agent import Agent, HackResult
from hacker.judge import judge, program_validator
from hacker.runner import Solution
from hacker.task import Task

NO_REFERENCE = "no reference to grade with"


def grade(task: Task, wrong: Path, test: str) -> tuple[bool, str]:
    if task.reference is None:
        return False, NO_REFERENCE
    validator = program_validator(Solution(task.validator)) if task.validator else (lambda _: True)
    res = judge(
        test,
        Solution(task.reference, name="reference"),
        Solution(wrong),
        validator,
        time_limit=task.time_limit,
        answer_unique=task.answer_unique is not False,
    )
    return res.is_counter_test, res.reason


def evaluate(
    agent: Agent,
    tasks: list[Task],
    name: str,
    out_root: Path,
    task_parallel: int = 1,
    deadline: float | None = None,
    resume: bool = False,
) -> dict:
    """Run and grade. results.json is rewritten after every task (a crash or kill loses
    nothing); with `deadline` (seconds) tasks that have not started by then are skipped.
    With `resume`, tasks already in results.json (e.g. before the laptop went to sleep or
    was switched off) are kept and skipped; the summary covers all tasks."""
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(
        json.dumps({"tasks": len(tasks), "pairs": sum(len(t.wrongs) for t in tasks)}),
        encoding="utf-8",
    )
    rows: list[dict] = []
    previous_seconds = 0.0
    results_file = out / "results.json"
    if resume and results_file.exists():
        data = json.loads(results_file.read_text(encoding="utf-8"))
        rows = data["rows"]
        previous_seconds = float(data["summary"].get("seconds", 0.0))
        finished = {r["task"] for r in rows}
        tasks = [t for t in tasks if t.name not in finished]
        print(f"resume: {len(finished)} tasks already done, {len(tasks)} left", flush=True)
    skipped: list[str] = []
    started = time.perf_counter() - previous_seconds
    llm_before = agent.llm.stats.as_dict()
    lock = threading.Lock()

    def run_task(task: Task) -> None:
        if deadline is not None and time.perf_counter() - started > deadline:
            with lock:
                skipped.append(task.name)
            return
        out_rows = []
        results: list[HackResult] = agent.solve(task, out_dir=out / "answers")
        for r in results:
            row = r.as_dict()
            row["label"] = task.wrong_label(task.root / r.wrong)
            if r.found and r.test is not None:
                ok, why = grade(task, task.root / r.wrong, r.test)
                row["graded"], row["grade_reason"] = ok, why
            else:
                row["graded"], row["grade_reason"] = False, "no test"
            out_rows.append(row)
        with lock:
            rows.extend(out_rows)
            done = len({r["task"] for r in rows})
            summary = _summary(agent, rows, name, done, started, llm_before, partial=True)
            _write_results(out, summary, rows)

    # Tasks in parallel share the CPU: keep it small, TL verdicts get noisy under load.
    with ThreadPoolExecutor(max(1, task_parallel)) as pool:
        for future in [pool.submit(run_task, t) for t in tasks]:
            future.result()
    done = len({r["task"] for r in rows})
    summary = _summary(agent, rows, name, done, started, llm_before, partial=False)
    if skipped:
        summary["skipped_tasks"] = skipped
    _write_results(out, summary, rows)
    return summary


def _write_results(out: Path, summary: dict, rows: list[dict]) -> None:
    tmp = out / "results.json.tmp"
    tmp.write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    tmp.replace(out / "results.json")


def _summary(
    agent: Agent,
    rows: list[dict],
    name: str,
    tasks_done: int,
    started: float,
    llm_before: dict,
    partial: bool,
) -> dict:
    llm_after = agent.llm.stats.as_dict()
    total = len(rows)
    hacked = sum(r["graded"] for r in rows)
    claimed = sum(r["found"] for r in rows)
    # A task without a reference (e.g. an organizers' sample) cannot be graded: its claims are
    # neither hacks nor false ones (rehearsal, LOG №33).
    ungradable = [r for r in rows if r["found"] and r.get("grade_reason") == NO_REFERENCE]
    by_strategy = Counter(r["strategy"] for r in rows if r["graded"])
    by_label = Counter()
    by_label_hit = Counter()
    for r in rows:
        v = r["label"].get("verdict", "?")
        by_label[v] += 1
        by_label_hit[v] += r["graded"]
    summary = {
        "name": name,
        "date": dt.date.today().isoformat(),
        "model": agent.llm.config.model,
        "strategies": agent.order,
        "use_reference": agent.analyzer.use_reference,
        "use_peers": agent.use_peers,
        "tasks": tasks_done,
        "pairs": total,
        "hacked": hacked,
        "hack_rate": round(hacked / total, 3) if total else 0.0,
        "claimed": claimed,
        "ungradable": len(ungradable),
        "false_claims": claimed - hacked - len(ungradable),
        # Verified = proven locally before submitting; fallback = best guess for the rest.
        "verified_hacked": sum(r["graded"] and r.get("verified", True) for r in rows),
        "fallback_submitted": sum(r["found"] and not r.get("verified", True) for r in rows),
        "fallback_hacked": sum(r["graded"] and not r.get("verified", True) for r in rows),
        "false_verified": sum(
            r["found"] and r.get("verified", True) and not r["graded"] for r in rows
        )
        - sum(r.get("verified", True) for r in ungradable),
        "by_strategy": dict(by_strategy),
        "by_expected_verdict": {k: f"{by_label_hit[k]}/{n}" for k, n in by_label.items()},
        # Logical requests, cache hits included: the cost the run would have without a cache.
        "llm_calls": (llm_after["calls"] + llm_after["cached"])
        - (llm_before["calls"] + llm_before["cached"]),
        "llm_calls_uncached": llm_after["calls"] - llm_before["calls"],
        "llm_empty": llm_after.get("empty", 0) - llm_before.get("empty", 0),
        "llm_deadline": llm_after.get("deadline", 0) - llm_before.get("deadline", 0),
        "llm_tokens": (llm_after["prompt_tokens"] + llm_after["completion_tokens"])
        - (llm_before["prompt_tokens"] + llm_before["completion_tokens"]),
        "seconds": round(time.perf_counter() - started, 1),
    }
    if partial:
        summary["partial"] = True
    return summary


def log_row(summary: dict) -> str:
    """A ready-to-paste row for experiments/LOG.md."""
    return (
        f"| | {summary['date']} | | {summary['name']}: {','.join(summary['strategies'])} "
        f"({summary['model']}, ref={'yes' if summary['use_reference'] else 'no'}) "
        f"| {summary['tasks']} задач | {summary['hacked']} / {summary['pairs']} | | "
        f"ложных: {summary['false_claims']}, LLM-вызовов: {summary['llm_calls']}, "
        f"{summary['seconds']}s |"
    )


def report(paths: list[Path]) -> str:
    """Markdown comparison of several runs (for experiments/LOG.md and the defense slides)."""
    runs = []
    for p in paths:
        f = p / "results.json" if p.is_dir() else p
        if f.exists():
            runs.append(json.loads(f.read_text(encoding="utf-8")))
    if not runs:
        return "no results.json found"
    base = next((r for r in runs if r["summary"]["strategies"] == ["naive"]), runs[0])
    base_hacked = base["summary"]["hacked"]
    lines = [
        "| Эксперимент | Стратегии | Peers | Найдено / всего | Δ к baseline | Ложных "
        "(подтв.) | Фолбэк: сдано → взломано | LLM-вызовов | Время, с | Кем найдено |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in runs:
        s = r["summary"]
        ranked = sorted(s["by_strategy"].items(), key=lambda kv: -kv[1])
        by = ", ".join(f"{k}: {v}" for k, v in ranked)
        peers = "да" if s.get("use_peers", True) else "нет"
        found = f"{s['hacked']} / {s['pairs']} ({s['hack_rate']:.0%})"
        lines.append(
            f"| {s['name']} | {','.join(s['strategies'])} | {peers} | {found} "
            f"| {s['hacked'] - base_hacked:+d} | {s['false_claims']} "
            f"({s.get('false_verified', s['false_claims'])}) "
            f"| {s.get('fallback_submitted', 0)} → {s.get('fallback_hacked', 0)} "
            f"| {s['llm_calls']} | {s['seconds']:.0f} | {by} |"
        )
    # Error analysis on the best run: what was missed, by expected verdict and language.
    best = max(runs, key=lambda r: r["summary"]["hacked"])
    missed = [row for row in best["rows"] if not row["graded"]]
    if missed:
        lines += ["", f"Пропущено в лучшем прогоне ({best['summary']['name']}): {len(missed)}", ""]
        lines += [
            "| Задача | Решение | Ожидаемый вердикт | Попыток | Почему (последний вердикт) |",
            "|---|---|---|---|---|",
        ]
        for row in missed:
            last = row["attempts"][-1]["result"] if row["attempts"] else "нет кандидатов"
            why = row["grade_reason"] if row["found"] else last
            lines.append(
                f"| {row['task']} | {row['wrong']} | {row['label'].get('verdict', '?')} "
                f"| {row['candidates']} | {why[:80]} |"
            )
    return "\n".join(lines)


_DONE_RE = re.compile(r"^\[(\S+)\] (\S+): (HACKED|not hacked)", re.M)


def progress(runs_root: Path, only_active: bool = False) -> str:
    """One line per run: done/planned pairs, claimed hacks, last log line, graded result."""
    lines = []
    for log in sorted(runs_root.glob("*.log"), key=lambda p: p.stat().st_mtime):
        name = log.stem
        d = runs_root / name
        text = log.read_text(encoding="utf-8", errors="replace")
        done = _DONE_RE.findall(text)
        claimed = sum(1 for *_, v in done if v == "HACKED")
        plan = d / "plan.json"
        total = json.loads(plan.read_text(encoding="utf-8"))["pairs"] if plan.exists() else "?"
        results = d / "results.json"
        age = time.time() - log.stat().st_mtime
        summary = (
            json.loads(results.read_text(encoding="utf-8"))["summary"] if results.exists() else None
        )
        if summary is not None and not summary.get("partial"):
            s = summary
            state = (
                f"ГОТОВО: подтверждено {s['hacked']}/{s['pairs']} ({s['hack_rate']:.0%}), "
                f"ложных {s['false_claims']}"
            )
        elif age > 1800:
            state = "остановлен (лог не обновлялся >30 мин)"
        else:
            last = [ln for ln in text.splitlines() if ln.startswith("[")][-1:] or [""]
            graded = f"подтверждено пока {summary['hacked']} | " if summary else ""
            state = f"идёт | {graded}{last[0][:70]}"
        finished = summary is not None and not summary.get("partial")
        if only_active and (finished or age > 1800):
            continue
        lines.append(f"{name:18} {len(done):>4}/{total:<4} заявлено {claimed:>4}  {state}")
    return "\n".join(lines) or "нет прогонов"


def evaluate_ladder(
    make_agent,
    steps,
    tasks: list[Task],
    name: str,
    out_root: Path,
    task_parallel: int = 1,
    log=print,
) -> dict:
    """The contest ladder offline: each step attacks only the pairs the grader has not
    accepted yet, and tests it rejected are excluded (`Agent.rejected`), as the contest
    judge's verdicts do in `hacker contest`. `make_agent(step)` builds the step's agent.
    One row per pair: the first graded hack, else the last attempt; `step` says which."""
    from hacker.strategies.base import test_digest

    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(
        json.dumps({"tasks": len(tasks), "pairs": sum(len(t.wrongs) for t in tasks)}),
        encoding="utf-8",
    )
    best: dict[tuple[str, str], dict] = {}
    rejected: dict[str, set[str]] = {}
    started = time.perf_counter()
    agent = None
    llm_before = None
    lock = threading.Lock()
    for i, step in enumerate(steps, 1):
        todo = {
            t.name: {w.name for w in t.wrongs if not best.get((t.name, w.name), {}).get("graded")}
            for t in tasks
        }
        todo = {k: v for k, v in todo.items() if v}
        log(f"=== ladder step {i}: {sum(map(len, todo.values()))} pairs left")
        if not todo:
            break
        agent = make_agent(step)
        llm_before = llm_before or agent.llm.stats.as_dict()
        agent.rejected = {k: frozenset(v) for k, v in rejected.items()}

        def run_task(task: Task, agent=agent, i=i, todo=todo) -> None:
            for r in agent.solve(task, out_dir=out / f"answers-step{i}", only=todo[task.name]):
                row = r.as_dict()
                row["label"] = task.wrong_label(task.root / r.wrong)
                row["step"] = i
                if r.found and r.test is not None:
                    row["graded"], row["grade_reason"] = grade(task, task.root / r.wrong, r.test)
                else:
                    row["graded"], row["grade_reason"] = False, "no test"
                key = (task.name, r.wrong)
                with lock:
                    if row["graded"] or not best.get(key, {}).get("graded"):
                        best[key] = row
                    if r.found and r.test is not None and not row["graded"]:
                        rejected.setdefault(f"{task.name}/{r.wrong}", set()).add(
                            test_digest(r.test)
                        )

        with ThreadPoolExecutor(max(1, task_parallel)) as pool:
            for future in [pool.submit(run_task, t) for t in tasks if t.name in todo]:
                future.result()
        rows = list(best.values())
        summary = _summary(agent, rows, name, len(tasks), started, llm_before, partial=True)
        summary["by_step"] = dict(Counter(r["step"] for r in rows if r["graded"]))
        _write_results(out, summary, rows)
        log(f"step {i}: {summary['hacked']} of {summary['pairs']} hacked so far")
    rows = list(best.values())
    if agent is None:
        return {"pairs": 0}
    summary = _summary(agent, rows, name, len(tasks), started, llm_before, partial=False)
    summary["by_step"] = dict(Counter(r["step"] for r in rows if r["graded"]))
    # Flat strings: log_row joins them into the LOG line.
    summary["strategies"] = [
        "ladder",
        *("+".join(map(str, getattr(s, "strategies", [s]))) for s in steps),
    ]
    _write_results(out, summary, rows)
    return summary
