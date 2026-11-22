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
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from hacker.agent import Agent, HackResult
from hacker.judge import judge, program_validator
from hacker.runner import Solution
from hacker.task import Task


def grade(task: Task, wrong: Path, test: str) -> tuple[bool, str]:
    if task.reference is None:
        return False, "no reference to grade with"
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
    agent: Agent, tasks: list[Task], name: str, out_root: Path, task_parallel: int = 1
) -> dict:
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(
        json.dumps({"tasks": len(tasks), "pairs": sum(len(t.wrongs) for t in tasks)})
    )
    rows: list[dict] = []
    started = time.perf_counter()
    llm_before = agent.llm.stats.as_dict()

    def run_task(task: Task) -> list[dict]:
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
        return out_rows

    # Tasks in parallel share the CPU: keep it small, TL verdicts get noisy under load.
    with ThreadPoolExecutor(max(1, task_parallel)) as pool:
        for task_rows in pool.map(run_task, tasks):
            rows.extend(task_rows)
    llm_after = agent.llm.stats.as_dict()

    total = len(rows)
    hacked = sum(r["graded"] for r in rows)
    claimed = sum(r["found"] for r in rows)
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
        "tasks": len(tasks),
        "pairs": total,
        "hacked": hacked,
        "hack_rate": round(hacked / total, 3) if total else 0.0,
        "claimed": claimed,
        "false_claims": claimed - hacked,
        "by_strategy": dict(by_strategy),
        "by_expected_verdict": {k: f"{by_label_hit[k]}/{n}" for k, n in by_label.items()},
        # Logical requests, cache hits included: the cost the run would have without a cache.
        "llm_calls": (llm_after["calls"] + llm_after["cached"])
        - (llm_before["calls"] + llm_before["cached"]),
        "llm_calls_uncached": llm_after["calls"] - llm_before["calls"],
        "llm_tokens": (llm_after["prompt_tokens"] + llm_after["completion_tokens"])
        - (llm_before["prompt_tokens"] + llm_before["completion_tokens"]),
        "seconds": round(time.perf_counter() - started, 1),
    }
    (out / "results.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False)
    )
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
            runs.append(json.loads(f.read_text()))
    if not runs:
        return "no results.json found"
    base = next((r for r in runs if r["summary"]["strategies"] == ["naive"]), runs[0])
    base_hacked = base["summary"]["hacked"]
    lines = [
        "| Эксперимент | Стратегии | Peers | Найдено / всего | Δ к baseline | Ложных | "
        "LLM-вызовов | Время, с | Кем найдено |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in runs:
        s = r["summary"]
        ranked = sorted(s["by_strategy"].items(), key=lambda kv: -kv[1])
        by = ", ".join(f"{k}: {v}" for k, v in ranked)
        peers = "да" if s.get("use_peers", True) else "нет"
        found = f"{s['hacked']} / {s['pairs']} ({s['hack_rate']:.0%})"
        lines.append(
            f"| {s['name']} | {','.join(s['strategies'])} | {peers} | {found} "
            f"| {s['hacked'] - base_hacked:+d} | {s['false_claims']} | {s['llm_calls']} "
            f"| {s['seconds']:.0f} | {by} |"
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
        text = log.read_text(errors="replace")
        done = _DONE_RE.findall(text)
        claimed = sum(1 for *_, v in done if v == "HACKED")
        plan = d / "plan.json"
        total = json.loads(plan.read_text())["pairs"] if plan.exists() else "?"
        results = d / "results.json"
        age = time.time() - log.stat().st_mtime
        if results.exists():
            s = json.loads(results.read_text())["summary"]
            state = (
                f"ГОТОВО: подтверждено {s['hacked']}/{s['pairs']} ({s['hack_rate']:.0%}), "
                f"ложных {s['false_claims']}"
            )
        elif age > 1800:
            state = "остановлен (лог не обновлялся >30 мин)"
        else:
            last = [ln for ln in text.splitlines() if ln.startswith("[")][-1:] or [""]
            state = f"идёт | {last[0][:70]}"
        if only_active and (results.exists() or age > 1800):
            continue
        lines.append(f"{name:18} {len(done):>4}/{total:<4} заявлено {claimed:>4}  {state}")
    return "\n".join(lines) or "нет прогонов"
