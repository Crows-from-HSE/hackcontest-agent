"""Contest day: `hacker solve` over a folder of tasks.

Tasks run in parallel (`task_parallel`) and are resumable: a task is finished once
`<out>/<task>/report.json` exists, so after a crash or a reboot the same command with
`resume=True` continues where it stopped. The summary separates what we can rely on:

- verified — a counter-test proven locally (validator + oracle / confirmed crash);
- guess — the fallback's unverified answer (free unless wrong tests are penalized);
- empty — nothing to submit, with the most frequent reason from the pair's attempts.
"""

from __future__ import annotations

import json
import re
import threading
import time
import zipfile
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import BinaryIO

from hacker.agent import Agent
from hacker.task import Task


def solve_all(
    agent: Agent,
    tasks: list[Task],
    out: Path,
    task_parallel: int = 1,
    resume: bool = False,
    deadline: float | None = None,
    log: Callable[[str], None] = print,
    only: dict[str, set[str]] | None = None,
    on_done: Callable[[Task, list[dict]], None] | None = None,
) -> dict:
    """Solve every task, write `<out>/summary.json`, return the summary.

    `deadline` (seconds from the start): tasks not started by then are skipped and listed.
    `only`: task name → wrong solutions to attack (contest: pairs not hacked yet).
    `on_done(task, results)` runs as soon as a task is finished (contest: upload its tests);
    its failure is logged and does not stop the other tasks.
    """
    out.mkdir(parents=True, exist_ok=True)
    todo = [t for t in tasks if not (resume and (out / t.name / "report.json").exists())]
    if resume:
        log(f"resume: {len(tasks) - len(todo)} tasks already solved, {len(todo)} left")
    started = time.perf_counter()
    skipped: list[str] = []
    failed: list[str] = []
    lock = threading.Lock()

    def run(task: Task) -> None:
        if deadline is not None and time.perf_counter() - started > deadline:
            with lock:
                skipped.append(task.name)
            return
        try:
            kwargs = {} if only is None else {"only": only.get(task.name, set())}
            results = [r.as_dict() for r in agent.solve(task, out_dir=out, **kwargs)]
        except Exception as e:  # noqa: BLE001 — one broken task must not stop the others
            with lock:
                failed.append(task.name)
            log(f"{task.name}: FAILED — {e!r}"[:300])
            return
        counts = Counter(_status(r) for r in results)
        log(
            f"{task.name}: verified {counts['verified']}, guesses {counts['guess']}, "
            f"empty {counts['empty']} of {len(results)} → {out / task.name}"
        )
        if on_done is not None:
            try:
                on_done(task, results)
            except Exception as e:  # noqa: BLE001 — an upload error must not lose the run
                log(f"{task.name}: after-task step failed — {e!r}"[:300])

    # Tasks in parallel share the CPU: keep it small, TL verdicts get noisy under load.
    with ThreadPoolExecutor(max(1, task_parallel)) as pool:
        for future in [pool.submit(run, t) for t in todo]:
            future.result()
    summary = collect(out, [t.name for t in tasks])
    if skipped:
        summary["skipped_tasks"] = sorted(skipped)
    if failed:
        summary["failed_tasks"] = sorted(failed)
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def _status(r: dict) -> str:
    if not r.get("found"):
        return "empty"
    return "verified" if r.get("verified") else "guess"


def solve_ladder(
    make_agent: Callable[[int], Agent],
    steps: int,
    tasks: list[Task],
    out: Path,
    task_parallel: int = 1,
    resume: bool = False,
    deadline: float | None = None,
    log: Callable[[str], None] = print,
) -> dict:
    """`hacker solve` without --strategies: the contest ladder on a folder of tasks.

    Step i (`make_agent(i)`) attacks only the pairs without a verified test after the steps
    before it and writes to `<out>/steps/step<i>`. The answer folder `<out>/<task>` gets,
    per pair, the first verified test, else the latest guess — the same layout as one pass,
    so `hacker pack` and the summary work unchanged. `resume` continues an interrupted run
    step by step (finished step folders are read back, not solved again)."""
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    summary: dict = {}
    for i in range(1, steps + 1):
        best = _best_of_steps(out, i - 1)
        todo = {
            t.name: {
                w.name for w in t.wrongs if _status(best.get((t.name, w.name), {})) != "verified"
            }
            for t in tasks
        }
        todo = {k: v for k, v in todo.items() if v}
        log(f"=== ladder step {i}: {sum(map(len, todo.values()))} pairs left")
        if not todo:
            break
        left = None if deadline is None else max(0.0, deadline - (time.perf_counter() - started))
        summary = solve_all(
            make_agent(i),
            [t for t in tasks if t.name in todo],
            out / "steps" / f"step{i}",
            task_parallel=task_parallel,
            resume=resume,
            deadline=left,
            log=log,
            only=todo,
        )
        if summary.get("failed_tasks"):
            log("failed in step " + str(i) + ": " + ", ".join(summary["failed_tasks"]))
    _merge_steps(out, tasks, steps)
    merged = collect(out, [t.name for t in tasks])
    merged["by_step"] = dict(
        Counter(r.get("step") for r in _best_of_steps(out, steps).values() if r.get("verified"))
    )
    (out / "summary.json").write_text(
        json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return merged


def _best_of_steps(out: Path, steps: int) -> dict[tuple[str, str], dict]:
    """(task, wrong) → the best result of steps 1..steps: first verified, else the latest
    found, else the latest attempt. Each row remembers its step."""
    best: dict[tuple[str, str], dict] = {}
    for i in range(1, steps + 1):
        for report in sorted((out / "steps" / f"step{i}").glob("*/report.json")):
            data = json.loads(report.read_text(encoding="utf-8"))
            for r in data.get("results", []):
                key = (report.parent.name, r["wrong"])
                old = best.get(key)
                if old is not None and _status(old) == "verified":
                    continue
                if old is not None and _status(old) == "guess" and _status(r) == "empty":
                    continue
                best[key] = {**r, "step": i, "_context": data.get("context", {})}
    return best


def _merge_steps(out: Path, tasks: list[Task], steps: int) -> None:
    best = _best_of_steps(out, steps)
    for task in tasks:
        rows = [(w, best.get((task.name, w.name))) for w in task.wrongs]
        rows = [(w, r) for w, r in rows if r is not None]
        if not rows:
            continue
        d = out / task.name
        d.mkdir(parents=True, exist_ok=True)
        for _w, r in rows:
            answer = out / "steps" / f"step{r['step']}" / task.name / f"{Path(r['wrong']).stem}.txt"
            target = d / f"{Path(r['wrong']).stem}.txt"
            if r.get("found") and answer.exists():
                target.write_text(answer.read_text(encoding="utf-8"), encoding="utf-8")
            elif target.exists():
                target.unlink()
        context = rows[-1][1].get("_context", {})
        results = [{k: v for k, v in r.items() if k != "_context"} for _, r in rows]
        (d / "report.json").write_text(
            json.dumps({"context": context, "results": results}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


def _why(r: dict) -> str:
    """Why a pair has no verified test: an explicit verdict or its most frequent judge result."""
    if _status(r) == "verified":
        return ""
    if not r.get("found") and r.get("verdict"):
        return str(r["verdict"])
    results = Counter(
        a["result"][:70]
        for a in r.get("attempts", [])
        if not a.get("result", "").startswith("unverified")
    )
    if not results:
        return "no candidates"
    reason, n = results.most_common(1)[0]
    return f"{reason} ×{n} of {sum(results.values())} candidates"


def collect(out: Path, names: list[str]) -> dict:
    """Summary of the finished tasks among `names`, read from their report.json files."""
    rows, notes = [], {}
    for name in names:
        report = out / name / "report.json"
        if not report.exists():
            continue
        data = json.loads(report.read_text(encoding="utf-8"))
        notes[name] = data.get("context", {}).get("notes", [])
        for r in data["results"]:
            rows.append(
                {
                    "task": name,
                    "wrong": r["wrong"],
                    "status": _status(r),
                    "by": r.get("strategy"),
                    "verdict": r.get("verdict"),
                    "why": _why(r),
                }
            )
    counts = Counter(row["status"] for row in rows)
    return {
        "tasks": len(notes),
        "pairs": len(rows),
        "verified": counts["verified"],
        "guess": counts["guess"],
        "empty": counts["empty"],
        "rows": rows,
        "notes": notes,
    }


def format_summary(summary: dict) -> str:
    """Plain-text table for the terminal: per task, the total, then every pair to look at."""
    per_task: dict[str, Counter] = {}
    for row in summary["rows"]:
        per_task.setdefault(row["task"], Counter())[row["status"]] += 1
    head = f"{'task':<20} {'pairs':>5} {'verified':>8} {'guess':>5} {'empty':>5}"
    lines = [head, "-" * len(head)]
    for task, c in per_task.items():
        lines.append(
            f"{task:<20} {sum(c.values()):>5} {c['verified']:>8} {c['guess']:>5} {c['empty']:>5}"
        )
    lines.append("-" * len(head))
    lines.append(
        f"{'TOTAL':<20} {summary['pairs']:>5} {summary['verified']:>8} "
        f"{summary['guess']:>5} {summary['empty']:>5}"
    )
    look = [r for r in summary["rows"] if r["status"] != "verified"]
    if look:
        lines.append("\nNot verified (see <out>/<task>/report.json and docs/contest-day.md):")
        for r in look:
            lines.append(f"  {r['task']}/{r['wrong']}: {r['status']} — {r['why']}")
    for task, task_notes in summary.get("notes", {}).items():
        if task_notes and any(r["task"] == task for r in look):
            lines.append(f"  notes {task}: " + "; ".join(n[:120] for n in task_notes[:4]))
    if summary.get("skipped_tasks"):
        lines.append("\nSkipped (deadline): " + ", ".join(summary["skipped_tasks"]))
    if summary.get("failed_tasks"):
        lines.append(
            "\nFAILED (rerun with --only after a fix): " + ", ".join(summary["failed_tasks"])
        )
    return "\n".join(lines)


ZIP_LIMIT = 15 * 2**20  # upload limit of the contest system
_SUBMIT_NAME = re.compile(r"\d+-\d+\.in")


def write_submission_zip(out: Path | BinaryIO, entries: Iterable[tuple[str, bytes]]) -> None:
    """Стабильные метки времени сохраняют ключ повторной отправки."""
    with zipfile.ZipFile(out, "w") as archive:
        for filename, contents in entries:
            archive.writestr(
                zipfile.ZipInfo(filename), contents, compress_type=zipfile.ZIP_DEFLATED
            )


def pack_answers(
    answers_dir: Path, out_zip: Path, verified_only: bool = False
) -> tuple[list[str], list[str]]:
    """Pack `<answers_dir>/<task>/wrong_*.txt` into a flat ZIP of `<task>-<sol>.in` files.

    The contest system takes only names like `4-1.in` (task 4, solution 1): any other name
    is skipped, not uploaded, so one bad file cannot spoil the archive. Unverified guesses
    are packed too unless `verified_only`: a failed test costs nothing. Returns the packed
    names and the reasons for skipped files.
    """
    answers_dir = Path(answers_dir)
    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    packed: list[str] = []
    skipped: list[str] = []

    def entries() -> Iterator[tuple[str, bytes]]:
        for task_dir in sorted(p for p in answers_dir.iterdir() if p.is_dir()):
            verified_map: dict[str, bool] = {}
            report_path = task_dir / "report.json"
            if report_path.exists():
                data = json.loads(report_path.read_text(encoding="utf-8"))
                for r in data.get("results", []):
                    verified_map[Path(r["wrong"]).stem] = bool(r.get("verified"))
            for txt in sorted(task_dir.glob("*.txt")):
                if verified_only and not verified_map.get(txt.stem, False):
                    continue
                stem = txt.stem.removeprefix("wrong_")
                arcname = (
                    f"{stem}.in" if re.fullmatch(r"\d+-\d+", stem) else f"{task_dir.name}-{stem}.in"
                )
                if not _SUBMIT_NAME.fullmatch(arcname):
                    skipped.append(f"{task_dir.name}/{txt.name}: {arcname} is not <task>-<sol>.in")
                    continue
                if arcname in packed:
                    skipped.append(f"{task_dir.name}/{txt.name}: {arcname} already packed")
                    continue
                packed.append(arcname)
                yield arcname, txt.read_text(encoding="utf-8").encode("utf-8")

    write_submission_zip(out_zip, entries())
    return packed, skipped
