"""`hacker run`: the whole closed-testing launch in one command, everything in parallel.

Two `hacker contest` processes attack the same pairs at once, each with all tasks in parallel
and the same time limit:

- free: samples, max, stress, slow-probe, mutate, ref-values, stress-more (the LLM writes
  only the task tools: validator, generator, checker);
- llm: tl-search, diff-gen, targeted, direct, tl, stress-more (the model attacks each pair).

On the finals (29.11) the pairs closed fastest exactly this way, run by hand: a free process
and an LLM process side by side. They share the workspace, so the upload ledger (file lock)
keeps one test from being sent twice, and the LLM answer cache, so the second process gets the
first one's spec and validator for free. The second process starts once the first has
downloaded the tasks (no two writers of the same task files).
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

FREE = "samples,max,stress,slow-probe,mutate,ref-values,stress-more"
LLM = "tl-search,diff-gen,targeted,direct,tl,stress-more"


def mode_args(name: str, args, workdir: Path) -> list[str]:
    """`hacker contest` arguments of one mode."""
    common = [
        "contest",
        "--time-limit",
        f"{max(1.0, args.time_limit - 0.5):g}",  # the launcher keeps the last half minute
        "--out",
        str(args.out),
        "--workdir",
        str(workdir / name),
    ]
    if args.only:
        common += ["--only", args.only]
    if args.client:
        common += ["--client", str(args.client)]
    if args.llm_from_env:
        common += ["--llm-from-env"]
    if args.task_parallel > 1:
        common += ["--task-parallel", str(args.task_parallel)]
    if getattr(args, "rehearsal", False):
        common += ["--dry-run", "--fresh"]
    if name == "free":
        # One test per pair: guesses are left to the LLM process, which sends them last.
        if not getattr(args, "no_llm_mode", False):
            common += ["--verified-only"]
        return [*common, "--strategies", FREE, "--next-strategies", FREE, "--rounds", "3"]
    return [
        *common,
        "--strategies",
        LLM,
        "--next-strategies",
        LLM,
        "--rounds",
        "2",
        "--time-budget",
        "900",
        "--llm-budget",
        "25",
        "--llm-reserve",
        "0",
    ]


def _pump(
    proc: subprocess.Popen, prefix: str, log_file: Path, ready: threading.Event, board=None
) -> None:
    with log_file.open("w", encoding="utf-8") as log:
        for line in proc.stdout:  # type: ignore[union-attr]
            log.write(line)
            log.flush()
            if board is None:
                print(f"[{prefix}] {line}", end="", flush=True)
            else:
                board.feed(prefix, line)
            if "=== round 1" in line:
                ready.set()
    ready.set()  # the process ended: do not keep the other one waiting


def _console():
    try:
        from rich.console import Console
    except ImportError:  # rich is optional: plain output
        return None
    return Console()


def _poll_judge(board, stop: threading.Event) -> None:
    """The judge's verdicts on the board every 15 s (the same key as the processes)."""
    from hacker.contest_api import ContestAPI, ContestError

    try:
        api = ContestAPI.from_env()
    except ContestError:
        return
    while not stop.wait(15.0):
        try:
            board.judge(api.progress().get("results") or {})
        except (ContestError, OSError, ValueError):
            continue


def run_parallel(args) -> int:
    started = time.monotonic()
    out = Path(args.out)
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    workdir = out / "work-run"
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    env.setdefault("LLM_CACHE", str(out / "llm-cache"))
    modes = ("free",) if args.no_llm_mode else ("free", "llm")
    procs: list[subprocess.Popen] = []
    threads = []
    from hacker.ui import Board, print_banner

    console = _console()
    print_banner(console)
    board = live = None
    stop = threading.Event()
    if getattr(args, "pretty", False) and console is not None:
        from rich.live import Live

        board = Board(limit=args.time_limit * 60)
        live = Live(get_renderable=board.render, console=console, refresh_per_second=4)
        live.start()
        threading.Thread(target=_poll_judge, args=(board, stop), daemon=True).start()
    limit = args.time_limit * 60
    codes = []
    try:
        for i, name in enumerate(modes):
            cmd = [sys.executable, "-m", "hacker.cli", *mode_args(name, args, workdir)]
            mode_env = dict(env)
            # The judge's model allows ~2 generations per key at once (measured 29.11): the free
            # process needs the model only for the task analysis, the LLM process gets the rest.
            mode_env.setdefault("LLM_MAX_CONCURRENCY", "1" if name == "free" else "2")
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=mode_env
            )
            procs.append(proc)
            ready = threading.Event()
            t = threading.Thread(
                target=_pump, args=(proc, name, logs / f"{name}.log", ready, board), daemon=True
            )
            t.start()
            threads.append(t)
            if i + 1 < len(modes):
                ready.wait(timeout=180)  # tasks downloaded (or the first process gave up)
        for proc in procs:
            left = limit - (time.monotonic() - started) - 5
            try:
                codes.append(proc.wait(timeout=max(1.0, left)))
            except subprocess.TimeoutExpired:
                proc.kill()
                codes.append(0)  # stopped at the limit: what it found is already uploaded
        for t in threads:
            t.join(timeout=5)
    finally:
        stop.set()
        if live is not None:
            live.stop()
    for name, code in zip(modes, codes, strict=True):
        if code:
            print(f"hacker run: the {name} process failed (exit {code}), see {logs}/{name}.log")
    print(f"hacker run: done in {time.monotonic() - started:.0f} s; logs in {logs}", flush=True)
    return 0 if any(c == 0 for c in codes) else 1
