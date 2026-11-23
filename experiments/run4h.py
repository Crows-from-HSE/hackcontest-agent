"""Unattended multi-hour benchmark on any OS: `hacker eval` + keep-awake + ollama check.

`hacker eval` itself now checkpoints results.json after every task and honours a deadline;
this wrapper only adds what a long unattended run on a laptop needs:
- keeps the machine from idle sleep (Windows: SetThreadExecutionState, macOS: caffeinate);
- makes sure the ollama server is up when the model is local (LLM_BASE_URL on localhost).

    RUN4H_NAME=e1-local-qwen7b RUN4H_LIMIT=14 RUN4H_SECONDS=13200 python experiments/run4h.py

Environment: RUN4H_NAME, RUN4H_TASKS (default data/cc_valid), RUN4H_LIMIT, RUN4H_ONLY
(comma-separated task names), RUN4H_SECONDS (deadline), RUN4H_TIME_BUDGET (seconds per
pair, default 300), RUN4H_STRATEGIES (comma-separated or "free"), OLLAMA_EXE.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

from hacker.agent import Agent
from hacker.evaluate import evaluate, log_row
from hacker.llm import LLM
from hacker.runner import install_signal_handlers
from hacker.strategies import resolve_strategies
from hacker.strategies.base import Budget
from hacker.task import load_tasks

NAME = os.environ.get("RUN4H_NAME", "e1-local-qwen7b")
TASKS = Path(os.environ.get("RUN4H_TASKS", "data/cc_valid"))
LIMIT = int(os.environ.get("RUN4H_LIMIT", "0"))
ONLY = os.environ.get("RUN4H_ONLY", "")
SECONDS = float(os.environ.get("RUN4H_SECONDS", "13200"))  # default: 3h40m
TIME_BUDGET = float(os.environ.get("RUN4H_TIME_BUDGET", "300"))
STRATEGIES = os.environ.get("RUN4H_STRATEGIES", "")
USE_REFERENCE = os.environ.get("RUN4H_USE_REFERENCE", "") == "1"


def keep_system_awake() -> None:
    """No idle sleep while this process lives; the display may still turn off."""
    if sys.platform == "win32":
        import ctypes

        es_continuous, es_system_required = 0x80000000, 0x00000001

        def loop() -> None:
            while True:
                ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required)
                time.sleep(60)

        threading.Thread(target=loop, daemon=True).start()
    elif sys.platform == "darwin" and shutil.which("caffeinate"):
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])


def _ollama_up(base: str) -> bool:
    try:
        urllib.request.urlopen(base.rstrip("/").removesuffix("/v1") + "/api/tags", timeout=3)
        return True
    except Exception:  # noqa: BLE001
        return False


def ensure_ollama() -> None:
    base = os.environ.get("LLM_BASE_URL", "")
    if "localhost" not in base and "127.0.0.1" not in base:
        return  # hosted model, nothing to start
    if _ollama_up(base):
        print("ollama: already up", flush=True)
        return
    exe = os.environ.get("OLLAMA_EXE") or shutil.which("ollama")
    if exe is None:
        raise RuntimeError("ollama is not running and not found: set OLLAMA_EXE")
    Path("experiments/runs").mkdir(parents=True, exist_ok=True)
    log = open("experiments/runs/ollama-serve.log", "ab")  # noqa: SIM115 — lives with the server
    flags = {}
    if sys.platform == "win32":
        flags["creationflags"] = 0x00000008 | 0x00000200  # DETACHED | NEW_PROCESS_GROUP
    else:
        flags["start_new_session"] = True
    subprocess.Popen([exe, "serve"], stdout=log, stderr=log, **flags)
    for _ in range(60):
        time.sleep(2)
        if _ollama_up(base):
            print("ollama: started", flush=True)
            return
    raise RuntimeError("cannot start ollama server")


def main() -> None:
    install_signal_handlers()
    keep_system_awake()
    llm = LLM.from_env()
    ensure_ollama()
    tasks = load_tasks(TASKS)
    if ONLY:
        wanted = set(ONLY.split(","))
        tasks = [t for t in tasks if t.name in wanted]
    if LIMIT:
        tasks = tasks[:LIMIT]
    agent = Agent(
        llm,
        strategies=resolve_strategies(STRATEGIES),
        budget=Budget(llm_calls=12, seconds=TIME_BUDGET),
        use_reference=USE_REFERENCE,
    )
    if USE_REFERENCE:
        print("run4h: oracle = reference (calibration run, not contest-like)", flush=True)
    print(f"run4h: {len(tasks)} tasks, deadline in {SECONDS / 3600:.2f}h", flush=True)
    # Leave room for the last task to finish: stop starting new ones 12 min early.
    summary = evaluate(agent, tasks, NAME, Path("experiments/runs"), deadline=SECONDS - 720)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("\nСтрока для experiments/LOG.md:\n" + log_row(summary), flush=True)


if __name__ == "__main__":
    main()
