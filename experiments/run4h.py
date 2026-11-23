"""Unattended multi-hour benchmark: CodeContests tasks -> agent -> counter-tests.

Differences from `hacker eval`:
- deadline-based: stops before starting a task that would not finish in the remaining time;
- results.json is rewritten after EVERY task (safe to kill at any moment, no data loss);
- keeps the system awake via SetThreadExecutionState (display may turn off);
- makes sure the ollama server is up before starting.

    RUN4H_NAME=e1-local-qwen7b-cc RUN4H_LIMIT=30 RUN4H_SECONDS=13200 python experiments/run4h.py
"""

from __future__ import annotations

import ctypes
import datetime as dt
import json
import os
import subprocess
import threading
import time
import traceback
import urllib.request
from collections import Counter
from pathlib import Path

from hacker.agent import Agent
from hacker.evaluate import grade, log_row
from hacker.llm import LLM
from hacker.strategies.base import Budget
from hacker.task import load_tasks

NAME = os.environ.get("RUN4H_NAME", "e1-local-qwen7b-cc")
LIMIT = int(os.environ.get("RUN4H_LIMIT", "30"))
SECONDS = float(os.environ.get("RUN4H_SECONDS", "13200"))  # default: 3h40m
# Do not start a new task unless at least this much time is left.
TASK_MARGIN = float(os.environ.get("RUN4H_TASK_MARGIN", "12")) * 60

OLLAMA_EXE = r"C:\Users\Артем\AppData\Local\Programs\Ollama\ollama.exe"


def keep_system_awake() -> None:
    """ES_CONTINUOUS | ES_SYSTEM_REQUIRED: no idle sleep while this process lives.

    Display timeout is not touched (screen may turn off). Reverts on process exit;
    critical-battery actions are not overridden.
    """
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001

    def loop() -> None:
        while True:
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
            time.sleep(60)

    threading.Thread(target=loop, daemon=True).start()


def ensure_ollama() -> None:
    try:
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3)
        print("ollama: already up", flush=True)
        return
    except Exception:
        pass
    log = open("experiments/runs/ollama-serve.log", "ab")
    detached = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    subprocess.Popen([OLLAMA_EXE, "serve"], stdout=log, stderr=log, creationflags=detached)
    for _ in range(60):
        time.sleep(2)
        try:
            urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3)
            print("ollama: started", flush=True)
            return
        except Exception:
            pass
    raise RuntimeError("cannot start ollama server")


def build_summary(
    rows: list[dict], tasks_done: int, started: float, agent: Agent, partial: bool
) -> dict:
    llm = agent.llm.stats.as_dict()
    hacked = sum(r["graded"] for r in rows)
    claimed = sum(r["found"] for r in rows)
    by_strategy = Counter(r["strategy"] for r in rows if r["graded"])
    by_label, by_label_hit = Counter(), Counter()
    for r in rows:
        v = r["label"].get("verdict", "?")
        by_label[v] += 1
        by_label_hit[v] += r["graded"]
    return {
        "name": NAME,
        "date": dt.date.today().isoformat(),
        "model": agent.llm.config.model,
        "strategies": agent.order,
        "use_reference": agent.analyzer.use_reference,
        "use_peers": agent.use_peers,
        "tasks": tasks_done,
        "pairs": len(rows),
        "hacked": hacked,
        "hack_rate": round(hacked / len(rows), 3) if rows else 0.0,
        "claimed": claimed,
        "false_claims": claimed - hacked,
        "by_strategy": dict(by_strategy),
        "by_expected_verdict": {k: f"{by_label_hit[k]}/{n}" for k, n in by_label.items()},
        "llm_calls": llm["calls"],
        "llm_tokens": llm["prompt_tokens"] + llm["completion_tokens"],
        "seconds": round(time.perf_counter() - started, 1),
        **({"partial": True} if partial else {}),
    }


def main() -> None:
    keep_system_awake()
    ensure_ollama()
    out = Path("experiments/runs") / NAME
    (out / "answers").mkdir(parents=True, exist_ok=True)
    agent = Agent(LLM.from_env(), budget=Budget(llm_calls=12, seconds=600))
    tasks = load_tasks(Path("data/cc_valid"))[:LIMIT]
    print(f"run4h: {len(tasks)} tasks, deadline in {SECONDS / 3600:.2f}h", flush=True)

    rows: list[dict] = []
    started = time.perf_counter()
    tasks_done = 0
    for task in tasks:
        left = SECONDS - (time.perf_counter() - started)
        if left < TASK_MARGIN:
            print(f"stop: {left / 60:.0f} min left < {TASK_MARGIN / 60:.0f} min margin", flush=True)
            break
        t0 = time.perf_counter()
        try:
            results = agent.solve(task, out_dir=out / "answers")
        except Exception:  # noqa: BLE001 — one broken task must not kill the run
            print(f"!!! task {task.name} crashed:\n{traceback.format_exc()}", flush=True)
            continue
        for r in results:
            row = r.as_dict()
            row["label"] = task.wrong_label(task.root / r.wrong)
            if r.found and r.test is not None:
                try:
                    ok, why = grade(task, task.root / r.wrong, r.test)
                    row["graded"], row["grade_reason"] = ok, why
                except Exception as e:  # noqa: BLE001
                    row["graded"], row["grade_reason"] = False, f"grade error: {e!r}"
            else:
                row["graded"], row["grade_reason"] = False, "no test"
            row["task_seconds"] = round(time.perf_counter() - t0, 1)
            rows.append(row)
        tasks_done += 1
        hacked_now = sum(r["graded"] for r in rows[-len(results) :])
        print(
            f"### TASK {tasks_done}/{len(tasks)} {task.name}: "
            f"+{hacked_now}/{len(results)} graded, total hacked {sum(r['graded'] for r in rows)}, "
            f"task took {time.perf_counter() - t0:.0f}s, "
            f"elapsed {(time.perf_counter() - started) / 60:.0f} min",
            flush=True,
        )
        # incremental checkpoint after every task
        summary = build_summary(rows, tasks_done, started, agent, partial=True)
        (out / "results.json").write_text(
            json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False)
        )

    summary = build_summary(rows, tasks_done, started, agent, partial=False)
    (out / "results.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False)
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("\nСтрока для experiments/LOG.md:\n" + log_row(summary), flush=True)


if __name__ == "__main__":
    main()
