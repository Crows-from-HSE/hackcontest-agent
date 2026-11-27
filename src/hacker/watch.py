"""`hacker watch`: progress of the local `hacker contest` run, refreshed on one screen.

Per task: the analysis step, then every pair — credited by the judge, being searched,
found (by which strategy) and uploaded, or not found. Read from the run's log and the
judge's /api/v1/progress.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

GREEN, RED, YELLOW, DIM, BOLD, CYAN, RESET = (
    "\033[32m",
    "\033[31m",
    "\033[33m",
    "\033[2m",
    "\033[1m",
    "\033[36m",
    "\033[0m",
)
ROUND = re.compile(r"^=== round (\d+): (\d+) pairs left")
STEP = re.compile(
    r"^\[(?P<t>[^\]]+)\] (?P<k>samples|validator|checker|generator|oracle): (?P<v>.*)"
)
PAIR = re.compile(r"^\[(?P<t>[^\]]+)\] wrong_(?P<p>[\w-]+?)\.\w+: (?P<rest>.*)")
DONE = re.compile(r"^(?P<t>\S+): verified (\d+), guesses (\d+), empty (\d+) of (\d+)")
SENT = re.compile(r"^Submitted \S+ \((?P<pairs>[^)]*)\)")


def _latest(pattern: str) -> Path | None:
    found = sorted(Path().glob(pattern), key=lambda p: p.stat().st_mtime)
    return found[-1] if found else None


def parse_log(lines: list[str]) -> dict:
    """State of the current (last) round: analysis steps, pair results, finished tasks."""
    state: dict = {"round": None, "left": None, "steps": {}, "pairs": {}, "done": {}, "sent": set()}
    for line in lines:
        line = line.strip()
        if m := ROUND.match(line):
            state.update(round=int(m[1]), left=int(m[2]), steps={}, pairs={}, done={})
        elif m := STEP.match(line):
            state["steps"].setdefault(m["t"], {})[m["k"]] = m["v"]
        elif m := PAIR.match(line):
            state["pairs"][m["p"]] = m["rest"]
        elif m := DONE.match(line):
            state["done"][m["t"]] = f"подтверждено {m[2]}, догадок {m[3]}, пусто {m[4]}"
        elif m := SENT.match(line):
            state["sent"].update(p.strip() for p in m["pairs"].split(","))
    return state


def _analysis(steps: dict) -> str:
    if not steps:
        return f"{DIM}ждёт очереди{RESET}"
    parts = []
    if "validator" in steps:
        v = steps["validator"]
        parts.append("валидатор " + ("строгий" if "strict=True" in v else "мягкий"))
    if "checker" in steps:
        parts.append("проверщик " + steps["checker"].split()[0])
    if "generator" in steps:
        parts.append("генератор " + ("есть" if steps["generator"].startswith("True") else "нет"))
    if "oracle" in steps:
        parts.append("оракул " + steps["oracle"])
    return ", ".join(parts) if parts else "анализ условия…"


def _pair_line(pair: str, judge, state: dict, task_started: bool) -> str:
    rest = state["pairs"].get(pair)
    sent = f"  {CYAN}→ отправлено{RESET}" if pair in state["sent"] else ""
    verdict = ""
    if judge == "HACKED":
        verdict = f"  {GREEN}судья: засчитан{RESET}"
    elif judge:
        verdict = f"  {RED}судья: не засчитан{RESET}"
    if rest is not None:
        m = re.match(r"HACKED by (\S+) \(([^)]*)\)(?:.*?([\d.]+)s)?", rest)
        if m:
            kind = "догадка" if m[2] == "unverified" else m[2]
            secs = f", {float(m[3]):.0f} с" if m[3] else ""
            return f"   {GREEN}✔{RESET} {pair}  найден: {m[1]} ({kind}{secs}){sent}{verdict}"
        secs = re.search(r"([\d.]+)s$", rest)
        took = f" за {float(secs[1]):.0f} с" if secs else ""
        return f"   {RED}✘{RESET} {pair}  не найден{took}{verdict}"
    if judge == "HACKED":
        return f"   {DIM}✔ {pair}  засчитан судьёй раньше{RESET}"
    if task_started:
        return f"   {YELLOW}…{RESET} {pair}  ищет{verdict}"
    return f"   {DIM}· {pair}  в очереди{RESET}{verdict}"


def render(progress: dict, mine: set[str], state: dict, ledger: dict | None) -> str:
    results = progress.get("results") or {}
    lines = [f"{BOLD}Локальный прогон{RESET}  {time.strftime('%H:%M:%S')}"]
    if state["round"] is not None:
        lines.append(f"Раунд {state['round']}: пар в работе в начале раунда — {state['left']}")
    groups = sorted(mine or {p.split("-")[0] for p in results}, key=int)
    for g in groups:
        pairs = sorted(
            (p for p in results if p.split("-")[0] == g), key=lambda p: int(p.split("-")[1])
        )
        steps = state["steps"].get(g, {})
        head = (
            f"{GREEN}готово{RESET}: {state['done'][g]}" if g in state["done"] else _analysis(steps)
        )
        credited = sum(results[p] == "HACKED" for p in pairs)
        lines += ["", f"{BOLD}Задача {g}{RESET}  [{credited}/{len(pairs)} у судьи]  {head}"]
        lines += [_pair_line(p, results[p], state, bool(steps)) for p in pairs]
    total = sum(v == "HACKED" for v in results.values())
    ours = [p for p in results if p.split("-")[0] in mine]
    summary = f"Команда: {BOLD}{total}{RESET} из {len(results)}"
    if ours:
        summary += (
            f"   наши: {BOLD}{sum(results[p] == 'HACKED' for p in ours)}{RESET} из {len(ours)}"
        )
    summary += f"   в очереди судьи: {len(progress.get('pending_submissions') or [])}"
    lines += ["", summary]
    if ledger is not None:
        lines.append(
            f"Отправлено этой машиной: {ledger.get('uploads', 0)} посылок из 1000, "
            f"{ledger.get('bytes', 0) / 2**20:.1f} МБ из 64"
        )
    return "\n".join(lines)


def watch(mine: set[str], every: float, log: Path | None) -> None:
    from hacker.contest_api import ContestAPI, ContestError

    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    api = ContestAPI.from_env()
    while True:
        log_path = log or _latest("experiments/runs/contest-*.log")
        ledger_path = _latest("data/contest/*/submitted.json")
        lines = (
            log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            if log_path is not None and log_path.exists()
            else []
        )
        ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path else None
        try:
            screen = render(api.progress(), mine, parse_log(lines), ledger)
        except ContestError as e:
            screen = f"судья недоступен: {e}"
        footer = f"\n\n{DIM}лог: {log_path}   обновление каждые {every:g} с, Ctrl+C — выход{RESET}"
        print("\033[2J\033[H" + screen + footer, flush=True)
        if every <= 0:
            return
        time.sleep(every)
