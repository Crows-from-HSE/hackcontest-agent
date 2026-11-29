"""The look of `hacker run`: the team banner at start and, with `--pretty`, a live board.

The board is built from the same lines the two `hacker contest` processes print (they are still
written to the logs unchanged) plus the judge's progress, polled every 15 s. It needs `rich`;
without it `hacker run` prints the plain lines as before.
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field

CROWS = r"""
 ██████╗██████╗  ██████╗ ██╗    ██╗███████╗
██╔════╝██╔══██╗██╔═══██╗██║    ██║██╔════╝
██║     ██████╔╝██║   ██║██║ █╗ ██║███████╗
██║     ██╔══██╗██║   ██║██║███╗██║╚════██║
╚██████╗██║  ██║╚██████╔╝╚███╔███╔╝███████║
 ╚═════╝╚═╝  ╚═╝ ╚═════╝  ╚══╝╚══╝ ╚══════╝
""".strip("\n").splitlines()

CROW = r"""
        ▄▄▄▄
     ▄███████▄
◄▄▄▄██● ███████▌
     ▀█████████▙▄▄
       ▐██████████▀
        ▀█▀▀▀█▀
         ▌    ▌
""".strip("\n").splitlines()

SUBTITLE = "hackcontest agent · counter-tests by the agent · start hacking"


def banner_lines() -> list[tuple[str, str]]:
    """(crow part, letters part) per line, the crow centred against the letters."""
    pad = (len(CROW) - len(CROWS)) // 2
    rows = []
    for i, crow in enumerate(CROW):
        j = i - pad
        rows.append((crow, CROWS[j] if 0 <= j < len(CROWS) else ""))
    return rows


def print_banner(console=None) -> None:
    width = max(len(c) for c in CROW) + 3
    if console is None:
        for crow, letters in banner_lines():
            print(crow.ljust(width) + letters)
        print(SUBTITLE + "\n", flush=True)
        return
    from rich.text import Text

    for crow, letters in banner_lines():
        line = Text(crow.ljust(width), style="bold grey70")
        line.append(letters, style="bold bright_cyan")
        console.print(line)
    console.print(Text(SUBTITLE, style="italic grey62"))
    console.print()


# --- the live board -----------------------------------------------------------------------

_FOUND = re.compile(r"\[(\w+)\] wrong_([\w-]+)\.\w+: HACKED by (\S+) \((\S+)\)")
_MISS = re.compile(r"\[(\w+)\] wrong_([\w-]+)\.\w+: not hacked")
_SENT = re.compile(r"Submitted \S+ \(([\w-]+)\)")
_PREPARED = re.compile(r"Prepared \S+ \(([\w-]+)\)")
_TASK = re.compile(r"^task (\w+): (\d+) solutions")
_ROUND = re.compile(r"=== round (\d+): (\d+) pairs left")
_INVALID = re.compile(r"judge: INVALID_TEST on ([\w\-, ]+?) —")

# state → (glyph, style, label); later states win over earlier ones
STATES = {
    "wait": ("·", "grey50", "working"),
    "miss": ("✗", "red", "missed"),
    "guess": ("?", "yellow", "guess"),
    "found": ("✓", "green", "found"),
    "sent": ("↑", "cyan", "sent"),
    "invalid": ("!", "magenta", "invalid"),
    "hacked": ("★", "bold bright_green", "hacked"),
}
_RANK = {s: i for i, s in enumerate(STATES)}


@dataclass
class Pair:
    pair: str
    state: str = "wait"
    by: str = ""
    verified: bool = False  # proven locally (not a fallback guess)


@dataclass
class Board:
    limit: float  # seconds
    started: float = field(default_factory=time.monotonic)
    tasks: dict[str, list[str]] = field(default_factory=dict)
    pairs: dict[str, Pair] = field(default_factory=dict)
    modes: dict[str, str] = field(default_factory=dict)
    events: list[str] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def _set(self, pair: str, state: str, by: str = "") -> bool:
        """Move `pair` to `state` unless it is already further; True if it moved."""
        p = self.pairs.setdefault(pair, Pair(pair))
        if _RANK[state] >= _RANK[p.state] or p.state == "miss":
            p.state, p.by = state, by or p.by
            return True
        return False

    def feed(self, mode: str, line: str) -> None:
        with self.lock:
            if m := _TASK.match(line):
                group, n = m.group(1), int(m.group(2))
                self.tasks.setdefault(group, [f"{group}-{i}" for i in range(1, n + 1)])
            if m := _ROUND.search(line):
                self.modes[mode] = f"round {m.group(1)}, {m.group(2)} pairs left"
            if "all pairs are hacked" in line:
                self.modes[mode] = "done: all pairs hacked"
            for m in _FOUND.finditer(line):
                how, verdict = m.group(3), m.group(4)
                state = "guess" if verdict == "unverified" else "found"
                if self._set(m.group(2), state, f"{how} ({verdict})"):
                    self.events.append(f"[{mode}] {m.group(2)}: {how} ({verdict})")
                if state == "found":
                    self.pairs[m.group(2)].verified = True
            for m in _MISS.finditer(line):
                self._set(m.group(2), "miss")
            for m in _SENT.finditer(line):
                if self._set(m.group(1), "sent"):
                    self.events.append(f"[{mode}] {m.group(1)}: sent to the judge")
            for m in _PREPARED.finditer(line):
                self._set(m.group(1), "sent")
            if m := _INVALID.search(line):
                for pair in m.group(1).replace(" ", "").split(","):
                    self._set(pair, "invalid")
            del self.events[:-6]

    def judge(self, results: dict) -> None:
        with self.lock:
            for pair, verdict in (results or {}).items():
                if verdict == "HACKED":
                    self._set(pair, "hacked")

    def render(self):
        from rich.console import Group
        from rich.panel import Panel
        from rich.progress_bar import ProgressBar
        from rich.table import Table
        from rich.text import Text

        with self.lock:
            elapsed = time.monotonic() - self.started
            table = Table(expand=True, box=None, padding=(0, 1))
            table.add_column("task", style="bold", width=6)
            table.add_column("pairs")
            table.add_column("judge", justify="right", width=7)
            table.add_column("last", style="grey62", overflow="ellipsis", no_wrap=True)
            total = hacked = 0
            for group in sorted(self.tasks, key=lambda g: (len(g), g)):
                chips = Text()
                last = ""
                won = 0
                for pair in self.tasks[group]:
                    p = self.pairs.get(pair, Pair(pair))
                    glyph, style, _ = STATES[p.state]
                    chips.append(f" {glyph} {pair.split('-')[-1]} ", style=style)
                    won += p.state == "hacked"
                    last = p.by or last
                total += len(self.tasks[group])
                hacked += won
                table.add_row(group, chips, f"{won}/{len(self.tasks[group])}", last)
            bar = ProgressBar(
                total=self.limit,
                completed=min(elapsed, self.limit),
                width=40,
                complete_style="bright_cyan",
                finished_style="bright_green",
            )
            head = Text.assemble(
                ("time ", "grey62"),
                (f"{elapsed / 60:4.1f}", "bold"),
                (f" / {self.limit / 60:.0f} min   ", "grey62"),
                ("judge ", "grey62"),
                (f"{hacked}/{total} HACKED", "bold bright_green"),
            )
            modes = Text("   ".join(f"{m}: {s}" for m, s in sorted(self.modes.items())), "grey70")
            legend = Text("   ".join(f"{g} {lbl}" for g, _, lbl in STATES.values()), "grey50")
            events = Text("\n".join(self.events[-5:]), "grey70")
            return Panel(
                Group(head, bar, Text(), table, Text(), modes, events, legend),
                title="[bold bright_cyan]CROWS[/] · hacker run",
                border_style="cyan",
            )
