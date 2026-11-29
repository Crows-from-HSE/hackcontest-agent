"""The wall-clock budget of one run (closed testing, 29.11: 30 minutes for all tasks of a
launch, 6 minutes for one task; the harness is killed past the limit).

Everything that can wait is cut to it: the ladder steps get a share of the time left, every
LLM call ends by `end` (LLM.hard_deadline), no round starts without enough time, and a
watchdog stops the solutions shortly before the hard limit. Tests are uploaded as soon as a
pair is done, so what was found before the limit is already submitted.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable

# Shares of the time left that rounds 1, 2, 3+ may use; the rest stays for later rounds.
ROUND_SHARE = {1: 0.45, 2: 0.6}
# A short run (one task in 6 minutes): later rounds cost a verdict wait and a new analysis,
# so the first round gets almost everything.
SHORT_RUN_MINUTES = 10.0
SHORT_ROUND_SHARE = {1: 0.8, 2: 0.9}
ANALYSIS_SECONDS = 75.0  # per task and round: spec, validator, checker, generator (LLM)
MIN_ROUND_SECONDS = 60.0  # do not start a round with less time left than this


class Timebox:
    def __init__(self, minutes: float, margin: float = 45.0):
        self.started = time.perf_counter()
        self.minutes = minutes
        self.hard = self.started + minutes * 60.0
        self.end = self.hard - margin

    def left(self) -> float:
        return self.end - time.perf_counter()

    def can_start_round(self) -> bool:
        return self.left() >= MIN_ROUND_SECONDS

    def pair_seconds(self, rnd: int, nominal: float, waves: int = 1) -> float:
        """Seconds per pair for round `rnd`: its share of the time left, split over `waves`
        groups of tasks run one after another, minus the task analysis; at most `nominal`."""
        shares = SHORT_ROUND_SHARE if self.minutes <= SHORT_RUN_MINUTES else ROUND_SHARE
        share = shares.get(rnd, 1.0)
        per = self.left() * share / max(1, waves) - ANALYSIS_SECONDS
        return max(20.0, min(nominal, per))

    def watchdog(self, on_expire: Callable[[], None], before: float = 10.0) -> threading.Timer:
        """Call `on_expire` `before` seconds ahead of the hard limit (daemon timer)."""
        delay = max(1.0, self.hard - time.perf_counter() - before)
        timer = threading.Timer(delay, on_expire)
        timer.daemon = True
        timer.start()
        return timer


def waves(tasks: int, parallel: int) -> int:
    return max(1, math.ceil(tasks / max(1, parallel)))
