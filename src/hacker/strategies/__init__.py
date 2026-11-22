"""Candidate generation strategies.

A strategy gets a `Session` (task context + one wrong solution + budget) and calls
`session.check(test, origin)` for every candidate; it stops as soon as `session.found`.
Order is cheap → expensive (research/prompt-recipes.md, «Порядок вызовов»):

    samples   statement examples                         0 LLM calls
    stress    generator tiny/small/edge vs oracle        0 extra LLM calls (generator is shared)
    mutate    structure-preserving mutations of samples  0 LLM calls
    targeted  attacks chosen by static analysis          1 call per detected pattern
    direct    bug hypothesis → test program, feedback    1–3 calls
    tl        worst-case input for the time limit       1 call
    max       generator "max" profile (TL/RE)            0 extra LLM calls
"""

from __future__ import annotations

from hacker.strategies.base import Session, Strategy
from hacker.strategies.basic import MaxStress, Mutate, Samples, Stress
from hacker.strategies.llm import Direct, Naive, Targeted, TimeLimit

ALL: dict[str, type[Strategy]] = {
    "samples": Samples,
    "stress": Stress,
    "mutate": Mutate,
    "targeted": Targeted,
    "direct": Direct,
    "tl": TimeLimit,
    "max": MaxStress,
    "naive": Naive,  # baseline only, not in the default order
}
DEFAULT_ORDER = ["samples", "stress", "mutate", "targeted", "direct", "tl", "max"]

__all__ = ["ALL", "DEFAULT_ORDER", "Session", "Strategy"]
