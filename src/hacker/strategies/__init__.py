"""Candidate generation strategies.

A strategy gets a `Session` (task context + one wrong solution + budget) and calls
`session.check(test, origin)` for every candidate; it stops as soon as `session.found`.
Order is cheap → expensive (research/prompt-recipes.md, «Порядок вызовов»):

    samples   statement examples                         0 LLM calls
    stress    generator tiny/small/edge vs oracle        0 extra LLM calls (generator is shared)
    slow-probe  2 max inputs; much slower than peers → TL attack moves forward   0 LLM calls
              (after stress: generated max inputs are less reliable — GLM 1551_C/wrong_4 got a
              TL on an invalid max input before stress could find the real WA)
    mutate    structure-preserving mutations of samples  0 LLM calls
    targeted  attacks chosen by static analysis          1 call per detected pattern
    direct    bug hypothesis → test program, feedback    1–3 calls
    tl        worst-case input for the time limit       1 call
    max       generator "max" profile (TL/RE)            0 extra LLM calls
"""

from __future__ import annotations

from hacker.strategies.base import Session, Strategy
from hacker.strategies.basic import MaxStress, Mutate, Samples, SlowProbe, Stress
from hacker.strategies.llm import DiffGen, Direct, Naive, Targeted, TimeLimit

ALL: dict[str, type[Strategy]] = {
    "samples": Samples,
    "slow-probe": SlowProbe,
    "stress": Stress,
    "mutate": Mutate,
    "targeted": Targeted,
    "direct": Direct,
    "diff-gen": DiffGen,
    "tl": TimeLimit,
    "max": MaxStress,
    "naive": Naive,  # baseline only, not in the default order
}
DEFAULT_ORDER = ["samples", "stress", "slow-probe", "mutate", "targeted", "direct", "tl", "max"]
PRESETS = {
    # No LLM calls per pair: on qwen 7B every graded hack came from these (LOG №8),
    # while targeted/direct/tl spent 102 calls for nothing.
    "free": ["samples", "stress", "slow-probe", "mutate", "max"],
    "default": DEFAULT_ORDER,
}


def resolve_strategies(spec: str | None) -> list[str] | None:
    """ "a,b,c" or a preset name ("free", "default") → list; empty → None (default order)."""
    if not spec:
        return None
    if spec in PRESETS:
        return list(PRESETS[spec])
    return [x.strip() for x in spec.split(",") if x.strip()]


__all__ = ["ALL", "DEFAULT_ORDER", "PRESETS", "Session", "Strategy", "resolve_strategies"]
