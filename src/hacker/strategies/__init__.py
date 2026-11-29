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
    ref-values  integers the Python reference computes, in place of sample numbers  0 calls
    diff-gen  brute + wrong side by side → generator of the suspicious family,
              60 seeds against the oracle                1–2 calls (alone: 117/125 hard-25,
              direct alone 98/125, LOG №26–27)
    targeted  attacks chosen by static analysis          1 call per detected pattern
    direct    bug hypothesis → test program, feedback    1–3 calls
    tl        worst-case input for the time limit       1 call
    max       generator "max" profile (TL/RE)            0 extra LLM calls
    stress-more  stress past 60 seeds until the budget ends  0 LLM calls

Free strategies ahead of an LLM one stop at (1 - Budget.llm_reserve) of the pair budget,
so the LLM strategies always get their turn (#75).
"""

from __future__ import annotations

from hacker.strategies.base import Session, Strategy
from hacker.strategies.basic import (
    MaxStress,
    Mutate,
    RefValues,
    Samples,
    SlowProbe,
    Stress,
    StressMore,
)
from hacker.strategies.llm import DiffGen, Direct, Naive, Targeted, TimeLimit, TimeLimitSearch

ALL: dict[str, type[Strategy]] = {
    "samples": Samples,
    "slow-probe": SlowProbe,
    "stress": Stress,
    "mutate": Mutate,
    "ref-values": RefValues,
    "targeted": Targeted,
    "direct": Direct,
    "diff-gen": DiffGen,
    "tl": TimeLimit,
    "tl-search": TimeLimitSearch,
    "max": MaxStress,
    "stress-more": StressMore,
    "naive": Naive,  # baseline only, not in the default order
}
# diff-gen after mutate, not before: on a local 7B a call takes minutes, and mutate gives
# half of its hacks (LOG №8).
DEFAULT_ORDER = [
    "samples",
    "stress",
    "slow-probe",
    "mutate",
    "ref-values",
    "diff-gen",
    "targeted",
    "direct",
    "tl",
    "max",
    "stress-more",
]
PRESETS = {
    # No LLM calls per pair: on qwen 7B every graded hack came from these (LOG №8),
    # while targeted/direct/tl spent 102 calls for nothing.
    # "max" right after the samples: 4 inputs, and a slow wrong solution can spend the whole
    # budget on small stress tests first (28.11, wrong_9-3: 0.75 s per run, 106 runs in 300 s,
    # no max input ever ran).
    "free": ["samples", "max", "stress", "slow-probe", "mutate", "ref-values", "stress-more"],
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
