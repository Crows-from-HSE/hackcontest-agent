"""Escalation ladder: what `hacker contest` (and `hacker eval --ladder`) runs on the pairs left.

Each step attacks only the pairs not hacked yet, with tests already rejected excluded. Cheap
strategies first; LLM strategies with more time only for what is left. This is the sequence
that was switched by hand on the online stage (27-28.11, LOG): free → tl/targeted with the
toolkit → diff-gen/direct.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

from hacker.strategies import PRESETS


@dataclass(frozen=True)
class Step:
    strategies: tuple[str, ...]
    seconds: float  # per pair
    llm_calls: int  # per pair


LADDER: tuple[Step, ...] = (
    Step(tuple(PRESETS["free"]), 300.0, 12),
    Step(("tl", "targeted", "stress-more"), 600.0, 8),
    Step(("tl-search", "diff-gen", "direct", "tl", "stress-more"), 900.0, 10),
)


def step_for_round(rnd: int, ladder: tuple[Step, ...] = LADDER) -> Step:
    """Round 1 → the first step; rounds past the ladder repeat its last step."""
    return ladder[min(rnd, len(ladder)) - 1]


def new_generator_for_step(agent, rnd: int) -> None:
    """Steps after the first ask the model for another generator (see Analyzer)."""
    if hasattr(agent, "analyzer"):
        agent.analyzer.generator_variant = max(0, min(rnd, len(LADDER)) - 1)


def step_args(args: argparse.Namespace, step: Step) -> argparse.Namespace:
    """A copy of the CLI arguments with this step's strategies and budgets."""
    out = argparse.Namespace(**vars(args))
    out.strategies = ",".join(step.strategies)
    out.time_budget = step.seconds
    out.llm_budget = step.llm_calls
    return out
