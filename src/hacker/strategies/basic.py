"""Strategies that need no LLM calls of their own."""

from __future__ import annotations

from hacker.strategies.base import Session


class Samples:
    name = "samples"

    def run(self, s: Session) -> None:
        for inp, _ in s.ctx.samples:
            s.check(inp, self.name)
            if s.out_of_budget():
                return


class Stress:
    """Random small tests from the shared generator against the oracle."""

    name = "stress"

    def __init__(self, seeds_per_profile: int = 60, profiles=("tiny", "small", "edge")):
        self.seeds = seeds_per_profile
        self.profiles = profiles

    def run(self, s: Session) -> None:
        if s.ctx.generator is None:
            return
        # Interleave profiles so that a budget cut still covers all of them.
        for seed in range(1, self.seeds + 1):
            for profile in self.profiles:
                s.check(s.ctx.generate(seed, profile), f"{self.name}:{profile}")
                if s.out_of_budget():
                    return


class MaxStress:
    """Generator's "max" profile: aimed at TL / RE (a crash counts without the oracle)."""

    name = "max"

    def __init__(self, seeds: int = 4):
        self.seeds = seeds

    def run(self, s: Session) -> None:
        if s.ctx.generator is None:
            return
        for seed in range(1, self.seeds + 1):
            s.check(s.ctx.generate(1000 + seed, "max"), self.name)
            if s.out_of_budget():
                return
