"""Strategies that need no LLM calls of their own."""

from __future__ import annotations

import json
import random
import re
import threading
from collections.abc import Iterator
from pathlib import Path

from hacker.runner import PYTHON, run_command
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


class StressMore(Stress):
    """Stress past the first 60 seeds per profile, until the pair budget runs out.

    Last in the order: the other strategies get their turn first. Contest 27.11: pairs
    stopped after ~180 tests in 25-60 s of a 300 s budget, and wrong_6-1 first fails on
    the 90th test of the very same "small" profile.
    """

    name = "stress-more"

    def __init__(self, first: int = 61, last: int = 20000, profiles=("tiny", "small", "edge")):
        super().__init__(last, profiles)
        self.first = first

    def run(self, s: Session) -> None:
        ctx = s.ctx
        if ctx.generator is None:
            return
        profiles = tuple(self.profiles)
        # The reference is exact at any size, so maximum inputs are fair stress too
        # (27.11, wrong_6-1: 15 of 2000 "max" inputs fail, 0 of 3000 "small" ones).
        if ctx.oracle_is_reference and (not ctx.gen_profiles or "max" in ctx.gen_profiles):
            profiles += ("max",)
        for seed in range(self.first, self.seeds + 1):
            for profile in profiles:
                s.check(ctx.generate(seed, profile), f"{self.name}:{profile}")
                if s.out_of_budget() or s.found is not None:
                    return


class SlowProbe:
    """Early, cheap TL probe: a couple of maximum inputs from the generator.

    TL attacks used to sit at the end of the queue and almost never ran (v3 hard-25: 2 `tl`
    and 8 `max` attempts vs 2628 stress). Here a max input is judged right after stress
    (a crash/TL counts with the usual sanity checks). If the solution is not caught but is
    much slower than its peers on the same input, it is marked as a slow suspect: more max
    inputs are tried and the LLM TL attack is moved forward with the measured times.
    """

    name = "slow-probe"

    def __init__(self, seeds: int = 2, extra: int = 4, ratio: float = 3.0, tl_share: float = 0.3):
        self.seeds = seeds
        self.extra = extra
        self.ratio = ratio
        self.tl_share = tl_share

    def run(self, s: Session) -> None:
        ctx = s.ctx
        if ctx.generator is None or (ctx.gen_profiles and "max" not in ctx.gen_profiles):
            return
        tl = ctx.task.time_limit
        for seed in range(1, self.seeds + 1):
            test = ctx.generate(2000 + seed, "max")
            res = s.check(test, self.name, trust_crash=True)
            if s.out_of_budget() or res is None or res.wrong is None or not res.wrong.ok:
                continue
            spent = res.wrong.time
            if spent < self.tl_share * tl or not s.peers:
                continue  # fast enough: not worth timing the peers
            times = sorted(r.time for r in s.peer_runs(test) if r.ok)
            if not times:
                continue
            median = times[len(times) // 2]
            if spent >= self.ratio * median:
                s.slow_hint = (spent, median, len(test))
                for extra in range(self.extra):
                    s.check(
                        ctx.generate(3000 + extra, "max"), f"{self.name}:more", trust_crash=True
                    )
                    if s.out_of_budget():
                        return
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
            test = s.ctx.generate(1000 + seed, "max")
            s.check(test, self.name)
            if s.found is not None or s.out_of_budget():
                return
            # The same maximum input with every long array reshaped: random max arrays
            # almost never hit the worst case of recursion on the maximum, quicksort pivots
            # or two pointers (29.11, finals task 5). The validator filters invalid shapes.
            for shape, variant in array_shapes(test):
                s.check(variant, f"{self.name}:{shape}")
                if s.found is not None or s.out_of_budget():
                    return


_INT = re.compile(r"-?\d+")
ARRAY_MIN_LEN = 8


def array_shapes(test: str | None) -> list[tuple[str, str]]:
    """(shape, input): every line of at least ARRAY_MIN_LEN integers sorted ascending,
    descending, or set to its maximum; the other lines are kept. Task-agnostic."""
    if not test:
        return []
    lines = test.rstrip("\n").split("\n")
    arrays = []
    for i, line in enumerate(lines):
        toks = line.split()
        if len(toks) >= ARRAY_MIN_LEN and all(_INT.fullmatch(t) for t in toks):
            arrays.append(i)
    if not arrays:
        return []
    out = []
    for shape in ("sorted", "sorted-desc", "equal"):
        new = list(lines)
        for i in arrays:
            vals = [int(t) for t in lines[i].split()]
            if shape == "sorted":
                vals.sort()
            elif shape == "sorted-desc":
                vals.sort(reverse=True)
            else:
                vals = [max(vals)] * len(vals)
            new[i] = " ".join(map(str, vals))
        out.append((shape, "\n".join(new) + "\n"))
    return out


_MAGNITUDE = re.compile(r"10\s*\^\s*\{?\s*(\d+)\s*\}?|(\d+)\s*[⋅·*]\s*10\s*\^\s*\{?\s*(\d+)")


def boundary_values(statement: str) -> list[int]:
    """Numbers that look like constraint bounds: 10^k, c·10^k, and their ±1 neighbours."""
    vals: set[int] = {0, 1, 2}
    for m in _MAGNITUDE.finditer(statement):
        if m.group(1):
            v = 10 ** int(m.group(1))
        else:
            v = int(m.group(2)) * 10 ** int(m.group(3))
        if v <= 10**19:
            vals.update({v, v - 1, -v})
    return sorted(vals)


def mutate_line(tokens: list[str], rng: random.Random) -> list[str]:
    """Whole-array mutations that classic bugs are sensitive to: sorted / reverse-sorted
    order (quicksort worst case, wrong two-pointer direction), reversal, all elements equal
    (ties, duplicates), extremes swapped to the ends. Keeps the length and the values."""
    values = [int(t) for t in tokens]
    op = rng.randrange(5)
    if op == 0:
        values.sort()
    elif op == 1:
        values.sort(reverse=True)
    elif op == 2:
        values.reverse()
    elif op == 3:
        values = [rng.choice(values)] * len(values)
    else:
        lo, hi = values.index(min(values)), values.index(max(values))
        values[0], values[lo] = values[lo], values[0]
        hi = values.index(max(values))
        values[-1], values[hi] = values[hi], values[-1]
    return [str(v) for v in values]


def mutate(test: str, rng: random.Random, bounds: list[int]) -> str:
    """Structure-preserving mutation: change 1–3 tokens, or reorder a whole line of numbers;
    the line/token layout is kept."""
    lines = [ln.split(" ") for ln in test.rstrip("\n").split("\n")]
    cells = [(i, j) for i, ln in enumerate(lines) for j, tok in enumerate(ln) if tok]
    if not cells:
        return test
    arrays = [
        i for i, ln in enumerate(lines) if len(ln) >= 3 and all(_INT.fullmatch(t) for t in ln)
    ]
    if arrays and rng.random() < 0.3:
        i = rng.choice(arrays)
        lines[i] = mutate_line(lines[i], rng)
        return "\n".join(" ".join(ln) for ln in lines) + "\n"
    ints = [(i, j) for i, j in cells if _INT.fullmatch(lines[i][j])]
    for _ in range(rng.randint(1, 3)):
        i, j = rng.choice(cells)
        tok = lines[i][j]
        if _INT.fullmatch(tok):
            v = int(tok)
            choices = [
                v + 1,
                v - 1,
                v * 2,
                v // 2,
                -v,
                rng.choice(bounds),
                rng.randint(0, max(1, abs(v)) * 2),
            ]
            if len(ints) > 1 and rng.random() < 0.3:
                # Another value of the same test ±1: breaks relations between fields that
                # the statement does not require (28.11, wrong_1-5: no check of N2 > M,
                # the model's generator always kept N2 <= M; "89 20 41 1 21" hacks it).
                oi, oj = rng.choice([c for c in ints if c != (i, j)])
                other = int(lines[oi][oj])
                choices = [other, other + 1, other - 1]
            lines[i][j] = str(rng.choice(choices))
        elif set(tok) <= {"0", "1"} and len(tok) > 1:
            chars = list(tok)
            op = rng.randrange(4)
            if op == 0:
                k = rng.randrange(len(chars))
                chars[k] = "1" if chars[k] == "0" else "0"
            elif op == 1:
                chars = ["1"] * len(chars)
            elif op == 2:
                chars = ["0"] * len(chars)
            else:
                rng.shuffle(chars)
            lines[i][j] = "".join(chars)
        elif tok.isalpha() and len(tok) > 1:
            chars = list(tok)
            op = rng.randrange(3)
            if op == 0:
                chars = [chars[0]] * len(chars)
            elif op == 1:
                chars.reverse()
            else:
                k = rng.randrange(len(chars))
                chars[k] = rng.choice(tok)
            lines[i][j] = "".join(chars)
    return "\n".join(" ".join(ln) for ln in lines) + "\n"


class Mutate:
    """LLM-free fuzzing of the statement samples; the validator filters broken mutants.

    Works even when the model failed to write a generator. Only runs with a validator that
    accepts the samples, otherwise mutants could violate the constraints unnoticed.
    """

    name = "mutate"

    def __init__(self, rounds: int = 150, seed: int = 12345):
        self.rounds = rounds
        self.seed = seed

    def run(self, s: Session) -> None:
        if not s.ctx.samples or not s.ctx.validator_trusted:
            return
        rng = random.Random(self.seed)
        bounds = boundary_values(s.ctx.task.statement)
        pool = [inp for inp, _ in s.ctx.samples]
        for _ in range(self.rounds):
            base = rng.choice(pool)
            cand = mutate(base, rng, bounds)
            res = s.check(cand, self.name)
            if res is not None and res.valid:
                pool.append(cand)  # grow from valid mutants, like a fuzzing corpus
                if len(pool) > 50:
                    pool.pop(rng.randrange(len(s.ctx.samples), len(pool)))
            if s.out_of_budget():
                return


_TRACE = Path(__file__).resolve().parents[1] / "value_trace.py"
_TRACE_LOCK = threading.Lock()
_TRACE_SECONDS = 30.0


def reference_values(ctx) -> list[str]:
    """Integers the Python reference computes on the samples (value_trace.py), once per
    task: the 5 pairs share them. Empty for other languages or if tracing fails."""
    with _TRACE_LOCK:
        if ctx.ref_values is not None:
            return ctx.ref_values
        values: dict[str, None] = {}
        ref = ctx.task.reference
        if ref is not None and ref.suffix == ".py":
            from hacker.value_trace import MARKER

            for inp, _ in ctx.samples[:2]:
                res = run_command([PYTHON, str(_TRACE), str(ref.resolve())], inp, _TRACE_SECONDS)
                _, sep, tail = res.stdout.rpartition(MARKER)
                if not sep:
                    continue
                try:
                    values.update(dict.fromkeys(json.loads(tail)))
                except ValueError:
                    continue
        ctx.ref_values = list(values)
        return ctx.ref_values


def substituted(bases: list[str], values: list[str]) -> Iterator[str]:
    """Each value (then value ± 1) in place of each integer token of each base test."""
    spans = [(b, [m.span() for m in _INT.finditer(b)]) for b in bases]
    for delta in (0, 1, -1):
        for v in values:
            text = str(int(v) + delta) if delta else v
            for base, tokens in spans:
                for lo, hi in tokens:
                    yield base[:lo] + text + base[hi:]


class RefValues:
    """The reference's own values as inputs: a wrong solution often knows only part of the
    special values of a task (a table of the first 10 000 Fibonacci numbers where the
    reference computes all up to 5000 digits — wrong_9-4) and fails exactly on them.

    The Python reference runs under sys.settrace on the samples (value_trace.py); each
    collected integer, largest first, replaces each number of a sample; the validator
    filters what breaks the constraints. Idea from team hex's kontra (28.11), our code."""

    name = "ref-values"

    def __init__(self, max_candidates: int = 600, share: float = 0.2):
        self.max_candidates = max_candidates
        # A slow wrong solution (0.75 s per run, wrong_9-3) must not spend the pair's budget
        # here: 400 candidates took 283 of 300 s.
        self.share = share

    def run(self, s: Session) -> None:
        ctx = s.ctx
        if not ctx.oracle_is_reference or not ctx.samples or not ctx.validator_trusted:
            return
        values = reference_values(ctx)
        if not values:
            return
        stop_at = s.elapsed() + self.share * s.budget.seconds
        bases = [inp for inp, _ in ctx.samples[:3]]
        for n, cand in enumerate(substituted(bases, values), 1):
            s.check(cand, self.name)
            if (
                s.found is not None
                or s.out_of_budget()
                or n >= self.max_candidates
                or s.elapsed() > stop_at
            ):
                return
