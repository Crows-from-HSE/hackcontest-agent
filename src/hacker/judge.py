"""Check whether a candidate input is a valid counter-test.

A counter-test counts when:
1. it satisfies the problem constraints (validator);
2. the reference solution handles it correctly;
3. the wrong solution fails on it (WA, RE or TL).

The "reference" is anything implementing `Oracle`: a real reference solution, or a
`ConsensusOracle` over several brute-force solutions when the organizers give no reference.
"""

from __future__ import annotations

import math
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from hacker.runner import RunResult, Solution, Verdict

Validator = Callable[[str], bool]
Checker = Callable[[str, str, str], bool]  # (input, expected, actual) -> correct?


class Oracle(Protocol):
    name: str

    def run(self, stdin: str, time_limit: float) -> RunResult: ...


_CASELESS = {"yes", "no"}


def tokens_equal(_input: str, expected: str, actual: str) -> bool:
    """Default checker: whitespace-separated tokens; YES/Yes/yes are equal, as on Codeforces."""
    exp, act = expected.split(), actual.split()
    if exp == act:
        return True
    if len(exp) != len(act):
        return False
    return all(
        e == a or (e.lower() == a.lower() and e.lower() in _CASELESS)
        for e, a in zip(exp, act, strict=True)
    )


def float_checker(eps: float = 1e-6) -> Checker:
    """Tokens equal, numbers compared with absolute/relative tolerance `eps`."""

    def check(_input: str, expected: str, actual: str) -> bool:
        exp, act = expected.split(), actual.split()
        if len(exp) != len(act):
            return False
        for e, a in zip(exp, act, strict=True):
            if e == a:
                continue
            try:
                fe, fa = float(e), float(a)
            except ValueError:
                return False
            if not (math.isfinite(fe) and math.isfinite(fa)):
                return False
            if abs(fe - fa) > eps * max(1.0, abs(fe)):
                return False
        return True

    return check


class ExternalChecker:
    """testlib-style checker program: `checker <input> <output> <answer>`, exit 0 = accepted."""

    def __init__(self, solution: Solution, time_limit: float = 10.0):
        self.solution = solution
        self.time_limit = time_limit

    def __call__(self, test: str, expected: str, actual: str) -> bool:
        with tempfile.TemporaryDirectory(prefix="chk_") as d:
            paths = []
            for name, content in (("input", test), ("output", actual), ("answer", expected)):
                p = Path(d) / name
                p.write_text(content, encoding="utf-8")
                paths.append(str(p))
            res = self.solution.run("", self.time_limit, args=paths)
        return res.ok


def program_validator(solution: Solution, time_limit: float = 10.0) -> Validator:
    """Validator program: reads the test from stdin, exit code 0 means the test is valid."""

    def validate(test: str) -> bool:
        return solution.run(test, time_limit).ok

    return validate


class SafeChecker:
    """Wrap a generated checker: if it rejects the expected answer against itself, the checker
    is broken on this input, so we accept (no WA claim) instead of trusting it."""

    def __init__(self, inner: Checker):
        self.inner = inner

    def __call__(self, test: str, expected: str, actual: str) -> bool:
        if not self.inner(test, expected, expected):
            return True
        return self.inner(test, expected, actual)


class ConsensusOracle:
    """Expected output = the agreed output of several independent solutions.

    Any failure or disagreement makes the oracle refuse (verdict RE with an explanation),
    so the candidate is not counted: a false counter-test costs more than a missed one.
    """

    def __init__(self, solutions: Sequence[Solution], checker: Checker = tokens_equal):
        if not solutions:
            raise ValueError("ConsensusOracle needs at least one solution")
        self.solutions = list(solutions)
        self.checker = checker
        self.name = "consensus(" + ",".join(s.name for s in self.solutions) + ")"

    def run(self, stdin: str, time_limit: float) -> RunResult:
        first: RunResult | None = None
        for sol in self.solutions:
            res = sol.run(stdin, time_limit)
            if not res.ok:
                return RunResult(res.verdict, stderr=f"{sol.name}: {res.verdict}", time=res.time)
            if first is None:
                first = res
            elif not self.checker(stdin, first.stdout, res.stdout):
                return RunResult(Verdict.RE, stderr=f"oracle disagreement on {sol.name}")
        assert first is not None
        return first


class PeerOracle:
    """Expected output = the unanimous output of the OTHER wrong solutions of the task.

    Every wrong solution fails only on some inputs, so on a random input the peers usually
    agree. We require at least `min_agree` peers to finish and all finished peers to agree;
    a peer that crashes or times out is ignored (it is wrong there). Any split → refuse.
    Peers are usually fast, so this oracle also works on big tests where a brute force can't.
    """

    def __init__(self, peers: Sequence[Solution], checker: Checker = tokens_equal, min_agree=3):
        self.peers = list(peers)
        self.checker = checker
        self.min_agree = min_agree
        self.name = f"peers({len(self.peers)}, min {min_agree})"

    def run(self, stdin: str, time_limit: float) -> RunResult:
        agreed: RunResult | None = None
        count = 0
        for peer in self.peers:
            res = peer.run(stdin, time_limit)
            if not res.ok:
                continue
            if agreed is None:
                agreed = res
            elif not self.checker(stdin, agreed.stdout, res.stdout):
                return RunResult(Verdict.RE, stderr="peers disagree")
            count += 1
        if agreed is None or count < self.min_agree:
            return RunResult(Verdict.RE, stderr=f"only {count} peers finished")
        return agreed


@dataclass
class JudgeResult:
    is_counter_test: bool
    reason: str
    valid: bool | None = None
    ref: RunResult | None = None
    wrong: RunResult | None = None

    def summary(self) -> str:
        parts = [("COUNTER-TEST" if self.is_counter_test else "no"), self.reason]
        if self.ref is not None:
            parts.append(f"ref={self.ref.verdict}/{self.ref.time:.2f}s")
        if self.wrong is not None:
            parts.append(f"wrong={self.wrong.verdict}/{self.wrong.time:.2f}s")
        return " ".join(parts)


def judge(
    test: str,
    reference: Oracle | None,
    wrong: Solution,
    validator: Validator,
    time_limit: float = 2.0,
    checker: Checker = tokens_equal,
    ref_time_factor: float = 3.0,
    answer_unique: bool = True,
    confirm_runs: int = 3,
    trust_crash: bool = False,
    confirm_all: bool = False,
    tl_margin: float = 1.0,
) -> JudgeResult:
    """Decide whether `test` is a counter-test for `wrong`.

    - The reference gets `ref_time_factor` × TL: we must not reject a good TL attack
      just because our oracle (often a brute force) is slower than the official one.
    - TL and RE of the wrong solution are confirmed over `confirm_runs` runs: majority, or
      every run with `confirm_all=True` (the agent's own claims: an UB crash that happens 2 of
      3 times locally may not reproduce on the official judge — LOG №20, 1551_E/wrong_4).
    - `tl_margin` > 1: a TL is confirmed with `tl_margin` × TL, so a solution just over the
      limit (machine load, a slower laptop) is not claimed: on a faster official judge it would
      pass. 2 of the 7 TL hacks found in our runs finished within 1.5 × TL on an idle machine.
    - With `answer_unique=False` and the default token checker, a mismatch is not proof
      of WA (another valid answer may exist), so only RE/TL count.
    - `trust_crash=True` (or no oracle at all): a confirmed RE/TL of the wrong solution on a
      valid input counts without running the oracle. Used when the oracle is a brute force
      that cannot handle big inputs; the official reference handles any valid input.
    """
    try:
        valid = bool(validator(test))
    except Exception as e:  # a buggy generated validator must not crash the pipeline
        return JudgeResult(False, f"validator crashed: {e}", valid=None)
    if not valid:
        return JudgeResult(False, "invalid input: constraints violated", valid=False)

    ref: RunResult | None = None
    if reference is not None and not trust_crash:
        ref = reference.run(test, time_limit * ref_time_factor)
        if ref.verdict != Verdict.OK:
            return _ref_failed(ref)

    res = wrong.run(test, time_limit)
    if res.verdict == Verdict.CE:
        return JudgeResult(False, "wrong solution does not compile locally", True, ref, res)

    borderline: str | None = None
    if res.verdict in (Verdict.TL, Verdict.RE, Verdict.OL):
        need = confirm_runs if confirm_all else confirm_runs // 2 + 1
        limit = time_limit * tl_margin if res.verdict == Verdict.TL else time_limit
        failures, runs = 1, 1
        again: RunResult | None = None
        while failures < need and runs < confirm_runs:
            again = wrong.run(test, limit)
            runs += 1
            if again.verdict == res.verdict:
                failures += 1
            elif confirm_all:
                break  # one clean run is enough to drop the claim
        if failures >= need:
            return JudgeResult(True, str(res.verdict), True, ref, res)
        if not (res.verdict == Verdict.TL and tl_margin > 1 and again is not None and again.ok):
            return JudgeResult(False, f"{res.verdict} not reproducible", True, ref, res)
        # Finished within the margin: no TL claim, but its answer may still be wrong (WA on a
        # fast judge, TL on a slow one — either way a hack). Without a WA it stays a suspect.
        borderline = f"TL not robust: finished in {again.time:.2f}s, TL {time_limit:g}s"
        res = again

    if reference is None:
        reason = borderline or "no oracle: WA cannot be proven"
        return JudgeResult(False, reason, True, None, res)
    if ref is None:
        ref = reference.run(test, time_limit * ref_time_factor)
        if ref.verdict != Verdict.OK:
            failed = _ref_failed(ref)
            failed.wrong = res
            if borderline:
                failed.reason = f"{borderline}; {failed.reason}"
            return failed

    try:
        same = checker(test, ref.stdout, res.stdout)
    except Exception as e:
        return JudgeResult(False, f"checker crashed: {e}", True, ref, res)
    if same:
        return JudgeResult(False, borderline or "wrong solution passed", True, ref, res)
    if not answer_unique and checker is tokens_equal:
        return JudgeResult(False, "WA unverifiable: answer is not unique", True, ref, res)
    return JudgeResult(True, "WA", True, ref, res)


def _ref_failed(ref: RunResult) -> JudgeResult:
    return JudgeResult(
        False, f"reference failed: {ref.verdict} {ref.stderr[:200]}".strip(), valid=True, ref=ref
    )
