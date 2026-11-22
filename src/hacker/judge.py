"""Check whether a candidate input is a valid counter-test.

A counter-test counts when:
1. it satisfies the problem constraints (validator);
2. the reference solution handles it correctly;
3. the wrong solution fails on it (WA, RE or TL).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from hacker.runner import Solution, Verdict

Validator = Callable[[str], bool]
Checker = Callable[[str, str, str], bool]  # (input, expected, actual) -> correct?


def tokens_equal(_input: str, expected: str, actual: str) -> bool:
    """Default checker: compare whitespace-separated tokens."""
    return expected.split() == actual.split()


@dataclass
class JudgeResult:
    is_counter_test: bool
    reason: str


def judge(
    test: str,
    reference: Solution,
    wrong: Solution,
    validator: Validator,
    time_limit: float = 2.0,
    checker: Checker = tokens_equal,
) -> JudgeResult:
    if not validator(test):
        return JudgeResult(False, "invalid input: constraints violated")

    ref = reference.run(test, time_limit)
    if ref.verdict != Verdict.OK:
        return JudgeResult(False, f"reference failed: {ref.verdict.value}")

    res = wrong.run(test, time_limit)
    if res.verdict != Verdict.OK:
        return JudgeResult(True, res.verdict.value)
    if not checker(test, ref.stdout, res.stdout):
        return JudgeResult(True, "WA")
    return JudgeResult(False, "wrong solution passed")
