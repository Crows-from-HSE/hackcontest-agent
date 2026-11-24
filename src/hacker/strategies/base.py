from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Protocol

from hacker.analysis import TaskContext, normalize_test
from hacker.judge import JudgeResult, PeerOracle, judge
from hacker.llm import LLM
from hacker.runner import Solution


@dataclass
class Budget:
    llm_calls: int = 12
    seconds: float = 600.0
    judge_runs: int = 400


@dataclass
class Attempt:
    origin: str
    result: str
    counter: bool
    size: int
    oracle: str = ""


@dataclass
class Session:
    ctx: TaskContext
    wrong: Solution
    llm: LLM
    budget: Budget = field(default_factory=Budget)
    max_test_bytes: int = 50 * 1024 * 1024
    started: float = field(default_factory=time.perf_counter)
    llm_calls: int = 0
    attempts: list[Attempt] = field(default_factory=list)
    found: JudgeResult | None = None
    found_test: str | None = None
    found_by: str | None = None
    peers: list[Solution] = field(default_factory=list)
    # Off by default: on hard-25 it added 0 hacks and 1 false WA (experiments/LOG.md, #7).
    peer_fallback: bool = False
    _seen: set[int] = field(default_factory=set)
    _peer_oracle: PeerOracle | None = None
    # Valid candidates on which the solution looked broken but it could not be proven:
    # (priority, order, test, why). Lower priority = stronger suspicion. Used for the
    # fallback answer when no verified counter-test is found.
    suspects: list[tuple[int, int, str, str]] = field(default_factory=list)
    # Set by slow-probe: (solution seconds, median peer seconds, test size) on a max input.
    slow_hint: tuple[float, float, int] | None = None
    _peer_cache: dict[int, list] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.peers) >= 3:
            # Every peer must finish and agree: with "3 of 4" the remaining peers sharing one
            # bug were enough for a false WA (GLM 1549_B, qwen 7B 1551_B1/1552_C, LOG №20).
            self._peer_oracle = PeerOracle(
                self.peers, self.ctx.checker, min_agree=max(3, len(self.peers))
            )

    def oracle_for(self, big: bool):
        """Reference > brute consensus (small tests) > unanimous peers > nothing."""
        ctx = self.ctx
        if ctx.oracle_is_reference:
            return ctx.oracle
        if big:
            return self._peer_oracle
        return ctx.oracle or self._peer_oracle

    @property
    def code(self) -> str:
        return self.wrong.source.read_text(encoding="utf-8", errors="replace")

    @property
    def lang(self) -> str:
        return self.wrong.lang

    def out_of_budget(self) -> bool:
        return (
            self.found_test is not None
            or time.perf_counter() - self.started > self.budget.seconds
            or len(self.attempts) >= self.budget.judge_runs
        )

    def can_call_llm(self) -> bool:
        return not self.out_of_budget() and self.llm_calls < self.budget.llm_calls

    def chat(self, messages, tag: str, sample: int = 0) -> str:
        from hacker import prompts

        self.llm_calls += 1
        return self.llm.chat(messages, system=prompts.SYSTEM, tag=tag, sample=sample)

    def check(
        self, test: str | None, origin: str, trust_crash: bool | None = None
    ) -> JudgeResult | None:
        """Judge a candidate; remembers the first counter-test. None = skipped."""
        if test is None or self.found is not None:
            return None
        test = normalize_test(test)
        if len(test) > self.max_test_bytes or not test.strip():
            return None
        h = hash(test)
        if h in self._seen:
            return None
        self._seen.add(h)
        ctx = self.ctx
        big = len(test) > 20_000
        if trust_crash is None:
            # A brute-force oracle cannot handle big inputs: let a crash/TL count alone.
            trust_crash = big and not ctx.oracle_is_reference
        oracle = self.oracle_for(big or trust_crash)
        res = judge(
            test,
            oracle,
            self.wrong,
            validator=ctx.validate,
            time_limit=ctx.task.time_limit,
            checker=ctx.checker,
            answer_unique=ctx.answer_unique,
            trust_crash=trust_crash and not ctx.oracle_is_reference,
            confirm_all=True,
        )
        if (
            self.peer_fallback
            and not res.is_counter_test
            and res.reason.startswith("reference failed: TL")
            and self._peer_oracle is not None
            and oracle is not self._peer_oracle
        ):
            # The brute force is too slow for this input: ask the peers instead of dropping it.
            oracle = self._peer_oracle
            res = judge(
                test,
                oracle,
                self.wrong,
                validator=ctx.validate,
                time_limit=ctx.task.time_limit,
                checker=ctx.checker,
                answer_unique=ctx.answer_unique,
                confirm_all=True,
            )
        if res.is_counter_test and res.ref is None:
            self._sanity_check_crash(test, res)
        elif res.is_counter_test and res.reason == "WA" and oracle is not self._peer_oracle:
            self._peer_check_wa(test, res)
        self.attempts.append(
            Attempt(origin, res.reason, res.is_counter_test, len(test), getattr(oracle, "name", ""))
        )
        if not res.is_counter_test and res.valid:
            self._remember_suspect(test, res)
        if res.is_counter_test:
            self.found, self.found_test, self.found_by = res, test, origin
        return res

    # Reason prefix → priority (lower = more suspicious). Order chosen by how directly the
    # solution itself misbehaved; measured in experiments/LOG.md (fallback runs).
    SUSPECT_PRIORITY = (
        ("TL not reproducible", 0),
        ("RE not reproducible", 0),
        ("OL not reproducible", 0),
        ("WA rejected: none", 1),
        ("WA unverifiable", 1),
        ("no oracle: WA", 1),
        ("WA vetoed", 2),
        ("WA rejected: every peer", 3),
        ("RE, but", 3),
        ("TL, but", 3),
    )

    def _remember_suspect(self, test: str, res: JudgeResult) -> None:
        for prefix, prio in self.SUSPECT_PRIORITY:
            if res.reason.startswith(prefix):
                self.suspects.append((prio, len(self.suspects), test, res.reason[:120]))
                self.suspects.sort()
                del self.suspects[5:]
                return

    def best_suspect(self) -> tuple[str, str] | None:
        return (self.suspects[0][2], self.suspects[0][3]) if self.suspects else None

    def peer_runs(self, test: str) -> list:
        """Each peer's RunResult on `test` (cached: sanity checks and timing share runs)."""
        key = hash(test)
        if key not in self._peer_cache:
            if len(self._peer_cache) > 8:
                self._peer_cache.clear()
            tl = self.ctx.task.time_limit * 2
            self._peer_cache[key] = [p.run(test, tl) for p in self.peers]
        return self._peer_cache[key]

    def _peer_outputs(self, test: str) -> list[str | None]:
        """Each peer's stdout on `test` (None if it did not finish OK)."""
        return [(r.stdout if r.ok else None) for r in self.peer_runs(test)]

    def _sanity_check_crash(self, test: str, res: JudgeResult) -> None:
        """RE/TL accepted without an oracle: make sure the input itself is not the problem.

        - without a validator that accepts the samples the input may be invalid → reject;
        - if most peer wrong solutions fail too, the input is likely invalid (a weak model's
          validator lets it through) rather than exposing this solution's bug → reject.
          (One surviving peer was not enough: LOG №8, 5 false RE on qwen 7B.)
        """
        if not self.ctx.validator_trusted:
            res.is_counter_test = False
            res.reason = f"{res.reason} without oracle and without a validator: not trusted"
            return
        if self.peers:
            alive = sum(out is not None for out in self._peer_outputs(test))
            if alive * 2 <= len(self.peers):
                res.is_counter_test = False
                res.reason = (
                    f"{res.reason}, but {len(self.peers) - alive}/{len(self.peers)} peers fail "
                    "too: input likely invalid"
                )

    def _peer_check_wa(self, test: str, res: JudgeResult) -> None:
        """WA proven only by generated brute forces: the peers must not contradict it.

        - ≥3 live peers all print exactly this solution's answer → the brutes (same model,
          same misunderstanding) are the likelier culprit: veto;
        - every peer fails on the input → it is probably invalid: reject.
        Peers that disagree with the oracle *and* with this solution do not block the WA:
        then this solution is wrong by both accounts. (An earlier rule "some live peer must
        confirm the oracle" rejected 102 candidates on GLM, all in pairs hacked anyway, and
        cost a real hack on qwen 7B — LOG №19–20; removed.) Never applied to a reference.
        """
        if self.ctx.oracle_is_reference or not self.peers or res.wrong is None or res.ref is None:
            return
        outs = [o for o in self._peer_outputs(test) if o is not None]
        same_as_us = sum(self.ctx.checker(test, res.wrong.stdout, o) for o in outs)
        if not outs:
            res.is_counter_test = False
            res.reason = "WA rejected: every peer fails on this input, likely invalid"
        elif len(outs) >= 3 and same_as_us == len(outs):
            res.is_counter_test = False
            res.reason = f"WA vetoed: all {len(outs)} peers print the same answer, oracle suspect"

    def submit_unverified(self, test: str, origin: str) -> None:
        """Baseline only: accept a test without any local check."""
        if self.found_test is None:
            self.found_test, self.found_by = normalize_test(test), origin
            self.attempts.append(Attempt(origin, "unverified", True, len(test)))

    def feedback(self, res: JudgeResult | None, test: str | None) -> str:
        """Human-readable judge report for the LLM feedback loop."""
        if test is None:
            return "the program did not print a test (it crashed or printed nothing)"
        if res is None:
            return "the test was empty, too big or a duplicate of a previous one"
        if res.valid is False:
            why = self.ctx.validation_error(test)
            return f"the test violates the constraints ({why})"
        shown = test if len(test) < 600 else test[:600] + "...(truncated)"
        if "reference failed" in res.reason:
            return f"the reference solution failed on it ({res.reason}); test:\n{shown}"
        if res.wrong is not None and res.ref is not None:
            return (
                f"on this test:\n{shown}\nthe wrong solution printed {res.wrong.stdout[:200]!r} "
                f"in {res.wrong.time:.2f}s and the correct answer is {res.ref.stdout[:200]!r}"
            )
        return f"{res.reason}; test:\n{shown}"


class Strategy(Protocol):
    name: str

    def run(self, session: Session) -> None: ...
