from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Protocol

from hacker.analysis import TaskContext, normalize_test
from hacker.judge import ConsensusOracle, JudgeResult, PeerOracle, judge
from hacker.llm import LLM
from hacker.runner import Solution


@dataclass
class Budget:
    llm_calls: int = 12
    seconds: float = 300.0  # all measurements since №4 ran with 300 s (№17: 120 s loses ~nothing)
    judge_runs: int = 400
    # Share of `seconds` that LLM strategies keep for themselves: free strategies running
    # before them stop at (1 - llm_reserve) * seconds. Without it `direct` made no attempt
    # on 7-9 of the 9-10 pairs left on hard-25 (LOG №26): stress/mutate used up all 300 s.
    llm_reserve: float = 0.4


@dataclass
class Attempt:
    origin: str
    result: str
    counter: bool
    size: int
    oracle: str = ""
    seconds: float | None = None  # the wrong solution's run, when it ran
    ref_seconds: float | None = None


def test_digest(test: str) -> str:
    """Identity of a test as the judge sees it: sha256 of the normalized text."""
    return hashlib.sha256(normalize_test(test).encode("utf-8")).hexdigest()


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
    # Seconds the current strategy may use (set by the agent for free strategies so that
    # LLM strategies keep Budget.llm_reserve); None = the whole budget.
    soft_limit: float | None = None
    _seen: set[int] = field(default_factory=set)
    _peer_oracle: PeerOracle | None = None
    # Valid candidates on which the solution looked broken but it could not be proven:
    # (priority, order, test, why). Lower priority = stronger suspicion. Used for the
    # fallback answer when no verified counter-test is found.
    suspects: list[tuple[int, int, str, str]] = field(default_factory=list)
    # Set by slow-probe: (solution seconds, median peer seconds, test size) on a max input.
    slow_hint: tuple[float, float, int] | None = None
    # sha256 of tests the contest judge already rejected for this pair (`test_digest`):
    # never offered again, so the search goes on to another counter-test.
    rejected: frozenset[str] = frozenset()
    program_error: str | None = None  # why the last LLM-written test program printed nothing
    _sibling_seen: int = 0
    _in_siblings: bool = False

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

    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    def out_of_budget(self) -> bool:
        limit = self.budget.seconds if self.soft_limit is None else self.soft_limit
        return (
            self.found_test is not None
            or self.elapsed() > limit
            or len(self.attempts) >= self.budget.judge_runs
        )

    def can_call_llm(self) -> bool:
        return not self.out_of_budget() and self.llm_calls < self.budget.llm_calls

    # A TL claim is confirmed with this × TL (judge(tl_margin=...)): the official judge may be
    # faster than a loaded laptop. The offline grader keeps × 1, like the official judge.
    TL_MARGIN = 1.5

    # How far one LLM call may run past the pair budget. Without a bound a single call on a
    # congested endpoint took up to ~24 min (180 s timeout × client retry × 4 tries) and the
    # 429 back-off up to ~9 min; the contest model is shared by every team.
    LLM_GRACE = 60.0

    def chat(self, messages, tag: str, sample: int = 0, deadline: float | None = None) -> str:
        """LLM call bounded by the pair budget (+ LLM_GRACE) unless `deadline` is given."""
        from hacker import prompts

        self.llm_calls += 1
        if deadline is None:
            deadline = self.started + self.budget.seconds + self.LLM_GRACE
        return self.llm.chat(
            messages, system=prompts.SYSTEM, tag=tag, sample=sample, deadline=deadline
        )

    def check(
        self, test: str | None, origin: str, trust_crash: bool | None = None
    ) -> JudgeResult | None:
        """Judge a candidate; remembers the first counter-test. None = skipped.

        Crash-first: unless the oracle is the real reference, the solution runs before the
        oracle and a confirmed RE/TL needs no oracle (see `_sanity_check_crash`). Before, a
        slow brute force on a small input hid the solution's crash ("reference failed: TL"
        was the top miss class on GLM hard-25) and cost a brute run on every crash.
        """
        if test is None or self.found is not None:
            return None
        self._try_siblings()
        if self.found is not None:
            return None
        test = normalize_test(test)
        if len(test) > self.max_test_bytes or not test.strip():
            return None
        h = hash(test)
        if h in self._seen:
            return None
        if self.rejected and test_digest(test) in self.rejected:
            self._seen.add(h)
            self.attempts.append(Attempt(origin, "rejected by the contest judge", False, len(test)))
            return None
        self._seen.add(h)
        ctx = self.ctx
        limit = ctx.task.meta.get("input_limit_bytes")
        if limit and len(test.encode()) > limit:
            # The judge refuses it on upload; ranked as the slowest suspect it pushed out the
            # real one (the idea from team hex's kontra, 28.11).
            self.attempts.append(
                Attempt(
                    origin, "invalid input: larger than the judge's input limit", False, len(test)
                )
            )
            return None
        big = len(test) > 20_000
        if trust_crash is None:
            trust_crash = not ctx.oracle_is_reference
        # The oracle depends on the input size only: a brute force on small inputs, peers on
        # big ones. (slow-probe used to force peers on small max inputs too and got a false
        # WA from 4 identically wrong peers — GLM easy-10 1561_A/wrong_2.)
        oracle = self.oracle_for(big)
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
            tl_margin=self.TL_MARGIN,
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
                tl_margin=self.TL_MARGIN,
            )
        if res.is_counter_test and res.ref is None:
            self._sanity_check_crash(test, res, oracle if not big else None)
        elif res.is_counter_test and res.reason == "WA" and oracle is not self._peer_oracle:
            lone = isinstance(oracle, ConsensusOracle) and len(oracle.solutions) == 1
            self._peer_check_wa(test, res, lone_brute=lone)
        self.attempts.append(
            Attempt(
                origin,
                res.reason,
                res.is_counter_test,
                len(test),
                getattr(oracle, "name", ""),
                round(res.wrong.time, 3) if res.wrong is not None else None,
                round(res.ref.time, 3) if res.ref is not None else None,
            )
        )
        if not res.is_counter_test and res.valid:
            self._remember_suspect(test, res)
            self._remember_slow(test, res)
        if res.is_counter_test:
            self.found, self.found_test, self.found_by = res, test, origin
            ctx.shared_hacks.append(test)  # list.append is atomic: siblings pick it up
        return res

    def _try_siblings(self) -> None:
        """Tests that hacked another wrong solution of the same task go first: on GLM a
        sibling's test breaks 80 of 125 hard-25 pairs (64%) — a free shortcut."""
        if self._in_siblings:
            return
        shared = self.ctx.shared_hacks
        self._in_siblings = True
        try:
            while self._sibling_seen < len(shared) and self.found is None:
                test = shared[self._sibling_seen]
                self._sibling_seen += 1
                self.check(test, "sibling")
        finally:
            self._in_siblings = False

    # Reason prefix → priority (lower = more suspicious). Order chosen by how directly the
    # solution itself misbehaved; measured in experiments/LOG.md (fallback runs).
    SUSPECT_PRIORITY = (
        ("TL not robust", 0),
        ("TL not reproducible", 0),
        ("RE not reproducible", 0),
        ("OL not reproducible", 0),
        ("WA unverifiable", 1),
        ("no oracle: WA", 1),
        ("WA vetoed", 2),
        ("WA rejected: a single brute", 2),
        ("WA rejected: every peer", 3),
        ("RE, but", 3),
        ("TL, but", 3),
        ("RE without oracle", 3),
        ("TL without oracle", 3),
    )

    def _remember_suspect(self, test: str, res: JudgeResult) -> None:
        for prefix, prio in self.SUSPECT_PRIORITY:
            if res.reason.startswith(prefix):
                self.suspects.append((prio, len(self.suspects), test, res.reason[:120]))
                self.suspects.sort()
                del self.suspects[5:]
                return

    # A test on which the solution is far slower than the reference: our machine may be
    # faster than the judge's (27.11: an O(min(A, B)) loop ran 0.45 s here, TL counts above
    # 4 s there). Not provable locally, but a better fallback guess than none.
    SLOW_SHARE = 0.1  # of the time limit
    SLOW_RATIO = 20.0  # times the reference
    # 28.11, wrong_9-3 on 1 MiB of short lines: 1.05 s at a 4 s TL threshold, 8x the
    # reference; 0.4 and then 0.25 dropped it under load and a 25-byte test went instead.
    # Suspects are ranked by time anyway (slowest first), so a low bar only adds candidates.
    NEAR_SHARE = 0.1
    NEAR_RATIO = 3.0

    def _remember_slow(self, test: str, res: JudgeResult) -> None:
        w, r = res.wrong, res.ref
        if not self.ctx.oracle_is_reference or w is None or r is None or not (w.ok and r.ok):
            return
        tl = self.ctx.task.time_limit
        ratio = w.time / max(r.time, 0.01)
        far = w.time >= self.SLOW_SHARE * tl and ratio >= self.SLOW_RATIO
        # Close to the limit and clearly slower than the reference: a slower judge may time
        # out (27.11, wrong_3-2: 0.40 s vs 0.10 s at TL 0.5 s on long common prefixes).
        near = w.time >= self.NEAR_SHARE * tl and ratio >= self.NEAR_RATIO
        if not (far or near):
            return
        why = f"slow: {w.time:.2f} s vs reference {r.time:.2f} s (TL {tl:g} s)"
        self.suspects.append((2, -round(w.time * 1000), test, why))  # slowest first
        self.suspects.sort()
        del self.suspects[5:]

    def best_suspect(self) -> tuple[str, str] | None:
        for _prio, _order, test, why in self.suspects:
            if test_digest(test) not in self.rejected:
                return test, why
        return None

    def peer_runs(self, test: str) -> list:
        """Each peer's RunResult on `test`. Peers go through the task-wide RunCache, with the
        same time limit as PeerOracle (3×TL), so sanity checks, timing and the oracle share
        one run per peer and input across all 5 pairs."""
        tl = self.ctx.task.time_limit * 3
        return [p.run(test, tl) for p in self.peers]

    def _peer_outputs(self, test: str) -> list[str | None]:
        """Each peer's stdout on `test` (None if it did not finish OK)."""
        return [(r.stdout if r.ok else None) for r in self.peer_runs(test)]

    def _sanity_check_crash(self, test: str, res: JudgeResult, oracle=None) -> None:
        """RE/TL accepted without an oracle: make sure the input itself is not the problem.

        1. A small input the brute-force oracle handles is valid enough: accept.
        2. Without a validator that accepts the samples the input may be invalid: reject.
        3. Peers must survive the input: at least one with a strict validator, the majority
           with a lenient one (LOG №8: one survivor was not enough on qwen 7B). Several wrong
           solutions crashing on one input is common (shared bugs), so with a strict
           validator one survivor is enough.
        4. TL only: some peer must finish within half the TL — otherwise the input is just
           heavy or the machine is loaded (pairs run in parallel), not a slow solution.
        """
        verdict = str(res.wrong.verdict) if res.wrong is not None else res.reason
        if oracle is not None and not self.ctx.oracle_is_reference:
            ref = oracle.run(test, self.ctx.task.time_limit * 3)
            if ref.ok:
                res.ref = ref
                return
        if not self.ctx.validator_trusted:
            res.is_counter_test = False
            res.reason = f"{verdict} without oracle and without a validator: not trusted"
            return
        if not self.peers:
            return
        runs = self.peer_runs(test)
        alive = [r for r in runs if r.ok]
        need = 1 if self.ctx.validator_strict else len(self.peers) // 2 + 1
        if len(alive) < need:
            res.is_counter_test = False
            res.reason = (
                f"{verdict}, but {len(self.peers) - len(alive)}/{len(self.peers)} peers fail "
                "too: input likely invalid"
            )
            return
        if verdict == "TL" and min(r.time for r in alive) > 0.5 * self.ctx.task.time_limit:
            res.is_counter_test = False
            res.reason = "TL, but every peer needs > TL/2 too: heavy input or loaded machine"

    def _peer_check_wa(self, test: str, res: JudgeResult, lone_brute: bool = False) -> None:
        """WA proven only by generated brute forces: the peers must not contradict it.

        - ≥3 live peers all print exactly this solution's answer → the brutes (same model,
          same misunderstanding) are the likelier culprit: veto;
        - every peer fails on the input → it is probably invalid: reject.
        Peers that disagree with the oracle *and* with this solution do not block the WA:
        then this solution is wrong by both accounts. (An earlier rule "some live peer must
        confirm the oracle" rejected 102 candidates on GLM, all in pairs hacked anyway, and
        cost a real hack on qwen 7B — LOG №19–20; removed.) Never applied to a reference.
        - `lone_brute`: the oracle is a single brute force (the model could not write a
          second one), so nothing cross-checks it: some live peer must print the oracle's
          answer. On GLM top-25 this kept all 7 true single-brute WA hacks (2–4 peers agreed)
          and dropped all 3 false ones (1558_E, no peer agreed) — LOG №38.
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
        elif lone_brute and not any(self.ctx.checker(test, res.ref.stdout, o) for o in outs):
            res.is_counter_test = False
            res.reason = "WA rejected: a single brute force and no peer agrees with it"

    def submit_unverified(self, test: str, origin: str, why: str = "") -> None:
        """Baseline only: accept a test without any local check."""
        test = normalize_test(test)
        if self.found_test is None and test_digest(test) not in self.rejected:
            self.found_test, self.found_by = test, origin
            result = f"unverified: {why}" if why else "unverified"
            self.attempts.append(Attempt(origin, result, True, len(test)))

    def feedback(self, res: JudgeResult | None, test: str | None) -> str:
        """Human-readable judge report for the LLM feedback loop."""
        if test is None:
            why = f":\n{self.program_error}" if self.program_error else ""
            return f"the program did not print a test (it crashed or printed nothing){why}"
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
    uses_llm: bool  # optional class attribute; absent = False (see uses_llm())

    def run(self, session: Session) -> None: ...


def uses_llm(strategy: type) -> bool:
    """Does the strategy ask the LLM per pair (and so needs a time reserve)?"""
    return bool(getattr(strategy, "uses_llm", False))
