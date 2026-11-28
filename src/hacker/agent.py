"""Orchestrator: task → shared analysis → strategies per wrong solution → counter-tests."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

from hacker.analysis import Analyzer, TaskContext, log
from hacker.llm import LLM
from hacker.runner import CachedSolution, Solution
from hacker.strategies import ALL, DEFAULT_ORDER, Session
from hacker.strategies.base import Attempt, Budget, uses_llm
from hacker.strategies.llm import Naive


@dataclass
class HackResult:
    task: str
    wrong: str
    found: bool
    test: str | None
    strategy: str | None
    verdict: str | None
    llm_calls: int
    candidates: int
    seconds: float
    attempts: list[Attempt] = field(default_factory=list)
    verified: bool = False  # proven locally; False for fallback answers

    def as_dict(self, with_test: bool = False) -> dict:
        d = asdict(self)
        if not with_test:
            d.pop("test")
        d["attempts"] = [asdict(a) for a in self.attempts]
        return d


class Agent:
    # The fallback runs after the pair budget is spent: it gets its own time for one request.
    FALLBACK_SECONDS = 120.0

    def __init__(
        self,
        llm: LLM,
        strategies: list[str] | None = None,
        budget: Budget | None = None,
        use_reference: bool = False,
        workdir: Path = Path(".cache/work"),
        parallel: int = 5,
        use_peers: bool = True,
        peer_fallback: bool = False,
        fallback: bool = True,
    ):
        self.fallback = fallback
        self.use_peers = use_peers
        self.peer_fallback = peer_fallback
        unknown = set(strategies or []) - set(ALL)
        if unknown:
            raise ValueError(f"unknown strategies: {sorted(unknown)}; known: {sorted(ALL)}")
        self.llm = llm
        self.order = strategies or DEFAULT_ORDER
        self.budget = budget or Budget()
        self.analyzer = Analyzer(llm, use_reference=use_reference)
        self.workdir = workdir
        self.parallel = parallel
        # "<task>/<wrong file>" → sha256 of tests the contest judge rejected for that pair
        self.rejected: dict[str, frozenset[str]] = {}
        # Called with (task, result) as soon as a pair has a test: the contest uploads it
        # at once instead of waiting for the slowest pair of the task.
        self.on_pair = None

    def prepare(self, task) -> TaskContext:
        if self.order == ["naive"]:  # the baseline uses no analysis at all
            return TaskContext(task=task, workdir=self.workdir / task.name)
        return self.analyzer.analyze(task, self.workdir / task.name)

    def hack(self, ctx: TaskContext, wrong_path: Path) -> HackResult:
        wrong = Solution(wrong_path)
        peers = (
            [CachedSolution(Solution(p), ctx.run_cache) for p in ctx.task.wrongs if p != wrong_path]
            if self.use_peers
            else []
        )
        session = Session(
            ctx=ctx,
            wrong=wrong,
            llm=self.llm,
            budget=self.budget,
            peers=peers,
            peer_fallback=self.peer_fallback,
            rejected=self.rejected.get(f"{ctx.task.name}/{wrong_path.name}", frozenset()),
        )
        start = time.perf_counter()
        order = list(self.order)
        if not wrong.build():
            # Every candidate would end as "does not compile locally": do not spend the budget.
            # The fallback still guesses from the source code.
            why = " ".join((wrong.compile_error or "").split())[:300]
            note = f"{wrong_path.name}: does not compile locally, search skipped: {why}"
            ctx.notes.append(note)
            log(f"[{ctx.task.name}] WARNING {note}")
            order = []
        i = 0
        while i < len(order):
            name = order[i]
            session.soft_limit = None  # a skipped strategy must not leave its share behind
            if session.out_of_budget():
                break
            limit = self._soft_limit(order[i:])
            if limit is not None and session.elapsed() > limit:
                i += 1  # this free strategy is out of its share; LLM strategies still have time
                continue
            session.soft_limit = limit
            try:
                ALL[name]().run(session)
            except Exception as e:  # noqa: BLE001 — one broken strategy must not lose the pair
                ctx.notes.append(f"{wrong_path.name}: strategy {name} crashed: {e!r}")
            session.soft_limit = None
            if name == "slow-probe" and session.slow_hint and "tl" in order[i + 1 :]:
                order.remove("tl")
                order.insert(i + 1, "tl")  # measured evidence of slowness: attack the time now
            i += 1
        verified = session.found is not None
        if session.found_test is None and self.fallback:
            self._fallback(session)
        found = session.found
        result = HackResult(
            task=ctx.task.name,
            wrong=wrong_path.name,
            found=session.found_test is not None,
            test=session.found_test,
            strategy=session.found_by,
            verdict=found.reason if found else ("unverified" if session.found_test else None),
            llm_calls=session.llm_calls,
            candidates=len(session.attempts),
            seconds=round(time.perf_counter() - start, 2),
            attempts=session.attempts,
            verified=verified,
        )
        log(
            f"[{ctx.task.name}] {wrong_path.name}: "
            + (f"HACKED by {result.strategy} ({result.verdict})" if result.found else "not hacked")
            + f" — {result.candidates} candidates, {result.llm_calls} LLM calls, {result.seconds}s"
        )
        if self.on_pair is not None and result.found:
            try:
                self.on_pair(ctx.task, result)
            except Exception as e:  # noqa: BLE001 — the task upload retries it later
                log(f"[{ctx.task.name}] {wrong_path.name}: upload failed, retried later: {e!r}")
        return result

    def _soft_limit(self, rest: list[str]) -> float | None:
        """Time limit for a free strategy while an LLM strategy is still ahead in `rest`."""
        reserve = self.budget.llm_reserve
        if reserve <= 0 or uses_llm(ALL[rest[0]]):
            return None
        if not any(uses_llm(ALL[n]) for n in rest[1:]):
            return None
        return self.budget.seconds * (1 - reserve)

    def _fallback(self, session: Session) -> None:
        """No verified counter-test: submit the best guess instead of nothing.

        Only a valid test can count, so a guess costs nothing unless wrong tests are
        penalized (ask the organizers; disable with --no-fallback). Order: the strongest
        suspect seen during the search, else one plain "give me a failing test" request,
        filtered by the validator.
        """
        suspect = session.best_suspect()
        if suspect is not None:
            session.submit_unverified(suspect[0], "fallback:suspect", why=suspect[1])
            return
        try:
            test = Naive.ask(session, deadline=time.perf_counter() + self.FALLBACK_SECONDS)
        except Exception:  # noqa: BLE001 — LLM outage / offline cache miss
            return
        if not test or not test.strip():
            return
        if session.ctx.validator_trusted and not session.ctx.validate(test):
            return
        session.submit_unverified(test, "fallback:naive")

    def solve(
        self, task, out_dir: Path | None = None, only: set[str] | None = None
    ) -> list[HackResult]:
        """Hack every wrong solution of `task`, or only those named in `only` (the others
        are still peers: the judge already accepted a test for them)."""
        ctx = self.prepare(task)
        targets = [w for w in task.wrongs if only is None or w.name in only]
        with ThreadPoolExecutor(max(1, self.parallel)) as pool:
            results = list(pool.map(lambda w: self.hack(ctx, w), targets))
        for path in task.unsupported if only is None else []:
            log(f"[{task.name}] WARNING {path.name}: language not supported, pair skipped")
            results.append(
                HackResult(
                    task.name, path.name, False, None, None, "unsupported language", 0, 0, 0.0
                )
            )
        if out_dir is not None:
            d = out_dir / task.name
            d.mkdir(parents=True, exist_ok=True)
            for r in results:
                if r.test is not None:
                    (d / f"{Path(r.wrong).stem}.txt").write_text(r.test, encoding="utf-8")
            (d / "report.json").write_text(
                json.dumps(
                    {"context": ctx.summary(), "results": [r.as_dict() for r in results]},
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        return results
