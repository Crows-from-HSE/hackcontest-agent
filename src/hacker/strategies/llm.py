"""Strategies that ask the LLM to construct a test (as a program printing it)."""

from __future__ import annotations

from hacker import prompts
from hacker.analysis import run_program
from hacker.features import detect, hints_text
from hacker.llm import extract_code
from hacker.runner import Verdict
from hacker.strategies.base import Session

MAX_CODE_CHARS = 12_000


def _code(s: Session) -> str:
    code = s.code
    return code if len(code) <= MAX_CODE_CHARS else code[:MAX_CODE_CHARS] + "\n// ...truncated"


def _try_program(s: Session, answer: str, origin: str):
    program = extract_code(answer, "python")
    errors: list[str] = []
    test = run_program(program, f"{origin}.py", errors=errors) if program else None
    # Shown to the model by Session.feedback: "crashed" without the traceback was not
    # enough to fix a NameError (27.11, tl on task 9).
    s.program_error = errors[-1] if errors else (None if program else "no ```python block")
    return test, s.check(test, origin)


class Direct:
    """Bug hypothesis → program printing a test → judge → feedback, up to `rounds` times."""

    name = "direct"
    uses_llm = True

    def __init__(self, rounds: int = 3):
        self.rounds = rounds

    def run(self, s: Session) -> None:
        attacks = detect(s.code, s.lang, s.ctx.task.statement)
        prompt = prompts.HYPOTHESES.format(
            statement=s.ctx.task.statement,
            spec=s.ctx.spec_text,
            lang=s.lang,
            code=_code(s),
            hints=hints_text(attacks),
        )
        prompt += prompts.TOOLKIT
        messages = [{"role": "user", "content": prompt}]
        for r in range(self.rounds):
            if not s.can_call_llm():
                return
            answer = s.chat(messages, tag=self.name, sample=r)
            test, res = _try_program(s, answer, self.name)
            if s.found is not None:
                return
            messages += [
                {"role": "assistant", "content": answer},
                {"role": "user", "content": prompts.RETRY.format(feedback=s.feedback(res, test))},
            ]


class Targeted:
    """One LLM call per pattern found by static analysis (features.detect)."""

    name = "targeted"
    uses_llm = True

    def __init__(self, max_attacks: int = 3):
        self.max_attacks = max_attacks

    def run(self, s: Session) -> None:
        attacks = [
            a for a in detect(s.code, s.lang, s.ctx.task.statement) if a.name != "complexity"
        ]
        for attack in attacks[: self.max_attacks]:
            if not s.can_call_llm():
                return
            prompt = prompts.TARGETED.format(
                attack=attack.text,
                statement=s.ctx.task.statement,
                spec=s.ctx.spec_text,
                lang=s.lang,
                code=_code(s),
            )
            prompt += prompts.TOOLKIT
            answer = s.chat([{"role": "user", "content": prompt}], tag=f"targeted:{attack.name}")
            _try_program(s, answer, f"targeted:{attack.name}")
            if s.found is not None:
                return


class TimeLimit:
    """Worst-case input for this solution's complexity, with feedback like `direct`.

    One shot used to be all: on wrong_3-2 (27.11) the only test was invalid and the slow
    structure (long common prefixes) was never tried. Invalid or not-slow-enough tests go
    back to the model with the judge's report (validator reason, measured time).
    """

    name = "tl"
    uses_llm = True

    def __init__(self, rounds: int = 3):
        self.rounds = rounds

    def run(self, s: Session) -> None:
        if not s.can_call_llm():
            return
        prompt = prompts.TL_ATTACK.format(
            statement=s.ctx.task.statement, spec=s.ctx.spec_text, lang=s.lang, code=_code(s)
        )
        prompt += prompts.TOOLKIT
        if s.slow_hint:
            spent, median, size = s.slow_hint
            prompt += prompts.TL_HINT.format(
                spent=spent, median=median, size=size, tl=s.ctx.task.time_limit
            )
        messages = [{"role": "user", "content": prompt}]
        for r in range(self.rounds):
            if not s.can_call_llm():
                return
            answer = s.chat(messages, tag=self.name, sample=r)
            test, res = _try_program(s, answer, self.name)
            if s.found is not None:
                return
            messages += [
                {"role": "assistant", "content": answer},
                {
                    "role": "user",
                    "content": prompts.RETRY.format(feedback=s.feedback(res, test))
                    + f"\nThe goal is time: the solution must run far longer than "
                    f"{s.ctx.task.time_limit:g} s on a VALID input.",
                },
            ]


class TimeLimitSearch:
    """`tl` as a search: the model writes a seeded generator of the slow structure, the agent
    runs many seeds, times the solution on each and reports the slowest one back.

    29.11, finals task 5: four TL/WA tests came from a hand-run script (not the agent) that
    did exactly this loop: a parametrised construction, local runs, keep the slowest. One
    `tl` program printing one input guessed the parameters once and lost.
    """

    name = "tl-search"
    uses_llm = True

    def __init__(self, rounds: int = 4, seeds: int = 12):
        self.rounds = rounds
        self.seeds = seeds

    def run(self, s: Session) -> None:
        if not s.can_call_llm():
            return
        from hacker.runner import Solution

        tl = s.ctx.task.time_limit
        prompt = prompts.TL_ATTACK.format(
            statement=s.ctx.task.statement, spec=s.ctx.spec_text, lang=s.lang, code=_code(s)
        )
        prompt += prompts.TOOLKIT + prompts.TL_SEARCH.format(seeds=self.seeds)
        messages = [{"role": "user", "content": prompt}]
        for r in range(self.rounds):
            if not s.can_call_llm():
                return
            answer = s.chat(messages, tag=self.name, sample=r)
            program = extract_code(answer, "python")
            produced = invalid = skipped = errors = 0
            invalid_example = error_example = ""
            # (wrong time, ref time, seed, input): what the model needs to see to adjust its
            # construction — one "best time" number was not enough (29.11, finals task 5).
            timed: list[tuple[float, float | None, int, str]] = []
            cut: set[int] = set()  # seeds whose run hit the time limit (TL not confirmed)
            if program:
                gen = Solution.from_code(program, ".py", name="tlgen.py")
                for seed in range(1, self.seeds + 1):
                    if s.out_of_budget():
                        return
                    limit = s.budget.seconds if s.soft_limit is None else s.soft_limit
                    remaining = limit - s.elapsed()
                    if remaining <= 0:
                        return
                    out = gen.run("", min(10.0, remaining), args=[str(seed)])
                    if not out.ok or not out.stdout.strip():
                        errors += 1
                        error_example = error_example or (out.stderr or str(out.verdict))[-300:]
                        if errors >= 4 and produced == 0:
                            break
                        continue
                    produced += 1
                    res = s.check(out.stdout, self.name)
                    if s.found is not None or s.out_of_budget():
                        return
                    if res is None:
                        skipped += 1
                        continue
                    if res.valid is False:
                        invalid += 1
                        invalid_example = invalid_example or res.reason[:200]
                    elif res.wrong is not None and (
                        res.wrong.ok or res.wrong.verdict == Verdict.TL
                    ):
                        # A run cut at the limit whose TL was not confirmed by the reruns is the
                        # strongest signal: keep it in the table, marked, not dropped.
                        ref = res.ref.time if res.ref is not None and res.ref.ok else None
                        timed.append((res.wrong.time, ref, seed, out.stdout))
                        if not res.wrong.ok:
                            cut.add(seed)
            else:
                s.program_error = "no ```python block"
            messages += [
                {"role": "assistant", "content": answer},
                {
                    "role": "user",
                    "content": self._feedback(
                        tl,
                        produced,
                        invalid,
                        skipped,
                        errors,
                        invalid_example,
                        error_example,
                        timed,
                        cut,
                    ),
                },
            ]

    def _feedback(
        self,
        tl,
        produced,
        invalid,
        skipped,
        errors,
        invalid_example,
        error_example,
        timed,
        cut=frozenset(),
    ) -> str:
        timed = sorted(timed, key=lambda row: row[0], reverse=True)
        rows: list[str] = []
        ratios: list[tuple[float, int, str]] = []
        for w, r, seed, inp in timed:
            reference = "reference not measured"
            if r is not None:
                ratio = w / max(r, 0.01)
                reference = f"reference {r:.2f} s ({ratio:.1f}×)"
                ratios.append((ratio, seed, inp))
            if len(rows) < 5:
                solution = (
                    f"solution hit the limit at {w:.2f} s (TL not confirmed on reruns)"
                    if seed in cut
                    else f"solution {w:.2f} s"
                )
                rows.append(f"- seed {seed}: {len(inp.encode())} bytes, {solution}, {reference}")
        diagnosis, sample = "", "(no valid input)"
        if timed:
            inp = timed[0][3]
            promising = next((row for row in ratios if row[0] >= 2.0), None)
            if promising is not None:
                ratio, seed, inp = promising
                diagnosis = prompts.TL_SEARCH_CLOSER.format(ratio=ratio, seed=seed)
            elif ratios:
                diagnosis = prompts.TL_SEARCH_SAME.format(ratio=max(row[0] for row in ratios))
            else:
                diagnosis = prompts.TL_SEARCH_NO_REFERENCE
            sample = inp[:400] + ("…" if len(inp) > 400 else "")
        return prompts.TL_SEARCH_RETRY.format(
            seeds=self.seeds,
            produced=produced,
            invalid=invalid,
            skipped=skipped,
            invalid_example=invalid_example or "none",
            errors=errors,
            error_example=f" (last error: {error_example})" if error_example else "",
            tl=tl,
            table="\n".join(rows) or "- none",
            diagnosis=diagnosis,
            sample=sample,
        )


class Naive:
    """Baseline from the ТЗ rubric (0 points): one request, the answer is submitted as is.

    No validator, no oracle, no feedback — the grader alone decides. Every other technique
    is measured against this.
    """

    name = "naive"
    uses_llm = True

    @staticmethod
    def ask(s: Session, deadline: float | None = None) -> str | None:
        """One plain request for a failing test (same prompt as the baseline: cache-shared)."""
        prompt = prompts.NAIVE.format(statement=s.ctx.task.statement, lang=s.lang, code=_code(s))
        answer = s.chat([{"role": "user", "content": prompt}], tag="naive", deadline=deadline)
        return extract_code(answer, "text")

    def run(self, s: Session) -> None:
        if not s.can_call_llm():
            return
        test = self.ask(s)
        if test and test.strip():
            s.submit_unverified(test, self.name)


class DiffGen:
    """The model sees the wrong solution next to a verified correct-but-slow one (the brute
    force from the task analysis) and writes a generator of small inputs where they are likely
    to differ; the generator is stress-tested against the oracle over many seeds.

    Two fixes over `direct`, both from the LLM-strategy analysis: comparing two programs is
    easier than finding a bug blind, and a family of inputs turns an approximately right
    hypothesis into a hack where a single hand-made test misses.
    """

    name = "diff-gen"
    uses_llm = True

    def __init__(self, rounds: int = 2, seeds: int = 60):
        self.rounds = rounds
        self.seeds = seeds

    def run(self, s: Session) -> None:
        from hacker.runner import Solution

        brutes = s.ctx.brutes
        reference = (
            brutes[0].source.read_text(encoding="utf-8", errors="replace")[:MAX_CODE_CHARS]
            if brutes
            else "(not available: reason about the statement instead)"
        )
        prompt = prompts.DIFF_GEN.format(
            statement=s.ctx.task.statement,
            spec=s.ctx.spec_text,
            reference=reference,
            lang=s.lang,
            code=_code(s),
        )
        messages = [{"role": "user", "content": prompt}]
        for r in range(self.rounds):
            if not s.can_call_llm():
                return
            answer = s.chat(messages, tag=self.name, sample=r)
            program = extract_code(answer, "python")
            produced = invalid = errors = 0
            example = ""
            if program:
                gen = Solution.from_code(program, ".py", name="diffgen.py")
                for seed in range(1, self.seeds + 1):
                    out = gen.run("", 10.0, args=[str(seed)])
                    if not out.ok or not out.stdout.strip():
                        errors += 1
                        if errors >= 5 and produced == 0:
                            break
                        continue
                    produced += 1
                    res = s.check(out.stdout, self.name)
                    if s.found is not None or s.out_of_budget():
                        return
                    if res is not None and res.valid is False:
                        invalid += 1
                    elif res is not None and not example:
                        example = f"; e.g. on\n{out.stdout[:300]}\nboth printed {res.reason!r}"
            messages += [
                {"role": "assistant", "content": answer},
                {
                    "role": "user",
                    "content": prompts.DIFF_GEN_RETRY.format(
                        produced=produced, invalid=invalid, errors=errors, example=example
                    ),
                },
            ]
