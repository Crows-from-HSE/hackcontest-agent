"""Per-task analysis, done ONCE per problem and shared by all its wrong solutions (#11).

Builds a `TaskContext`:
- samples parsed from the statement;
- input spec (format, constraints, multitest, answer uniqueness) — LLM, JSON;
- validator (#4): LLM-written, self-checked: must accept every sample and reject garbage;
- oracle: the reference if we have it, otherwise a consensus of LLM-written brute forces,
  each verified on the samples;
- random generator with profiles tiny/small/edge/max, checked against the validator.

All generated programs are saved to the context's work dir: they are artifacts for the
defense and for debugging a miss.
"""

from __future__ import annotations

import json
import re
import shlex
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from hacker import prompts
from hacker.judge import (
    Checker,
    ConsensusOracle,
    ExternalChecker,
    Oracle,
    SafeChecker,
    float_checker,
    tokens_equal,
)
from hacker.llm import LLM, extract_code, extract_json
from hacker.runner import Solution, Verdict
from hacker.task import Task, allows_any_answer

GEN_PROFILES = ("tiny", "small", "edge", "max")
SMALL_PROFILES = ("tiny", "small", "edge")


def log(msg: str) -> None:
    print(msg, flush=True)


# --- samples ---------------------------------------------------------------------------

_IN_HDR = (
    r"(?:sample[ \t]*)?input(?:[ \t]*\d+)?|входные[ \t]+данные|ввод"
    r"|пример[ \t]+входных[ \t]+данных"
)
_OUT_HDR = (
    r"(?:sample[ \t]*)?output(?:[ \t]*\d+)?|выходные[ \t]+данные|вывод"
    r"|пример[ \t]+выходных[ \t]+данных"
)
_STOP_HDR = r"note|notes|explanation|примечани[ея]|пояснени[ея]|замечани[ея]"
_HDR_LINE = re.compile(
    rf"^[ \t]*(?:#+[ \t]*)?\**[ \t]*({_IN_HDR}|{_OUT_HDR}|{_STOP_HDR})[ \t]*:?[ \t]*\**[ \t]*$",
    re.I | re.M,
)


def _clean_block(text: str) -> str:
    text = re.sub(r"^```\w*\s*\n|\n```\s*$", "", text.strip())
    lines = [ln.rstrip() for ln in text.strip("\n").splitlines()]
    return "\n".join(lines).strip("\n") + "\n" if any(lines) else ""


def parse_samples(statement: str) -> list[tuple[str, str]]:
    """Find (input, output) examples by Input/Output headers (English and Russian).

    Only headers that sit on their own line count, so 'The input consists of...' in the
    legend is not mistaken for a sample.
    """
    ex = _EXAMPLES_HDR.search(statement)
    if ex is not None:
        found = parse_samples_from(statement[ex.end() :])
        if found:
            return found
    return parse_samples_from(statement)


_EXAMPLES_HDR = re.compile(
    r"^[ \t]*(?:#+[ \t]*)?\**[ \t]*"
    r"(?:examples?|samples?|sample[ \t]+tests?|примеры?|пример[ \t]*\d*)"
    r"[ \t]*:?[ \t]*\**[ \t]*$",
    re.I | re.M,
)


def parse_samples_from(statement: str) -> list[tuple[str, str]]:
    marks = [(m.start(), m.end(), m.group(1).lower()) for m in _HDR_LINE.finditer(statement)]
    # The first "Input"/"Output" headers are usually the format sections; samples are the
    # pairs whose bodies look like data. We take every Input header followed by an Output.
    samples = []
    for i, (_s, e, kind) in enumerate(marks):
        if not re.match(_IN_HDR, kind, re.I):
            continue
        if i + 1 >= len(marks) or not re.match(_OUT_HDR, marks[i + 1][2], re.I):
            continue
        inp = statement[e : marks[i + 1][0]]
        out_end = marks[i + 2][0] if i + 2 < len(marks) else len(statement)
        out = statement[marks[i + 1][1] : out_end]
        inp, out = _clean_block(inp), _clean_block(out)
        if inp and out and _looks_like_data(inp):
            samples.append((inp, _trim_output(out)))
    return samples


def _looks_like_data(block: str) -> bool:
    """False for prose: a line with 4+ words of letters and sentence punctuation.

    Single words ("codeforces"), binary strings and numbers are data.
    """
    if not block.split():
        return False
    for line in block.splitlines():
        words = re.findall(r"[A-Za-zА-Яа-яЁё]{2,}", line)
        if len(words) >= 4 and re.search(r"[.,;:!?)]\s|[.,;:!?]$", line.strip()):
            return False
    return True


def _trim_output(out: str) -> str:
    # Output block may run into the next section ("Examples", prose) — cut at a blank line
    # followed by prose.
    parts = re.split(r"\n\s*\n", out.strip("\n"))
    kept = [parts[0]]
    for p in parts[1:]:
        if _looks_like_data(p):
            kept.append(p)
        else:
            break
    return "\n".join(kept).strip("\n") + "\n"


# --- context ---------------------------------------------------------------------------


@dataclass
class TaskContext:
    task: Task
    workdir: Path
    samples: list[tuple[str, str]] = field(default_factory=list)
    spec: dict = field(default_factory=dict)
    spec_text: str = ""
    validator: Solution | None = None
    validator_trusted: bool = False  # accepts every sample
    validator_strict: bool = False  # also rejects garbage / out-of-range input
    brutes: list[Solution] = field(default_factory=list)
    oracle: Oracle | None = None
    oracle_is_reference: bool = False
    generator: Solution | None = None
    gen_profiles: list[str] = field(default_factory=list)
    checker: Checker = tokens_equal
    answer_unique: bool = True
    notes: list[str] = field(default_factory=list)

    def validate(self, test: str) -> bool:
        if self.validator is None:
            return True
        return self.validator.run(test, 10.0).ok

    def validation_error(self, test: str) -> str:
        if self.validator is None:
            return ""
        res = self.validator.run(test, 10.0)
        return "" if res.ok else (res.stderr.strip()[-300:] or f"exit code {res.returncode}")

    def generate(self, seed: int, profile: str) -> str | None:
        if self.generator is None or (self.gen_profiles and profile not in self.gen_profiles):
            return None
        res = self.generator.run("", 10.0, args=[str(seed), profile])
        if not res.ok or not res.stdout.strip():
            return None
        return normalize_test(res.stdout)

    def summary(self) -> dict:
        return {
            "samples": len(self.samples),
            "validator": bool(self.validator),
            "validator_trusted": self.validator_trusted,
            "validator_strict": self.validator_strict,
            "gen_profiles": self.gen_profiles,
            "brutes": [b.name for b in self.brutes],
            "oracle": getattr(self.oracle, "name", None),
            "oracle_is_reference": self.oracle_is_reference,
            "generator": bool(self.generator),
            "answer_unique": self.answer_unique,
            "notes": self.notes,
        }


def normalize_test(text: str) -> str:
    lines = [ln.rstrip() for ln in text.replace("\r\n", "\n").strip("\n").split("\n")]
    return "\n".join(lines) + "\n"


def run_program(code: str, name: str, timeout: float = 20.0) -> str | None:
    """Run an LLM-written test-printing program, return its normalized stdout."""
    res = Solution.from_code(code, ".py", name=name).run("", timeout)
    if not res.ok or not res.stdout.strip():
        return None
    return normalize_test(res.stdout)


class Analyzer:
    def __init__(
        self, llm: LLM, use_reference: bool = False, n_brutes: int = 2, sample_tl: float = 10.0
    ):
        self.sample_tl = sample_tl
        self.llm = llm
        self.use_reference = use_reference
        self.n_brutes = n_brutes

    def ask_code(self, prompt: str, tag: str, sample: int = 0, history=None) -> tuple[str, str]:
        messages = [*(history or []), {"role": "user", "content": prompt}]
        temperature = None if sample == 0 else 0.7  # retries: don't echo the same code
        answer = self.llm.chat(
            messages, system=prompts.SYSTEM, tag=tag, sample=sample, temperature=temperature
        )
        return answer, extract_code(answer, "python") or ""

    # --- steps -----------------------------------------------------------------------

    def build_spec(self, ctx: TaskContext) -> None:
        statement = ctx.task.statement
        try:
            answer = self.llm.chat(
                prompts.SPEC.format(statement=statement), system=prompts.SYSTEM, tag="spec"
            )
            spec = extract_json(answer)
            if not isinstance(spec, dict):
                raise ValueError("spec is not an object")
        except Exception as e:  # noqa: BLE001 — a failed spec must not kill the pipeline
            ctx.notes.append(f"spec failed: {e}")
            spec = {}
        ctx.spec = spec
        cons = spec.get("constraints") or []
        if isinstance(cons, str):
            cons = [cons]
        ctx.spec_text = (
            f"Input format: {spec.get('input_format', 'see statement')}\n"
            + "Constraints:\n"
            + "\n".join(f"- {c}" for c in cons)
        ).strip()
        unique = ctx.task.answer_unique
        if unique is None:
            unique = spec.get("answer_unique", True) is not False
            if allows_any_answer(statement):
                unique = False
        ctx.answer_unique = bool(unique)
        if spec.get("float_output"):
            ctx.checker = float_checker(1e-6)
            ctx.answer_unique = True  # tolerance checker makes the comparison meaningful

    def build_validator(self, ctx: TaskContext, attempts: int = 3) -> None:
        """Hard requirement: accept every sample. Strictness (rejecting garbage) is soft:
        one extra attempt, then the validator is used anyway and the gap is noted."""
        if ctx.task.validator is not None:
            ctx.validator = Solution(ctx.task.validator, name="validator(human)")
            ctx.validator_trusted = ctx.validator_strict = True
            return
        prompt = prompts.VALIDATOR.format(statement=ctx.task.statement, spec=ctx.spec_text)
        history: list = []
        lenient: tuple[Solution, str] | None = None
        for attempt in range(attempts):
            answer, code = self.ask_code(prompt, "validator", sample=attempt, history=history)
            if not code:
                problem = "the answer contained no ```python block"
            else:
                sol = Solution.from_code(code, ".py", name="validator.py")
                hard, problem = self._validator_problem(sol, ctx)
                if problem is None:
                    ctx.validator, ctx.validator_trusted, ctx.validator_strict = sol, True, True
                    (ctx.workdir / "validator.py").write_text(code)
                    return
                if not hard:
                    lenient = (sol, code)
                    if attempt >= 1:
                        break  # good enough: accepts samples, just lenient
            history += [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": answer},
            ]
            prompt = prompts.VALIDATOR_FIX.format(problem=problem, code=code)
        if lenient is not None:
            ctx.validator, ctx.validator_trusted = lenient[0], True
            (ctx.workdir / "validator.py").write_text(lenient[1])
            ctx.notes.append("validator accepts samples but is lenient on garbage input")
        else:
            ctx.notes.append("no validator accepting the samples: constraints are NOT checked")

    def _validator_problem(self, sol: Solution, ctx: TaskContext) -> tuple[bool, str | None]:
        """(is_hard_failure, problem). Empty input is rejected by the session itself."""
        for inp, _ in ctx.samples:
            res = sol.run(inp, 10.0)
            if not res.ok:
                why = res.stderr.strip()[-300:] or f"exit code {res.returncode}"
                return True, (
                    f"it rejects a sample input which is valid:\n{inp}\nreason: {why}\n"
                    "Check only the constraints from the Input section; do not solve the problem."
                )
        bad_inputs = ["abc def\n"]
        if ctx.samples:
            bad_inputs.append(re.sub(r"\d+", "1000000000000000000000", ctx.samples[0][0]))
        for bad in bad_inputs:
            if sol.run(bad, 10.0).ok:
                return False, f"it accepts an invalid input:\n{bad!r}"
        return False, None

    def build_checker(self, ctx: TaskContext, attempts: int = 2) -> None:
        """Only for problems with several correct outputs: without a checker a mismatch is no
        proof of WA. Hard requirement: accepts each sample output against itself."""
        if ctx.answer_unique:
            return
        if ctx.task.checker is not None:
            ctx.checker = SafeChecker(ExternalChecker(Solution(ctx.task.checker, name="checker")))
            ctx.answer_unique = True
            return
        if not ctx.samples:
            ctx.notes.append("answer not unique, no samples to verify a checker")
            return
        prompt = prompts.CHECKER.format(statement=ctx.task.statement)
        history: list = []
        for attempt in range(attempts):
            answer, code = self.ask_code(prompt, "checker", sample=attempt, history=history)
            if not code:
                continue
            ext = ExternalChecker(Solution.from_code(code, ".py", name="checker.py"))
            problem = None
            for inp, out in ctx.samples:
                if not ext(inp, out, out):
                    problem = f"it rejects the sample output, which is correct:\n{inp}\n---\n{out}"
                    break
                if ext(inp, out, "abc\n"):
                    problem = f"it accepts garbage output 'abc' for input:\n{inp}"
                    break
            if problem is None:
                ctx.checker = SafeChecker(ext)
                ctx.answer_unique = True  # a real checker makes WA provable again
                (ctx.workdir / "checker.py").write_text(code)
                return
            history += [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": answer},
            ]
            prompt = f"Your checker is wrong: {problem}\nFix it. Answer with one ```python block."
        ctx.notes.append("answer not unique and no working checker: only RE/TL count")

    def build_oracle(self, ctx: TaskContext) -> None:
        if self.use_reference and ctx.task.reference is not None:
            ctx.oracle = Solution(ctx.task.reference, name="reference")
            ctx.oracle_is_reference = True
            return
        if not ctx.answer_unique and ctx.checker is tokens_equal:
            ctx.notes.append("answer is not unique and there is no checker: only RE/TL count")
            return
        for i, (kind, style) in enumerate(prompts.BRUTE_STYLES):
            if len(ctx.brutes) >= self.n_brutes:
                break
            sol = self._brute(ctx, i, kind, style)
            if sol is not None:
                ctx.brutes.append(sol)
        if ctx.brutes:
            ctx.oracle = ConsensusOracle(ctx.brutes, ctx.checker)
        else:
            ctx.notes.append("no brute force passes the samples: only RE/TL can be proven")

    def _brute(self, ctx: TaskContext, idx: int, kind: str, style: str) -> Solution | None:
        prompt = prompts.BRUTE.format(kind=kind, statement=ctx.task.statement, style=style)
        history: list = []
        for attempt in range(2):
            answer, code = self.ask_code(prompt, f"brute{idx}", sample=attempt, history=history)
            if not code:
                return None
            sol = Solution.from_code(code, ".py", name=f"brute{idx}.py")
            failure = None
            verified = 0
            for inp, out in ctx.samples:
                res = sol.run(inp, self.sample_tl)
                if res.verdict == Verdict.TL:
                    continue  # slow by design: samples may hold n = 10^9, not a failure
                if not res.ok or not ctx.checker(inp, out, res.stdout):
                    failure = (
                        inp,
                        out,
                        res.stdout if res.ok else f"<{res.verdict}> {res.stderr[-300:]}",
                    )
                    break
                verified += 1
            if failure is None:
                if verified == 0:
                    ctx.notes.append(f"brute{idx} unverified: no sample it can finish")
                (ctx.workdir / f"brute{idx}.py").write_text(code)
                return sol
            history += [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": answer},
            ]
            prompt = prompts.BRUTE_FIX.format(
                input=failure[0], expected=failure[1], actual=failure[2], code=code
            )
        return None

    def build_generator(self, ctx: TaskContext, attempts: int = 3) -> None:
        """Accepted when at least one small profile works; broken profiles are skipped."""
        prompt = prompts.GENERATOR.format(statement=ctx.task.statement, spec=ctx.spec_text)
        history: list = []
        for attempt in range(attempts):
            answer, code = self.ask_code(prompt, "generator", sample=attempt, history=history)
            if code:
                gen = Solution.from_code(code, ".py", name="gen.py")
                working, problem = self._generator_profiles(gen, ctx)
                if working:
                    ctx.generator, ctx.gen_profiles = gen, working
                    (ctx.workdir / "gen.py").write_text(code)
                    if problem:
                        ctx.notes.append(f"generator: only profiles {working} work")
                    return
            else:
                problem = "the answer contained no ```python block"
            history += [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": answer},
            ]
            prompt = f"Your generator is wrong: {problem}\nFix it. Answer with one ```python block."
        ctx.notes.append("no working generator")

    def _generator_profiles(self, gen: Solution, ctx: TaskContext) -> tuple[list[str], str | None]:
        working: list[str] = []
        first_problem: str | None = None
        for profile in GEN_PROFILES:
            seeds = range(1, 6) if profile != "max" else range(1, 2)
            bad, problem = 0, None
            for seed in seeds:
                res = gen.run("", 20.0, args=[str(seed), profile])
                if not res.ok or not res.stdout.strip():
                    problem = (
                        f"`python3 gen.py {seed} {profile}` failed: {res.verdict} "
                        f"{res.stderr.strip()[-300:]}"
                    )
                    break
                test = normalize_test(res.stdout)
                err = ctx.validation_error(test) if ctx.validator_trusted else ""
                if err:
                    bad += 1
                    problem = (
                        f"profile {profile!r} produced an invalid input, e.g.\n{test[:400]}\n"
                        f"validator says: {err}"
                    )
            if problem is None or (bad and bad * 2 < len(seeds) and "failed" not in problem):
                working.append(profile)
            elif first_problem is None:
                first_problem = problem
        if not any(p in working for p in SMALL_PROFILES):
            return [], first_problem
        return working, first_problem

    # --- entry point -----------------------------------------------------------------

    def analyze(
        self, task: Task, workdir: Path, progress: Callable[[str], None] = log
    ) -> TaskContext:
        workdir.mkdir(parents=True, exist_ok=True)
        ctx = TaskContext(task=task, workdir=workdir)
        ctx.samples = parse_samples(task.statement)
        progress(f"[{task.name}] samples: {len(ctx.samples)}")
        self.build_spec(ctx)
        progress(
            f"[{task.name}] spec: unique={ctx.answer_unique} {shlex.quote(ctx.spec_text[:80])}"
        )
        self.build_validator(ctx)
        progress(f"[{task.name}] validator: {bool(ctx.validator)} trusted={ctx.validator_trusted}")
        self.build_checker(ctx)
        if ctx.checker is not tokens_equal:
            progress(f"[{task.name}] checker: {type(ctx.checker).__name__}")
        self.build_oracle(ctx)
        progress(f"[{task.name}] oracle: {getattr(ctx.oracle, 'name', None)}")
        self.build_generator(ctx)
        progress(f"[{task.name}] generator: {bool(ctx.generator)}")
        (workdir / "context.json").write_text(
            json.dumps({"spec": ctx.spec, **ctx.summary()}, indent=2, ensure_ascii=False)
        )
        return ctx
