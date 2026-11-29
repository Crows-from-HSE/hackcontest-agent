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
from concurrent.futures import ThreadPoolExecutor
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
from hacker.runner import CachedSolution, RunCache, Solution, Verdict
from hacker.task import PRECISION_RE, Task, allows_any_answer

GEN_PROFILES = ("tiny", "small", "edge", "max")
SMALL_PROFILES = ("tiny", "small", "edge")


def log(msg: str) -> None:
    print(msg, flush=True)


# --- samples ---------------------------------------------------------------------------

_IN_HDR = (
    r"(?:sample[ \t]*)?input(?:[ \t]*\d+)?|входные[ \t]+данные|ввод"
    r"|пример[ \t]+входных[ \t]+данных|стандартный[ \t]+ввод|standard[ \t]+input|stdin"
)
_OUT_HDR = (
    r"(?:sample[ \t]*)?output(?:[ \t]*\d+)?|выходные[ \t]+данные|вывод"
    r"|пример[ \t]+выходных[ \t]+данных|стандартный[ \t]+вывод|standard[ \t]+output|stdout"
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
    """Find (input, output) examples (English and Russian statements).

    1. Input/Output headers, each on its own line (Codeforces). Only whole-line headers
       count, so 'The input consists of...' in the legend is not mistaken for a sample.
    2. A table header with both words on one line ("Ввод | Вывод", Yandex Contest) followed
       by code blocks: input, output, input, output...
    3. "Example 1" / "Пример 1" sections without titles: the first two code blocks.
    Later layouts are tried only when the earlier ones find nothing, so statements that
    parsed before parse exactly the same.
    """
    ex = _EXAMPLES_HDR.search(statement)
    if ex is not None:
        found = parse_samples_from(statement[ex.end() :])
        if found:
            return found
    return (
        parse_samples_from(statement)
        or _samples_from_tables(statement)
        or _samples_from_example_sections(statement)
    )


_EXAMPLES_HDR = re.compile(
    r"^[ \t]*(?:#+[ \t]*)?\**[ \t]*"
    r"(?:(?:examples?|samples?|sample[ \t]+tests?)(?:[ \t]*\d+)?|примеры?|пример[ \t]*\d*)"
    r"[ \t]*:?[ \t]*\**[ \t]*$",
    re.I | re.M,
)
_TABLE_HDR = re.compile(
    rf"^[ \t|*#]*(?:{_IN_HDR})[ \t|*]+(?:{_OUT_HDR})[ \t|*]*$",
    re.I | re.M,
)
_FENCE = re.compile(r"```[\w+-]*[ \t]*\n(.*?)```", re.S)


def _pair_blocks(blocks: list[str]) -> list[tuple[str, str]]:
    samples = []
    for i in range(0, len(blocks) - 1, 2):
        inp, out = _clean_block(blocks[i]), _clean_block(blocks[i + 1])
        if inp and out and _looks_like_data(inp):
            samples.append((inp, _trim_output(out)))
    return samples


def _samples_from_tables(statement: str) -> list[tuple[str, str]]:
    """'Ввод <tab> Вывод' header row, then the cells' code blocks in reading order."""
    samples = []
    for m in _TABLE_HDR.finditer(statement):
        rest, pos, blocks = statement[m.end() :], 0, []
        for b in _FENCE.finditer(rest):
            if rest[pos : b.start()].strip(" \t\n|"):
                break  # prose between blocks: the table is over
            blocks.append(b.group(1))
            pos = b.end()
        samples += _pair_blocks(blocks)
    return samples


def _samples_from_example_sections(statement: str) -> list[tuple[str, str]]:
    """'Example 1' + two untitled code blocks (input, output), section by section."""
    heads = list(_EXAMPLES_HDR.finditer(statement))
    samples = []
    for k, h in enumerate(heads):
        end = heads[k + 1].start() if k + 1 < len(heads) else len(statement)
        samples += _pair_blocks(_FENCE.findall(statement[h.end() : end]))
    return samples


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
        inp, out = _clean_block(_fenced(inp)), _clean_block(_fenced(out))
        if inp and out and _looks_like_data(inp):
            samples.append((inp, _trim_output(out)))
    return samples


def _fenced(section: str) -> str:
    """A section that holds a ``` code block: its data is the first block. Otherwise the
    output of "Пример 1" ran into "```" and the "### Пример 2" header (contest 27.11)."""
    m = _FENCE.search(section)
    return m.group(1) if m else section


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
    # Inputs the validator must accept besides the samples (validator second opinion).
    must_accept: list[str] = field(default_factory=list)
    # (input, wrong solution) where the contest judge did NOT credit a WA claim: the wrong
    # solution's output there is correct, so a checker must accept it (contest rounds).
    judge_accepted: list[tuple[str, Path]] = field(default_factory=list)
    # Inputs the contest judge called INVALID_TEST: the validator must reject them (29.11,
    # finals task 4: "blocks do not intersect" was in the spec, the validator skipped it).
    must_reject: list[str] = field(default_factory=list)
    gen_rejected: tuple[str, str] | None = None  # (generated input, validator's complaint)
    checker: Checker = tokens_equal
    answer_unique: bool = True
    notes: list[str] = field(default_factory=list)
    # Shared by the 5 pairs of the task: deterministic runs, and tests that hacked a sibling.
    run_cache: RunCache = field(default_factory=RunCache)
    shared_hacks: list[str] = field(default_factory=list)
    ref_values: list[str] | None = None  # integers the reference computes (ref-values)

    def validate(self, test: str) -> bool:
        if self.validator is None:
            return True
        return self.run_cache.run(self.validator, test, 20.0).ok

    def validation_error(self, test: str) -> str:
        if self.validator is None:
            return ""
        res = self.run_cache.run(self.validator, test, 20.0)
        return "" if res.ok else (res.stderr.strip()[-300:] or f"exit code {res.returncode}")

    def generate(self, seed: int, profile: str) -> str | None:
        if self.generator is None or (self.gen_profiles and profile not in self.gen_profiles):
            return None
        res = self.run_cache.run(self.generator, "", 20.0, (str(seed), profile))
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


def run_program(
    code: str, name: str, timeout: float = 20.0, errors: list[str] | None = None
) -> str | None:
    """Run an LLM-written test-printing program, return its normalized stdout. On a failure
    the reason (traceback tail or "printed nothing") is appended to `errors`."""
    res = Solution.from_code(code, ".py", name=name).run("", timeout)
    if not res.ok or not res.stdout.strip():
        if errors is not None:
            errors.append(res.stderr.strip()[-600:] or f"{res.verdict}: it printed nothing")
        return None
    return normalize_test(strip_prose(res.stdout))


def strip_prose(text: str) -> str:
    """Drop debug sentences a test program printed before or after the input
    (27.11, wrong_3-4: "Collision found: 'aea' and 'ian' both hash to 20663" made the
    hash-collision test invalid)."""
    lines = text.strip("\n").split("\n")
    while lines and lines[0].strip() and not _looks_like_data(lines[0]):
        lines.pop(0)
    while lines and lines[-1].strip() and not _looks_like_data(lines[-1]):
        lines.pop()
    return "\n".join(lines) + "\n" if lines else text


class Analyzer:
    def __init__(
        self, llm: LLM, use_reference: bool = False, n_brutes: int = 2, sample_tl: float = 10.0
    ):
        # task name → (input, wrong solution) the contest judge accepted (TaskContext)
        self.judge_accepted: dict[str, list[tuple[str, Path]]] = {}
        self.judge_invalid: dict[str, list[str]] = {}
        # Ladder step: a later step asks for a NEW generator (another cache key), so stress
        # sees other random inputs (28.11: one generator missed 6-1, 6-5 and 8-5 in all steps).
        self.generator_variant = 0
        self.sample_tl = sample_tl
        self.llm = llm
        self.use_reference = use_reference
        self.n_brutes = n_brutes

    def ask_code(
        self, prompt: str, tag: str, sample: int = 0, history=None, temperature: float | None = None
    ) -> tuple[str, str]:
        messages = [*(history or []), {"role": "user", "content": prompt}]
        answer = self.llm.chat(
            messages, system=prompts.SYSTEM, tag=tag, sample=sample, temperature=temperature
        )
        return answer, extract_code(answer, "python") or ""

    def refine(
        self,
        prompt: str,
        tag: str,
        check: Callable[[str], tuple[str, str | None]],
        attempts: int,
        fix: Callable[[str, str], str],
        soft_after: int = 1,
    ) -> tuple[str | None, str | None]:
        """Ask for code until `check(code)` returns ("ok", None).

        `check` returns (status, problem) with status "ok" | "soft" | "fail"; a "soft" result
        is kept as a fallback and accepted after the second attempt. Odd attempts fix the code
        inside the conversation; even attempts resample from scratch with the lesson learned
        and a higher temperature — weak models tend to echo their own previous answer.
        Returns (code, status) of the accepted / best soft attempt, or (None, last problem).
        """
        history: list = []
        problem: str | None = None
        code = ""
        soft: str | None = None
        for attempt in range(attempts):
            if attempt == 0:
                msg, hist, temp = prompt, [], None
            elif attempt % 2 == 1 and code:
                msg, hist, temp = fix(problem or "", code), history, 0.5
            else:
                lesson = f"\n\nIMPORTANT: a previous attempt was wrong: {problem}\nAvoid this."
                msg, hist, temp = prompt + lesson, [], 0.8
            sample = attempt + (100 * self.generator_variant if tag == "generator" else 0)
            if tag == "generator" and self.generator_variant and attempt == 0:
                temp = 0.8  # a different generator, not the cached one
            answer, code = self.ask_code(msg, tag, sample=sample, history=hist, temperature=temp)
            history = [
                *hist,
                {"role": "user", "content": msg},
                {"role": "assistant", "content": answer},
            ]
            if not code:
                problem = "the answer contained no ```python block"
                continue
            status, problem = check(code)
            if status == "ok":
                return code, "ok"
            if status == "soft":
                soft = code
                if attempt >= soft_after:
                    break
        if soft is not None:
            return soft, "soft"
        return None, problem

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
        limit = ctx.task.meta.get("input_limit_bytes")
        if limit:
            cons = [*cons, f"the whole input file is at most {int(limit)} bytes (judge limit)"]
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
            elif not unique and not PRECISION_RE.search(statement):
                # The model guessed "several answers", the statement never says so: a lenient
                # generated checker then hides every WA (27.11, task 1: wrong_1-5 printed
                # "0 1" for "-1 -1" in 2121 tests, all accepted).
                unique = True
                ctx.notes.append("statement allows one answer only: outputs compared exactly")
        ctx.answer_unique = bool(unique)
        reals_only = bool(ctx.samples) and all(
            re.fullmatch(r"-?\d*\.\d+(?:[eE][-+]?\d+)?|-?\d+[eE][-+]?\d+", tok)
            for _, out in ctx.samples
            for tok in out.split()
        )
        if spec.get("float_output") and (unique or reals_only):
            # A tolerance checker makes the comparison meaningful — only when the rest of the
            # answer is unique. 29.11, finals task 2: a radius AND one of many colorings; the
            # tolerance checker compared colorings token by token and 5 of 5 sample "WA" were
            # correct answers. Not unique: build_checker writes a checker instead. Outputs of
            # real numbers only: the model's "not unique" is about precision (as before).
            ctx.checker = float_checker(1e-6)
            ctx.answer_unique = True

    def build_validator(self, ctx: TaskContext, attempts: int = 4) -> None:
        """Hard requirement: accept every sample. Strictness (rejecting garbage) is soft."""
        if ctx.task.validator is not None:
            ctx.validator = Solution(ctx.task.validator, name="validator(human)")
            ctx.validator_trusted = ctx.validator_strict = True
            return

        def check(code: str) -> tuple[str, str | None]:
            hard, problem = self._validator_problem(Solution.from_code(code, ".py"), ctx)
            return ("ok" if problem is None else "fail" if hard else "soft"), problem

        code, status = self.refine(
            prompts.VALIDATOR.format(statement=ctx.task.statement, spec=ctx.spec_text),
            "validator",
            check,
            attempts,
            lambda problem, code: prompts.VALIDATOR_FIX.format(problem=problem, code=code),
        )
        if code is None:
            ctx.notes.append(
                f"no validator accepting the samples ({status}): constraints NOT checked"
            )
            return
        ctx.validator = Solution.from_code(code, ".py", name="validator.py")
        ctx.validator_trusted = True
        ctx.validator_strict = status == "ok"
        (ctx.workdir / "validator.py").write_text(code, encoding="utf-8")
        if status == "soft":
            ctx.notes.append("validator accepts samples but is lenient on garbage input")

    def _validator_problem(self, sol: Solution, ctx: TaskContext) -> tuple[bool, str | None]:
        """(is_hard_failure, problem). Empty input is rejected by the session itself."""
        for inp in [s for s, _ in ctx.samples] + ctx.must_accept:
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
            # testlib rejects anything after the input: a generator that also printed its
            # answer passed a lenient validator and 3 "verified" tests were invalid (27.11).
            bad_inputs.append(ctx.samples[0][0] + "1 2 3\n")
        for bad in bad_inputs:
            if sol.run(bad, 10.0).ok:
                return False, f"it accepts an invalid input:\n{bad!r}"
        for bad in ctx.must_reject:
            if sol.run(bad, 10.0).ok:
                # Soft: a validator that misses one guarantee still beats none at all.
                return False, (
                    f"the official judge rejected this input as INVALID, your validator accepts "
                    f"it:\n{bad[:1500]}\nFind the constraint or guarantee of the Input section it "
                    "breaks (e.g. objects must not intersect, values distinct, a graph is a tree) "
                    "and check it."
                )
        return False, None

    def build_checker(self, ctx: TaskContext, attempts: int = 4) -> None:
        """Only for problems with several correct outputs: without a checker a mismatch is no
        proof of WA. Hard requirement: accepts each sample output against itself."""
        # A human checker.py wins even when the spec judged the answer unique: 29.11, task 2
        # (finals) had a float power plus any valid 2-coloring, and float_checker compared the
        # colors token by token, so every wrong solution "failed" the samples.
        if ctx.task.checker is not None:
            ctx.checker = SafeChecker(ExternalChecker(Solution(ctx.task.checker, name="checker")))
            ctx.answer_unique = True
            return
        if ctx.answer_unique:
            return
        if not ctx.samples:
            ctx.notes.append("answer not unique, no samples to verify a checker")
            return

        examples = self._judge_examples(ctx)

        def check(code: str) -> tuple[str, str | None]:
            ext = ExternalChecker(Solution.from_code(code, ".py", name="checker.py"))
            for inp, out in ctx.samples:
                if not ext(inp, out, out):
                    return (
                        "fail",
                        f"it rejects the sample output, which is correct:\n{inp}\n---\n{out}",
                    )
                if ext(inp, out, "abc\n"):
                    return "fail", f"it accepts garbage output 'abc' for input:\n{inp}"
            for inp, jury, accepted in examples:
                if not ext(inp, jury, accepted):
                    return "fail", (
                        "the official judge ACCEPTED output_file below as correct, but your "
                        f"checker rejects it.\ninput_file:\n{inp[:1500]}\n---\nanswer_file:\n"
                        f"{jury[:1500]}\n---\noutput_file:\n{accepted[:1500]}"
                    )
            return "ok", None

        prompt = prompts.CHECKER.format(statement=ctx.task.statement)
        if ctx.task.reference is not None:
            # The exact rules of the process (how a move, a key, a cost works) are in the
            # author's code: models got them wrong three times on task 3 (27.11).
            ref = ctx.task.reference.read_text(encoding="utf-8", errors="replace")[:12000]
            prompt += (
                "\n\nThe author's correct solution, for the exact rules of the process (it "
                "prints ONE of the correct outputs; other outputs may be correct too):\n"
                f"```\n{ref}\n```"
            )
        code, _ = self.refine(
            prompt,
            "checker",
            check,
            attempts,
            lambda problem, code: (
                f"Your checker is wrong: {problem}\nDo not recompute the optimal values: take "
                "them from answer_file. Fix it. Answer with one ```python block."
            ),
        )
        if code is None:
            ctx.notes.append("answer not unique and no working checker: only RE/TL count")
            return
        ctx.checker = SafeChecker(
            ExternalChecker(Solution.from_code(code, ".py", name="checker.py"))
        )
        ctx.answer_unique = True  # a real checker makes WA provable again
        (ctx.workdir / "checker.py").write_text(code, encoding="utf-8")

    def _judge_examples(self, ctx: TaskContext, limit: int = 4) -> list[tuple[str, str, str]]:
        """(input, reference output, wrong output) for inputs where the contest judge did not
        credit a WA: the wrong output is correct there. Only valid inputs (an invalid test is
        rejected for another reason: 27.11, task 7) and outputs that differ from the
        reference's (otherwise there is nothing to learn)."""
        if ctx.task.reference is None or not ctx.judge_accepted:
            return []
        ref = Solution(ctx.task.reference, name="reference")
        found = []
        for test, wrong_path in ctx.judge_accepted:
            if len(found) >= limit:
                break
            if ctx.validator is not None and not ctx.validate(test):
                continue
            jury, got = ref.run(test, 10.0), Solution(wrong_path).run(test, 10.0)
            if jury.ok and got.ok and jury.stdout.split() != got.stdout.split():
                found.append((test, jury.stdout, got.stdout))
        return found

    def build_oracle(self, ctx: TaskContext) -> None:
        if self.use_reference and ctx.task.reference is not None:
            ctx.oracle = CachedSolution(
                Solution(ctx.task.reference, name="reference"), ctx.run_cache
            )
            ctx.oracle_is_reference = True
            return
        if not ctx.answer_unique and ctx.checker is tokens_equal:
            ctx.notes.append("answer is not unique and there is no checker: only RE/TL count")
            return
        styles = list(enumerate(prompts.BRUTE_STYLES))
        # The first n_brutes styles are requested at once (each only waits on the model);
        # the next style is tried only if one of them failed — as the sequential order did.
        first = styles[: self.n_brutes]
        with ThreadPoolExecutor(max(1, len(first))) as pool:
            built = list(pool.map(lambda st: self._brute(ctx, st[0], *st[1]), first))
        ctx.brutes = [b for b in built if b is not None]
        for i, (kind, style) in styles[self.n_brutes :]:
            if len(ctx.brutes) >= self.n_brutes:
                break
            sol = self._brute(ctx, i, kind, style)
            if sol is not None:
                ctx.brutes.append(sol)
        if ctx.brutes:
            cached = [CachedSolution(b, ctx.run_cache) for b in ctx.brutes]
            ctx.oracle = ConsensusOracle(cached, ctx.checker)
        else:
            ctx.notes.append("no brute force passes the samples: only RE/TL can be proven")

    def _brute(self, ctx: TaskContext, idx: int, kind: str, style: str) -> Solution | None:
        verified_count = {}

        def check(code: str) -> tuple[str, str | None]:
            sol = Solution.from_code(code, ".py", name=f"brute{idx}.py")
            verified = 0
            for inp, out in ctx.samples:
                res = sol.run(inp, self.sample_tl)
                if res.verdict == Verdict.TL:
                    continue  # slow by design: samples may hold n = 10^9, not a failure
                actual = res.stdout if res.ok else f"<{res.verdict}> {res.stderr[-300:]}"
                if not res.ok or not ctx.checker(inp, out, res.stdout):
                    return "fail", prompts.BRUTE_FIX_PROBLEM.format(
                        input=inp, expected=out, actual=actual
                    )
                verified += 1
            verified_count[code] = verified
            return "ok", None

        code, _ = self.refine(
            prompts.BRUTE.format(kind=kind, statement=ctx.task.statement, style=style),
            f"brute{idx}",
            check,
            3,
            lambda problem, code: (
                f"{problem}\nCode:\n```python\n{code}```\n"
                "Find the mistake and fix it. Answer with one ```python block only."
            ),
        )
        if code is None:
            return None
        if verified_count.get(code, 0) == 0:
            ctx.notes.append(f"brute{idx} unverified: no sample it can finish")
        (ctx.workdir / f"brute{idx}.py").write_text(code, encoding="utf-8")
        return Solution.from_code(code, ".py", name=f"brute{idx}.py")

    def build_generator(self, ctx: TaskContext, attempts: int = 4) -> None:
        """Accepted when at least one small profile works; broken profiles are skipped."""
        profiles: dict[str, list[str]] = {}

        def check(code: str) -> tuple[str, str | None]:
            working, problem = self._generator_profiles(Solution.from_code(code, ".py"), ctx)
            profiles[code] = working
            if not working:
                return "fail", problem
            return ("ok" if problem is None else "soft"), problem

        code, status = self.refine(
            prompts.GENERATOR.format(statement=ctx.task.statement, spec=ctx.spec_text)
            + prompts.TOOLKIT,
            "generator",
            check,
            attempts,
            lambda problem, code: (
                f"Your generator is wrong: {problem}\nFix it. Answer with one ```python block."
            ),
            # A broken "max" profile loses every TL hack (27.11, task 3: duplicate names in
            # max): keep fixing it with all attempts before settling for fewer profiles.
            soft_after=attempts - 1,
        )
        if code is None:
            ctx.notes.append("no working generator")
            return
        ctx.generator = Solution.from_code(code, ".py", name="gen.py")
        ctx.gen_profiles = profiles[code]
        (ctx.workdir / "gen.py").write_text(code, encoding="utf-8")
        if status == "soft":
            ctx.notes.append(f"generator: only profiles {ctx.gen_profiles} work")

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
                size, limit = len(test.encode()), ctx.task.meta.get("input_limit_bytes")
                if limit and size > limit:
                    # The validator only says "too big" and the model sees 400 characters: it
                    # did not fix 1.24 MB against 1 MiB in all attempts (28.11, task 9).
                    bad += 1
                    problem = (
                        f"profile {profile!r} printed {size} bytes, the judge limit is {limit} "
                        f"bytes ({size - limit} too many): print fewer or shorter items, count "
                        "every character of a line (a minus sign too) and its newline"
                    )
                    continue
                err = ctx.validation_error(test) if ctx.validator_trusted else ""
                if err:
                    bad += 1
                    if ctx.gen_rejected is None:
                        ctx.gen_rejected = (test, err)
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

    def second_opinion(self, ctx: TaskContext) -> None:
        """The validator is a single point of failure: if it rejects what the generator makes,
        every candidate of the task is lost (LOG №8, 1549_C). Let the model arbitrate one
        rejected input; if it is valid, rewrite the validator so it must accept it and retry
        the generator."""
        if ctx.generator is not None or ctx.gen_rejected is None or ctx.task.validator:
            return
        test, err = ctx.gen_rejected
        answer = self.llm.chat(
            prompts.VALIDITY_JUDGE.format(
                statement=ctx.task.statement, spec=ctx.spec_text, test=test[:3000], reason=err
            ),
            system=prompts.SYSTEM,
            tag="second_opinion",
        )
        try:
            verdict = extract_json(answer)
        except ValueError:
            return
        if not (isinstance(verdict, dict) and verdict.get("valid") is True):
            ctx.notes.append("second opinion: the validator was right, generator is wrong")
            return
        ctx.notes.append(f"second opinion: validator rejected a valid input ({err[:80]})")
        old = (ctx.validator, ctx.validator_trusted, ctx.validator_strict)
        ctx.must_accept.append(test)
        ctx.gen_rejected = None
        self.build_validator(ctx)
        if not ctx.validator_trusted:  # could not fix it: keep the old one
            ctx.validator, ctx.validator_trusted, ctx.validator_strict = old
            return
        self.build_generator(ctx)

    # --- entry point -----------------------------------------------------------------

    @staticmethod
    def _describe(ctx: TaskContext, step: str) -> str:
        if step == "spec":
            return f"unique={ctx.answer_unique} {shlex.quote(ctx.spec_text[:80])}"
        if step == "validator":
            v = ctx
            return f"{bool(v.validator)} trusted={v.validator_trusted} strict={v.validator_strict}"
        if step == "checker":
            return type(ctx.checker).__name__ if ctx.checker is not tokens_equal else "tokens"
        if step == "oracle":
            return str(getattr(ctx.oracle, "name", None))
        if step == "second opinion":
            return "used" if ctx.must_accept else "not needed"
        return f"{bool(ctx.generator)} profiles={ctx.gen_profiles}"

    def analyze(
        self, task: Task, workdir: Path, progress: Callable[[str], None] = log
    ) -> TaskContext:
        workdir.mkdir(parents=True, exist_ok=True)
        ctx = TaskContext(task=task, workdir=workdir)
        ctx.judge_accepted = list(self.judge_accepted.get(task.name, []))
        ctx.must_reject = list(self.judge_invalid.get(task.name, []))
        ctx.samples = parse_samples(task.statement)
        progress(f"[{task.name}] samples: {len(ctx.samples)}")

        def run(name: str, step: Callable[[TaskContext], None]) -> None:
            try:
                step(ctx)
            except Exception as e:  # noqa: BLE001 — e.g. LLM outage: degrade, don't crash
                ctx.notes.append(f"{name} step failed: {e!r}"[:300])

        for name, step in (
            ("spec", self.build_spec),
            ("validator", self.build_validator),
            ("checker", self.build_checker),
        ):
            run(name, step)
            progress(f"[{task.name}] {name}: {self._describe(ctx, name)}")
        # Brute forces and the generator need only the spec, validator and checker: on a slow
        # model asking for them at once cuts the analysis time; the prompts are unchanged.
        with ThreadPoolExecutor(2) as pool:
            done = [
                pool.submit(run, "oracle", self.build_oracle),
                pool.submit(run, "generator", self.build_generator),
            ]
            for future in done:
                future.result()
        for name in ("oracle", "generator"):
            progress(f"[{task.name}] {name}: {self._describe(ctx, name)}")
        run("second opinion", self.second_opinion)
        progress(f"[{task.name}] second opinion: {self._describe(ctx, 'second opinion')}")
        (workdir / "context.json").write_text(
            json.dumps({"spec": ctx.spec, **ctx.summary()}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return ctx
