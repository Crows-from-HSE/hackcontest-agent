"""Command-line entry point.

hacker solve TASKS [--out answers] [--task-parallel N] [--resume]  contest: tests for every pair
hacker contest [--strategies free] [--rounds 2] [--dry-run]      download, solve, submit
hacker watch [--mine 2,3,6,7]                                    contest progress screen
hacker import SRC --out contest                                    organizers' files → task folders
hacker eval TASKS_ROOT --name NAME [--strategies a,b] [--limit N]  offline metric
hacker report RUN [RUN ...]                                        compare eval runs
hacker progress [--watch S] [--active]                             progress of eval runs
hacker check TEST --reference REF --wrong WRONG [--validator V]    judge one ready test
hacker fetch-cc --split valid --out data/cc                        build CodeContests set
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

from hacker.judge import judge, program_validator
from hacker.runner import Solution

if TYPE_CHECKING:
    from hacker.llm import LLM


def _cmd_check(args: argparse.Namespace) -> None:
    ref, wrong = Solution(args.reference), Solution(args.wrong)
    validator = program_validator(Solution(args.validator)) if args.validator else (lambda _: True)
    result = judge(
        args.test.read_text(encoding="utf-8"), ref, wrong, validator=validator, time_limit=args.tl
    )
    print(result.summary())


def _agent(args: argparse.Namespace, llm: LLM | None = None):
    from hacker.agent import Agent
    from hacker.llm import LLM
    from hacker.strategies import resolve_strategies
    from hacker.strategies.base import Budget

    strategies = resolve_strategies(args.strategies)
    budget = Budget(
        llm_calls=args.llm_budget,
        seconds=args.time_budget,
        llm_reserve=args.llm_reserve,
        judge_runs=args.judge_runs,
    )
    return Agent(
        LLM.from_env() if llm is None else llm,
        strategies=strategies,
        budget=budget,
        use_reference=args.use_reference,
        workdir=Path(args.workdir),
        use_peers=not args.no_peers,
        peer_fallback=args.peer_fallback,
        fallback=not args.no_fallback,
    )


def _cmd_solve(args: argparse.Namespace) -> None:
    from hacker.contest import format_summary, solve_all
    from hacker.task import load_tasks

    tasks = load_tasks(args.task)
    if args.only:
        tasks = [t for t in tasks if t.name in set(args.only.split(","))]
    deadline = args.deadline * 60 if args.deadline else None
    if args.strategies is None:  # no --strategies: the contest ladder, the agent escalates
        from hacker.contest import solve_ladder
        from hacker.ladder import LADDER, new_generator_for_step, step_args
        from hacker.llm import LLM

        llm = LLM.from_env()
        # Time is the limit on each step, not 400 candidates (as in `hacker contest`).
        args.judge_runs = max(args.judge_runs, 50000)

        def make_agent(i: int):
            agent = _agent(step_args(args, LADDER[i - 1]), llm=llm)
            new_generator_for_step(agent, i)
            return agent

        summary = solve_ladder(
            make_agent,
            len(LADDER),
            tasks,
            Path(args.out),
            task_parallel=args.task_parallel,
            resume=args.resume,
            deadline=deadline,
        )
        stats = llm.stats.as_dict()
    else:
        agent = _agent(args)
        summary = solve_all(
            agent,
            tasks,
            Path(args.out),
            task_parallel=args.task_parallel,
            resume=args.resume,
            deadline=deadline,
        )
        stats = agent.llm.stats.as_dict()
    print("\n" + format_summary(summary))
    print(f"\nsummary: {Path(args.out) / 'summary.json'}")
    print(f"submit: hacker pack {args.out} --out submit.zip")
    print(json.dumps(stats))


def contest_llm_config(cfg, origin: str, token: str, from_env: bool):
    """The model for `hacker contest`: the judge's endpoint with the team key, or (with
    --llm-from-env) LLM_BASE_URL / LLM_API_KEY / LLM_MODEL from .env (29.11: zveno.ai)."""
    from dataclasses import replace

    from hacker.contest_api import CONTEST_MODEL

    # Either way: a call that hits the hourly quota waits (~30 min of retries) instead of
    # leaving the task analysis without a validator or generator; tl answers reasoned past
    # 4096 tokens and lost the program (28.11, task 9).
    common = {
        "rate_limit_retries": max(cfg.rate_limit_retries, 20),
        "max_tokens": max(cfg.max_tokens, 8192),
    }
    if from_env:
        if not (cfg.base_url and cfg.model):
            raise SystemExit("--llm-from-env: set LLM_BASE_URL and LLM_MODEL in .env")
        return replace(cfg, **common)
    # extra_body of another provider (.env of the experiments) must not reach the judge's one.
    return replace(
        cfg,
        base_url=f"{origin}/v1",
        api_key=token,
        # HACK_MODEL: if the organizers switch the model (finals).
        model=os.environ.get("HACK_MODEL") or CONTEST_MODEL,
        extra_body=None,
        **common,
    )


def _start_timebox(args: argparse.Namespace):
    """`--time-limit MIN`: the whole run fits into it (closed testing: 30 min for all tasks,
    6 for one). A watchdog stops the solutions and exits 10 s before the hard limit; found
    tests are uploaded as soon as each pair is done, so they are already in."""
    if not getattr(args, "time_limit", 0):
        return None
    from hacker.runner import kill_all_children
    from hacker.timebox import Timebox

    timebox = Timebox(args.time_limit)

    def bail() -> None:
        print("time limit reached: stopping (found tests are already uploaded)", flush=True)
        kill_all_children()
        os._exit(0)

    timebox.watchdog(bail)
    return timebox


def _auto_parallel(requested: int, tasks: int) -> int:
    """Tasks at once under a time limit: all of them if the CPU allows (each task runs its 5
    pairs in parallel already); an explicit --task-parallel above 1 wins."""
    if requested > 1:
        return requested
    return max(1, min(tasks, (os.cpu_count() or 2) // 2))


def _cmd_contest(args: argparse.Namespace) -> None:

    from hacker.contest_api import ContestAPI, ContestError
    from hacker.llm import LLM, LLMConfig
    from hacker.online import download_tasks, read_catalogue, run_rounds

    timebox = _start_timebox(args)
    try:
        cfg = LLMConfig.from_env()
        api = ContestAPI.from_env()
        if args.client:
            api.client = str(Path(args.client).resolve())
        if api.client and not Path(api.client).is_file():
            raise ContestError(f"client.py not found: {api.client}")
        catalogue, limits, run = read_catalogue(api, args.out)
        if args.only:
            # Task numbers ("3") or single pairs ("3-1"): a task, several tasks or solutions.
            wanted = {x.strip() for x in args.only.split(",") if x.strip()}
            known = {t.group for t in catalogue} | {t.pair for t in catalogue}
            unknown = wanted - known
            if unknown:
                raise ContestError(f"Unknown tasks or pairs: {', '.join(sorted(unknown))}")
            catalogue = [t for t in catalogue if t.group in wanted or t.pair in wanted]

        print(f"Contest workspace: {run}", flush=True)
        tasks = download_tasks(api, catalogue, run / "tasks")
        llm_cfg = contest_llm_config(cfg, api.origin, api.token, args.llm_from_env)
        if llm_cfg.cache_dir is None:
            # A restart must not wait for the model again on the same task analysis
            # (29.11 finals: up to 8 min per restart of task 5 without LLM_CACHE).
            from dataclasses import replace as _replace

            llm_cfg = _replace(llm_cfg, cache_dir=run / "llm-cache")
        if timebox is not None:
            # One answer must not eat a 6-minute task (29.11 rehearsal: a validator answer took
            # 248 s, a diff-gen one 531 s); a cut call is an ordinary LLM failure for the agent.
            from dataclasses import replace as _replace

            llm_cfg = _replace(llm_cfg, timeout=min(llm_cfg.timeout, 120.0))
        llm = LLM(llm_cfg)
        if timebox is not None:
            llm.hard_deadline = timebox.end
            args.task_parallel = _auto_parallel(args.task_parallel, len(tasks))
        args.workdir = args.workdir or run / "work"

        from hacker.ladder import LADDER, new_generator_for_step, step_args, step_for_round

        ladder = args.strategies is None  # no --strategies: the agent escalates by itself

        def agent_for_round(rnd: int, waves: int = 1):
            if ladder:
                step = step_for_round(rnd)
                step_ns = step_args(args, step)
            elif rnd == 1:
                step_ns = argparse.Namespace(**vars(args))
            else:
                # Pairs left after a round: the full system with more time, rejected tests
                # excluded.
                step_ns = argparse.Namespace(**vars(args))
                step_ns.strategies = args.next_strategies
                step_ns.time_budget = args.next_time_budget or 2 * args.time_budget
            if timebox is not None:
                step_ns.time_budget = timebox.pair_seconds(rnd, step_ns.time_budget, waves)
            print(
                f"round {rnd}: {step_ns.strategies or 'default'}, {step_ns.time_budget:.0f} s and "
                f"{step_ns.llm_budget} LLM calls per pair"
                + (f", {timebox.left():.0f} s left" if timebox is not None else ""),
                flush=True,
            )
            agent = _agent(step_ns, llm=llm)
            if ladder:
                new_generator_for_step(agent, rnd)
            return agent

        run_rounds(
            api,
            tasks,
            catalogue,
            limits,
            run,
            agent_for_round,
            rounds=args.rounds or (len(LADDER) if ladder else 2),
            task_parallel=args.task_parallel,
            resume=args.resume,
            deadline=args.deadline * 60 if args.deadline else None,
            dry_run=args.dry_run,
            one_shot=not args.multi_submit,
            verified_only=args.verified_only,
            timebox=timebox,
            fresh=args.fresh and args.dry_run,
        )
        print(json.dumps(llm.stats.as_dict()))
    except (ContestError, OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"hacker contest: {exc}") from exc


def _cmd_run(args: argparse.Namespace) -> None:
    from hacker.launch import run_parallel

    raise SystemExit(run_parallel(args))


def _cmd_watch(args: argparse.Namespace) -> None:
    from hacker.watch import watch

    try:
        watch(set(filter(None, args.mine.split(","))), args.every, args.log)
    except KeyboardInterrupt:
        pass


def _cmd_eval(args: argparse.Namespace) -> None:
    from hacker.evaluate import evaluate, log_row
    from hacker.task import load_tasks

    tasks = load_tasks(args.tasks)
    if args.only:
        tasks = [t for t in tasks if t.name in set(args.only.split(","))]
    tasks = tasks[: args.limit] if args.limit else tasks
    if args.ladder:
        from hacker.evaluate import evaluate_ladder
        from hacker.ladder import LADDER, new_generator_for_step, step_args
        from hacker.llm import LLM

        llm = LLM.from_env()
        # Contest conditions: time is the limit, not 400 candidates (stress-more, #109).
        args.judge_runs = max(args.judge_runs, 50000)

        def make_agent(step):
            agent = _agent(step_args(args, step), llm=llm)
            new_generator_for_step(agent, LADDER.index(step) + 1)
            return agent

        summary = evaluate_ladder(
            make_agent,
            LADDER,
            tasks,
            args.name,
            Path(args.out),
            task_parallel=args.task_parallel,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        print("\nСтрока для experiments/LOG.md:\n" + log_row(summary))
        return
    agent = _agent(args)
    summary = evaluate(
        agent,
        tasks,
        args.name,
        Path(args.out),
        task_parallel=args.task_parallel,
        deadline=args.deadline * 60 if args.deadline else None,
        resume=args.resume,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\nСтрока для experiments/LOG.md:\n" + log_row(summary))


def _cmd_import(args: argparse.Namespace) -> None:
    from hacker.analysis import parse_samples
    from hacker.importer import import_path
    from hacker.task import Task

    for d in import_path(args.src, Path(args.out)):
        t = Task.load(d)
        tl = t.meta.get("time_limit", "? (default 2 s, check meta.json)")
        samples = len(parse_samples(t.statement))
        print(f"{d}: {len(t.wrongs)} solutions, {samples} samples, time limit {tl}")
        if t.reference is not None:
            print(f"  reference: {t.reference.name} (run with --use-reference)")
        if not samples:
            # Without samples the brute forces and the validator cannot be verified.
            print(f"  WARNING: no samples found — check {d / 'statement.md'} (rehearsal, LOG №33)")
        if "time_limit" not in t.meta:
            print(f"  WARNING: time limit not found — set time_limit in {d / 'meta.json'}")
        for p in t.unsupported:
            print(f"  WARNING: {p.name}: language not supported, this pair cannot be hacked")


def _cmd_report(args: argparse.Namespace) -> None:
    from hacker.evaluate import report

    print(report(args.runs))


def _cmd_progress(args: argparse.Namespace) -> None:
    import time

    from hacker.evaluate import progress

    while True:
        text = progress(Path(args.out), only_active=args.active)
        if args.watch:
            print("\033[2J\033[H" + time.strftime("%H:%M:%S") + "\n" + text, flush=True)
            time.sleep(args.watch)
        else:
            print(text)
            return


def _cmd_fetch(args: argparse.Namespace) -> None:
    from hacker.datasets import BuildConfig, build

    cfg = BuildConfig(max_problems=args.max_problems, max_wrong=args.max_wrong)
    results = build(args.split, Path(args.out), cfg)
    ok = sum(r["status"] == "ok" for r in results)
    print(f"built {ok} tasks into {args.out} (looked at {len(results)} problems)")


def _cmd_pack(args: argparse.Namespace) -> None:
    from hacker.contest import ZIP_LIMIT, pack_answers

    packed, skipped = pack_answers(args.answers, args.out, verified_only=args.verified_only)
    print(f"packed {len(packed)} tests into {args.out}: {', '.join(packed)}")
    for why in skipped:
        print(f"  WARNING: skipped {why}")
    size = args.out.stat().st_size
    if size > ZIP_LIMIT:
        print(f"  WARNING: {size / 2**20:.1f} MiB > 15 MiB upload limit: split by --only tasks")


def _agent_args(p: argparse.ArgumentParser, online: bool = False) -> None:
    p.add_argument(
        "--strategies",
        help='one pass with these strategies: comma-separated or "free" (no LLM per pair), '
        '"default" (all). Not given: the ladder (contest, solve)',
    )
    p.add_argument(
        "--llm-budget", type=int, default=12, help="LLM calls per pair (ladder: set per step)"
    )
    p.add_argument(
        "--time-budget",
        type=float,
        default=300.0,
        help="seconds per pair (ladder: 300 / 600 / 900 per step)",
    )
    p.add_argument(
        "--judge-runs",
        type=int,
        default=400,
        help="candidates judged per pair (contest: 50000, time is the limit there)",
    )
    p.add_argument(
        "--llm-reserve",
        type=float,
        default=0.4,
        help="share of --time-budget kept for LLM strategies (0: free ones may use it all)",
    )
    p.add_argument(
        "--workdir",
        default=None if online else ".cache/work",
        help="generated validators/brutes/gens",
    )
    p.add_argument("--no-peers", action="store_true", help="ablation: no PeerOracle")
    if not online:  # `hacker contest` always uses the author solution it downloads
        p.add_argument(
            "--use-reference",
            action="store_true",
            help="let the agent use ref.* as oracle (default: contest-like, no reference)",
        )
    p.add_argument(
        "--no-fallback",
        action="store_true",
        help="leave a pair empty instead of submitting an unverified best guess",
    )
    p.add_argument(
        "--peer-fallback",
        action="store_true",
        help="when the brute force times out, judge the test by peers (off: no gain on hard-25)",
    )


def _solve_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--only", help="comma-separated task names")
    p.add_argument("--task-parallel", type=int, default=1, help="tasks solved at once")
    p.add_argument(
        "--resume",
        action="store_true",
        help="skip tasks with saved reports (after a crash or reboot)",
    )
    p.add_argument(
        "--deadline", type=float, default=0, help="minutes: do not start tasks after this"
    )


MAIN_HELP = """\
Agent that finds counter-tests: for each wrong solution of a task, an input on which it
gives a wrong answer, crashes or exceeds the time limit. Tests are found by the agent
(stress, mutations, LLM strategies), never written by hand.

Most used:
  hacker run                          closed testing: all tasks, 2 modes in parallel, 30 min
  hacker contest                      the official judge: download tasks, find tests, submit
  hacker solve TASKS --use-reference  a folder of tasks: tests into answers/<task>/*.txt
  hacker pack answers --out submit.zip
  hacker check TEST --reference REF --wrong WRONG

Without --strategies, `contest` and `solve` run the ladder by themselves: free strategies
(5 min per pair) → tl/targeted (10 min) → diff-gen/direct (15 min), each step only on the
pairs left. `hacker <command> --help` lists every option.

Environment (.env in the current folder is read; see .env.example):
  HACK_TOKEN / HACK_TOKEN_FILE  team key of the judge (contest; also its LLM endpoint)
  HACK_SERVER                   judge URL (default: https://hack-contest.hse-hack-club.ru)
  HACK_MODEL                    judge's model (default: Qwen/Qwen3-Coder-Next)
  LLM_BASE_URL, LLM_API_KEY, LLM_MODEL   any OpenAI-compatible model (solve/eval)
  LLM_MAX_TOKENS, LLM_MAX_CONCURRENCY, LLM_CACHE (folder: reproducible reruns)
Guide for a first run: docs/for-organizers.md.
"""


def _sub(sub, name: str, help: str, description: str = "", epilog: str = ""):
    return sub.add_parser(
        name,
        help=help,
        description=description or help,
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )


def _version() -> str:
    try:
        from importlib.metadata import version

        return version("hacker")
    except Exception:  # noqa: BLE001 — running from a source tree without install
        return "dev"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="hacker", description=MAIN_HELP, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--version", action="version", version=f"hacker {_version()}")
    sub = parser.add_subparsers(dest="cmd", required=True, metavar="command")

    check = _sub(
        sub,
        "check",
        "check a ready test against two solutions",
        "Run the reference and the wrong solution on TEST and print the verdict\n"
        "(COUNTER-TEST WA/RE/TL or no).",
        "example:\n  hacker check tasks/example/test.txt --reference tasks/example/ref.py \\\n"
        "    --wrong tasks/example/wrong_overflow.cpp --validator tasks/example/validator.py",
    )
    check.add_argument("test", type=Path)
    check.add_argument("--reference", type=Path, required=True)
    check.add_argument("--wrong", type=Path, required=True)
    check.add_argument("--validator", type=Path, help="program: stdin test → exit 0 if valid")
    check.add_argument("--tl", type=float, default=2.0)
    check.set_defaults(func=_cmd_check)

    solve = _sub(
        sub,
        "solve",
        "find counter-tests for every wrong solution of a task",
        "Find a counter-test for every wrong solution of a task or of a folder of tasks.\n"
        "Task folder: statement.md, ref.* (author solution), wrong_*.{py,cpp,c,java},\n"
        'optional meta.json {"time_limit": 2} — see tasks/README.md.\n'
        "Without --strategies the ladder runs (3 steps, each on the pairs left).\n"
        "Result: <out>/<task>/wrong_*.txt (the tests), report.json, <out>/summary.json.",
        "examples:\n"
        "  hacker solve tasks --use-reference --task-parallel 2      the ladder, all tasks\n"
        "  hacker solve tasks/example --use-reference --strategies free   one quick pass\n"
        "  hacker pack answers --out submit.zip                      <task>-<n>.in archive",
    )
    solve.add_argument("task", type=Path, help="task folder or folder of tasks")
    solve.add_argument("--out", default="answers", help="answers folder (default: answers)")
    _solve_args(solve)
    _agent_args(solve)
    solve.set_defaults(func=_cmd_solve)

    contest = _sub(
        sub,
        "contest",
        "download, solve, pack and submit contest tests",
        "The official judge end to end: download the tasks (statements, wrong solutions,\n"
        "reference), find tests, upload each pair's test as soon as it is found, read the\n"
        "verdicts and attack the pairs left with the next ladder step. Needs HACK_TOKEN.",
        "examples:\n"
        "  hacker contest                           all tasks, the ladder (3 rounds)\n"
        "  hacker contest --only 2,9 --task-parallel 2\n"
        "  hacker contest --dry-run --rounds 1      prepare files, upload nothing\n"
        "  hacker watch                             progress screen in another terminal",
    )
    contest.add_argument(
        "--out", type=Path, default=Path("data/contest"), help="workspace (default: data/contest)"
    )
    contest.add_argument(
        "--fresh",
        action="store_true",
        help="with --dry-run: attack every pair as if none were hacked (a rehearsal)",
    )
    contest.add_argument(
        "--client",
        help="submit through the organizers' client.py (path; or set HACK_CLIENT); reading "
        "tasks and verdicts goes to the same API directly",
    )
    contest.add_argument(
        "--time-limit",
        type=float,
        default=0,
        help="minutes for the whole run (closed testing: 30 for all tasks, 6 for one); the "
        "ladder is cut to fit and the run stops before the limit",
    )
    contest.add_argument(
        "--llm-from-env",
        action="store_true",
        help="the model from LLM_BASE_URL / LLM_API_KEY / LLM_MODEL in .env (e.g. zveno.ai) "
        "instead of the judge's endpoint",
    )
    contest.add_argument("--dry-run", action="store_true", help="prepare files without uploading")
    contest.add_argument(
        "--multi-submit",
        action="store_true",
        help="send another test to a pair the judge did not credit (default: one test per "
        "pair, never a second one; guesses go last — closed testing, 29.11)",
    )
    contest.add_argument(
        "--verified-only",
        action="store_true",
        help="do not upload fallback guesses (they cost nothing on this judge)",
    )
    contest.add_argument(
        "--rounds",
        type=int,
        default=None,
        help="rounds (default: the ladder's 3 steps; 2 with --strategies)",
    )
    contest.add_argument(
        "--next-strategies",
        default="default",
        help="strategies for rounds after the first (default: the full system)",
    )
    contest.add_argument(
        "--next-time-budget",
        type=float,
        default=0,
        help="seconds per pair after the first round (0: twice --time-budget)",
    )
    _solve_args(contest)
    _agent_args(contest, online=True)
    # 400 candidates stopped stress-more after ~60 s of a 900 s pair (27.11, wrong_3-2).
    contest.set_defaults(func=_cmd_contest, use_reference=True, judge_runs=50000)

    rn = _sub(
        sub,
        "run",
        "closed testing: all tasks, two modes in parallel, within the time limit",
        "One command for the whole launch: two `hacker contest` processes (free strategies and\n"
        "LLM strategies) attack all tasks of the judge at once, submit each test as soon as it\n"
        "is found and stop before the time limit. Needs HACK_TOKEN (the judge key; the model\n"
        "is the judge's one unless --llm-from-env).",
        "examples:\n"
        "  hacker run                          all tasks, 30 minutes\n"
        "  hacker run --only 3 --time-limit 6  one task, 6 minutes\n"
        "  hacker run --client client.py       submit through the organizers' client.py",
    )
    rn.add_argument("--time-limit", type=float, default=30.0, help="minutes (default: 30)")
    rn.add_argument("--only", help="task numbers or pairs, e.g. 3 or 3-1,3-2 (default: all)")
    rn.add_argument("--client", help="the organizers' client.py to submit through")
    rn.add_argument("--llm-from-env", action="store_true", help="model from LLM_* in .env")
    rn.add_argument("--task-parallel", type=int, default=0, help="tasks at once (default: auto)")
    rn.add_argument("--no-llm-mode", action="store_true", help="only the free-strategy process")
    rn.add_argument(
        "--pretty",
        action="store_true",
        help="a live board (tasks, pairs, judge verdicts, time left) instead of the log lines; "
        "needs `rich` (pip install rich), the logs are written either way",
    )
    rn.add_argument(
        "--rehearsal",
        action="store_true",
        help="dry run on every pair, nothing uploaded (one round: no verdicts without uploads)",
    )
    rn.add_argument(
        "--out", type=Path, default=Path("data/contest"), help="workspace (default: data/contest)"
    )
    rn.set_defaults(func=_cmd_run)

    w = _sub(sub, "watch", "judge table, our uploads and agent events, refreshed")
    w.add_argument("--mine", default="", help="our task numbers to mark, e.g. 2,3,6,7")
    w.add_argument("--every", type=float, default=20, help="refresh period, s (0: once)")
    w.add_argument(
        "--log", type=Path, help="agent log (default: latest experiments/runs/contest-*.log)"
    )
    w.set_defaults(func=_cmd_watch)

    ev = _sub(
        sub,
        "eval",
        "offline metric on a task set",
        "Solve a task set and grade every test independently with the reference.\n"
        "Result: experiments/runs/<name>/results.json and a line for experiments/LOG.md.",
        "example:\n"
        "  hacker eval data/contest/<run>/tasks --name ladder-all --ladder --use-reference",
    )
    ev.add_argument("tasks", type=Path)
    ev.add_argument("--name", required=True, help="experiment name, e.g. e0-baseline")
    ev.add_argument("--limit", type=int, default=0)
    ev.add_argument("--only", help="comma-separated task names")
    ev.add_argument("--out", default="experiments/runs")
    ev.add_argument("--task-parallel", type=int, default=1, help="tasks evaluated at once")
    ev.add_argument(
        "--deadline", type=float, default=0, help="minutes: do not start tasks after this"
    )
    ev.add_argument(
        "--resume",
        action="store_true",
        help="continue an interrupted run: keep tasks already in results.json",
    )
    _agent_args(ev)
    ev.add_argument(
        "--ladder",
        action="store_true",
        help="the contest ladder: free → tl/targeted → diff-gen/direct on the pairs left",
    )
    ev.set_defaults(func=_cmd_eval)

    imp = sub.add_parser("import", help="organizers' problems (md/html/pdf/json) → task folders")
    imp.add_argument("src", type=Path)
    imp.add_argument("--out", default="contest")
    imp.set_defaults(func=_cmd_import)

    rep = sub.add_parser("report", help="markdown table comparing experiment runs")
    rep.add_argument("runs", type=Path, nargs="+", help="experiments/runs/<name> folders")
    rep.set_defaults(func=_cmd_report)

    prog = sub.add_parser("progress", help="progress of eval runs in experiments/runs")
    prog.add_argument("--out", default="experiments/runs")
    prog.add_argument("--watch", type=float, default=0, help="refresh every N seconds")
    prog.add_argument("--active", action="store_true", help="only running evals")
    prog.set_defaults(func=_cmd_progress)

    fetch = sub.add_parser("fetch-cc", help="build offline tasks from DeepMind CodeContests")
    fetch.add_argument("--split", default="valid", choices=["valid", "test", "train"])
    fetch.add_argument("--out", default="data/cc")
    fetch.add_argument("--max-problems", type=int, default=40)
    fetch.add_argument("--max-wrong", type=int, default=5)
    fetch.set_defaults(func=_cmd_fetch)

    pack = _sub(sub, "pack", "pack answers/<task>/*.txt into a flat contest ZIP")
    pack.add_argument("answers", type=Path, help="answers directory from `hacker solve`")
    pack.add_argument("--out", type=Path, default=Path("submit.zip"))
    pack.add_argument("--verified-only", action="store_true", help="skip unverified guesses")
    pack.set_defaults(func=_cmd_pack)

    args = parser.parse_args(argv)
    from hacker.runner import install_signal_handlers

    install_signal_handlers()
    if args.cmd in ("eval", "solve", "contest", "run"):
        from hacker.awake import keep_awake

        print(f"keep-awake: {keep_awake()}", flush=True)
    args.func(args)


if __name__ == "__main__":
    main()
