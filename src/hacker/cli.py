"""Command-line entry point.

hacker check TEST --reference REF --wrong WRONG [--validator V]   judge one ready test
hacker solve TASK_DIR [--out answers]                             hack all wrong_* of a task
hacker eval TASKS_ROOT --name NAME [--strategies a,b] [--limit N] offline metric
hacker fetch-cc --split valid --out data/cc                       build CodeContests set
"""

from __future__ import annotations

import argparse
from pathlib import Path

from hacker.judge import judge, program_validator
from hacker.runner import Solution


def _cmd_check(args: argparse.Namespace) -> None:
    ref, wrong = Solution(args.reference), Solution(args.wrong)
    validator = program_validator(Solution(args.validator)) if args.validator else (lambda _: True)
    result = judge(args.test.read_text(), ref, wrong, validator=validator, time_limit=args.tl)
    print(result.summary())


def _cmd_fetch(args: argparse.Namespace) -> None:
    from hacker.datasets import BuildConfig, build

    cfg = BuildConfig(max_problems=args.max_problems, max_wrong=args.max_wrong)
    results = build(args.split, Path(args.out), cfg)
    ok = sum(r["status"] == "ok" for r in results)
    print(f"built {ok} tasks into {args.out} (looked at {len(results)} problems)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="hacker")
    sub = parser.add_subparsers(dest="cmd", required=True)

    check = sub.add_parser("check", help="check a ready test against two solutions")
    check.add_argument("test", type=Path)
    check.add_argument("--reference", type=Path, required=True)
    check.add_argument("--wrong", type=Path, required=True)
    check.add_argument("--validator", type=Path, help="program: stdin test → exit 0 if valid")
    check.add_argument("--tl", type=float, default=2.0)
    check.set_defaults(func=_cmd_check)

    fetch = sub.add_parser("fetch-cc", help="build offline tasks from DeepMind CodeContests")
    fetch.add_argument("--split", default="valid", choices=["valid", "test", "train"])
    fetch.add_argument("--out", default="data/cc")
    fetch.add_argument("--max-problems", type=int, default=40)
    fetch.add_argument("--max-wrong", type=int, default=5)
    fetch.set_defaults(func=_cmd_fetch)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
