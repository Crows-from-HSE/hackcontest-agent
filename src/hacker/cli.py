"""Command-line entry point.

Example:
    hacker check tasks/example/test.txt \\
        --reference tasks/example/ref.py --wrong tasks/example/wrong_overflow.cpp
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

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
