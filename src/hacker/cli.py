"""Command-line entry point.

Example:
    hacker check tasks/example/test.txt \
        --reference tasks/example/ref.py --wrong tasks/example/wrong_overflow.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from hacker.judge import judge
from hacker.runner import Solution


def main() -> None:
    parser = argparse.ArgumentParser(prog="hacker")
    sub = parser.add_subparsers(dest="cmd", required=True)

    check = sub.add_parser("check", help="check a ready test against two solutions")
    check.add_argument("test", type=Path)
    check.add_argument("--reference", type=Path, required=True)
    check.add_argument("--wrong", type=Path, required=True)
    check.add_argument("--tl", type=float, default=2.0)

    args = parser.parse_args()

    if args.cmd == "check":
        ref, wrong = Solution(args.reference), Solution(args.wrong)
        try:
            result = judge(
                args.test.read_text(), ref, wrong, validator=lambda _: True, time_limit=args.tl
            )
        finally:
            ref.cleanup()
            wrong.cleanup()
        print(("COUNTER-TEST" if result.is_counter_test else "NOT A COUNTER-TEST"), result.reason)


if __name__ == "__main__":
    main()
