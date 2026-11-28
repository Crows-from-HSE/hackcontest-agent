"""Integers a Python reference computes, for the `ref-values` strategy.

Run as a script in its own process: `python value_trace.py REF.py < test`; the values are
printed after the `MARKER` line. The
reference runs under `sys.settrace`; on every line of its own code the integer locals are
sampled. Values are kept per bit length (a few per length), so both small constants and the
largest numbers the reference builds (Fibonacci numbers of thousands of digits, big powers)
survive instead of thousands of neighbours. The reference's own output goes nowhere.

The idea — "values of the correct solution as inputs" — comes from team hex's kontra
(28.11); this implementation is ours.
"""

from __future__ import annotations

import json
import os
import sys

MAX_EVENTS = 2_000_000
PER_BITLEN = 2
SMALL_LIMIT = 1 << 20  # below: constants and sizes, kept apart
SMALL_KEEP = 300
TOP = 40  # the largest values, all kept: bugs hide at the top of a precomputed table
SPREAD = 60  # then evenly over the other bit lengths
SMALL_OUT = 30


def trace(src: str, max_events: int = MAX_EVENTS) -> list[int]:
    if hasattr(sys, "set_int_max_str_digits"):
        sys.set_int_max_str_digits(0)
    with open(src, encoding="utf-8", errors="replace") as f:
        code = compile(f.read(), src, "exec")
    by_bits: dict[int, list[int]] = {}
    small: dict[int, None] = {}
    events = 0

    def keep(v: object) -> None:
        if isinstance(v, bool) or not isinstance(v, int):
            return
        a = abs(v)
        if a < SMALL_LIMIT:
            if len(small) < SMALL_KEEP:
                small[v] = None
            return
        bucket = by_bits.setdefault(a.bit_length(), [])
        if v not in bucket and len(bucket) < PER_BITLEN:
            bucket.append(v)

    def tracer(frame, event, _arg):
        nonlocal events
        if frame.f_code.co_filename != src:
            return None  # library code: not the reference's own values
        if event == "line":
            events += 1
            if events > max_events:
                sys.settrace(None)
                return None
            for v in list(frame.f_locals.values()):
                keep(v)
        return tracer

    out, sys.stdout = sys.stdout, open(os.devnull, "w")  # noqa: SIM115 — closed in finally
    sys.settrace(tracer)
    try:
        exec(code, {"__name__": "__main__", "__file__": src})
    except BaseException:  # noqa: BLE001 — SystemExit, a crash or the event cap: keep what we saw
        pass
    finally:
        sys.settrace(None)
        sys.stdout.close()
        sys.stdout = out
    big = [v for bits in sorted(by_bits, reverse=True) for v in by_bits[bits]]
    rest = big[TOP:]
    step = max(1, len(rest) // SPREAD)
    return big[:TOP] + rest[::step][:SPREAD] + list(small)[:SMALL_OUT]


MARKER = "=== hacker value_trace ==="


def main() -> None:
    values = trace(os.path.abspath(sys.argv[1]))
    if hasattr(sys, "set_int_max_str_digits"):
        sys.set_int_max_str_digits(0)  # the reference may have lowered it again
    # A marker line: a reference that writes to fd 1 directly cannot spoil the answer.
    sys.stdout.write("\n" + MARKER + "\n" + json.dumps([str(v) for v in values]) + "\n")


if __name__ == "__main__":
    main()
