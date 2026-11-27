"""Input builders for test-generating programs written by the model (`import hacktools`).

Generic: nothing here knows a task. Each function is a standard way to build a big or
structured input that small models rarely write correctly by themselves (exact byte budgets,
many distinct strings, equal hashes). The prompts say when each one is useful; the model
decides what to call. See docs/defense.md, «Инструменты для генераторов».
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence


def fill_to_size(
    limit_bytes: int,
    make_line: Callable[[int], str],
    header_reserve: int = 32,
    max_lines: int | None = None,
) -> list[str]:
    """Lines make_line(0), make_line(1), ... while they fit into `limit_bytes` (newlines
    included), keeping `header_reserve` bytes for a first line such as the count."""
    lines: list[str] = []
    used = header_reserve
    while max_lines is None or len(lines) < max_lines:
        line = make_line(len(lines))
        size = len(line.encode()) + 1
        if used + size > limit_bytes:
            break
        lines.append(line)
        used += size
    return lines


def common_prefix_strings(
    n: int, length: int, alphabet: str = "ab", prefix_len: int | None = None, seed: int = 0
) -> list[str]:
    """`n` distinct strings of `length` characters with one shared prefix (by default as
    long as distinctness allows)."""
    rng = random.Random(seed)
    tail = 1
    while len(alphabet) ** tail < n:
        tail += 1
    if tail > length:
        raise ValueError("too many strings for this length and alphabet")
    longest = length - tail
    prefix_len = longest if prefix_len is None else max(0, min(prefix_len, longest))
    prefix = "".join(rng.choice(alphabet) for _ in range(prefix_len))
    found: dict[str, None] = {}
    while len(found) < n:
        found[prefix + "".join(rng.choice(alphabet) for _ in range(length - prefix_len))] = None
    return list(found)


def poly_hash(s: str, base: int, mod: int, value: Callable[[str], int] = ord) -> int:
    """h = h * base + value(ch) (mod mod), over the characters of `s`."""
    h = 0
    for ch in s:
        h = (h * base + value(ch)) % mod
    return h


def poly_hash_collision(
    base: int,
    mod: int,
    length: int,
    alphabet: str = "ab",
    value: Callable[[str], int] = ord,
    tries: int = 1_000_000,
    seed: int = 0,
) -> tuple[str, str] | None:
    """Two different strings of `length` characters with equal poly_hash (random search;
    about sqrt(mod) strings are needed). None if `tries` were not enough."""
    rng = random.Random(seed)
    seen: dict[int, str] = {}
    for _ in range(tries):
        s = "".join(rng.choice(alphabet) for _ in range(length))
        h = poly_hash(s, base, mod, value)
        if h in seen and seen[h] != s:
            return seen[h], s
        seen[h] = s
    return None


def ordered(values: Sequence[int], kind: str) -> list[int]:
    """values in a given order: "sorted", "reversed", "sawtooth", "organ_pipe" or
    "all_equal" (the smallest value repeated)."""
    v = sorted(values)
    if kind == "sorted":
        return v
    if kind == "reversed":
        return v[::-1]
    if kind == "sawtooth":
        out: list[int] = []
        lo, hi = 0, len(v) - 1
        while lo <= hi:
            out.append(v[lo])
            if lo != hi:
                out.append(v[hi])
            lo, hi = lo + 1, hi - 1
        return out
    if kind == "organ_pipe":
        return v[0::2] + v[1::2][::-1]
    if kind == "all_equal":
        return [v[0]] * len(v) if v else []
    raise ValueError(f"unknown order {kind!r}")


def big_number(digits: int, seed: int = 0) -> str:
    """A positive integer with exactly `digits` decimal digits, as a string."""
    rng = random.Random(seed)
    return str(rng.randint(1, 9)) + "".join(rng.choice("0123456789") for _ in range(digits - 1))


def path_edges(n: int) -> list[tuple[int, int]]:
    """Edges of the path 1-2-...-n (1-based)."""
    return [(i, i + 1) for i in range(1, n)]


def star_edges(n: int) -> list[tuple[int, int]]:
    """Edges of the star with centre 1 (1-based)."""
    return [(1, i) for i in range(2, n + 1)]
