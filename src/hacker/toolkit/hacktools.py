"""Input builders for test-generating programs written by the model (`import hacktools`).

Generic: nothing here knows a task. Each function is a standard way to build a big or
structured input that small models rarely write correctly by themselves (exact byte budgets,
many distinct strings, equal hashes). The prompts say when each one is useful; the model
decides what to call. See docs/defense.md, «Инструменты для генераторов».
"""

from __future__ import annotations

import math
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


# --- sizes of a multitest ---------------------------------------------------------------


def split_total(
    total: int, parts: int, kind: str = "random", minimum: int = 1, seed: int = 0
) -> list[int]:
    """`parts` sizes (each >= minimum) summing to `total`, for "the sum of n over all test cases
    does not exceed ...": "equal", "one_big" (one case takes almost all), "random"."""
    if parts * minimum > total:
        raise ValueError("total too small for that many parts")
    rest = total - parts * minimum
    if kind == "equal":
        sizes = [minimum + rest // parts] * parts
        for i in range(rest % parts):
            sizes[i] += 1
        return sizes
    if kind == "one_big":
        return [minimum + rest] + [minimum] * (parts - 1)
    if kind == "random":
        rng = random.Random(seed)
        cuts = sorted(rng.randint(0, rest) for _ in range(parts - 1))
        bounds = [0, *cuts, rest]
        return [minimum + bounds[i + 1] - bounds[i] for i in range(parts)]
    raise ValueError(f"unknown kind {kind!r}")


def gray_xor_steps(bits: Sequence[int], steps: int) -> list[int]:
    """Single-bit changes whose prefix XORs, including zero, are all distinct."""
    if len(set(bits)) != len(bits) or any(bit < 0 for bit in bits):
        raise ValueError("bit positions must be distinct and nonnegative")
    if not 0 <= steps < (1 << len(bits)):
        raise ValueError("too many steps for these bit positions")
    return [1 << bits[(i & -i).bit_length() - 1] for i in range(1, steps + 1)]


def bit_values(n: int, bits: int, kind: str, seed: int = 0) -> list[int]:
    """n values below 2**bits with a bit pattern: "all_ones" (2**bits-1), "powers" (single
    bits), "high_bit" (top bit set, rest random), "dense" (random with many bits set),
    "low_bits" (only the lowest few bits)."""
    rng = random.Random(seed)
    top = (1 << bits) - 1
    if kind == "all_ones":
        return [top] * n
    if kind == "powers":
        return [1 << rng.randrange(bits) for _ in range(n)]
    if kind == "high_bit":
        return [(1 << (bits - 1)) | rng.randrange(1 << (bits - 1)) for _ in range(n)]
    if kind == "dense":
        return [top & ~(1 << rng.randrange(bits)) & ~(1 << rng.randrange(bits)) for _ in range(n)]
    if kind == "low_bits":
        return [rng.randrange(1 << min(3, bits)) for _ in range(n)]
    raise ValueError(f"unknown kind {kind!r}")


# --- trees ------------------------------------------------------------------------------


def random_binary_tree(
    n: int, shape: str = "random", seed: int = 0
) -> tuple[int, list[int | None], list[int | None]]:
    """A binary tree on nodes 1..n: (root, left, right), left[v]/right[v] a child or None
    (index 0 unused). shape: "random", "left_chain", "right_chain", "zigzag", "complete"."""
    rng = random.Random(seed)
    left: list[int | None] = [None] * (n + 1)
    right: list[int | None] = [None] * (n + 1)
    if n == 0:
        return 0, left, right
    if shape == "complete":
        for v in range(1, n + 1):
            left[v] = 2 * v if 2 * v <= n else None
            right[v] = 2 * v + 1 if 2 * v + 1 <= n else None
        return 1, left, right
    for v in range(2, n + 1):
        p = v - 1
        if shape == "left_chain":
            left[p] = v
        elif shape == "right_chain":
            right[p] = v
        elif shape == "zigzag":
            (left if v % 2 else right)[p] = v
        elif shape == "random":
            while True:  # a random free child slot among the nodes so far
                p = rng.randint(1, v - 1)
                side = left if rng.random() < 0.5 else right
                if side[p] is None:
                    side[p] = v
                    break
        else:
            raise ValueError(f"unknown shape {shape!r}")
    return 1, left, right


def inorder(root: int, left: list[int | None], right: list[int | None]) -> list[int]:
    """Nodes in symmetric order (iterative: deep chains are fine)."""
    out: list[int] = []
    stack: list[int] = []
    v: int | None = root or None
    while stack or v is not None:
        while v is not None:
            stack.append(v)
            v = left[v]
        v = stack.pop()
        out.append(v)
        v = right[v]
    return out


def bst_keys(
    root: int, left: list[int | None], right: list[int | None], keys: Sequence[int]
) -> list[int]:
    """key[v] for a binary SEARCH tree: the sorted `keys` assigned in symmetric order
    (index 0 unused). Pass keys with duplicates to test how a solution treats equal keys."""
    key = [0] * len(left)
    for v, k in zip(inorder(root, left, right), sorted(keys), strict=False):
        key[v] = k
    return key


def red_black_tree(n: int, seed: int = 0, keys: Sequence[int] | None = None):
    """A VALID red-black tree with n nodes built by standard insertions: (root, left, right,
    key, color), nodes 1..n, color[v] in {"R", "B"}, root black. Break one property on purpose
    (recolor a node, swap two keys, add a red child to a red node) to get an invalid tree."""
    rng = random.Random(seed)
    if keys is None:
        keys = rng.sample(range(1, 10 * n + 10), n)
    left: list[int | None] = [None] * (n + 1)
    right: list[int | None] = [None] * (n + 1)
    parent: list[int | None] = [None] * (n + 1)
    key = [0] * (n + 1)
    color = ["B"] * (n + 1)
    root: int | None = None

    def rotate(x: int, to_left: bool) -> None:
        nonlocal root
        y = right[x] if to_left else left[x]
        assert y is not None
        if to_left:
            right[x] = left[y]
            if left[y] is not None:
                parent[left[y]] = x
        else:
            left[x] = right[y]
            if right[y] is not None:
                parent[right[y]] = x
        parent[y] = parent[x]
        p = parent[x]
        if p is None:
            root = y
        elif left[p] == x:
            left[p] = y
        else:
            right[p] = y
        if to_left:
            left[y] = x
        else:
            right[y] = x
        parent[x] = y

    for z, k in enumerate(keys, 1):
        key[z], color[z] = k, "R"
        y, x = None, root
        while x is not None:
            y = x
            x = left[x] if k < key[x] else right[x]
        parent[z] = y
        if y is None:
            root = z
        elif k < key[y]:
            left[y] = z
        else:
            right[y] = z
        while parent[z] is not None and color[parent[z]] == "R":
            p = parent[z]
            g = parent[p]
            assert g is not None
            uncle = right[g] if left[g] == p else left[g]
            if uncle is not None and color[uncle] == "R":
                color[p] = color[uncle] = "B"
                color[g] = "R"
                z = g
                continue
            if left[g] == p:
                if right[p] == z:
                    z = p
                    rotate(z, True)
                p = parent[z]
                color[p], color[g] = "B", "R"
                rotate(g, False)
            else:
                if left[p] == z:
                    z = p
                    rotate(z, False)
                p = parent[z]
                color[p], color[g] = "B", "R"
                rotate(g, True)
        color[root] = "B"
    return root or 0, left, right, key, color


def relabel(root: int, left: list, right: list, *values: list, seed: int = 0):
    """Random node numbers for a tree on 1..n (inputs often list nodes in any order with any
    ids): returns (root, left, right, *values) under a random permutation."""
    n = len(left) - 1
    perm = list(range(1, n + 1))
    random.Random(seed).shuffle(perm)
    new = [0, *perm]  # old id -> new id

    def child(c):
        return None if c is None else new[c]

    nl: list = [None] * (n + 1)
    nr: list = [None] * (n + 1)
    nv = [[None] * (n + 1) for _ in values]
    for v in range(1, n + 1):
        nl[new[v]], nr[new[v]] = child(left[v]), child(right[v])
        for i, vals in enumerate(values):
            nv[i][new[v]] = vals[v]
    return (new[root] if root else 0, nl, nr, *nv)


# --- geometry -----------------------------------------------------------------------------


def distinct_points(
    n: int, lo: int, hi: int, kind: str = "random", seed: int = 0
) -> list[tuple[int, int]]:
    """n distinct integer points with coordinates in [lo, hi]: "random", "grid" (a dense
    lattice block), "line" (collinear), "circle" (near a circle, rounded), "clusters"."""
    rng = random.Random(seed)
    if kind == "grid":
        side = 1
        while side * side < n:
            side += 1
        pts = [(lo + i // side, lo + i % side) for i in range(n)]
        if lo + side - 1 > hi:
            raise ValueError("range too small for the grid")
        return pts
    if kind == "line":
        if hi - lo + 1 < n:
            raise ValueError("range too small")
        return [(x, x) for x in rng.sample(range(lo, hi + 1), n)]
    found: dict[tuple[int, int], None] = {}
    cx, cy, rad = (lo + hi) / 2, (lo + hi) / 2, (hi - lo) / 2
    centers = [(rng.randint(lo, hi), rng.randint(lo, hi)) for _ in range(5)]
    tries = 0
    while len(found) < n:
        tries += 1
        if tries > 100 * n + 1000:
            raise ValueError("cannot place that many distinct points")
        if kind == "random":
            p = (rng.randint(lo, hi), rng.randint(lo, hi))
        elif kind == "circle":
            t = rng.random() * 2 * math.pi
            p = (round(cx + rad * math.cos(t)), round(cy + rad * math.sin(t)))
        elif kind == "clusters":
            ox, oy = rng.choice(centers)
            d = max(3, math.isqrt(n))  # 5 clusters must hold n distinct points
            p = (
                min(hi, max(lo, ox + rng.randint(-d, d))),
                min(hi, max(lo, oy + rng.randint(-d, d))),
            )
        else:
            raise ValueError(f"unknown kind {kind!r}")
        found[p] = None
    return list(found)


def disjoint_boxes(
    n: int, sizes: Sequence[int], seed: int = 0
) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """n axis-aligned boxes with integer corners in [0, sizes[d]] per dimension that do not
    intersect (they may touch): a grid of cells, one random sub-box per chosen cell. Returns
    [(low corner, high corner)], low < high in every coordinate."""
    rng = random.Random(seed)
    dims = len(sizes)
    per = 1
    while per**dims < n:
        per += 1
    if any(s < per for s in sizes):
        raise ValueError("space too small for that many boxes")
    cells = []
    for idx in range(per**dims):
        c, rest = [], idx
        for _ in range(dims):
            c.append(rest % per)
            rest //= per
        cells.append(c)
    out = []
    for c in rng.sample(cells, n):
        lo, hi = [], []
        for d in range(dims):
            a = c[d] * sizes[d] // per
            b = (c[d] + 1) * sizes[d] // per
            x1 = rng.randint(a, b - 1)
            x2 = rng.randint(x1 + 1, b)
            lo.append(x1)
            hi.append(x2)
        out.append((tuple(lo), tuple(hi)))
    return out


# --- long-range and repetitive arrays ----------------------------------------------------


def spaced(n: int, items: Sequence[int], gap: int, fill: int = 0, start: int = 0) -> list[int]:
    """An array of n values `fill` with items[k] at position start + k*gap: elements that
    matter placed farther apart than a solution's window (`j <= i + K` → use gap > K)."""
    out = [fill] * n
    for k, v in enumerate(items):
        pos = start + k * gap
        if pos >= n:
            raise ValueError("array too short for these items at this gap")
        out[pos] = v
    return out


def periodic(n: int, pattern: Sequence[int]) -> list[int]:
    """`pattern` repeated to length n: the same values / prefix sums / prefix XORs come back
    many times (beats code that keeps only the last few occurrences of a key)."""
    return [pattern[i % len(pattern)] for i in range(n)]


def equal_runs(n: int, values: Sequence[int], run: int) -> list[int]:
    """Runs of `run` equal elements cycling through `values` (ties of the maximum,
    equal keys, many equal neighbours)."""
    return [values[(i // run) % len(values)] for i in range(n)]


def break_bst_globally(root: int, left: list, right: list, key: list, seed: int = 0) -> list:
    """A copy of `key` (a valid binary search tree) where ONE node violates the bound of an
    ancestor above its parent, while every node still compares correctly with its parent and
    children. Beats checks that compare a node only with its direct children."""
    rng = random.Random(seed)
    parent = [0] * len(left)
    for v in range(1, len(left)):
        for c in (left[v], right[v]):
            if c is not None:
                parent[c] = v
    candidates = []
    for v in range(1, len(left)):
        p = parent[v]
        g = parent[p] if p else 0
        if not g or v == root:
            continue
        kids = [c for c in (left[v], right[v]) if c is not None]
        # v in the right subtree of p, p in the left subtree of g: v must stay below key[g].
        if right[p] == v and left[g] == p:
            lo = max([key[p]] + [key[c] for c in kids if c == left[v]])
            hi = min([key[c] for c in kids if c == right[v]], default=None)
            new = key[g] + 1
            if new > lo and (hi is None or new < hi):
                candidates.append((v, new))
        if left[p] == v and right[g] == p:
            hi = min([key[p]] + [key[c] for c in kids if c == right[v]])
            lo = max([key[c] for c in kids if c == left[v]], default=None)
            new = key[g] - 1
            if new < hi and (lo is None or new > lo):
                candidates.append((v, new))
    if not candidates:
        raise ValueError("no node can break an ancestor bound locally: use a deeper tree")
    v, new = rng.choice(candidates)
    out = list(key)
    out[v] = new
    return out
