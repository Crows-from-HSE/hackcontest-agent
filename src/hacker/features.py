"""Static analysis of the wrong solution → targeted attacks (research/attack-techniques.md).

Cheap regexes, no LLM. Each detected pattern becomes an `Attack` whose text goes into the
TARGETED prompt, and a short hint list goes into the hypotheses prompt. This is the
"обоснованный выбор стратегии" part of the architecture score: we pick attacks by code.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Attack:
    name: str
    text: str


def _strip_comments(code: str) -> str:
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
    code = re.sub(r"//[^\n]*", "", code)
    return re.sub(r"(?m)^\s*#(?!include|define)[^\n]*", "", code)


def _loop_depth(code: str) -> int:
    """Rough max nesting of for/while loops by indentation (works for both languages)."""
    depth_stack: list[int] = []
    best = 0
    for line in code.splitlines():
        stripped = line.lstrip()
        if not stripped:
            continue
        indent = len(line) - len(stripped)
        while depth_stack and depth_stack[-1] >= indent:
            depth_stack.pop()
        if re.match(r"(for|while)\b", stripped):
            depth_stack.append(indent)
            best = max(best, len(depth_stack))
    return best


def detect(code: str, lang: str, statement: str = "") -> list[Attack]:
    src = _strip_comments(code) if lang in ("cpp", "c") else re.sub(r"#[^\n]*", "", code)
    attacks: list[Attack] = []
    big_values = bool(
        re.search(r"10\s*\^\s*(9|1[0-8])|10\^\{?(9|1\d)\}?|1e9|1e18|10{9}", statement)
    )

    if lang in ("cpp", "c"):
        has_int = re.search(r"\bint\b(?!\s*main)", src)
        has_ll = re.search(r"long\s+long|int64_t|\bll\b|__int128", src)
        if has_int and (big_values or not has_ll):
            attacks.append(
                Attack(
                    "overflow",
                    "Integer overflow: the code stores values/sums/products in 32-bit `int` "
                    "(max 2147483647). Use the largest allowed values so that a sum, product, "
                    "multiplication by n or a square exceeds 2^31 (or 2^63 if long long is used "
                    "for products of two 10^18-ish numbers).",
                )
            )
        if re.search(r"unordered_(map|set)|gp_hash_table|cc_hash_table", src):
            attacks.append(
                Attack(
                    "anti_hash",
                    "Anti-hash: the code uses std::unordered_map/set with the default hash. Insert "
                    "many distinct keys that are all multiples of one bucket-count prime of "
                    "libstdc++ (e.g. 107897 or 126271, or 172933 for ~10^5 elements) so that "
                    "every key falls in the same bucket — the solution degrades to O(n^2) and TLs.",
                )
            )
        small_mod = [int(m) for m in re.findall(r"%\s*\(?\s*(\d{3,7})\b", src) if int(m) < 10**7]
        if small_mod and re.search(r"hash", src, re.I):
            attacks.append(
                Attack(
                    "hash_collision",
                    f"Weak string hash: the code compares strings/prefixes by a polynomial hash "
                    f"modulo {max(small_mod)} (too small: collisions are easy). Write a program "
                    "that reimplements EXACTLY the same hash (same base, modulus, character codes, "
                    "order), generates random strings over the allowed alphabet until two "
                    "different ones (or two different prefixes of the needed length) get equal "
                    "hashes (birthday paradox: a few thousand tries), then prints an input where "
                    "the solution treats them as equal — e.g. both as names/strings whose common "
                    "prefix or equality decides the answer.",
                )
            )
        if re.search(r"\b(double|float|long double)\b|sqrt|pow\s*\(", src):
            attacks.append(
                Attack(
                    "precision",
                    "Floating point: the code uses double/sqrt/pow. Pick values where the exact "
                    "answer is an integer near a rounding boundary (perfect squares near 10^18, "
                    "pow(10, k) truncation, large values losing precision past 2^53).",
                )
            )
        arrays = [int(x) for x in re.findall(r"\w+\s*\[\s*(\d{2,9})\s*\]", src)]
        if arrays:
            attacks.append(
                Attack(
                    "array_bounds",
                    f"Fixed-size arrays of size {sorted(set(arrays))[:5]}: check whether the "
                    "maximum n (or n+1, 2n, value used as index) exceeds the array size or "
                    "index -1 is accessed; build the maximum-size test touching the last index.",
                )
            )
        if re.search(r"sort\s*\([^;]*\[\s*\&?\s*\]\s*\([^)]*\)\s*\{[^}]*<=", src) or re.search(
            r"return[^;]*<=", src
        ):
            attacks.append(
                Attack(
                    "comparator",
                    "Comparator uses <= (not a strict weak ordering): std::sort on many EQUAL "
                    "elements (n large, all values equal) may read out of bounds and crash.",
                )
            )
    if lang == "python":
        if re.search(r"\bdef\s+(\w+)\s*\(", src):
            names = re.findall(r"\bdef\s+(\w+)\s*\(", src)
            body_calls = any(len(re.findall(rf"\b{n}\s*\(", src)) > 1 for n in names)
            if body_calls and "setrecursionlimit" not in src:
                attacks.append(
                    Attack(
                        "recursion_python",
                        "Python recursion without sys.setrecursionlimit: depth > 1000 raises "
                        "RecursionError. Build a test that forces deep recursion (path graph, "
                        "long chain, n at maximum).",
                    )
                )
        if re.search(r"\bfloat\(|/(?!/)|math\.sqrt|\*\*\s*0?\.5", src):
            attacks.append(
                Attack(
                    "precision",
                    "Floating point division/sqrt in Python: choose values where float rounding "
                    "gives a different integer (numbers above 2^53, perfect squares near 10^18).",
                )
            )
    # Language-independent patterns
    funcs = re.findall(r"\b(\w+)\s*\([^;{)]*\)\s*\{", src) if lang in ("cpp", "c") else []
    recursive = [
        f
        for f in set(funcs)
        if f not in ("main", "if", "for", "while", "switch")
        and len(re.findall(rf"\b{f}\s*\(", src)) > 1
    ]
    if recursive and lang in ("cpp", "c"):
        attacks.append(
            Attack(
                "deep_recursion",
                f"Recursive function(s) {recursive[:3]}: a maximum-size degenerate structure (path "
                "graph / chain / sorted input) makes the recursion depth ~n and may overflow the "
                "stack or exceed the time limit.",
            )
        )
    if re.search(r"\bt\b|test", statement[:3000], re.I) and re.search(
        r"while\s*\(\s*t\s*--|for[^\n]*\bt\b|range\(\s*int\(input", src
    ):
        if not re.search(r"memset|fill|assign|clear\(\)|\.clear|= *\[\]|= *\{\}", src):
            attacks.append(
                Attack(
                    "multitest_state",
                    "Multiple test cases but global state is never reset: put two test cases in "
                    "one input where the first leaves data that corrupts the answer of the second.",
                )
            )
    depth = _loop_depth(src)
    if depth >= 2:
        attacks.append(
            Attack(
                "complexity",
                f"Nested loops (depth {depth}): probably O(n^{depth}). Use the maximum n and the "
                "value pattern that avoids early breaks to exceed the time limit.",
            )
        )
    # The most specific signal first: with a small LLM budget it must not wait behind
    # A heuristic cap: a window `i + 7500`, a loop stopped after K steps, or only the last K
    # candidates kept per key (29.11, finals wrong_5-4: j <= min(n, i + 7500); wrong_5-5:
    # s[value][0..2] — the last 3 occurrences of each prefix value).
    caps = re.findall(r"[+<]\s*=?\s*(\d{3,6})\b", src)
    caps = [int(c) for c in caps if 100 <= int(c) <= 300_000 and int(c) not in (1000, 100000)]
    small_slots = re.search(r"\[\s*\d{4,}\s*\]\s*\[\s*([2-5])\s*\]", src)
    if caps or small_slots:
        what = []
        if caps:
            what.append(f"a window/step limit K = {max(caps)} (e.g. `i + K`, `cnt < K`)")
        if small_slots:
            what.append(f"only the last/first {small_slots.group(1)} candidates kept per key")
        attacks.append(
            Attack(
                "capped_search",
                "The code cuts its search short: "
                + "; ".join(what)
                + ". Build an input where the ONLY optimal answer needs more than that: the "
                "important elements farther apart than K (ht.spaced), or more equal keys / "
                "repeated prefix values than it keeps (ht.periodic, ht.equal_runs), at the "
                "maximum size.",
            )
        )
    # A search-tree check against the direct children only (29.11, finals wrong_3-5:
    # `left->key >= key`, no lower/upper bound passed down the recursion).
    local_bst = re.search(
        r"(left|l|lc)\s*->\s*key\s*[<>]=?\s*key|key\s*[<>]=?\s*(left|l|lc)\s*->\s*key", src
    )
    bounds = re.search(r"\b(lo|hi|low|high|mn|mx|minv|maxv|lower|upper|bound)\b", src)
    if local_bst and not bounds:
        attacks.append(
            Attack(
                "local_bst_check",
                "The search-tree order seems to be checked only between a node and its "
                "children. Build a valid tree where one key breaks the bound of a grand-"
                "ancestor while every parent/child pair is ordered (ht.red_black_tree / "
                "ht.bst_keys, then ht.break_bst_globally); keep every other property valid.",
            )
        )
    # generic attacks (27.11, wrong_3-4: 3 calls went to overflow/anti_hash/recursion).
    attacks.sort(key=lambda a: a.name != "hash_collision")
    return attacks


def hints_text(attacks: list[Attack]) -> str:
    if not attacks:
        return ""
    lines = "\n".join(f"- {a.name}: {a.text}" for a in attacks)
    return f"\nStatic analysis flagged these suspicious patterns (may be false alarms):\n{lines}\n"
