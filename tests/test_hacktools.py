import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src" / "hacker" / "toolkit"))

import hacktools as ht  # noqa: E402


def test_fill_to_size_respects_the_byte_limit():
    lines = ht.fill_to_size(1000, lambda i: "1", header_reserve=10)
    assert len(lines) == 495 and 10 + sum(len(x) + 1 for x in lines) <= 1000


def test_common_prefix_strings_are_distinct_with_a_long_prefix():
    names = ht.common_prefix_strings(1000, 2000, "abc")
    assert len(set(names)) == 1000 and all(len(s) == 2000 for s in names)
    first = names[0]
    shared = min(
        next((k for k, (a, b) in enumerate(zip(first, s, strict=True)) if a != b), 2000)
        for s in names[1:]
    )
    assert shared >= 1990


def test_poly_hash_collision_finds_two_strings_with_equal_hash():
    pair = ht.poly_hash_collision(7727, 99733, 6, "abcdefghij")
    assert pair is not None and pair[0] != pair[1]
    assert ht.poly_hash(pair[0], 7727, 99733) == ht.poly_hash(pair[1], 7727, 99733)


def test_ordered_and_small_builders():
    assert ht.ordered([3, 1, 2], "reversed") == [3, 2, 1]
    assert ht.ordered([1, 2, 3, 4], "sawtooth") == [1, 4, 2, 3]
    assert len(ht.big_number(5000)) == 5000 and ht.big_number(3)[0] != "0"
    assert ht.path_edges(3) == [(1, 2), (2, 3)] and ht.star_edges(3) == [(1, 2), (1, 3)]


def test_model_programs_can_import_hacktools():
    from hacker.runner import Solution

    code = "import hacktools as ht\nprint(len(ht.fill_to_size(100, lambda i: 'ab')))\n"
    res = Solution.from_code(code, ".py", name="uses_tools.py").run("", 20.0)
    assert res.ok and res.stdout.strip() == str((100 - 32) // 3)
