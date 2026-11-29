import sys
from itertools import accumulate
from operator import xor
from pathlib import Path

import pytest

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


def test_gray_xor_steps_visit_distinct_prefixes_in_selected_bits():
    steps = ht.gray_xor_steps([5, 0, 7], 7)
    assert steps == [32, 1, 32, 128, 32, 1, 32]
    assert len(set(accumulate(steps, xor, initial=0))) == 8
    assert ht.gray_xor_steps([], 0) == []
    with pytest.raises(ValueError):
        ht.gray_xor_steps([5, 0, 5], 3)
    with pytest.raises(ValueError):
        ht.gray_xor_steps([5, 0], 4)


def test_model_programs_can_import_hacktools():
    from hacker.runner import Solution

    code = "import hacktools as ht\nprint(len(ht.fill_to_size(100, lambda i: 'ab')))\n"
    res = Solution.from_code(code, ".py", name="uses_tools.py").run("", 20.0)
    assert res.ok and res.stdout.strip() == str((100 - 32) // 3)


def _rb_valid(root, left, right, key, color):
    """Black height equal on all paths, no red-red, BST order, black root."""
    if color[root] != "B":
        return False

    def walk(v, lo, hi):
        if v is None:
            return 1
        if not (lo < key[v] < hi):
            return -1
        for c in (left[v], right[v]):
            if c is not None and color[v] == "R" and color[c] == "R":
                return -1
        a, b = walk(left[v], lo, key[v]), walk(right[v], key[v], hi)
        if a < 0 or a != b:
            return -1
        return a + (color[v] == "B")

    return walk(root, float("-inf"), float("inf")) > 0


def test_tree_builders():
    import hacktools as ht

    for seed in range(20):
        root, left, right, key, color = ht.red_black_tree(200, seed=seed)
        assert _rb_valid(root, left, right, key, color)
        r2, l2, rr2, k2, c2 = ht.relabel(root, left, right, key, color, seed=seed)
        assert _rb_valid(r2, l2, rr2, k2, c2) and sorted(k2[1:]) == sorted(key[1:])
    for shape in ("random", "left_chain", "right_chain", "zigzag", "complete"):
        root, left, right = ht.random_binary_tree(50, shape=shape, seed=1)
        children = [c for c in left[1:] + right[1:] if c is not None]
        assert sorted(children + [root]) == list(range(1, 51))
        key = ht.bst_keys(root, left, right, range(100, 150))
        assert [key[v] for v in ht.inorder(root, left, right)] == list(range(100, 150))


def test_multitest_and_bits_and_geometry():
    import hacktools as ht

    for kind in ("equal", "one_big", "random"):
        sizes = ht.split_total(200000, 7, kind, minimum=2, seed=3)
        assert sum(sizes) == 200000 and min(sizes) >= 2 and len(sizes) == 7
    for kind in ("all_ones", "powers", "high_bit", "dense", "low_bits"):
        assert all(0 <= v < 2**18 for v in ht.bit_values(100, 18, kind, seed=1))
    for kind in ("random", "grid", "line", "circle", "clusters"):
        pts = ht.distinct_points(300, -(10**4), 10**4, kind, seed=2)
        assert len(set(pts)) == 300 and all(-(10**4) <= c <= 10**4 for p in pts for c in p)
    boxes = ht.disjoint_boxes(100, [10**4, 10**4, 10**9], seed=4)
    for i, (a1, b1) in enumerate(boxes):
        assert all(a1[d] < b1[d] for d in range(3))
        for a2, b2 in boxes[i + 1 :]:
            assert any(b1[d] <= a2[d] or b2[d] <= a1[d] for d in range(3))


def test_long_range_and_repetitive_arrays():
    import hacktools as ht

    a = ht.spaced(20000, [5, 7], 8000, fill=0, start=1)
    assert a[1] == 5 and a[8001] == 7 and sum(1 for x in a if x) == 2
    assert ht.periodic(7, [1, 2, 3]) == [1, 2, 3, 1, 2, 3, 1]
    assert ht.equal_runs(6, [9, 4], 2) == [9, 9, 4, 4, 9, 9]


def test_break_bst_globally_keeps_local_order():
    import hacktools as ht

    for seed in range(10):
        root, left, right, key, color = ht.red_black_tree(60, seed=seed)
        bad = ht.break_bst_globally(root, left, right, key, seed=seed)
        assert sum(a != b for a, b in zip(key, bad, strict=True)) == 1
        for v in range(1, 61):  # every parent/child pair still ordered
            if left[v] is not None:
                assert bad[left[v]] < bad[v]
            if right[v] is not None:
                assert bad[right[v]] > bad[v]
        order = [bad[v] for v in ht.inorder(root, left, right)]
        assert order != sorted(order)  # but not a search tree any more
