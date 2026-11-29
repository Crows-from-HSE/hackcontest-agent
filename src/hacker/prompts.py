"""Prompt templates. English instructions (open models follow them better), the
statement is passed as is (it may be Russian). Every prompt asks for ONE fenced block —
small models are much more reliable with a single artifact per answer.

Recipes come from research/prompt-recipes.md; iterate here and log effects in
experiments/LOG.md.
"""

from __future__ import annotations

SYSTEM = (
    "You are a world-class competitive programmer and problem setter. You write correct, "
    "simple Python 3 code. You follow the requested output format exactly."
)

SPEC = """Read the problem statement and describe its INPUT precisely.

PROBLEM STATEMENT:
{statement}

Answer with one ```json block of the form:
{{
  "input_format": "line-by-line description of the input",
  "constraints": ["every numeric/structural constraint the Input section states, e.g.
                  1 <= n <= 2*10^5", "..."],
  "multitest": true or false (is there a number of test cases t at the start?),
  "answer_unique": true or false (is the correct output uniquely determined by the input? false
                   if the statement says 'print any', 'if there are several answers', etc.),
  "float_output": true or false (is the answer a real number checked with tolerance?)
}}
List a constraint only if the Input section states it. Do not derive relations from the story
or the output section (a floor number at most the number of floors, an index at most a count):
inputs that break such relations are valid, and the output section often says what to print
for them."""

VALIDATOR = """Write a strict input validator for this problem in Python 3.

PROBLEM STATEMENT:
{statement}

INPUT FORMAT AND CONSTRAINTS:
{spec}

Requirements:
- Read the whole stdin (sys.stdin.read()) and parse it as TOKENS (data.split()), not line by
  line: the samples are the ground truth for the layout, and they often put on one line what
  the text describes as separate lines (29.11: "N" and "root" in one line). Check line
  structure only where tokens alone are ambiguous. Then check EVERY constraint:
  token count, integer ranges, string lengths and alphabets, and relations between values
  that the Input section STATES (e.g. "l <= r", "all a_i are distinct", "the graph is a tree",
  "the sum of n over test cases").
- Check EVERY guarantee of the Input section too ("it is guaranteed that ...": objects do not
  intersect, all values are distinct, the answer exists, the graph is connected): the official
  validator rejects inputs that break them. A quadratic check is fine for n up to a few
  thousand; for larger n sort or use a set.
- Do NOT derive relations from the story: a floor number above the number of floors, an index
  above a count, an apartment that cannot exist are VALID inputs unless the Input section
  forbids them — the official validator checks only the stated constraints, and such inputs
  are exactly the ones that break wrong solutions.
- Exit with code 0 if the input is valid, call sys.exit(1) on the first violation.
- Be tolerant to trailing whitespace and a missing final newline, nothing else.
- Reject any data after the input (extra lines or tokens), as testlib's readEof() does.
- Check ONLY what the Input section states. Do NOT solve the problem and do not check
  guarantees about the answer.
- On a violation print the reason to stderr, then sys.exit(1). Print nothing to stdout.

Answer with one ```python block only."""

VALIDATOR_FIX = """Your validator is wrong: {problem}

Validator code:
```python
{code}
```

Fix it. Answer with one ```python block only."""

BRUTE = """Write a {kind} solution for this problem in Python 3.

PROBLEM STATEMENT:
{statement}

Requirements:
- {style}
- Read from stdin, write to stdout exactly in the required output format.
- It will only be run on SMALL inputs, so speed does not matter at all — correctness does.

Answer with one ```python block only."""

BRUTE_STYLES = [
    (
        "brute-force",
        "Use exhaustive search / direct simulation of the definition from the statement: "
        "try all candidates, no clever observations, no greedy shortcuts.",
    ),
    (
        "straightforward reference",
        "Implement the most direct, obviously correct algorithm. Prefer clarity over "
        "efficiency, use Python big integers, avoid floating point when possible.",
    ),
    (
        "independent brute-force",
        "Think about the problem from scratch and solve it by trying every possibility "
        "(recursion / itertools), written as simply as possible.",
    ),
]

BRUTE_FIX_PROBLEM = """Your solution gives a wrong answer on a sample test.

Input:
{input}
Expected output:
{expected}
Your output:
{actual}"""

GENERATOR = """Write a random test generator for this problem in Python 3.

PROBLEM STATEMENT:
{statement}

INPUT FORMAT AND CONSTRAINTS:
{spec}

The generator is run as `python3 gen.py <seed> <profile>` and prints ONE valid input to stdout.
Use random.seed(int(sys.argv[1])). Profiles (sys.argv[2]):
- "tiny": the smallest sizes (n = minimum value, 1, 2, 3), small values;
- "small": sizes up to ~8, values in a small range like 1..10 so that duplicates and ties appear;
- "edge": small sizes but values at the boundaries of the constraints (min and max values,
  e.g. 1 and 10^9, negative extremes if allowed), equal elements, sorted/reversed arrays;
- "max": maximum sizes and maximum values allowed by the constraints; in about half of the seeds
  use the structure that makes slow solutions slowest (long common prefixes of strings, all
  values equal, a long chain or path, the worst order of elements); in other seeds use the MOST
  items: as many of the shortest valid items as the count and size limits allow (when the input
  size in bytes is limited, fill it with short lines, e.g. ht.fill_to_size) — reading, parsing
  and printing each item often costs more than the values themselves.
Draw each value independently within its OWN range: do not add relations that the Input section
does not state (a floor number larger than the number of floors, an index above a count, a > b
where a <= b is only "natural"). Such inputs are valid and often break wrong solutions.
If there are multiple test cases, put several (1..4) cases in one input and respect the limit on
the total size. EVERY generated input must satisfy ALL constraints.

Answer with one ```python block only."""

HYPOTHESES = """You are hacking a WRONG solution, like a Codeforces hacker.

PROBLEM STATEMENT:
{statement}

INPUT CONSTRAINTS:
{spec}

WRONG SOLUTION ({lang}):
```
{code}
```
{hints}
Find the bug. Think step by step about where this code differs from a correct solution:
integer overflow, off-by-one, wrong loop bounds, uninitialized or not-reset state between test
cases, wrong greedy, missed edge case (n = 1, all equal, negative numbers, zero), precision,
wrong complexity (too slow on the maximum test), recursion depth, hash collisions.

Then write a Python 3 program that PRINTS one input that makes this solution fail (wrong
answer, crash or time limit). The input must satisfy all constraints. Prefer the smallest
input that triggers the bug; if the bug needs large input (overflow, time limit), generate it
in a loop.

Answer format: first 2-5 sentences describing the bug and the triggering input, then one
```python block with the program that prints the test."""

RETRY = """That test did not break the solution: {feedback}

Think again: maybe the bug is elsewhere, or the test must be different (bigger, smaller,
another edge case). Write a new Python 3 program that prints a better test. Explain briefly,
then one ```python block."""

TARGETED = """You are hacking a WRONG solution. Static analysis found this suspicious pattern:

{attack}

PROBLEM STATEMENT:
{statement}

INPUT CONSTRAINTS:
{spec}

WRONG SOLUTION ({lang}):
```
{code}
```

Write a Python 3 program that PRINTS one valid input exploiting exactly this weakness.
The input must satisfy all constraints. Briefly explain, then one ```python block."""

TL_ATTACK = """This solution may be too slow. Construct the WORST-CASE valid input for it.

PROBLEM STATEMENT:
{statement}

INPUT CONSTRAINTS:
{spec}

SOLUTION ({lang}):
```
{code}
```

Analyse its time complexity and which input structure makes it do the most work (maximum n,
specific value patterns, sorted/anti-sorted order, star/line graphs, many equal keys, anti-hash
values). If a pruning guard skips work, trace why the proposed pattern keeps it false across
many iterations or recursive calls. Check the actual pivot order when ties use fixed-seed
randomness. If a trie query explores both children at ignored bits, construct diverse prefixes
that keep both branches eligible before the next decisive bit.
When the input size in bytes is limited, compare two shapes: the longest items and the
MOST items (the shortest valid lines repeated up to the limit) — per-item overhead often
dominates, especially in Python. Write a Python 3 program that PRINTS that input; it must use the
maximum sizes allowed and satisfy all constraints. Briefly explain, then one ```python block."""

NAIVE = """Find a test on which this solution is wrong.

PROBLEM STATEMENT:
{statement}

SOLUTION ({lang}):
```
{code}
```

Answer with the test input only, in one ``` block."""

CHECKER = """This problem accepts SEVERAL correct outputs. Write a checker for it in Python 3.

PROBLEM STATEMENT:
{statement}

Usage: python3 checker.py <input_file> <output_file> <answer_file>
- input_file: the test input;
- output_file: the contestant's output to check;
- answer_file: the jury's output, printed by a correct solution.

How to write it:
- Do NOT solve the problem again. Take every optimal value (minimum cost, number of moves,
  maximum size, ...) and whether a solution exists (e.g. -1) from answer_file: parse it with
  the same parser as output_file.
- Check output_file itself: it is well-formed, satisfies EVERY requirement of the statement
  (simulate the described process if there is one), and each optimized value equals the one
  in answer_file. If answer_file says there is no solution, output_file must say so too.
- Never crash on malformed output: treat it as wrong.
Exit 0 if correct; otherwise print the reason to stderr and sys.exit(1).

Answer with one ```python block only."""

VALIDITY_JUDGE = """A validator rejected this input. Decide who is right, strictly by the statement.

PROBLEM STATEMENT:
{statement}

INPUT FORMAT AND CONSTRAINTS:
{spec}

INPUT:
{test}

VALIDATOR'S REASON FOR REJECTING IT:
{reason}

Check the input against every constraint of the Input section, line by line. Answer with one
```json block: {{"valid": true or false, "why": "the violated constraint, or why it is fine"}}"""

TL_HINT = """

MEASURED: on a random maximum-size input ({size} bytes) this solution ran {spent:.2f} s while
other solutions of the same problem needed {median:.2f} s (time limit {tl:.1f} s). It IS slow:
find the input structure that makes it do even more work and push it over the limit."""

DIFF_GEN = """Two programs solve the same problem. Program A is CORRECT but slow (a brute force).
Program B is fast but WRONG on some inputs. Your job: find inputs where B's output differs from A's.

PROBLEM STATEMENT:
{statement}

INPUT CONSTRAINTS:
{spec}

PROGRAM A (correct, slow, Python 3):
```
{reference}
```

PROGRAM B (wrong, {lang}):
```
{code}
```

1. Compare the programs and list concrete places where B can behave differently from A: edge cases
   B mishandles (n = 1, equal elements, zeros, negatives, boundaries), a wrong formula or
   condition, off-by-one in loops, integer overflow, uninitialized or not-reset state between
   test cases, a greedy choice that is not always optimal.
2. Write a Python 3 generator: `python3 gen.py <seed>` prints ONE input from a family of SMALL
   inputs (sizes at most 8, small values) built to trigger the differences you listed. Use
   random.seed(int(sys.argv[1])); different seeds must give different inputs; mix the suspected
   cases. Every input must satisfy ALL constraints. Small inputs matter: program A is slow.

Briefly explain, then one ```python block with the generator."""

TL_SEARCH = """

Do NOT print one input. Write a GENERATOR: `python3 gen.py <seed>` prints one valid input, and
each seed must give a different VARIANT of the slow structure. Use the seed to vary every
parameter you are unsure about: sizes and block counts, which bits or values repeat, the order
of equal keys, how far apart the important elements are, and, if the solution uses randomness
with a fixed seed, reproduce its generator in your program and order the input against it.
We run seeds 1..{seeds}, time the solution on each valid input and keep the slowest one.
Vary one structural parameter across comparable sizes, and use other seeds to scale promising
structures. This lets the timing feedback separate a slow structure from a merely larger input.
Briefly explain, then one ```python block with the generator."""

TL_SEARCH_RETRY = """Seeds 1..{seeds}: {produced} inputs, {invalid} violated the constraints
({invalid_example}), {skipped} skipped before judging (e.g. duplicates or size limits),
{errors} generator runs failed{error_example}. Time limit {tl:g} s.

The slowest valid inputs (solution time vs the reference's on the same input):
{table}
{diagnosis}
The input to refine starts with:
{sample}

Trace the solution's code on THAT input: which check or early exit keeps the work small, which
loop or recursion never gets deep. Change the construction so that it fails; keep every other
parameter that already helped, and vary the uncertain ones over the seeds. Briefly explain, then
one ```python block with the new generator."""

TL_SEARCH_SAME = """On seeds with measured reference times, the solution was at most {ratio:.1f}×
slower. Check which pruning guard or cheap branch could explain this before increasing size."""

TL_SEARCH_CLOSER = """The solution is {ratio:.1f}× slower than the reference on seed {seed}.
Compare its elapsed time to the limit and push the same structure further (larger repeated
part, deeper nesting, or larger size) before changing the construction."""

TL_SEARCH_NO_REFERENCE = """No successful reference timing was available. Compare the measured
solution times to the limit, and use the slowest seed to identify the expensive code path."""

DIFF_GEN_RETRY = """Your generator produced {produced} inputs ({invalid} violated the constraints,
{errors} generator runs failed) and program B agreed with program A on every valid one{example}.

Your hypothesis is probably wrong or the family is too narrow. Look at the programs again, pick a
different difference, and write a new generator. Briefly explain, then one ```python block."""

# Appended to prompts whose answer is a Python program that prints a test (docs/defense.md,
# «Инструменты для генераторов»). Generic: it names situations, never tasks.
TOOLKIT = """

Your program may `import hacktools as ht` (always available) for big or structured inputs:
- ht.gray_xor_steps(bit_positions, steps): single-bit changes with distinct prefix XORs.
  Useful for controlling parity or preventing early exits caused by repeated masked prefixes.
- ht.fill_to_size(limit_bytes, make_line, header_reserve=32, max_lines=None) -> list[str]:
  as many lines make_line(i) as fit into a byte limit. Use when the statement limits the input
  SIZE (e.g. "at most 1 MB") or the number of items: the slowest test usually has the most
  items, and the shortest lines give the most items.
- ht.common_prefix_strings(n, length, alphabet="ab", prefix_len=None, seed=0) -> list[str]:
  n distinct strings of one length sharing a long common prefix. Use against code that
  compares strings char by char, computes common prefixes of pairs, or sorts/hashes strings.
- ht.poly_hash(s, base, mod, value=ord) and ht.poly_hash_collision(base, mod, length,
  alphabet="ab", value=ord) -> (s1, s2) | None: two different strings with equal polynomial
  hash. Use when the code compares strings by such a hash with a small modulus; copy its base,
  modulus and character values exactly. Put the pair where the comparison decides the answer.
- ht.ordered(values, kind): kind in "sorted", "reversed", "sawtooth", "organ_pipe",
  "all_equal". Use against greedy, sorting and search-tree code.
- ht.big_number(digits, seed=0) -> str: an integer with exactly `digits` digits.
- ht.path_edges(n), ht.star_edges(n): 1-based edges of a path / star (deep recursion, degree).
- ht.split_total(total, parts, kind="random"|"equal"|"one_big", minimum=1, seed=0) -> sizes:
  test-case sizes for "the sum of n over all test cases does not exceed X".
- ht.bit_values(n, bits, kind) with kind "all_ones", "powers", "high_bit", "dense",
  "low_bits": values below 2**bits with a bit pattern (AND/OR/XOR tasks).
- ht.random_binary_tree(n, shape="random"|"left_chain"|"right_chain"|"zigzag"|"complete",
  seed=0) -> (root, left, right), nodes 1..n, left[v]/right[v] a child or None;
  ht.inorder(root, left, right); ht.bst_keys(root, left, right, keys) -> key[v] of a valid
  binary SEARCH tree (pass duplicate keys to test equal keys).
- ht.red_black_tree(n, seed=0, keys=None) -> (root, left, right, key, color): a VALID
  red-black tree (color "R"/"B"); break ONE property on purpose for an invalid one.
- ht.relabel(root, left, right, *values, seed=0): random node ids, same tree.
- ht.break_bst_globally(root, left, right, key, seed=0) -> key: ONE node breaks the bound of
  an ancestor (not of its parent) — the tree is no longer a search tree, yet every
  parent/child pair is still ordered. Beats code that checks only node vs. its children.
- ht.distinct_points(n, lo, hi, kind="random"|"grid"|"line"|"circle"|"clusters", seed=0).
- ht.spaced(n, items, gap, fill=0, start=0): items placed `gap` apart in a fill array (beats
  a window limit `i + K`: gap > K). ht.periodic(n, pattern): a repeated pattern (the same
  value / prefix XOR many times). ht.equal_runs(n, values, run): runs of equal values (ties
  of the maximum, equal keys).
- ht.disjoint_boxes(n, sizes, seed=0) -> [(low corner, high corner)]: axis-aligned boxes in
  [0, sizes[d]] that do not intersect (any dimension count), for "objects do not overlap".
The program must still print ONLY the input and respect every constraint."""
