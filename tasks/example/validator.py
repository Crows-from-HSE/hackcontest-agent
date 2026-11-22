import sys

tokens = sys.stdin.read().split()
if len(tokens) != 2:
    sys.exit(1)
try:
    a, b = map(int, tokens)
except ValueError:
    sys.exit(1)
if not all(-(10**18) <= x <= 10**18 for x in (a, b)):
    sys.exit(1)
