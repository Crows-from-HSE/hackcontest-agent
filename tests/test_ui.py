"""The look of `hacker run`: the banner and the live board fed by the processes' log lines."""

import pytest

from hacker.ui import CROWS, Board, banner_lines, print_banner

LOG = [
    "task 1: 3 solutions, 2 samples, TL 1 s",
    "\n=== round 1: 3 pairs left, 0 hacked (judge)",
    "[1] wrong_1-1.cpp: HACKED by max (TL) — 4 candidates, 0 LLM calls, 3.1s",
    "[1] wrong_1-2.py: HACKED by fallback:naive (unverified) — 9 candidates, 1 LLM calls, 40s",
    "[1] wrong_1-3.cpp: not hacked — 70 candidates, 0 LLM calls, 120s",
    "Submitted 1-1.zip (1-1): {}",
]


def board() -> Board:
    b = Board(limit=30 * 60)
    for line in LOG:
        b.feed("free", line)
    return b


def test_banner_has_every_letter_row(capsys):
    assert sum(bool(letters) for _, letters in banner_lines()) == len(CROWS)
    print_banner()
    out = capsys.readouterr().out
    assert CROWS[0] in out and "start hacking" in out


def test_board_states_from_log_lines():
    b = board()
    assert b.tasks == {"1": ["1-1", "1-2", "1-3"]}
    assert b.modes["free"] == "round 1, 3 pairs left"
    assert [b.pairs[p].state for p in ("1-1", "1-2", "1-3")] == ["sent", "guess", "miss"]
    assert b.pairs["1-1"].verified and not b.pairs["1-2"].verified


def test_board_keeps_the_further_state_and_logs_only_changes():
    b = board()
    events = len(b.events)
    b.feed("llm", "[1] wrong_1-1.cpp: HACKED by fallback:naive (unverified) — 1 candidates")
    assert b.pairs["1-1"].state == "sent" and len(b.events) == events
    b.feed("llm", "judge: INVALID_TEST on 1-2 — validators must reject them")
    assert b.pairs["1-2"].state == "invalid"


def test_board_takes_the_judge_verdicts():
    b = board()
    b.judge({"1-1": "HACKED", "1-3": [{"verdict": "OK"}]})
    assert b.pairs["1-1"].state == "hacked" and b.pairs["1-3"].state == "miss"


def test_board_renders():
    rich = pytest.importorskip("rich")
    from rich.console import Console

    b = board()
    b.judge({"1-1": "HACKED"})
    console = Console(record=True, width=100, color_system=None)
    console.print(b.render())
    text = console.export_text()
    assert rich and "1/3 HACKED" in text and "★ 1" in text and "✗ 3" in text
