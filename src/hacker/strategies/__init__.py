"""Candidate generation strategies.

Each strategy takes a Task and yields candidate inputs. The orchestrator runs every
candidate through `judge` and stops at the first confirmed counter-test.

Planned strategies (see docs/architecture.md):
- llm_direct: the LLM reads the code and writes a breaking test.
- llm_generator: the LLM writes a random generator, then stress-test against the reference.
- edge_cases: min/max values, overflows, empty or equal elements.
- tl_attack: worst-case maximum input.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass
class Task:
    statement: str
    wrong_solution: Path
    reference_solution: Path | None = None


class Strategy(Protocol):
    name: str

    def candidates(self, task: Task) -> Iterator[str]: ...
