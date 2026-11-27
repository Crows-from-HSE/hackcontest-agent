"""Task = problem statement + wrong solutions (+ optional reference and helpers).

Folder layout (see tasks/README.md):

    <task>/
      statement.md          problem statement (the only thing that is always given)
      wrong_*.{py,cpp,c,java}  wrong solutions to hack (other languages: reported, skipped)
      ref.{py,cpp,c,java}   reference (optional: the contest may not give it to us)
      validator.py          human-reviewed validator, stdin → exit 0 if valid (optional)
      checker.py            testlib-style checker `checker in out ans` (optional)
      meta.json             time_limit, answer_unique, labels of wrong solutions (optional)
      tests/NNN.in|.out     known tests — used ONLY for grading, never shown to the agent
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from hacker.runner import LANGS, OTHER_CODE_SUFFIXES

SOURCE_SUFFIXES = tuple(LANGS)


ANY_ANSWER_RE = re.compile(
    r"print any|output any|any of them|any such|any one of|"
    r"(multiple|several|many) (possible |valid |correct |optimal )?(solutions|answers)|"
    r"люб(ой|ое|ую|ого|ая|ые) из|(выведите|выведи|напечатайте|выдайте|вывести) люб\w*|"
    r"несколько (возможных |правильных |оптимальных )?(ответов|решений|способов|вариантов)",
    re.I,
)
# Answers compared with a tolerance: not "several answers", but not exact tokens either.
PRECISION_RE = re.compile(
    r"точност|погрешност|precision|absolute or relative|relative error|absolute error", re.I
)


def allows_any_answer(statement: str) -> bool:
    """Statement says several outputs are accepted → token comparison is not a checker."""
    return bool(ANY_ANSWER_RE.search(statement))


def _find(root: Path, stem: str) -> Path | None:
    for suffix in SOURCE_SUFFIXES:
        p = root / f"{stem}{suffix}"
        if p.exists():
            return p
    return None


@dataclass
class Task:
    name: str
    root: Path
    statement: str
    wrongs: list[Path]
    reference: Path | None = None
    validator: Path | None = None
    checker: Path | None = None
    time_limit: float = 2.0
    answer_unique: bool | None = None
    meta: dict = field(default_factory=dict)
    # wrong_* files in a language we cannot run: reported in the results, never dropped silently
    unsupported: list[Path] = field(default_factory=list)

    @classmethod
    def load(cls, root: Path) -> Task:
        root = Path(root)
        statement_path = next(
            (root / n for n in ("statement.md", "statement.txt") if (root / n).exists()), None
        )
        if statement_path is None:
            raise FileNotFoundError(f"{root}: no statement.md")
        meta_path = root / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        candidates = [p for p in root.iterdir() if p.is_file() and p.name.startswith("wrong")]
        wrongs = sorted(p for p in candidates if p.suffix.lower() in SOURCE_SUFFIXES)
        unsupported = sorted(p for p in candidates if p.suffix.lower() in OTHER_CODE_SUFFIXES)
        return cls(
            name=meta.get("name", root.name),
            root=root,
            statement=statement_path.read_text(encoding="utf-8"),
            wrongs=wrongs,
            reference=_find(root, "ref"),
            validator=(root / "validator.py") if (root / "validator.py").exists() else None,
            checker=(root / "checker.py") if (root / "checker.py").exists() else None,
            time_limit=float(meta.get("time_limit", 2.0)),
            answer_unique=meta.get("answer_unique"),
            meta=meta,
            unsupported=unsupported,
        )

    def known_tests(self) -> list[tuple[str, str | None]]:
        """(input, expected output or None) pairs from tests/ — grading only."""
        d = self.root / "tests"
        if not d.is_dir():
            return []
        out = []
        for inp in sorted(d.glob("*.in")):
            ans = inp.with_suffix(".out")
            out.append(
                (
                    inp.read_text(encoding="utf-8"),
                    ans.read_text(encoding="utf-8") if ans.exists() else None,
                )
            )
        return out

    def wrong_label(self, wrong: Path) -> dict:
        return self.meta.get("wrong", {}).get(wrong.name, {})


def load_tasks(root: Path) -> list[Task]:
    """A single task folder, or a folder of task folders."""
    root = Path(root)
    if (root / "statement.md").exists():
        return [Task.load(root)]
    return [Task.load(p) for p in sorted(root.iterdir()) if (p / "statement.md").exists()]
