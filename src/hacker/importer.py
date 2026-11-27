"""Import problems in whatever format the organizers give into `hacker.task` folders.

    hacker import <path> --out contest/

<path> is a folder of problem folders, a single problem folder, or a single file.
In a problem folder:
- the statement: statement.* / problem.* / the only .md|.txt|.html|.htm|.pdf|.json file;
- wrong solutions: every *.cpp|*.cc|*.cxx|*.c|*.py|*.java → wrong_<original name>.<ext>;
  code in other languages (*.kt, *.go, ...) is copied too and reported as unsupported.
A .json file may hold everything: {"statement": "...", "time_limit": 2,
"solutions": [{"name": "a.cpp", "code": "..."}, ...]}.
"""

from __future__ import annotations

import html
import json
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

from hacker.runner import LANGS, OTHER_CODE_SUFFIXES

STATEMENT_SUFFIXES = (".md", ".txt", ".html", ".htm", ".pdf", ".json")
SOLUTION_SUFFIXES = tuple(LANGS)
CODE_SUFFIXES = SOLUTION_SUFFIXES + OTHER_CODE_SUFFIXES


# --- statement text ------------------------------------------------------------------


class _HTMLToText(HTMLParser):
    """HTML → markdown-ish text that `parse_samples` understands: block elements on their
    own lines, <pre> as fenced blocks, sample titles ("Input", "Входные данные") alone."""

    BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section"}
    CELL = {"td", "th"}  # a tab between table cells: "Ввод<tab>Вывод", not "ВводВывод"

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.pre = 0
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.skip += 1
        elif tag == "pre":
            self.pre += 1
            self.out.append("\n\n```\n")
        elif tag in self.BLOCK:
            self.out.append("\n")
        elif tag in self.CELL:
            self.out.append("\t")

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.skip = max(0, self.skip - 1)
        elif tag == "pre":
            self.pre = max(0, self.pre - 1)
            self.out.append("\n```\n\n")
        elif tag in self.BLOCK:
            self.out.append("\n")

    def handle_data(self, data):
        if self.skip:
            return
        if self.pre:
            self.out.append(data)
        else:
            self.out.append(re.sub(r"\s+", " ", data))

    def text(self) -> str:
        raw = "".join(self.out)
        lines = [ln.strip() if not ln.startswith(" ") else ln.rstrip() for ln in raw.split("\n")]
        text = "\n".join(lines)
        text = re.sub(r"```\n+", "```\n", text)
        text = re.sub(r"\n+```\n\n", "\n```\n\n", text)
        return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


def html_to_text(source: str) -> str:
    parser = _HTMLToText()
    parser.feed(source)
    return html.unescape(parser.text())


def pdf_to_text(path: Path) -> str:
    try:
        from pypdf import PdfReader  # optional: pip install pypdf

        return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    except ImportError:
        pass
    if shutil.which("pdftotext"):
        proc = subprocess.run(
            ["pdftotext", "-layout", str(path), "-"], capture_output=True, timeout=60
        )
        if proc.returncode == 0:
            return proc.stdout.decode("utf-8", errors="replace")
    raise RuntimeError(f"{path}: install pypdf (pip install pypdf) or poppler's pdftotext")


def read_statement(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in (".html", ".htm"):
        return html_to_text(path.read_text(encoding="utf-8", errors="replace"))
    if suffix == ".pdf":
        return pdf_to_text(path)
    if suffix == ".json":
        return str(json.loads(path.read_text(encoding="utf-8"))["statement"])
    return path.read_text(encoding="utf-8", errors="replace")


_TL_RE = re.compile(
    r"(?:time\s+limit(?:\s+per\s+test)?|ограничение\s+(?:по\s+)?времени(?:\s+на\s+тест)?"
    r"|лимит\s+времени(?:\s+на\s+тест)?|\bTL\b)"
    r"\s*[:\-—=]?\s*(\d+(?:[.,]\d+)?)\s*"
    r"(ms|мс|миллисекунд\w*|millisecond\w*|s|sec|second|seconds|секунд[аы]?|сек|с)?",
    re.I,
)


def parse_time_limit(statement: str) -> float | None:
    m = _TL_RE.search(statement)
    if not m:
        return None
    value = float(m.group(1).replace(",", "."))
    unit = (m.group(2) or "s").lower()
    return value / 1000 if unit.startswith(("ms", "мс", "милли", "milli")) else value


# --- problems --------------------------------------------------------------------------


def _safe(name: str) -> str:
    return re.sub(r"[^\w.-]+", "_", name, flags=re.UNICODE).strip("_") or "x"


def _is_reference_name(fname: str) -> bool:
    stem = Path(fname).stem.lower()
    return stem in {"ref", "reference", "author", "correct", "ok", "solution"} or stem.endswith(
        ("-correct", "_correct")
    )


def _pick_statement(files: list[Path]) -> Path | None:
    candidates = [f for f in files if f.suffix.lower() in STATEMENT_SUFFIXES]
    for stem in ("statement", "problem", "condition", "условие"):
        for f in candidates:
            if f.stem.lower() == stem:
                return f
    return candidates[0] if len(candidates) == 1 else None


def import_problem(src: Path, out_root: Path, name: str | None = None) -> Path:
    """One problem folder (or a single .json/.html/.pdf/.md file) → task folder."""
    src = Path(src)
    files = sorted(p for p in src.iterdir() if p.is_file()) if src.is_dir() else [src]
    statement_file = _pick_statement(files)
    if statement_file is None:
        raise ValueError(f"{src}: cannot tell which file is the statement")
    statement = read_statement(statement_file)
    meta: dict = {"source": str(src), "source_files": {}}

    solutions: list[tuple[str, str]] = []
    if statement_file.suffix.lower() == ".json":
        data = json.loads(statement_file.read_text(encoding="utf-8"))
        if data.get("time_limit"):
            meta["time_limit"] = float(data["time_limit"])
        for i, sol in enumerate(data.get("solutions", []), 1):
            fname = sol.get("name") or f"solution{i}{sol.get('ext', '.cpp')}"
            solutions.append((fname, sol["code"]))
    for f in files:
        if f.suffix.lower() in CODE_SUFFIXES:
            solutions.append((f.name, f.read_text(encoding="utf-8", errors="replace")))
    if not solutions:
        raise ValueError(f"{src}: no solutions (*.cpp, *.c, *.py, *.java) found")

    task_dir = out_root / _safe(name or (src.name if src.is_dir() else src.stem))
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "statement.md").write_text(statement, encoding="utf-8")
    ref_written = False
    for fname, code in solutions:
        stem, suffix = Path(fname).stem, Path(fname).suffix.lower()
        if _is_reference_name(fname) and suffix in SOLUTION_SUFFIXES:
            if ref_written:  # a second author solution: not a wrong one to hack
                meta.setdefault("extra_references", []).append(fname)
                continue
            target = f"ref{suffix}"
            ref_written = True
        else:
            target = f"wrong_{_safe(stem)}{suffix}"
        (task_dir / target).write_text(code, encoding="utf-8")
        meta["source_files"][target] = fname
    if "time_limit" not in meta:
        tl = parse_time_limit(statement)
        if tl:
            meta["time_limit"] = tl
    (task_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return task_dir


def import_path(src: Path, out_root: Path) -> list[Path]:
    """A folder of problem folders, one problem folder, or one file."""
    src = Path(src)
    out_root.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        subdirs = sorted(p for p in src.iterdir() if p.is_dir())
        if subdirs and not any(p.suffix.lower() in SOLUTION_SUFFIXES for p in src.iterdir()):
            return [import_problem(d, out_root) for d in subdirs]
    return [import_problem(src, out_root)]
