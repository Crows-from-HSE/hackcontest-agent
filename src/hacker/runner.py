"""Compile and run a solution on a given input with a time limit."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path


class Verdict(StrEnum):
    OK = "OK"
    RE = "RE"
    TL = "TL"
    CE = "CE"


@dataclass
class RunResult:
    verdict: Verdict
    stdout: str = ""
    stderr: str = ""
    returncode: int | None = None


class Solution:
    """A solution source file. Supports .py and .cpp."""

    def __init__(self, source: Path):
        self.source = Path(source)
        self._workdir = Path(tempfile.mkdtemp(prefix="sol_"))
        self._cmd: list[str] | None = None
        self.compile_error: str | None = None

    def build(self) -> bool:
        suffix = self.source.suffix
        if suffix == ".py":
            self._cmd = ["python3", str(self.source)]
            return True
        if suffix in {".cpp", ".cc", ".cxx"}:
            binary = self._workdir / "a.out"
            proc = subprocess.run(
                ["g++", "-O2", "-std=c++17", "-o", str(binary), str(self.source)],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                self.compile_error = proc.stderr
                return False
            self._cmd = [str(binary)]
            return True
        raise ValueError(f"Unsupported language: {suffix}")

    def run(self, stdin: str, time_limit: float) -> RunResult:
        if self._cmd is None and not self.build():
            return RunResult(Verdict.CE, stderr=self.compile_error or "")
        assert self._cmd is not None
        try:
            proc = subprocess.run(
                self._cmd, input=stdin, capture_output=True, text=True, timeout=time_limit
            )
        except subprocess.TimeoutExpired:
            return RunResult(Verdict.TL)
        if proc.returncode != 0:
            return RunResult(Verdict.RE, proc.stdout, proc.stderr, proc.returncode)
        return RunResult(Verdict.OK, proc.stdout, proc.stderr, 0)

    def cleanup(self) -> None:
        shutil.rmtree(self._workdir, ignore_errors=True)
