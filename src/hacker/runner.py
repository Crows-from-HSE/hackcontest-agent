"""Compile and run a solution on a given input with a time limit.

Hardening (see research/judge-pitfalls.md):
- output goes to temp files, never accumulates in memory; output limit → OL;
- compilation has its own timeout, failures → CE;
- each run lives in its own process group, which is killed as a whole on timeout;
- stdout/stderr are decoded as UTF-8 with replacement, so garbage bytes never crash us;
- `bits/stdc++.h` is shimmed for compilers that lack it (Apple clang).
"""

from __future__ import annotations

import atexit
import hashlib
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

try:  # HACKER_* may live in .env (loaded before constants are read)
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

CXX = os.environ.get("HACKER_CXX", "g++")
CXXFLAGS = os.environ.get("HACKER_CXXFLAGS", "-O2 -std=c++17").split()
CC = os.environ.get("HACKER_CC", "gcc")
PYTHON = os.environ.get("HACKER_PYTHON", sys.executable)
COMPILE_TIMEOUT = 60.0
OUTPUT_LIMIT = 64 * 1024 * 1024
MEMORY_LIMIT_MB = int(os.environ.get("HACKER_ML_MB", "1024"))
CACHE_DIR = Path(os.environ.get("HACKER_CACHE", Path.home() / ".cache" / "hacker"))
IS_WINDOWS = sys.platform == "win32"
EXE_SUFFIX = ".exe" if IS_WINDOWS else ""
# Windows: do not flash console windows for compiler/solution subprocesses.
CREATE_NO_WINDOW = 0x08000000 if IS_WINDOWS else 0
if IS_WINDOWS:
    # Wrong solutions crash on purpose (that is the whole point): suppress the
    # "program has stopped working" WER dialogs for this process tree.
    import ctypes

    ctypes.windll.kernel32.SetErrorMode(
        0x0001 | 0x0002 | 0x8000  # SEM_NOGPFAULTERRORBOX и др.: без WER-диалогов крашей
    )
# Child processes always talk UTF-8 (Windows consoles default to cp1251/cp866 otherwise and a
# Python solution printing non-ASCII would crash with UnicodeEncodeError → false RE).
CHILD_ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}

SHIM_HEADER = """#pragma once
#include <algorithm>
#include <array>
#include <bitset>
#include <cassert>
#include <cctype>
#include <chrono>
#include <climits>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <numeric>
#include <queue>
#include <random>
#include <set>
#include <sstream>
#include <stack>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
"""


class Verdict(StrEnum):
    OK = "OK"
    RE = "RE"
    TL = "TL"
    CE = "CE"
    OL = "OL"  # output limit exceeded


@dataclass
class RunResult:
    verdict: Verdict
    stdout: str = ""
    stderr: str = ""
    returncode: int | None = None
    time: float = 0.0

    @property
    def ok(self) -> bool:
        return self.verdict == Verdict.OK


LANGS = {
    ".py": "python",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".c": "c",
}


def detect_lang(path: Path) -> str:
    try:
        return LANGS[path.suffix.lower()]
    except KeyError:
        raise ValueError(f"Unsupported language: {path.suffix}") from None


def _shim_dir() -> Path:
    d = CACHE_DIR / "shim"
    header = d / "bits" / "stdc++.h"
    if not header.exists():
        header.parent.mkdir(parents=True, exist_ok=True)
        header.write_text(SHIM_HEADER, encoding="utf-8")
    return d


_SHIM_CACHED: bool | None = None


def _needs_shim() -> bool:
    """True when the C++ compiler cannot find <bits/stdc++.h> by itself."""
    global _SHIM_CACHED
    if _SHIM_CACHED is None:
        try:
            proc = subprocess.run(
                [CXX, "-x", "c++", "-fsyntax-only", "-"],
                input="#include <bits/stdc++.h>\nint main(){}\n",
                capture_output=True,
                text=True,
                timeout=COMPILE_TIMEOUT,
            )
            _SHIM_CACHED = proc.returncode != 0
        except (OSError, subprocess.TimeoutExpired):
            _SHIM_CACHED = True
    return _SHIM_CACHED


_LIVE_GROUPS: set[int] = set()
_LIVE_LOCK = threading.Lock()


def _kill_tree(pid: int) -> None:
    """Kill a process together with everything it spawned (its group / job)."""
    if IS_WINDOWS:
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            capture_output=True,
            creationflags=CREATE_NO_WINDOW,
        )
        return
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def kill_all_children() -> None:
    """Kill every process group we started that is still alive (on exit / SIGTERM)."""
    with _LIVE_LOCK:
        groups = list(_LIVE_GROUPS)
        _LIVE_GROUPS.clear()
    for pgid in groups:
        _kill_tree(pgid)


atexit.register(kill_all_children)


def install_signal_handlers() -> None:
    """Call from the main thread of a CLI: SIGTERM/SIGINT also kill running children."""

    def handler(signum, _frame):
        kill_all_children()
        # Hard exit: worker threads blocked on LLM calls would keep the interpreter alive.
        os._exit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, handler)
        except ValueError:  # not in the main thread
            pass


def _wrap_limits(cmd: list[str], time_limit: float) -> list[str]:
    """Run through `sh` with ulimits: the kernel kills a runaway process even if we die.

    CPU limit = 2×TL + 5 s, so it never fires before our own wall-clock timeout.
    (A shell wrapper instead of preexec_fn: preexec_fn is unsafe with threads.)
    """
    if IS_WINDOWS:  # no sh/ulimit: rely on the wall-clock timeout and taskkill /T
        return cmd
    cpu = int(time_limit * 2) + 5
    limits = f"ulimit -t {cpu}"
    if sys.platform.startswith("linux"):
        limits += f"; ulimit -v {MEMORY_LIMIT_MB * 1024} 2>/dev/null"
    return ["/bin/sh", "-c", f'{limits}; exec "$@"', "sh", *cmd]


def _kill_group(proc: subprocess.Popen) -> None:
    _kill_tree(proc.pid)
    try:
        proc.kill()
    except (ProcessLookupError, OSError):
        pass


def _read_head(f, limit: int) -> tuple[str, bool]:
    f.seek(0, os.SEEK_END)
    size = f.tell()
    f.seek(0)
    data = f.read(limit)
    return data.decode("utf-8", errors="replace"), size > limit


def run_command(
    cmd: list[str],
    stdin: str,
    time_limit: float,
    cwd: Path | None = None,
    output_limit: int = OUTPUT_LIMIT,
) -> RunResult:
    """Run `cmd` feeding `stdin`; never raises on solution misbehaviour.

    Without an explicit `cwd` the process runs in a fresh temp dir: solutions with
    freopen("output.txt") or generated scripts must not litter the repository.
    """
    with (
        # ignore_cleanup_errors: on Windows a just-killed process may still hold its cwd.
        tempfile.TemporaryDirectory(prefix="run_", ignore_cleanup_errors=True) as tmpdir,
        tempfile.TemporaryFile() as fin,
        tempfile.TemporaryFile() as fout,
        tempfile.TemporaryFile() as ferr,
    ):
        fin.write(stdin.encode("utf-8"))
        fin.seek(0)
        start = time.perf_counter()
        try:
            group = (
                {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW}
                if IS_WINDOWS
                else {"start_new_session": True}
            )
            proc = subprocess.Popen(
                _wrap_limits(cmd, time_limit),
                stdin=fin,
                stdout=fout,
                stderr=ferr,
                cwd=cwd or tmpdir,
                env=CHILD_ENV,
                **group,
            )
        except OSError as e:
            return RunResult(Verdict.RE, stderr=f"failed to start: {e}")
        with _LIVE_LOCK:
            _LIVE_GROUPS.add(proc.pid)
        timed_out = False
        try:
            proc.wait(timeout=time_limit)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_group(proc)
            proc.wait()
        elapsed = time.perf_counter() - start
        # Kill leftovers (children that outlived the parent). On Windows taskkill costs ~50 ms
        # per call, too much for stress loops: there only timed-out runs are tree-killed.
        if not timed_out and not IS_WINDOWS:
            _kill_tree(proc.pid)
        with _LIVE_LOCK:
            _LIVE_GROUPS.discard(proc.pid)
        out, out_over = _read_head(fout, output_limit)
        err, _ = _read_head(ferr, 1 << 16)

    if timed_out:
        return RunResult(Verdict.TL, out, err, None, elapsed)
    if out_over:
        return RunResult(Verdict.OL, out, err, proc.returncode, elapsed)
    if proc.returncode != 0:
        return RunResult(Verdict.RE, out, err, proc.returncode, elapsed)
    return RunResult(Verdict.OK, out, err, 0, elapsed)


class Solution:
    """A solution source file. Supports Python 3, C++ and C.

    Compiled binaries are cached by source hash, so re-creating a Solution for the same
    code (e.g. across strategies or runs) does not recompile it.
    """

    def __init__(self, source: Path, name: str | None = None):
        self.source = Path(source).resolve()
        self.name = name or self.source.name
        self.lang = detect_lang(self.source)
        self._cmd: list[str] | None = None
        self.compile_error: str | None = None

    @classmethod
    def from_code(cls, code: str, suffix: str, name: str | None = None) -> Solution:
        """Materialize generated code (LLM output) as a Solution in the cache dir."""
        digest = hashlib.sha256(code.encode()).hexdigest()[:16]
        d = CACHE_DIR / "src"
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{digest}{suffix}"
        if not path.exists():
            path.write_text(code, encoding="utf-8")
        return cls(path, name=name)

    def _compile(self, compiler: list[str], libs: tuple[str, ...] = ()) -> bool:
        digest = hashlib.sha256(self.source.read_bytes() + " ".join(compiler).encode()).hexdigest()[
            :20
        ]
        binary = CACHE_DIR / "bin" / f"{digest}{EXE_SUFFIX}"
        if binary.exists():
            self._cmd = [str(binary)]
            return True
        binary.parent.mkdir(parents=True, exist_ok=True)
        # MinGW appends .exe to an output name without it, so the temp name carries it too.
        tmp = binary.parent / f"{digest}.tmp{os.getpid()}-{threading.get_ident()}{EXE_SUFFIX}"
        try:
            proc = subprocess.run(
                [*compiler, "-o", str(tmp), str(self.source), *libs],
                capture_output=True,
                text=True,
                creationflags=CREATE_NO_WINDOW,
                errors="replace",
                timeout=COMPILE_TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            self.compile_error = "compilation timed out"
            return False
        except OSError as e:
            self.compile_error = f"compiler not available: {e}"
            return False
        if proc.returncode != 0:
            self.compile_error = proc.stderr
            return False
        try:
            os.replace(tmp, binary)
        except PermissionError:  # Windows: another thread built it and it is running now
            if not binary.exists():
                raise
            tmp.unlink(missing_ok=True)
        self._cmd = [str(binary)]
        return True

    def build(self) -> bool:
        if self._cmd is not None:
            return True
        if self.compile_error is not None:
            return False
        if self.lang == "python":
            self._cmd = [PYTHON, str(self.source)]
            return True
        if self.lang == "cpp":
            flags = [CXX, *CXXFLAGS]
            if _needs_shim():
                flags += ["-I", str(_shim_dir())]
            return self._compile(flags)
        if self.lang == "c":
            return self._compile([CC, "-O2", "-std=c11"], libs=("-lm",))
        raise ValueError(f"Unsupported language: {self.lang}")

    def run(self, stdin: str, time_limit: float, args: list[str] | None = None) -> RunResult:
        if not self.build():
            return RunResult(Verdict.CE, stderr=self.compile_error or "")
        assert self._cmd is not None
        return run_command([*self._cmd, *(args or [])], stdin, time_limit)

    def cleanup(self) -> None:
        """Kept for backwards compatibility: binaries live in the shared cache."""


def clear_cache() -> None:
    shutil.rmtree(CACHE_DIR, ignore_errors=True)


class RunCache:
    """Task-wide memo of deterministic runs: oracles, validator, generator, peer solutions.

    The 5 pairs of a task judge the same candidates (same stress seeds, same mutation seed),
    so without a cache every brute force, validator and peer run repeats up to 5 times.
    Concurrent requests for one key wait for the first (the pairs run in lockstep).
    The solution under attack is never cached: its TL/RE confirmations need fresh runs.
    """

    def __init__(self, max_items: int = 50_000, max_stdout: int = 1 << 20):
        self._done: dict[tuple, RunResult] = {}
        self._inflight: dict[tuple, threading.Event] = {}
        self._lock = threading.Lock()
        self.max_items = max_items
        self.max_stdout = max_stdout
        self.hits = 0
        self.misses = 0

    def run(self, sol: Solution, stdin: str, time_limit: float, args: tuple = ()) -> RunResult:
        key = (str(sol.source), hash(stdin), len(stdin), round(time_limit, 3), tuple(args))
        with self._lock:
            done = self._done.get(key)
            if done is not None:
                self.hits += 1
                return done
            event = self._inflight.get(key)
            owner = event is None
            if owner:
                event = self._inflight[key] = threading.Event()
        if not owner:
            event.wait()
            with self._lock:
                done = self._done.get(key)
                if done is not None:
                    self.hits += 1
                    return done
            return sol.run(stdin, time_limit, args=list(args) or None)  # owner did not store it
        try:
            res = sol.run(stdin, time_limit, args=list(args) or None)
            with self._lock:
                self.misses += 1
                if len(res.stdout) <= self.max_stdout:
                    if len(self._done) >= self.max_items:
                        self._done.clear()
                    self._done[key] = res
            return res
        finally:
            with self._lock:
                self._inflight.pop(key, None)
            event.set()


class CachedSolution:
    """A Solution whose runs go through a RunCache (same interface as Solution)."""

    def __init__(self, sol: Solution, cache: RunCache):
        self.sol = sol
        self.cache = cache
        self.name = sol.name
        self.source = sol.source
        self.lang = sol.lang

    def build(self) -> bool:
        return self.sol.build()

    def run(self, stdin: str, time_limit: float, args: list[str] | None = None) -> RunResult:
        return self.cache.run(self.sol, stdin, time_limit, tuple(args or ()))
