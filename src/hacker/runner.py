"""Compile and run a solution on a given input with a time limit.

Hardening (see research/judge-pitfalls.md):
- output goes to temp files, never accumulates in memory; output limit → OL;
- compilation has its own timeout, failures → CE;
- each run lives in its own process group, which is killed as a whole on timeout;
- stdout/stderr are decoded as UTF-8 with replacement, so garbage bytes never crash us;
- `bits/stdc++.h` is shimmed for compilers that lack it (Apple clang);
- C++ that does not build as C++17 is retried as GNU C++20 (C: C11 → GNU C11);
- Java: `javac`, run with a 64 MB stack like Codeforces.
"""

from __future__ import annotations

import atexit
import hashlib
import os
import re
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
# As the judge (organizers, 29.11): g++ -std=c++17 -O2 -pipe -fmax-errors=3.
CXXFLAGS = os.environ.get("HACKER_CXXFLAGS", "-O2 -std=c++17").split()
CC = os.environ.get("HACKER_CC", "gcc")
# Retried when the default standard fails: wrong solutions may use C++20 or GNU extensions.
CXX_FALLBACK_STD = os.environ.get("HACKER_CXX_FALLBACK_STD", "-std=gnu++20")
# The judge's GCC pulls these in transitively; a local compiler may not (int32_t, INT_MAX,
# memset "not declared"). Added on the fallback attempt only. Narrowing in {...} is an error
# in clang and only a warning in GCC for non-constants (28.11, wrong_10-1: long double →
# long long, "does not compile locally", hacked on the judge); each compiler ignores the
# other's -Wno- spelling.
CXX_FALLBACK_INCLUDES = (
    "-include",
    "cstdint",
    "-include",
    "climits",
    "-include",
    "cstring",
    "-Wno-narrowing",
    "-Wno-c++11-narrowing",
)
JAVAC = os.environ.get("HACKER_JAVAC", "javac")
JAVA = os.environ.get("HACKER_JAVA", "java")
# Codeforces runs Java with a 64 MB stack: deep recursion must not crash only locally.
JAVA_FLAGS = os.environ.get("HACKER_JAVA_FLAGS", "-Xss64m -XX:+UseSerialGC").split()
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
# PYTHONINTMAXSTRDIGITS=0: Python 3.11+ refuses int() of strings over 4300 digits, the contest
# judge does not (27.11, wrong_9-3: a local "RE" on 5000-digit numbers, NOT_HACKED there).
# Variables that change a Python solution's speed are not passed on: the judge does not set
# them. 28.11: `PYTHONUNBUFFERED=1 hacker contest` (for a live log) made every print() a
# syscall — the reference of task 9 ran 1.9 s instead of 0.3 s on 524k output lines, and the
# slowest test of wrong_9-3 no longer looked slow next to it.
_SPEED_VARS = (
    "PYTHONUNBUFFERED",
    "PYTHONDEVMODE",
    "PYTHONMALLOC",
    "PYTHONTRACEMALLOC",
    "PYTHONPROFILEIMPORTTIME",
    "PYTHONVERBOSE",
    "PYTHONDEBUG",
    "PYTHONINSPECT",
)
CHILD_ENV = {
    **{k: v for k, v in os.environ.items() if k not in _SPEED_VARS},
    "PYTHONIOENCODING": "utf-8",
    "PYTHONUTF8": "1",
    "PYTHONINTMAXSTRDIGITS": "0",
    # Programs written by the model may `import hacktools` (src/hacker/toolkit).
    "PYTHONPATH": os.pathsep.join(
        p for p in (str(Path(__file__).parent / "toolkit"), os.environ.get("PYTHONPATH")) if p
    ),
}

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
    ".java": "java",
}
# Source files we recognize but cannot run: reported instead of silently dropped.
OTHER_CODE_SUFFIXES = (
    ".kt",
    ".go",
    ".rs",
    ".cs",
    ".js",
    ".ts",
    ".rb",
    ".pas",
    ".dpr",
    ".scala",
    ".hs",
    ".php",
    ".swift",
    ".d",
    ".pl",
    ".lua",
    ".dart",
    ".ml",
    ".fs",
    ".r",
    ".jl",
)


def detect_lang(path: Path) -> str:
    try:
        return LANGS[path.suffix.lower()]
    except KeyError:
        raise ValueError(f"Unsupported language: {path.suffix}") from None


# GNU internals that wrong solutions call and libc++ lacks (29.11, finals wrong_5-5:
# `__bit_width`, "does not compile locally"). Force-included on the fallback attempt only.
GNU_COMPAT_HEADER = """#pragma once
#if defined(__cplusplus)
#include <cstddef>
#if defined(_LIBCPP_VERSION)
#include <type_traits>
namespace std {
template <class _Tp>
constexpr int __bit_width(_Tp __x) noexcept {
  typename std::make_unsigned<_Tp>::type __v = __x;
  int __n = 0;
  while (__v) { ++__n; __v >>= 1; }
  return __n;
}
}  // namespace std
#endif
#endif
"""


def _compat_header() -> Path:
    path = CACHE_DIR / "shim" / "hacker_gnu_compat.h"
    if not path.exists() or path.read_text(encoding="utf-8") != GNU_COMPAT_HEADER:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(GNU_COMPAT_HEADER, encoding="utf-8")
    return path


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
                creationflags=CREATE_NO_WINDOW,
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


def _wrap_limits(cmd: list[str], time_limit: float, limit_memory: bool = True) -> list[str]:
    """Run through `sh` with ulimits: the kernel kills a runaway process even if we die.

    CPU limit = 2×TL + 5 s, so it never fires before our own wall-clock timeout.
    (A shell wrapper instead of preexec_fn: preexec_fn is unsafe with threads.)
    `limit_memory=False` for the JVM: it reserves far more address space than it uses.
    """
    if IS_WINDOWS:  # no sh/ulimit: rely on the wall-clock timeout and taskkill /T
        return cmd
    cpu = int(time_limit * 2) + 5
    limits = f"ulimit -t {cpu}"
    if limit_memory and sys.platform.startswith("linux"):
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
    limit_memory: bool = True,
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
                _wrap_limits(cmd, time_limit, limit_memory),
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
        failed = CACHE_DIR / "bin" / f"{digest}.ce"
        if failed.exists():  # a compiler error is deterministic: 5 pairs × peers would repeat it
            self.compile_error = failed.read_text(encoding="utf-8", errors="replace")
            return False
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
            self.compile_error = proc.stderr or f"compiler exit code {proc.returncode}"
            tmp.unlink(missing_ok=True)
            failed.write_text(self.compile_error, encoding="utf-8")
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
            # The GNU compat header in every attempt: it is a no-op outside libc++.
            flags = [CXX, *CXXFLAGS, "-include", str(_compat_header())]
            if _needs_shim():
                flags += ["-I", str(_shim_dir())]
            return self._compile_with_fallback(flags, CXX_FALLBACK_STD, extra=CXX_FALLBACK_INCLUDES)
        if self.lang == "c":
            return self._compile_with_fallback([CC, "-O2", "-std=c11"], "-std=gnu11", ("-lm",))
        if self.lang == "java":
            return self._build_java()
        raise ValueError(f"Unsupported language: {self.lang}")

    def _compile_with_fallback(
        self,
        flags: list[str],
        fallback_std: str,
        libs: tuple[str, ...] = (),
        extra: tuple[str, ...] = (),
    ) -> bool:
        """Default standard first (what the measurements ran with), then the fallback one:
        a wrong solution written for C++20 or with GNU extensions must still be hackable."""
        if self._compile(flags, libs):
            return True
        first_error = self.compile_error or ""
        if (
            not fallback_std
            or fallback_std in flags
            or first_error.startswith(("compilation timed out", "compiler not available"))
        ):
            return False
        retry = [f for f in flags if not f.startswith("-std=")] + [fallback_std, *extra]
        self.compile_error = None
        if self._compile(retry, libs):
            return True
        self.compile_error = first_error  # the default standard's message is the readable one
        return False

    def _build_java(self) -> bool:
        """javac into a cached class dir; the entry point is the class with main(String[])."""
        source = self.source.read_text(encoding="utf-8", errors="replace")
        digest = hashlib.sha256(self.source.read_bytes() + JAVAC.encode()).hexdigest()[:20]
        root = CACHE_DIR / "java"
        out = root / digest
        if (out / "main.txt").exists():
            main = (out / "main.txt").read_text(encoding="utf-8").strip()
            self._cmd = [JAVA, *JAVA_FLAGS, "-cp", str(out), main]
            return True
        failed = root / f"{digest}.ce"
        if failed.exists():
            self.compile_error = failed.read_text(encoding="utf-8", errors="replace")
            return False
        tmp = root / f"{digest}.tmp{os.getpid()}-{threading.get_ident()}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        public = _JAVA_PUBLIC_CLASS.search(_JAVA_COMMENTS.sub(" ", source))
        # javac wants a public class in a file of the same name; otherwise any name works.
        src = tmp / f"{public.group(1) if public else 'Main'}.java"
        src.write_text(source, encoding="utf-8")
        error: str | None = None
        try:
            proc = subprocess.run(
                [JAVAC, "-encoding", "UTF-8", "-nowarn", "-d", str(tmp), str(src)],
                capture_output=True,
                text=True,
                creationflags=CREATE_NO_WINDOW,
                errors="replace",
                timeout=COMPILE_TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            self.compile_error = "compilation timed out"
        except OSError as e:
            self.compile_error = f"compiler not available: {e}"
        else:
            if proc.returncode != 0:
                error = proc.stderr or f"javac exit code {proc.returncode}"
            else:
                main = _java_entry(tmp, public.group(1) if public else None)
                if main is None:
                    error = "no class with public static void main(String[] args)"
        if self.compile_error is not None or error is not None:
            shutil.rmtree(tmp, ignore_errors=True)
            if error is not None:  # deterministic: remember it, like _compile
                self.compile_error = error
                failed.write_text(error, encoding="utf-8")
            return False
        (tmp / "main.txt").write_text(main, encoding="utf-8")
        try:
            os.replace(tmp, out)
        except OSError:  # another thread built it first
            shutil.rmtree(tmp, ignore_errors=True)
            if not (out / "main.txt").exists():
                raise
        self._cmd = [JAVA, *JAVA_FLAGS, "-cp", str(out), main]
        return True

    def run(self, stdin: str, time_limit: float, args: list[str] | None = None) -> RunResult:
        if not self.build():
            return RunResult(Verdict.CE, stderr=self.compile_error or "")
        assert self._cmd is not None
        return run_command(
            [*self._cmd, *(args or [])], stdin, time_limit, limit_memory=self.lang != "java"
        )

    def cleanup(self) -> None:
        """Kept for backwards compatibility: binaries live in the shared cache."""


_JAVA_COMMENTS = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_JAVA_PUBLIC_CLASS = re.compile(
    r"\bpublic\s+(?:(?:final|abstract|strictfp)\s+)*class\s+([A-Za-z_$][\w$]*)"
)
_JAVA_MAIN_DESCRIPTOR = b"([Ljava/lang/String;)V"


def _java_entry(classes: Path, public: str | None) -> str | None:
    """Top-level class whose bytecode declares main(String[]): the public one if it does."""
    names = []
    for f in sorted(classes.rglob("*.class")):
        rel = f.relative_to(classes).with_suffix("")
        if "$" in rel.name:
            continue  # nested / anonymous classes
        data = f.read_bytes()
        if b"main" in data and _JAVA_MAIN_DESCRIPTOR in data:
            names.append(".".join(rel.parts))
    if public is not None and public in names:
        return public
    return names[0] if names else None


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
