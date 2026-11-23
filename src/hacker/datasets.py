"""Build an offline benchmark from DeepMind CodeContests.

CodeContests has, per problem, the statement, correct solutions, *real incorrect
submissions* and tests. That is exactly the contest setting: we label every incorrect
submission by actually running it, and keep only the ones our tests can break.

    hacker fetch-cc --split valid --out data/cc --max-problems 40

Result: one task folder per problem in the format of `hacker.task` (statement, ref,
wrong_*, tests/, meta.json with per-solution labels). Data is not committed (data/ is
in .gitignore); the script is deterministic, so everyone rebuilds the same set.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from hacker.judge import tokens_equal
from hacker.runner import CACHE_DIR, Solution, Verdict
from hacker.task import allows_any_answer

PARQUET_URL = (
    "https://huggingface.co/api/datasets/deepmind/code_contests/parquet/default/{split}/0.parquet"
)
LANG = {2: ".cpp", 3: ".py"}  # CodeContests enum: 1=PYTHON2, 2=CPP, 3=PYTHON3, 4=JAVA


def download(split: str) -> Path:
    dest = CACHE_DIR / "datasets" / f"cc_{split}.parquet"
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        urllib.request.urlretrieve(PARQUET_URL.format(split=split), tmp)
        os.replace(tmp, dest)
    return dest


@dataclass
class BuildConfig:
    max_problems: int = 40
    max_wrong: int = 5
    max_tests: int = 40
    max_test_chars: int = 2_000_000
    # The largest tests are where TL lives; without them the set had 8 TL labels of 298.
    big_tests: int = 3
    big_test_chars: int = 40_000_000
    max_candidates: int = 25  # incorrect submissions tried per problem
    workers: int = max(1, (os.cpu_count() or 2) - 2)


def _tests(row: dict, cfg: BuildConfig) -> list[tuple[str, str, str]]:
    """(kind, input, output): public first, then private and generated up to the caps, plus
    the `big_tests` largest inputs (they expose TL) under their own size cap."""
    every = []
    for kind in ("public_tests", "private_tests", "generated_tests"):
        t = row.get(kind) or {}
        for inp, ans in zip(t.get("input") or [], t.get("output") or [], strict=False):
            every.append((kind.split("_")[0], inp, ans))
    out, total = [], 0
    for test in every:
        if len(out) >= cfg.max_tests or total + len(test[1]) > cfg.max_test_chars:
            break
        total += len(test[1])
        out.append(test)
    taken = {id(t) for t in out}
    big_total = 0
    for test in sorted(every, key=lambda t: -len(t[1]))[: cfg.big_tests]:
        if id(test) in taken or len(test[1]) <= 1000:
            continue
        if big_total + len(test[1]) > cfg.big_test_chars:
            continue
        big_total += len(test[1])
        out.append(test)
    return out


def _solutions(block: dict | None, limit: int) -> list[tuple[str, str]]:
    if not block:
        return []
    seen, out = set(), []
    for lang, code in zip(block.get("language") or [], block.get("solution") or [], strict=False):
        suffix = LANG.get(lang)
        if suffix is None:
            continue
        h = hashlib.sha1(code.encode()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        out.append((suffix, code))
        if len(out) >= limit:
            break
    return out


def _first_failure(sol: Solution, tests, tl: float) -> tuple[int, str] | None:
    """Index and verdict of the first failing test, None if it passes everything."""
    for i, (_kind, inp, ans) in enumerate(tests):
        res = sol.run(inp, tl)
        if res.verdict == Verdict.CE:
            return -1, "CE"
        if res.verdict != Verdict.OK:
            return i, str(res.verdict)
        if not tokens_equal(inp, ans, res.stdout):
            return i, "WA"
    return None


def build_problem(row: dict, out_root: Path, cfg: BuildConfig) -> dict:
    name = row["name"].split(".")[0].strip().replace(" ", "_").replace("/", "_")[:60]
    stats = {"name": name, "status": "skipped"}
    if row.get("input_file") or row.get("output_file"):
        stats["reason"] = "file io"
        return stats
    tl_raw = row.get("time_limit") or {}
    tl = (tl_raw.get("seconds") or 2) + (tl_raw.get("nanos") or 0) / 1e9
    if allows_any_answer(row["description"]):
        stats["reason"] = "answer not unique"
        return stats
    tests = _tests(row, cfg)
    if len(tests) < 3:
        stats["reason"] = "too few tests"
        return stats

    # Reference: first correct solution that reproduces every expected output.
    # Mismatch means several valid answers (or float formatting) — skip such problems for now.
    ref_code = None
    for suffix, code in sorted(_solutions(row.get("solutions"), 6), key=lambda s: s[0] != ".cpp"):
        sol = Solution.from_code(code, suffix, name=f"ref{suffix}")
        if _first_failure(sol, tests, tl * 2) is None:
            ref_code = (suffix, code)
            break
    if ref_code is None:
        stats["reason"] = "no reference reproduces expected outputs"
        return stats

    n_public = sum(1 for k, _, _ in tests if k == "public")
    labelled = []
    for suffix, code in _solutions(row.get("incorrect_solutions"), cfg.max_candidates):
        sol = Solution.from_code(code, suffix)
        fail = _first_failure(sol, tests, tl)
        if fail is None or fail[1] == "CE":
            continue
        idx, verdict = fail
        labelled.append(
            {
                "suffix": suffix,
                "code": code,
                "verdict": verdict,
                "test": idx,
                "passes_samples": idx >= n_public,
            }
        )
    # Prefer solutions that pass the samples (non-trivial bugs, like the contest), then
    # take one per verdict (WA/TL/RE) before filling up with the rest.
    labelled.sort(key=lambda w: (not w["passes_samples"], w["verdict"] != "WA"))
    chosen: list[dict] = []
    for w in labelled:
        if w["verdict"] not in {c["verdict"] for c in chosen}:
            chosen.append(w)
    for w in labelled:
        if w not in chosen:
            chosen.append(w)
    chosen = sorted(chosen[: cfg.max_wrong], key=labelled.index)
    if not chosen:
        stats["reason"] = "no breakable incorrect solutions"
        return stats

    d = out_root / name
    if d.exists():
        shutil.rmtree(d)
    (d / "tests").mkdir(parents=True)
    (d / "statement.md").write_text(row["description"], encoding="utf-8")
    (d / f"ref{ref_code[0]}").write_text(ref_code[1], encoding="utf-8")
    wrong_meta = {}
    for i, w in enumerate(chosen, 1):
        fname = f"wrong_{i}{w['suffix']}"
        (d / fname).write_text(w["code"], encoding="utf-8")
        wrong_meta[fname] = {k: w[k] for k in ("verdict", "test", "passes_samples")}
    for i, (_kind, inp, ans) in enumerate(tests):
        (d / "tests" / f"{i:03d}.in").write_text(inp, encoding="utf-8")
        (d / "tests" / f"{i:03d}.out").write_text(ans, encoding="utf-8")
    meta = {
        "name": name,
        "source": f"code_contests/{row.get('source')}",
        "cf": f"{row.get('cf_contest_id')}{row.get('cf_index')}",
        "cf_rating": row.get("cf_rating"),
        "tags": list(row.get("cf_tags") or []),
        "time_limit": tl,
        "memory_limit_mb": (row.get("memory_limit_bytes") or 256 << 20) >> 20,
        "answer_unique": True,
        "n_public_tests": n_public,
        "wrong": wrong_meta,
    }
    (d / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    stats.update(status="ok", wrong=len(chosen))
    return stats


def build(split: str, out_root: Path, cfg: BuildConfig) -> list[dict]:
    import pyarrow.parquet as pq

    table = pq.read_table(download(split))
    rows = table.to_pylist()
    out_root.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    ok = 0
    batch = cfg.workers * 2
    with ThreadPoolExecutor(cfg.workers) as pool:
        for start in range(0, len(rows), batch):
            if ok >= cfg.max_problems:
                break
            chunk = rows[start : start + batch]
            for stats in pool.map(lambda r: build_problem(r, out_root, cfg), chunk):
                results.append(stats)
                if stats["status"] == "ok":
                    ok += 1
                    print(f"[{ok}] {stats['name']}: {stats['wrong']} wrong", flush=True)
    (out_root / "build_report.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
