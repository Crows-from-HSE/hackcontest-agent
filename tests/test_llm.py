import json

import pytest

from hacker.llm import FakeLLM, LLMConfig, extract_code, extract_json, strip_thinking


def test_strip_thinking():
    assert strip_thinking("<think>hmm\nlong</think>\nanswer") == "answer"
    assert strip_thinking("answer <think>cut off") == "answer"


def test_extract_code_prefers_matching_language_and_longest():
    text = (
        "Here:\n```text\n1 2\n```\nand\n```python\nprint(1)\n```\n"
        "```python\nimport sys\nprint(2)\n```"
    )
    assert extract_code(text, "python") == "import sys\nprint(2)\n"
    assert extract_code(text, "text") == "1 2\n"


def test_extract_code_unterminated_and_bare():
    assert extract_code("```python\nprint(1)\n", "python") == "print(1)\n"
    assert extract_code("import sys\nprint(1)", "python") == "import sys\nprint(1)\n"
    assert extract_code("no code at all", "python") is None


def test_extract_json():
    assert extract_json('blah ```json\n{"a": [1, 2]}\n``` tail') == {"a": [1, 2]}
    assert extract_json('Answer: [{"x": 1}] thanks') == [{"x": 1}]
    with pytest.raises(ValueError):
        extract_json("nothing")


def test_fake_llm_counts_logs_and_caches(tmp_path):
    llm = FakeLLM(["<think>x</think>hello", "second"])
    llm.config.log_path = tmp_path / "log.jsonl"
    llm.config.cache_dir = tmp_path / "cache"
    assert llm.chat("hi", tag="t") == "hello"
    assert llm.chat("hi", tag="t") == "hello"  # served from cache, FakeLLM not consumed
    assert llm.chat("hi", sample=1) == "second"
    assert llm.stats.calls == 2 and llm.stats.cached == 1
    lines = (tmp_path / "log.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0])["tag"] == "t"


def test_config_from_env(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://x/v1")
    monkeypatch.setenv("LLM_MODEL", "m")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.7")
    cfg = LLMConfig.from_env()
    assert cfg.base_url == "http://x/v1" and cfg.model == "m" and cfg.temperature == 0.7


def test_extra_body_from_env(monkeypatch):
    monkeypatch.setenv("LLM_EXTRA_BODY", '{"thinking": {"type": "disabled"}}')
    assert LLMConfig.from_env().extra_body == {"thinking": {"type": "disabled"}}


class _RateLimited(Exception):
    status_code = 429


def test_rate_limit_is_retried_with_backoff(monkeypatch):
    import hacker.llm as llm_mod

    sleeps = []
    monkeypatch.setattr(llm_mod.time, "sleep", sleeps.append)
    calls = {"n": 0}

    def flaky(messages):
        calls["n"] += 1
        if calls["n"] <= 4:  # more than max_retries=3 for ordinary errors
            raise _RateLimited("Error code: 429 - Rate limit reached for requests")
        return "ok"

    llm = FakeLLM(flaky)
    assert llm.chat("hi") == "ok"
    assert sleeps == [5, 10, 20, 40]


def test_analysis_survives_llm_outage(tmp_path):
    from pathlib import Path

    from hacker.analysis import Analyzer
    from hacker.task import Task

    def down(messages):
        raise RuntimeError("connection refused")

    llm = FakeLLM(down)
    llm.config.max_retries = 0
    task = Task.load(Path(__file__).parent.parent / "tasks" / "example")
    import hacker.llm as llm_mod

    llm_mod.time.sleep, orig = (lambda _s: None), llm_mod.time.sleep
    try:
        ctx = Analyzer(llm).analyze(task, tmp_path, progress=lambda _m: None)
    finally:
        llm_mod.time.sleep = orig
    assert ctx.validator is not None  # human validator still used
    assert ctx.generator is None and any("failed" in n for n in ctx.notes)


def test_offline_mode_serves_cache_and_never_calls(tmp_path):
    import pytest

    from hacker.llm import LLMError

    llm = FakeLLM(["answer"])
    llm.config.cache_dir = tmp_path
    assert llm.chat("q") == "answer"  # fills the cache
    llm.config.offline = True
    assert llm.chat("q") == "answer"
    with pytest.raises(LLMError, match="offline"):
        llm.chat("another question")
    assert llm.stats.calls == 1 and llm.prompts and len(llm.prompts) == 1


def test_empty_answer_is_counted_and_not_cached(tmp_path):
    # glm-5.3-flash sometimes spends max_tokens on hidden reasoning and returns no text:
    # replaying that from the cache would make the failure permanent.
    llm = FakeLLM(["", "ok"])
    llm.config.cache_dir = tmp_path
    assert llm.chat("q") == ""
    assert llm.chat("q") == "ok"
    assert llm.stats.empty == 1 and llm.stats.calls == 2


def test_deadline_bounds_retries_and_rate_limit_waits(monkeypatch):
    # The contest model is shared by all teams: when it keeps failing, a pair must give up at
    # its deadline instead of sleeping through the back-off (5 + 10 + ... s for 429s).
    import pytest

    import hacker.llm as llm_mod
    from hacker.llm import LLMError

    clock = {"now": 1000.0}
    monkeypatch.setattr(llm_mod.time, "perf_counter", lambda: clock["now"])
    sleeps = []

    def sleep(s):
        sleeps.append(s)
        clock["now"] += s

    monkeypatch.setattr(llm_mod.time, "sleep", sleep)

    def busy(messages):
        raise _RateLimited("Error code: 429 - Rate limit reached for requests")

    llm = FakeLLM(busy)
    with pytest.raises(LLMError, match="deadline"):
        llm.chat("hi", tag="direct", deadline=clock["now"] + 12)
    assert sum(sleeps) <= 12 and sleeps == [5, 7]  # second wait cut to the time left
    assert llm.stats.deadline == 1


def test_cached_answer_ignores_deadline(tmp_path):
    llm = FakeLLM(["answer"])
    llm.config.cache_dir = tmp_path
    assert llm.chat("q") == "answer"
    assert llm.chat("q", deadline=0.0) == "answer"  # long past, but no request is needed


def test_request_timeout_is_cut_to_the_deadline():
    import time

    seen = []

    class Probe(FakeLLM):
        def _complete(self, messages, temperature, max_tokens):
            seen.append(self._local.timeout)
            return "ok", 0, 0

    llm = Probe(["unused"])
    llm.chat("a", deadline=time.perf_counter() + 30)
    llm.chat("b")
    assert 25 < seen[0] <= 30 and seen[1] is None  # no deadline: the configured timeout


def test_diff_gen_does_not_show_reference_code(tmp_path):
    # №36: the reference code instead of a brute force made diff-gen worse (102 vs 108).
    from hacker.analysis import TaskContext
    from hacker.runner import Solution
    from hacker.strategies.base import Budget, Session
    from hacker.strategies.llm import DiffGen
    from hacker.task import Task

    ref = tmp_path / "ref.py"
    ref.write_text("print('AUTHOR_REF_MARKER')\n", encoding="utf-8")
    wrong = tmp_path / "wrong_1.py"
    wrong.write_text("print('WRONG')\n", encoding="utf-8")
    task = Task(name="t", root=tmp_path, statement="Add.", wrongs=[wrong], reference=ref)
    ctx = TaskContext(task=task, workdir=tmp_path, oracle_is_reference=True)
    llm = FakeLLM(["no code"])
    session = Session(ctx=ctx, wrong=Solution(wrong), llm=llm, budget=Budget(llm_calls=1))

    DiffGen(rounds=1).run(session)
    content = llm.prompts[0][1]["content"]
    assert "AUTHOR_REF_MARKER" not in content and "not available" in content


def test_concurrency_429_is_retried_soon(monkeypatch):
    """29.11: "too many generations at once" frees in seconds; no minutes of backoff."""
    from hacker import llm as llm_mod
    from hacker.llm import LLM, LLMConfig

    waits: list[float] = []
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: waits.append(s))

    class Busy(Exception):
        status_code = 429

    calls = {"n": 0}

    class Twice(LLM):
        def _complete(self, messages, temperature, max_tokens):
            calls["n"] += 1
            if calls["n"] <= 3:
                raise Busy("Error code: 429 - Достигнут лимит одновременных генераций")
            return "ok", 1, 1

    llm = Twice(LLMConfig(base_url="x", model="m"))
    assert llm.chat("hi") == "ok"
    assert len(waits) == 3 and max(waits) <= 3.0
