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
