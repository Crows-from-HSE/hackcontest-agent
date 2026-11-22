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
    lines = (tmp_path / "log.jsonl").read_text().splitlines()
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
