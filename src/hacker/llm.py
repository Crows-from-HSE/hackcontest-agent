"""LLM client: OpenAI-compatible API (the FKN model, ollama, vLLM, ...).

- config from `.env` (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, optional `LLM_TEMPERATURE`,
  `LLM_MAX_TOKENS`, `LLM_TIMEOUT`);
- retries, per-call logging to JSONL, token and call counters (budget for experiments);
- optional on-disk response cache for reproducible reruns;
- helpers to pull code / JSON out of free-form answers of small open models
  (they ignore "answer only with code" and wrap reasoning in <think> tags).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

Message = dict[str, str]


@dataclass
class LLMConfig:
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    temperature: float = 0.2
    max_tokens: int = 4096
    timeout: float = 180.0
    max_retries: int = 3
    log_path: Path | None = None
    cache_dir: Path | None = None
    extra_body: dict | None = None  # provider-specific params, e.g. {"thinking": {...}}
    max_concurrency: int = 4  # simultaneous requests (rate limits of hosted APIs)
    rate_limit_retries: int = 8  # 429s are retried longer than other errors
    offline: bool = False  # answer only from the cache; a miss raises instead of calling

    @classmethod
    def from_env(cls) -> LLMConfig:
        try:
            from dotenv import load_dotenv

            load_dotenv()
        except ImportError:
            pass
        env = os.environ
        log = env.get("LLM_LOG")
        cache = env.get("LLM_CACHE")
        extra = env.get("LLM_EXTRA_BODY")
        return cls(
            base_url=env.get("LLM_BASE_URL", ""),
            api_key=env.get("LLM_API_KEY", "") or "none",
            model=env.get("LLM_MODEL", ""),
            temperature=float(env.get("LLM_TEMPERATURE", "0.2")),
            max_tokens=int(env.get("LLM_MAX_TOKENS", "4096")),
            timeout=float(env.get("LLM_TIMEOUT", "180")),
            log_path=Path(log) if log else None,
            cache_dir=Path(cache) if cache else None,
            extra_body=json.loads(extra) if extra else None,
            max_concurrency=int(env.get("LLM_MAX_CONCURRENCY", "4")),
            offline=env.get("LLM_OFFLINE", "") not in ("", "0", "false"),
        )


@dataclass
class LLMStats:
    calls: int = 0
    cached: int = 0
    errors: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    # Answers with no text: a reasoning model spent max_tokens on hidden thinking
    # (glm-5.3-flash cannot turn thinking off: 29 of 312 `direct` calls, LOG №26).
    empty: int = 0
    deadline: int = 0  # calls given up at the caller's deadline (pair budget used up)

    def as_dict(self) -> dict[str, float]:
        return dict(self.__dict__)


class LLMError(RuntimeError):
    pass


def is_rate_limit(e: Exception) -> bool:
    status = getattr(e, "status_code", None) or getattr(
        getattr(e, "response", None), "status_code", None
    )
    return status == 429 or "429" in str(e) or "rate limit" in str(e).lower()


def is_concurrency_limit(e: Exception) -> bool:
    """A 429 for too many generations at once (not a token quota): the message says so."""
    text = str(e).lower()
    return any(w in text for w in ("одновремен", "concurrent", "simultaneous", "parallel"))


def retry_after(e: Exception) -> float | None:
    headers = getattr(getattr(e, "response", None), "headers", None) or {}
    try:
        value = float(headers.get("retry-after", ""))
    except (TypeError, ValueError):
        return None
    return min(value, 300.0)


THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_thinking(text: str) -> str:
    text = THINK_RE.sub("", text)
    # An unterminated <think> (answer cut by max_tokens) — drop everything before it ends.
    if "<think>" in text.lower():
        text = text[: text.lower().index("<think>")]
    return text.strip()


@dataclass
class LLM:
    """Chat client. Subclass and override `_complete` to plug a different backend."""

    config: LLMConfig = field(default_factory=LLMConfig)
    stats: LLMStats = field(default_factory=LLMStats)
    # A perf_counter() value no call may pass, whatever its own deadline (`--time-limit`).
    hard_deadline: float | None = None

    def __post_init__(self) -> None:
        self._lock = threading.Lock()
        self._slots = threading.Semaphore(max(1, self.config.max_concurrency))
        self._client = None
        self._local = threading.local()  # per-thread request timeout (see chat(deadline=...))

    @classmethod
    def from_env(cls) -> LLM:
        cfg = LLMConfig.from_env()
        if not cfg.base_url or not cfg.model:
            raise LLMError("LLM_BASE_URL and LLM_MODEL must be set (see .env.example)")
        return cls(cfg)

    # --- backend -----------------------------------------------------------------

    def _complete(self, messages: list[Message], temperature: float, max_tokens: int) -> tuple:
        """→ (text, prompt_tokens, completion_tokens[, meta dict for the log])."""
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(
                base_url=self.config.base_url,
                api_key=self.config.api_key,
                timeout=self.config.timeout,
                max_retries=0,  # chat() retries itself, within the caller's deadline
            )
        resp = self._client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            extra_body=self.config.extra_body,
            timeout=getattr(self._local, "timeout", None) or self.config.timeout,
        )
        choice = resp.choices[0]
        text = choice.message.content or ""
        meta = {"finish_reason": choice.finish_reason}
        usage = resp.usage
        if usage is None:
            return text, 0, 0, meta
        details = getattr(usage, "completion_tokens_details", None)
        meta["reasoning_tokens"] = getattr(details, "reasoning_tokens", None)
        return text, usage.prompt_tokens, usage.completion_tokens, meta

    # --- public API ----------------------------------------------------------------

    def chat(
        self,
        prompt: str | Sequence[Message],
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tag: str = "",
        sample: int = 0,
        deadline: float | None = None,
    ) -> str:
        """One completion. `sample` distinguishes deliberate repeats in the cache key.

        `deadline` (a `time.perf_counter()` value) bounds the whole call: the request timeout,
        the wait for a free slot and the pauses between retries are cut to the time left, and
        LLMError is raised once it passes. The contest model is shared by every team, so a
        congested endpoint must not stall a pair far beyond its budget. Cached answers are
        returned regardless of the deadline.
        """
        if self.hard_deadline is not None:
            deadline = self.hard_deadline if deadline is None else min(deadline, self.hard_deadline)
        messages: list[Message] = []
        if system:
            messages.append({"role": "system", "content": system})
        if isinstance(prompt, str):
            messages.append({"role": "user", "content": prompt})
        else:
            messages.extend(prompt)
        temp = self.config.temperature if temperature is None else temperature
        mtok = max_tokens or self.config.max_tokens

        key = hashlib.sha256(
            json.dumps(
                [self.config.model, messages, temp, mtok, sample, self.config.extra_body]
            ).encode()
        ).hexdigest()
        cached = self._cache_get(key)
        if cached is not None:
            with self._lock:
                self.stats.cached += 1
            return cached
        if self.config.offline:
            with self._lock:
                self.stats.errors += 1
            raise LLMError(f"offline mode: no cached answer for tag {tag!r}")

        start = time.perf_counter()
        last_error: Exception | None = None
        errors = rate_limited = concurrent = 0
        while True:
            if deadline is not None and deadline - time.perf_counter() < 1.0:
                self._deadline_passed(tag, last_error)
            if deadline is None:
                self._slots.acquire()
            elif not self._slots.acquire(timeout=deadline - time.perf_counter()):
                self._deadline_passed(tag, last_error)  # every slot busy until the deadline
            error: Exception | None = None
            try:
                if deadline is not None:
                    left = max(1.0, deadline - time.perf_counter())
                    self._local.timeout = min(self.config.timeout, left)
                out = self._complete(messages, temp, mtok)
            except Exception as e:  # network, rate limit, timeout, malformed response
                error = e
            finally:
                self._local.timeout = None
                self._slots.release()  # never hold a slot while backing off
            if error is None:
                raw, ptok, ctok = out[:3]
                meta = out[3] if len(out) > 3 else {}
                break
            last_error = error
            with self._lock:
                self.stats.errors += 1
            if is_rate_limit(error) and is_concurrency_limit(error):
                # A slot frees in seconds (29.11: the judge's model allows ~2 generations per
                # key at once): retry soon instead of backing off for minutes.
                concurrent += 1
                if concurrent > 200:
                    raise LLMError(f"LLM concurrency limit persists: {error}") from error
                wait = 1.0 + random.random() * 2.0
            elif is_rate_limit(error):
                rate_limited += 1
                if rate_limited > self.config.rate_limit_retries:
                    raise LLMError(f"LLM rate limit persists: {error}") from error
                wait = retry_after(error) or min(5 * 2 ** (rate_limited - 1), 120)
            else:
                errors += 1
                if errors > self.config.max_retries:
                    raise LLMError(f"LLM call failed: {error}") from error
                wait = min(2**errors, 10)
            if deadline is not None:
                wait = min(wait, max(0.0, deadline - time.perf_counter()))
            time.sleep(wait)
        elapsed = time.perf_counter() - start
        text = strip_thinking(raw)

        with self._lock:
            self.stats.calls += 1
            self.stats.prompt_tokens += ptok
            self.stats.completion_tokens += ctok
            self.stats.seconds += elapsed
            self.stats.empty += not text
        if text:  # an empty answer is a failed call, not an answer to replay
            self._cache_put(key, text)
        self._log(
            {
                "tag": tag,
                "model": self.config.model,
                "temperature": temp,
                "messages": messages,
                "response": raw,
                "prompt_tokens": ptok,
                "completion_tokens": ctok,
                "seconds": round(elapsed, 3),
                **meta,
            }
        )
        return text

    def _deadline_passed(self, tag: str, last_error: Exception | None) -> None:
        with self._lock:
            self.stats.deadline += 1
        why = f" (last error: {last_error})" if last_error is not None else ""
        raise LLMError(f"LLM deadline passed for {tag!r}{why}")

    # --- cache and log -------------------------------------------------------------

    def _cache_get(self, key: str) -> str | None:
        if self.config.cache_dir is None:
            return None
        p = self.config.cache_dir / f"{key}.txt"
        return p.read_text(encoding="utf-8") if p.exists() else None

    def _cache_put(self, key: str, text: str) -> None:
        if self.config.cache_dir is None:
            return
        self.config.cache_dir.mkdir(parents=True, exist_ok=True)
        (self.config.cache_dir / f"{key}.txt").write_text(text, encoding="utf-8")

    def _log(self, record: dict[str, Any]) -> None:
        if self.config.log_path is None:
            return
        self.config.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self.config.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


class FakeLLM(LLM):
    """Scripted LLM for tests: a list of answers (consumed in order) or a function."""

    def __init__(self, responses: Sequence[str] | Callable[[list[Message]], str]):
        super().__init__(LLMConfig(model="fake"))
        self._responses = responses if callable(responses) else list(responses)
        self.prompts: list[list[Message]] = []

    def _complete(self, messages, temperature, max_tokens):
        self.prompts.append(messages)
        if callable(self._responses):
            text = self._responses(messages)
        elif self._responses:
            text = self._responses.pop(0)
        else:
            raise LLMError("FakeLLM: no scripted responses left")
        return text, 0, 0


# --- parsing helpers -------------------------------------------------------------------

FENCE_RE = re.compile(r"```([\w+#-]*)[ \t]*\n(.*?)```", re.DOTALL)

LANG_ALIASES = {
    "python": {"python", "py", "python3"},
    "cpp": {"cpp", "c++", "cc", "cxx"},
    "text": {"text", "txt", "plain", "plaintext", "input", ""},
    "json": {"json"},
}


def extract_code(text: str, lang: str = "python") -> str | None:
    """Return the most plausible fenced code block in `lang` (longest one wins).

    Falls back to an unterminated fence (answer cut off) and, for python, to the whole
    text if it looks like code.
    """
    text = strip_thinking(text)
    wanted = LANG_ALIASES.get(lang, {lang})
    blocks = [(tag.lower(), body) for tag, body in FENCE_RE.findall(text)]
    matching = [b for t, b in blocks if t in wanted]
    if not matching and lang != "text":
        matching = [b for t, b in blocks if t == ""]
    if matching:
        return max(matching, key=len).strip("\n") + "\n"
    m = re.search(r"```[\w+#-]*[ \t]*\n(.*)$", text, re.DOTALL)
    if m:
        return m.group(1).strip("\n") + "\n"
    if lang == "python" and re.search(r"^(import |from |def |print\(|for |while )", text, re.M):
        return text.strip("\n") + "\n"
    return None


def extract_json(text: str) -> Any:
    """Parse the first JSON value found in `text` (fenced or bare). Raises ValueError."""
    text = strip_thinking(text)
    candidates = [b for t, b in FENCE_RE.findall(text) if t.lower() in ("json", "")]
    candidates.append(text)
    decoder = json.JSONDecoder()
    for cand in candidates:
        for i, ch in enumerate(cand):
            if ch in "{[":
                try:
                    value, _ = decoder.raw_decode(cand[i:])
                    return value
                except json.JSONDecodeError:
                    continue
    raise ValueError("no JSON found in LLM answer")
