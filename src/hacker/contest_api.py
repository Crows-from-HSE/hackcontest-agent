"""Клиент тестирующей системы и кабинета участника."""

from __future__ import annotations

import json
import os
import re
from http.client import HTTPException
from http.cookiejar import CookieJar
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPCookieProcessor, HTTPRedirectHandler, Request, build_opener

DEFAULT_SERVER = "https://hack-contest.hse-hack-club.ru"
CONTEST_MODEL = "Qwen/Qwen3-Coder-Next"


class ContestError(RuntimeError):
    def __init__(self, message: str, status: int | None = None, retry_after: float = 0):
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


class _SameOrigin(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(req.full_url)[:2] != urlsplit(newurl)[:2]:
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class ContestAPI:
    def __init__(self, origin: str, token: str):
        url = urlsplit(origin)
        loopback = url.hostname in {"127.0.0.1", "::1", "localhost"}
        if (
            not (url.scheme == "https" or (url.scheme == "http" and loopback))
            or not url.hostname
            or url.username is not None
            or url.path not in ("", "/")
            or url.query
            or url.fragment
        ):
            raise ContestError("HACK_SERVER must be an HTTPS origin")
        if not token or not token.isascii() or any(ch.isspace() for ch in token):
            raise ContestError("Set HACK_TOKEN or HACK_TOKEN_FILE to the team key")
        self.origin = origin.rstrip("/")
        self.token = token
        self._opener = build_opener(_SameOrigin(), HTTPCookieProcessor(CookieJar()))

    @classmethod
    def from_env(cls) -> ContestAPI:
        token = os.environ.get("HACK_TOKEN", "").strip()
        if not token and (token_file := os.environ.get("HACK_TOKEN_FILE")):
            try:
                token = Path(token_file).read_text(encoding="utf-8-sig").strip()
            except OSError as exc:
                raise ContestError(f"Cannot read HACK_TOKEN_FILE: {exc}") from exc
        api = cls(os.environ.get("HACK_SERVER") or DEFAULT_SERVER, token)
        api.client = os.environ.get("HACK_CLIENT") or None
        return api

    def _request(
        self, path: str, body: bytes | None = None, headers: dict[str, str] | None = None
    ) -> bytes:
        request = Request(self.origin + path, data=body, headers=headers or {})
        try:
            with self._opener.open(request, timeout=30) as response:
                return response.read()
        except HTTPError as exc:
            with exc:
                try:
                    payload = json.load(exc)
                    code = payload["error"]["code"]
                    detail = f" ({code})" if isinstance(code, str) and code.isidentifier() else ""
                except (ValueError, TypeError, KeyError):
                    detail = ""
            retry = (exc.headers.get("Retry-After") or "").strip()
            raise ContestError(
                f"{request.get_method()} {path}: HTTP {exc.code}{detail}",
                status=exc.code,
                retry_after=float(retry) if retry.isascii() and retry.isdecimal() else 0,
            ) from exc
        except (OSError, HTTPException) as exc:
            raise ContestError(f"{request.get_method()} {path}: connection failed") from exc

    def _json(
        self, path: str, body: bytes | None = None, headers: dict[str, str] | None = None
    ) -> dict:
        headers = {**(headers or {}), "Authorization": f"Bearer {self.token}"}
        raw = self._request(f"/api/v1{path}", body, headers)
        try:
            payload = json.loads(raw)
            if not isinstance(payload, dict):
                raise ValueError("expected a JSON object")
        except ValueError as exc:
            raise ContestError(f"{path}: invalid API response") from exc
        return payload

    def catalogue(self) -> dict:
        return self._json("/problems")

    def problem(self, pair: str) -> dict:
        return self._json(f"/problems/{pair}")

    def progress(self) -> dict:
        """`results`: pair → "HACKED" or a list of attempts; `pending_submissions`."""
        return self._json("/progress")

    def reference_archive(self) -> bytes | None:
        login = self._request("/login").decode("utf-8")
        csrf = re.search(r'name="csrf"\s+value="([^"]+)"', login)
        if not csrf:
            raise ContestError("/login: missing CSRF token")
        self._request("/login", urlencode({"csrf": csrf[1], "key": self.token}).encode("ascii"))
        try:
            return self._request("/tasks/archive.zip")
        except ContestError as exc:
            if exc.status == 404:
                return None
            raise

    # The organizers' client (`client.py submit FILE --key KEY`, prints JSON). Set by
    # HACK_CLIENT or `hacker contest --client`: closed testing asks to submit through it.
    client: str | None = None

    def submit(self, filename: str, body: bytes, key: str) -> dict:
        if self.client:
            return self._submit_with_client(filename, body, key)
        return self._submit_http(filename, body, key)

    def _submit_with_client(self, filename: str, body: bytes, key: str) -> dict:
        import json as _json
        import subprocess
        import sys
        import tempfile

        with tempfile.TemporaryDirectory(prefix="hacker_submit_") as tmp:
            path = Path(tmp) / filename  # client.py sends the file name as X-Filename
            path.write_bytes(body)
            env = {**os.environ, "HACK_TOKEN": self.token, "HACK_SERVER": self.origin}
            proc = subprocess.run(
                [
                    sys.executable,
                    self.client,
                    "--server",
                    self.origin,
                    "submit",
                    str(path),
                    "--key",
                    key,
                ],
                capture_output=True,
                text=True,
                timeout=90,
                env=env,
            )
        try:
            result = _json.loads(proc.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError) as exc:
            raise ContestError(f"client.py: no JSON ({proc.stderr.strip()[-200:]})") from exc
        error = result.get("error") if isinstance(result, dict) else None
        if proc.returncode != 0 or error:
            error = error if isinstance(error, dict) else {}
            code = str(error.get("code", "")).upper()
            status = error.get("http_status") or (429 if "RATE" in code else None)
            retry = float(error.get("retry_after") or result.get("retry_after") or 0)
            raise ContestError(f"client.py submit: {code or result}", status, retry)
        return result

    def _submit_http(self, filename: str, body: bytes, key: str) -> dict:
        return self._json(
            "/submissions",
            body,
            {
                "Content-Type": "application/octet-stream",
                "X-Filename": filename,
                "Idempotency-Key": key,
            },
        )
