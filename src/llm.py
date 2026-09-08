"""Minimal LLM client.

Nebius, OpenAI, and most other providers expose an OpenAI-compatible
/chat/completions endpoint, so one httpx call covers all of them; only the
base URL and model name change. Anthropic uses a different envelope and gets
its own branch.

Keys come from the environment only. Nothing here reads a literal key from
config.yaml or from an argument, so a key cannot end up in Git.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

DEFAULT_BASE_URLS = {
    "nebius": "https://api.studio.nebius.ai/v1",
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com/v1",
}


class LLMError(RuntimeError):
    """Upstream failure. Distinct from a bad user query."""


class LLMClient(Protocol):
    """The seam the tests mock. Engine depends on this, not on a vendor SDK."""

    def complete(
        self, system: str, user: str, *, json_mode: bool = False,
        temperature: float = 0.0, max_tokens: int = 600,
    ) -> str: ...


@dataclass
class HTTPLLMClient:
    """OpenAI-compatible chat completions, plus an Anthropic branch."""

    provider: str = "nebius"
    model: str | None = None
    api_key: str | None = None
    base_url: str | None = None
    timeout: float = 30.0
    max_retries: int = 2

    def __post_init__(self) -> None:
        self.model = self.model or os.getenv("LLM_MODEL")
        self.api_key = self.api_key or os.getenv("LLM_API_KEY")
        self.base_url = (
            self.base_url
            or os.getenv("LLM_BASE_URL")
            or DEFAULT_BASE_URLS.get(self.provider)
        )
        if not self.api_key:
            raise LLMError(
                "LLM_API_KEY is not set. Copy .env.example to .env and fill it "
                "in, or export the variable. Never hardcode the key."
            )
        if not self.model:
            raise LLMError("LLM_MODEL is not set.")

    # -- request building ---------------------------------------------------

    def _payload(
        self, system: str, user: str, json_mode: bool,
        temperature: float, max_tokens: int,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        if self.provider == "anthropic":
            headers = {
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            }
            body: dict[str, Any] = {
                "model": self.model,
                "system": system,
                "messages": [{"role": "user", "content": user}],
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
            return f"{self.base_url}/messages", headers, body

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        return f"{self.base_url}/chat/completions", headers, body

    @staticmethod
    def _extract(provider: str, data: dict[str, Any]) -> str:
        if provider == "anthropic":
            blocks = [b for b in data.get("content", []) if b.get("type") == "text"]
            if not blocks:
                raise LLMError("no text block in response")
            return "".join(b["text"] for b in blocks)
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as exc:
            raise LLMError(f"unexpected response shape: {exc}") from exc

    # -- public API ---------------------------------------------------------

    def complete(
        self, system: str, user: str, *, json_mode: bool = False,
        temperature: float = 0.0, max_tokens: int = 600,
    ) -> str:
        url, headers, body = self._payload(
            system, user, json_mode, temperature, max_tokens
        )

        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = httpx.post(
                    url, headers=headers, json=body, timeout=self.timeout
                )
                if response.status_code == 429 or response.status_code >= 500:
                    raise LLMError(f"HTTP {response.status_code}")
                response.raise_for_status()
                return self._extract(self.provider, response.json())
            except (httpx.HTTPError, LLMError) as exc:
                last = exc
                if attempt < self.max_retries:
                    time.sleep(2 ** attempt)

        raise LLMError(f"LLM request failed after {self.max_retries + 1} attempts: {last}")


def client_from_config(cfg: dict[str, Any]) -> HTTPLLMClient:
    llm = cfg["interface"]["llm"]
    return HTTPLLMClient(
        provider=llm["provider"],
        model=os.getenv(llm["model"].strip("${}") if "${" in llm["model"]
                        else "LLM_MODEL"),
        api_key=os.getenv(llm["api_key_env"]),
        base_url=os.getenv(llm["base_url_env"]),
        timeout=cfg["interface"]["timeout_seconds"],
        max_retries=cfg["interface"]["max_retries"],
    )
