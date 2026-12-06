"""Small OpenAI-compatible chat-completions client with explicit error handling."""

import os
import time
from dataclasses import dataclass
from typing import Any

import requests
from dotenv import load_dotenv


load_dotenv()


class LLMClientError(RuntimeError):
    """Base error for LLM request and response failures."""


class LLMAPIError(LLMClientError):
    """An API rejected a request."""


class LLMConfigurationError(LLMClientError):
    """The client is missing required configuration."""


class LLMResponseError(LLMClientError):
    """The API returned an unusable response."""


@dataclass(frozen=True)
class LLMConfig:
    api_key: str
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    timeout_seconds: float = 45.0
    max_retries: int = 2
    retry_backoff_seconds: float = 1.0

    @classmethod
    def from_env(cls):
        api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise LLMConfigurationError(
                "Set LLM_API_KEY (or OPENAI_API_KEY) in the environment or .env file."
            )
        return cls(
            api_key=api_key,
            base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
            model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
            timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "45")),
            max_retries=int(os.getenv("LLM_MAX_RETRIES", "2")),
            retry_backoff_seconds=float(os.getenv("LLM_RETRY_BACKOFF_SECONDS", "1")),
        )


def _response_detail(response: requests.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        body = response.text
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            body = error.get("message", body)
    return str(body)[:1000]


def call_llm(
    messages: list[dict[str, str]],
    *,
    config: LLMConfig | None = None,
    temperature: float = 0.0,
    json_mode: bool = False,
    session: requests.Session | None = None,
) -> str:
    """Call a chat-completions endpoint; retry rate limits only."""
    config = config or LLMConfig.from_env()
    if config.max_retries < 0:
        raise ValueError("max_retries must be zero or greater")
    endpoint = f"{config.base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {config.api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    payload: dict[str, Any] = {
        "model": config.model,
        "messages": messages,
        "temperature": temperature,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    requester = session or requests

    for attempt in range(config.max_retries + 1):
        try:
            response = requester.post(
                endpoint,
                headers=headers,
                json=payload,
                timeout=config.timeout_seconds,
            )
        except requests.RequestException as exc:
            raise LLMClientError(f"LLM request failed before an HTTP response: {exc}") from exc

        if response.status_code == 429:
            if attempt >= config.max_retries:
                raise LLMAPIError(
                    f"LLM API rate limit (429) persisted after {attempt} retries: "
                    f"{_response_detail(response)}"
                )
            retry_after = response.headers.get("Retry-After")
            try:
                wait_seconds = float(retry_after) if retry_after is not None else (
                    config.retry_backoff_seconds * (2**attempt)
                )
            except ValueError:
                wait_seconds = config.retry_backoff_seconds * (2**attempt)
            time.sleep(max(0.0, wait_seconds))
            continue

        if response.status_code == 400:
            raise LLMAPIError(
                f"LLM API rejected the request (400); check model, payload, and parameters: "
                f"{_response_detail(response)}"
            )
        if response.status_code == 401:
            raise LLMAPIError(
                "LLM API authentication failed (401); check LLM_API_KEY. "
                f"Details: {_response_detail(response)}"
            )
        if response.status_code == 404:
            raise LLMAPIError(
                f"LLM endpoint or model was not found (404); check LLM_BASE_URL and "
                f"LLM_MODEL: {_response_detail(response)}"
            )
        if not 200 <= response.status_code < 300:
            raise LLMAPIError(
                f"LLM API request failed with HTTP {response.status_code}: "
                f"{_response_detail(response)}"
            )

        try:
            result = response.json()
            content = result["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMResponseError(
                "LLM API returned an invalid chat-completions response."
            ) from exc
        if not isinstance(content, str) or not content.strip():
            raise LLMResponseError("LLM API returned empty assistant content.")
        return content.strip()

    raise AssertionError("unreachable")
