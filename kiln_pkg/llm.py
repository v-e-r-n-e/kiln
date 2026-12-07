"""Zero-dependency OpenAI-compatible HTTP client with Venice.ai defaults."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from . import DEFAULT_BASE_URL, DEFAULT_MODEL


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    finish_reason: str = ""
    raw_message: dict[str, Any] = field(default_factory=dict)


class LLMError(RuntimeError):
    """Raised when an LLM API call fails after retries."""


class LLMClient:
    """Minimal OpenAI-compatible chat completions client (stdlib only)."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        api_key: str | None = None,
        timeout: int = 120,
        max_retries: int = 4,
        temperature: float | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = (
            api_key
            or os.environ.get("KILN_API_KEY")
            or os.environ.get("VENICE_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        )
        self.timeout = timeout
        self.max_retries = max_retries
        self.temperature = temperature

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "kiln/0.1.0",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def list_models(self) -> list[dict[str, Any]]:
        req = urllib.request.Request(
            f"{self.base_url}/models",
            headers=self._headers(),
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:500]
            raise LLMError(f"GET /models failed ({e.code}): {body}") from e
        except Exception as e:
            raise LLMError(f"GET /models failed: {e}") from e
        return data.get("data", [])

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        if not self.api_key:
            raise LLMError(
                "No API key found. Set VENICE_API_KEY (or KILN_API_KEY / OPENAI_API_KEY)."
            )

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        temp = self.temperature if temperature is None else temperature
        if temp is not None:
            payload["temperature"] = temp
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        # Disable Venice's default conversational system prompt so the harness stays clean.
        if "venice.ai" in self.base_url:
            payload["venice_parameters"] = {
                "include_venice_system_prompt": False,
            }

        body_bytes = json.dumps(payload).encode("utf-8")
        url = f"{self.base_url}/chat/completions"

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(
                url, data=body_bytes, headers=self._headers(), method="POST"
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                return self._parse_response(raw, messages)
            except urllib.error.HTTPError as e:
                err_body = e.read().decode("utf-8", errors="replace")
                last_err = LLMError(f"HTTP {e.code} from {url}: {err_body[:800]}")
                if e.code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(min(2 ** attempt, 16))
                    continue
                raise last_err from e
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
                last_err = LLMError(f"Request error to {url}: {e}")
                if attempt < self.max_retries:
                    time.sleep(min(2 ** attempt, 16))
                    continue
                raise last_err from e

        raise last_err or LLMError("Unknown LLM error")

    def _parse_response(
        self, raw: dict[str, Any], messages: list[dict[str, Any]]
    ) -> LLMResponse:
        choices = raw.get("choices") or []
        if not choices:
            raise LLMError(f"Empty choices in API response: {json.dumps(raw)[:500]}")

        choice = choices[0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        finish_reason = choice.get("finish_reason") or ""

        parsed_calls: list[ToolCall] = []
        for idx, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            if isinstance(raw_args, dict):
                args = raw_args
                raw_args_str = json.dumps(raw_args)
            else:
                raw_args_str = str(raw_args)
                try:
                    args = json.loads(raw_args_str)
                    if not isinstance(args, dict):
                        args = {"command": str(args)}
                except json.JSONDecodeError:
                    # Fallback if a model emits raw shell string instead of JSON object.
                    args = {"command": raw_args_str}

            parsed_calls.append(
                ToolCall(
                    id=tc.get("id") or f"call_{idx}",
                    name=fn.get("name") or "bash",
                    arguments=args,
                    raw_arguments=raw_args_str,
                )
            )

        usage = raw.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))

        # Estimate token counts if provider omitted usage.
        if total_tokens == 0:
            est_prompt = sum(len(json.dumps(m)) for m in messages) // 4
            est_comp = (len(content) + sum(len(c.raw_arguments) for c in parsed_calls)) // 4
            prompt_tokens = est_prompt
            completion_tokens = est_comp
            total_tokens = est_prompt + est_comp

        # Keep assistant message clean (strip reasoning_content to avoid bloating future turns).
        clean_msg: dict[str, Any] = {"role": "assistant"}
        if content:
            clean_msg["content"] = content
        else:
            clean_msg["content"] = None
        if msg.get("tool_calls"):
            clean_msg["tool_calls"] = msg["tool_calls"]

        return LLMResponse(
            content=content,
            tool_calls=parsed_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            finish_reason=finish_reason,
            raw_message=clean_msg,
        )
