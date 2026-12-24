"""Minimal OpenAI-compatible chat-completions client built on the standard library.

Only ``POST {base_url}/chat/completions`` with a bearer token is used, so any
OpenAI-compatible endpoint works (OpenAI, Azure OpenAI proxies, local vLLM /
Ollama gateways, etc.).  No third-party packages are required.

Configuration is resolved from explicit arguments first and environment
variables second:

* model:   ``--llm-model``    / ``RECOMMENDER_LLM_MODEL``    / ``OPENAI_MODEL``
* base:    ``--llm-base-url`` / ``RECOMMENDER_LLM_BASE_URL`` / ``OPENAI_BASE_URL``
* key:     ``--llm-api-key``  / ``RECOMMENDER_LLM_API_KEY``  / ``OPENAI_API_KEY``
* timeout: ``--llm-timeout``  / ``RECOMMENDER_LLM_TIMEOUT``
* reasoning effort: ``--llm-reasoning-effort`` /
  ``RECOMMENDER_LLM_REASONING_EFFORT`` / ``OPENAI_REASONING_EFFORT``
  (``low`` / ``medium`` / ``high``; omitted from the request body when unset)

The API key is only ever put into the ``Authorization`` header; it is never
printed, logged or written to disk.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_TIMEOUT = 60.0

# Values accepted for the optional ``reasoning_effort`` request field.  The
# empty string / "off" means "do not send the field at all".
REASONING_EFFORT_VALUES = ("low", "medium", "high")
REASONING_EFFORT_OFF_VALUES = ("", "off", "none", "default")


class LLMConfigurationError(RuntimeError):
    """Raised when the LLM endpoint is not configured (e.g. no API key)."""


class LLMError(RuntimeError):
    """Raised when the LLM endpoint fails (HTTP error, timeout, bad payload...)."""


class LLMConfigValueError(LLMConfigurationError):
    """Raised when a configuration value (e.g. --llm-reasoning-effort) is invalid."""


def normalize_reasoning_effort(value: Optional[Any]) -> Optional[str]:
    """Normalize a reasoning-effort setting to ``low``/``medium``/``high`` or ``None``.

    ``None`` (or an empty string / ``off`` / ``none`` / ``default``) means the
    ``reasoning_effort`` field is not sent, which keeps chat/completions
    requests compatible with endpoints that do not understand it.
    """
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in REASONING_EFFORT_OFF_VALUES:
        return None
    if text in REASONING_EFFORT_VALUES:
        return text
    raise LLMConfigValueError(
        "Invalid reasoning effort %r. Use one of: %s (or 'off' / empty to not send "
        "the reasoning_effort field). Set it with --llm-reasoning-effort, "
        "RECOMMENDER_LLM_REASONING_EFFORT or OPENAI_REASONING_EFFORT."
        % (value, ", ".join(REASONING_EFFORT_VALUES))
    )


@dataclass
class LLMConfig:
    """Resolved configuration for an OpenAI-compatible chat endpoint."""

    model: str = DEFAULT_MODEL
    base_url: str = DEFAULT_BASE_URL
    api_key: Optional[str] = None
    timeout: float = DEFAULT_TIMEOUT
    reasoning_effort: Optional[str] = None

    def __post_init__(self) -> None:
        self.reasoning_effort = normalize_reasoning_effort(self.reasoning_effort)

    @classmethod
    def from_env(
        cls,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: Optional[Any] = None,
        reasoning_effort: Optional[Any] = None,
    ) -> "LLMConfig":
        """Resolve configuration: explicit argument > env var > default."""
        resolved_model = (
            model
            or os.environ.get("RECOMMENDER_LLM_MODEL")
            or os.environ.get("OPENAI_MODEL")
            or DEFAULT_MODEL
        )
        resolved_base = (
            base_url
            or os.environ.get("RECOMMENDER_LLM_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or DEFAULT_BASE_URL
        )
        resolved_key = (
            api_key
            or os.environ.get("RECOMMENDER_LLM_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
        )
        resolved_timeout = timeout
        if resolved_timeout is None:
            resolved_timeout = os.environ.get("RECOMMENDER_LLM_TIMEOUT")
        try:
            timeout_value = float(resolved_timeout) if resolved_timeout not in (None, "") else DEFAULT_TIMEOUT
        except (TypeError, ValueError):
            timeout_value = DEFAULT_TIMEOUT
        if timeout_value <= 0:
            timeout_value = DEFAULT_TIMEOUT
        # Explicit flag > RECOMMENDER_LLM_REASONING_EFFORT > OPENAI_REASONING_EFFORT
        if reasoning_effort is None:
            reasoning_effort = os.environ.get("RECOMMENDER_LLM_REASONING_EFFORT")
        if reasoning_effort is None:
            reasoning_effort = os.environ.get("OPENAI_REASONING_EFFORT")
        resolved_effort = normalize_reasoning_effort(reasoning_effort)
        return cls(
            model=str(resolved_model),
            base_url=str(resolved_base),
            api_key=str(resolved_key) if resolved_key else None,
            timeout=timeout_value,
            reasoning_effort=resolved_effort,
        )

    def public_dict(self) -> Dict[str, Any]:
        """Non-sensitive description of the configuration (safe for output)."""
        return {
            "model": self.model,
            "base_url": self.base_url,
            "timeout": self.timeout,
            "reasoning_effort": self.reasoning_effort,
        }


class ChatClient:
    """Thin client around ``POST {base_url}/chat/completions``."""

    def __init__(self, config: LLMConfig):
        self.config = config

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Send a chat-completions request and return the parsed response JSON.

        Raises:
            LLMConfigurationError: no API key configured.
            LLMError: HTTP error, timeout, invalid JSON, or unexpected shape.
        """
        if not self.config.api_key:
            raise LLMConfigurationError(
                "No LLM API key configured. Pass --llm-api-key, or set the "
                "RECOMMENDER_LLM_API_KEY (or OPENAI_API_KEY) environment variable to "
                "the key for your OpenAI-compatible endpoint."
            )
        url = self.config.base_url.rstrip("/") + "/chat/completions"
        body: Dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
            body["max_tokens"] = int(max_tokens)
        # OpenAI-compatible ``reasoning_effort``: only sent when configured, so
        # endpoints that do not know the field are never affected.
        if self.config.reasoning_effort:
            body["reasoning_effort"] = self.config.reasoning_effort
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=data,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": "Bearer %s" % self.config.api_key,
                "User-Agent": "te-model-recommender",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout) as response:
                raw = response.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:500]
            except Exception:  # pragma: no cover - defensive
                pass
            raise LLMError(
                "LLM request failed with HTTP %s from %s%s"
                % (exc.code, url, (": " + detail) if detail else "")
            )
        except urllib.error.URLError as exc:
            reason = getattr(exc, "reason", exc)
            raise LLMError("LLM request to %s failed: %s" % (url, reason))
        except TimeoutError:
            raise LLMError("LLM request to %s timed out after %ss" % (url, self.config.timeout))
        except OSError as exc:
            raise LLMError("LLM request to %s failed: %s" % (url, exc))

        if not raw.strip():
            raise LLMError("LLM endpoint %s returned an empty response" % url)
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LLMError("LLM endpoint %s returned non-JSON response: %s" % (url, exc))
        if not isinstance(payload, dict):
            raise LLMError("LLM endpoint %s returned an unexpected JSON payload" % url)
        if "error" in payload and not payload.get("choices"):
            raise LLMError("LLM endpoint %s returned an error: %s" % (url, str(payload.get("error"))[:500]))
        return payload


def extract_message_content(payload: Dict[str, Any]) -> str:
    """Extract the assistant text from a chat-completions response payload."""
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LLMError("LLM response has no choices")
    first = choices[0]
    if not isinstance(first, dict):
        raise LLMError("LLM response choice is not an object")
    message = first.get("message")
    if not isinstance(message, dict):
        # Some compatible servers put the text at choice.text
        text = first.get("text")
        if isinstance(text, str):
            return text
        raise LLMError("LLM response choice has no message")
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        # content parts: [{"type": "text", "text": "..."}]
        parts = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
            elif isinstance(part, str):
                parts.append(part)
        return "".join(parts)
    raise LLMError("LLM response message has no text content")


def parse_json_content(content: str) -> Any:
    """Best-effort JSON parsing of an LLM message.

    Handles plain JSON, Markdown fenced blocks (```json ... ```) and JSON
    embedded in surrounding prose.  Raises ``LLMError`` when nothing usable
    is found.
    """
    if content is None:
        raise LLMError("LLM returned no content")
    text = content.strip()
    if not text:
        raise LLMError("LLM returned empty content")
    # 1) direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # 2) fenced code block
    fence_start = text.find("```")
    if fence_start != -1:
        after = text[fence_start + 3:]
        newline = after.find("\n")
        if newline != -1:
            after = after[newline + 1:]
        fence_end = after.find("```")
        if fence_end != -1:
            candidate = after[:fence_end].strip()
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass
    # 3) first balanced object/array in the text
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        if start == -1:
            continue
        depth = 0
        in_string = False
        escape = False
        for idx in range(start, len(text)):
            ch = text[idx]
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
                if depth == 0:
                    candidate = text[start:idx + 1]
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        break
    raise LLMError("LLM response is not valid JSON: %s" % text[:200])


def chat_json(
    client: ChatClient,
    messages: List[Dict[str, str]],
    temperature: float = 0.2,
    max_tokens: Optional[int] = None,
    retries: int = 1,
) -> Any:
    """Chat with the LLM and parse the reply as JSON, retrying invalid JSON once."""
    last_error: Optional[Exception] = None
    for attempt in range(retries + 1):
        payload = client.chat(messages, temperature=temperature, max_tokens=max_tokens)
        content = extract_message_content(payload)
        try:
            return parse_json_content(content)
        except LLMError as exc:
            last_error = exc
            continue
    raise LLMError(
        "LLM did not return valid JSON after %d attempt(s): %s" % (retries + 1, last_error)
    )
