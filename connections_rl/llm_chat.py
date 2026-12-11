"""Talk to a model provider through the Anthropic Messages format.

The solver depends only on the ``ChatModel`` protocol, so the game logic runs
offline with fake models. ``AnthropicChat`` is the real implementation. It
turns SDK failures into ``ProviderError`` so a run can record them per puzzle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, TypedDict


class ProviderConfig(TypedDict):
    base_url: str | None
    api_key_env: str
    default_model: str
    supports_effort: bool


# Each provider is reached through the Anthropic SDK. DeepSeek ships an
# Anthropic-compatible endpoint but does not accept Anthropic-only request
# fields such as ``output_config`` (effort), so those are omitted there.
PROVIDERS: dict[str, ProviderConfig] = {
    "anthropic": {
        "base_url": None,
        "api_key_env": "ANTHROPIC_API_KEY",
        "default_model": "claude-opus-5-5",
        "supports_effort": True,
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com/anthropic",
        "api_key_env": "DEEPSEEK_API_KEY",
        "default_model": "deepseek-chat",
        "supports_effort": False,
    },
}

# Seconds to wait for one model reply. Long enough for a reasoning model's
# turn, short enough that a dead connection does not hang a run.
DEFAULT_TIMEOUT_SECONDS = 300.0


@dataclass(frozen=True)
class Completion:
    """A model reply plus token accounting and why the model stopped."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str | None = None


class ChatModel(Protocol):
    """Anything that can turn a system prompt and messages into a reply."""

    def complete(self, system: str, messages: list[dict]) -> Completion:
        ...


class ProviderError(Exception):
    """A call to the model provider failed: network, timeout, rate limit or server error.

    The message names the error type only, never the provider's response body.
    The original SDK error is kept as ``__cause__``.
    """


def _provider_error_types() -> tuple[type[Exception], ...]:
    try:
        import anthropic  # noqa: PLC0415 - optional dependency
    except ImportError:
        return ()
    return (anthropic.APIError,)


def _describe(error: Exception) -> str:
    status = getattr(error, "status_code", None)
    name = type(error).__name__
    return f"{name} (HTTP {status})" if isinstance(status, int) else name


class AnthropicChat:
    """A ``ChatModel`` backed by the Anthropic Messages API.

    The same client drives any provider that speaks the Anthropic Messages
    format; ``base_url`` and ``api_key`` point it at an alternative endpoint
    such as DeepSeek's Anthropic-compatible API. ``effort`` is sent as
    ``output_config`` only when not ``None``, because DeepSeek rejects that field.

    The SDK is imported lazily so the rest of the package (and its tests) do
    not depend on the optional ``anthropic`` package. Pass a preconstructed
    ``client`` to reuse one across puzzles or to inject a stub. ``timeout``
    applies only to a client built here.
    """

    def __init__(
        self,
        model: str = "claude-opus-5-5",
        max_tokens: int = 2048,
        effort: str | None = "medium",
        temperature: float | None = None,
        client: object | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.effort = effort
        self.temperature = temperature
        if client is None:
            import anthropic  # noqa: PLC0415 - optional dependency

            options: dict = {"timeout": timeout}
            if base_url is not None:
                options["base_url"] = base_url
            if api_key is not None:
                options["api_key"] = api_key
            client = anthropic.Anthropic(**options)
        self._client = client
        self._provider_errors = _provider_error_types()

    def complete(self, system: str, messages: list[dict]) -> Completion:
        params: dict = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": messages,
        }
        if self.effort is not None:
            params["output_config"] = {"effort": self.effort}
        if self.temperature is not None:
            # The installed SDK doesn't expose ``temperature`` as a typed
            # argument, so pass it through the raw request body instead.
            params["extra_body"] = {"temperature": self.temperature}
        try:
            response = self._client.messages.create(**params)  # type: ignore[union-attr]
        except self._provider_errors as error:
            raise ProviderError(_describe(error)) from error
        stop_reason = getattr(response, "stop_reason", None)
        if not isinstance(stop_reason, str):
            stop_reason = None
        text = "" if stop_reason == "refusal" else "".join(
            block.text for block in response.content if getattr(block, "type", None) == "text"
        )
        return Completion(text, _usage(response, "input"), _usage(response, "output"), stop_reason)


def _usage(response: object, kind: str) -> int:
    usage = getattr(response, "usage", None)
    return int(getattr(usage, f"{kind}_tokens", 0) or 0) if usage is not None else 0
