"""Language-model access: settings, a tiny protocol, and an OpenAI-compatible client.

Any server that speaks the OpenAI chat API works (hosted APIs, Ollama, vLLM). The key is held as a
secret: it never appears in a repr, an error message or a report.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMError(RuntimeError):
    """The model could not be reached or answered with an error. Never contains the key."""


@dataclass(frozen=True)
class Completion:
    """One answer and what it cost in tokens."""

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0  # part of completion_tokens, when the provider reports it


@runtime_checkable
class LLM(Protocol):
    """Anything with this method can be passed as `llm=` (other providers, fakes in tests)."""

    def complete(self, system: str, user: str) -> Completion: ...


class LLMSettings(BaseSettings):
    """Connection settings, read from the environment or from an optional `.env` file.

    Kept apart from `Settings` so the key can never end up in `Settings.changed()`.
    The standard `OPENAI_BASE_URL` and `OPENAI_API_KEY` are used when the `BOOSTLENS_LLM_*`
    ones are not set.
    """

    base_url: str | None = Field(
        None, validation_alias=AliasChoices("BOOSTLENS_LLM_BASE_URL", "OPENAI_BASE_URL")
    )
    api_key: SecretStr | None = Field(
        None, validation_alias=AliasChoices("BOOSTLENS_LLM_API_KEY", "OPENAI_API_KEY")
    )
    model: str | None = Field(None, validation_alias="BOOSTLENS_LLM_MODEL")
    # "minimal", "low", ... (provider-specific). Not sent when unset.
    reasoning_effort: str | None = Field(None, validation_alias="BOOSTLENS_LLM_REASONING_EFFORT")
    max_tokens: int = Field(4000, validation_alias="BOOSTLENS_LLM_MAX_TOKENS")
    # Price per million tokens, in any currency; used only to show an estimate.
    price_input: float | None = Field(None, validation_alias="BOOSTLENS_LLM_PRICE_INPUT")
    price_output: float | None = Field(None, validation_alias="BOOSTLENS_LLM_PRICE_OUTPUT")

    model_config = SettingsConfigDict(
        env_file=".env", extra="ignore", frozen=True, populate_by_name=True
    )


class OpenAICompatible:
    """Chat client for any OpenAI-compatible endpoint (needs `pip install boostlens[llm]`).

    Arguments left out are read from `LLMSettings`. No `temperature` is sent, because some
    reasoning models reject it. The answer is requested as a JSON object.
    """

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        *,
        reasoning_effort: str | None = None,
        max_tokens: int | None = None,
        price_input: float | None = None,
        price_output: float | None = None,
        http_client: Any = None,
    ) -> None:
        try:
            import openai
        except ImportError as error:
            raise ImportError(
                "An LLM client needs the 'openai' package: pip install 'boostlens[llm]'"
            ) from error
        env = LLMSettings()
        self.model = model or env.model
        if not self.model:
            raise LLMError("No model name: pass model=... or set BOOSTLENS_LLM_MODEL.")
        key = api_key or (env.api_key.get_secret_value() if env.api_key else None)
        if not key:
            raise LLMError("No API key: pass api_key=... or set BOOSTLENS_LLM_API_KEY.")
        self._key = key
        self.base_url = base_url or env.base_url
        self.reasoning_effort = reasoning_effort or env.reasoning_effort
        self.max_tokens = max_tokens or env.max_tokens
        self.price_input = price_input if price_input is not None else env.price_input
        self.price_output = price_output if price_output is not None else env.price_output
        self._openai = openai
        self._client = openai.OpenAI(api_key=key, base_url=self.base_url, http_client=http_client)

    def __repr__(self) -> str:
        return f"OpenAICompatible(model={self.model!r}, base_url={self.base_url!r})"

    def _safe(self, error: Exception) -> LLMError:
        """An LLMError that carries the status and message with the key removed."""
        status = getattr(error, "status_code", None)
        message = str(getattr(error, "message", None) or error).replace(self._key, "***")
        label = type(error).__name__ + (f" ({status})" if status else "")
        return LLMError(f"{label}: {message}")

    def complete(self, system: str, user: str) -> Completion:
        args: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "response_format": {"type": "json_object"},
            "max_tokens": self.max_tokens,
        }
        if self.reasoning_effort:
            args["reasoning_effort"] = self.reasoning_effort
        try:
            response = self._client.chat.completions.create(**args)
        except self._openai.OpenAIError as error:
            raise self._safe(error) from None
        usage = response.usage
        details = getattr(usage, "completion_tokens_details", None)
        return Completion(
            text=response.choices[0].message.content or "",
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            reasoning_tokens=getattr(details, "reasoning_tokens", 0) or 0,
        )

    def models(self) -> list[str]:
        """Model IDs the endpoint offers (free of charge)."""
        try:
            return sorted(model.id for model in self._client.models.list())
        except self._openai.OpenAIError as error:
            raise self._safe(error) from None

    def cost(self, completion: Completion) -> float | None:
        """Cost of one answer from the configured prices, or None when they are not set."""
        if self.price_input is None or self.price_output is None:
            return None
        return (
            completion.prompt_tokens * self.price_input
            + completion.completion_tokens * self.price_output
        ) / 1e6
