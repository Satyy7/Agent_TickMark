"""Errors raised by the LLM layer. None of them are retried silently."""


class LLMError(Exception):
    """Base class for LLM-layer errors."""


class ConfigError(LLMError):
    """A config file is missing or malformed."""


class MissingApiKey(LLMError):
    """GROQ_API_KEY is not set."""


class PriceMissing(LLMError):
    """The model has no price in config/pricing.yaml, so the budget cannot be enforced."""


class BudgetExceeded(LLMError):
    """The call could push cumulative spend past the hard stop."""


class RequestTooLarge(LLMError):
    """The request could exceed the per-request token cap or the model's tokens-per-minute."""


class DailyLimitReached(LLMError):
    """The model's requests-per-day or tokens-per-day limit would be exceeded."""


class RateLimited(LLMError):
    """A 429 from the provider. Raised by backends, handled by the client."""

    def __init__(self, retry_after: float | None) -> None:
        super().__init__(f"rate limited (retry-after={retry_after})")
        self.retry_after = retry_after


class RateLimitRetriesExhausted(LLMError):
    """Still rate limited after the maximum number of retries."""


class BackendError(LLMError):
    """Any other provider or network failure."""
