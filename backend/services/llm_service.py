"""Centralised LLM service used by all five agents.

One public function: generate_structured(messages, output_model, agent_name).

How it works
------------
1. Providers are tried in the order PRIMARY_LLM -> FALLBACK_LLM_1 -> FALLBACK_LLM_2
   (default Gemini -> Groq -> Cohere). Providers without an API key are skipped.
2. Each provider is asked to return JSON matching `output_model`'s schema.
3. The reply is validated with Pydantic. Whatever provider answered, the agent
   always receives a valid `output_model` instance.
4. Errors are classified:
     - recoverable (rate limit, quota, 5xx, timeout, connection error):
       retry the same provider LLM_MAX_RETRIES_PER_PROVIDER times, then fall back.
     - permanent (bad key, bad request, unknown model): no retry, fall back at once.
     - invalid output (JSON fails validation): retry once with the error message
       shown to the model, then fall back.
5. If every provider fails, AllProvidersFailedError is raised. The graph state is
   safe in the checkpointer, so the interview can be retried later.

We deliberately do not use LangChain's `.with_fallbacks()`: we need our own error
classification (never retry a bad key) and a log line for every attempt.
"""

import logging
import time
from collections import deque
from typing import Any, TypeVar

from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import BaseModel, ValidationError

from backend.config import Settings, get_settings

logger = logging.getLogger("llm_service")

ModelT = TypeVar("ModelT", bound=BaseModel)

# HTTP status codes worth retrying / falling back on
RECOVERABLE_STATUS_CODES = {408, 409, 425, 429, 500, 502, 503, 504}
# Exception class-name fragments that mean "network / temporary" problems
RECOVERABLE_NAME_HINTS = ("timeout", "connection", "connecterror", "ratelimit", "unavailable", "overloaded")


class AllProvidersFailedError(Exception):
    """Raised when no configured provider could produce a valid response."""


class InvalidOutputError(Exception):
    """The provider answered, but the answer did not match the schema."""


# ---------------------------------------------------------------------------
# Provider setup (done once, then reused)
# ---------------------------------------------------------------------------
def _create_chat_model(name: str, settings: Settings):
    """Create the LangChain chat model for one provider, or None if no key is set.

    Built-in client retries are switched off (max_retries=0) so that this service
    alone decides when to retry and when to fall back.
    """
    if name == "gemini":
        if not settings.gemini_api_key:
            return None
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.gemini_api_key,
            timeout=settings.llm_timeout_seconds,
            max_retries=0,
            # No temperature: Gemini 3.x Flash models use fixed sampling defaults.
        )
    if name == "groq":
        if not settings.groq_api_key:
            return None
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=settings.groq_model,
            api_key=settings.groq_api_key,
            timeout=settings.llm_timeout_seconds,
            max_retries=0,
            temperature=0.3,
        )
    if name == "cohere":
        if not settings.cohere_api_key:
            return None
        from langchain_cohere import ChatCohere

        return ChatCohere(
            model=settings.cohere_model,
            cohere_api_key=settings.cohere_api_key,
            timeout_seconds=int(settings.llm_timeout_seconds),
            temperature=0.3,
        )
    raise ValueError(f"Unknown LLM provider '{name}'. Use gemini, groq or cohere.")


_providers: list[tuple[str, Any]] | None = None


def get_providers() -> list[tuple[str, Any]]:
    """Return [(provider_name, chat_model), ...] in priority order. Built once."""
    global _providers
    if _providers is None:
        settings = get_settings()
        _providers = []
        for name in settings.provider_order:
            model = _create_chat_model(name, settings)
            if model is None:
                logger.warning("LLM provider '%s' skipped: no API key configured", name)
            else:
                _providers.append((name, model))
        if not _providers:
            logger.error("No LLM provider has an API key. Set keys in .env.")
    return _providers


# ---------------------------------------------------------------------------
# Error classification
# ---------------------------------------------------------------------------
def _status_code(error: BaseException) -> int | None:
    """Find an HTTP status code on the error or on the errors it wraps."""
    current: BaseException | None = error
    for _ in range(5):  # walk a few levels of wrapped exceptions
        if current is None:
            return None
        for attribute in ("status_code", "code", "http_status"):
            value = getattr(current, attribute, None)
            if isinstance(value, int) and 100 <= value < 600:
                return value
        response = getattr(current, "response", None)
        value = getattr(response, "status_code", None)
        if isinstance(value, int):
            return value
        current = current.__cause__ or current.__context__
    return None


def is_recoverable(error: BaseException) -> bool:
    """True for temporary problems (worth retrying), False for permanent ones."""
    if isinstance(error, (TimeoutError, ConnectionError)):
        return True
    status = _status_code(error)
    if status is not None:
        return status in RECOVERABLE_STATUS_CODES
    message = f"{type(error).__name__} {error}".lower()
    if "resource_exhausted" in message or "quota" in message or "rate limit" in message:
        return True
    return any(hint in type(error).__name__.lower() for hint in RECOVERABLE_NAME_HINTS)


# ---------------------------------------------------------------------------
# One call to one provider
# ---------------------------------------------------------------------------
def _call_provider(name: str, chat_model, messages: list[BaseMessage], output_model: type[ModelT]):
    """Ask one provider for JSON matching output_model. Returns (parsed, usage)."""
    if name == "groq":
        # Strict mode = constrained decoding on gpt-oss models
        runnable = chat_model.with_structured_output(
            output_model, method="json_schema", strict=True, include_raw=True
        )
    else:
        runnable = chat_model.with_structured_output(output_model, method="json_schema", include_raw=True)

    result = runnable.invoke(messages)

    raw = result.get("raw") if isinstance(result, dict) else None
    usage = getattr(raw, "usage_metadata", None) or {}
    if isinstance(result, dict) and result.get("parsing_error"):
        raise InvalidOutputError(str(result["parsing_error"]))
    parsed = result.get("parsed") if isinstance(result, dict) and "parsed" in result else result

    # Always validate ourselves, whatever form the provider library returned.
    try:
        if isinstance(parsed, output_model):
            parsed = output_model.model_validate(parsed.model_dump())
        elif isinstance(parsed, dict):
            parsed = output_model.model_validate(parsed)
        elif isinstance(parsed, str):
            parsed = output_model.model_validate_json(parsed)
        else:
            raise InvalidOutputError(f"Provider returned no parsable output ({type(parsed).__name__})")
    except ValidationError as error:
        raise InvalidOutputError(str(error)) from error
    return parsed, usage


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def generate_structured(
    messages: list[BaseMessage],
    output_model: type[ModelT],
    agent_name: str,
    providers: list[tuple[str, Any]] | None = None,
) -> ModelT:
    """Get a validated `output_model` from the first provider that succeeds.

    `providers` can be passed in tests; normally the configured providers are used.
    """
    settings = get_settings()
    providers = get_providers() if providers is None else providers
    failures: list[str] = []

    for position, (name, chat_model) in enumerate(providers):
        attempt_messages = list(messages)
        recoverable_retries_left = settings.llm_max_retries_per_provider
        invalid_output_retries_left = 1
        attempt = 0

        while True:
            attempt += 1
            started = time.perf_counter()
            try:
                parsed, usage = _call_provider(name, chat_model, attempt_messages, output_model)
            except InvalidOutputError as error:
                _log_attempt(agent_name, name, attempt, started, "invalid_output", error=error)
                if invalid_output_retries_left > 0:
                    invalid_output_retries_left -= 1
                    # Show the model its mistake and ask again (once).
                    attempt_messages = list(messages) + [
                        HumanMessage(
                            content="Your previous reply did not match the required JSON schema. "
                            f"Validation error: {str(error)[:500]}. Reply again with valid JSON only."
                        )
                    ]
                    continue
                failures.append(f"{name}: invalid output")
                break
            except Exception as error:  # provider SDKs raise many different exception types
                recoverable = is_recoverable(error)
                _log_attempt(
                    agent_name, name, attempt, started,
                    "recoverable_error" if recoverable else "permanent_error", error=error,
                )
                if recoverable and recoverable_retries_left > 0:
                    recoverable_retries_left -= 1
                    time.sleep(settings.llm_retry_backoff_seconds)
                    continue
                failures.append(f"{name}: {type(error).__name__}")
                break
            else:
                _log_attempt(agent_name, name, attempt, started, "success", usage=usage)
                if position > 0:
                    logger.warning(
                        "Fallback used for agent=%s: answered by '%s' after failures: %s",
                        agent_name, name, "; ".join(failures),
                    )
                return parsed

    raise AllProvidersFailedError(
        "All LLM providers failed for agent "
        f"'{agent_name}': {'; '.join(failures) or 'no providers configured'}"
    )


def _log_attempt(agent, provider, attempt, started, outcome, usage=None, error=None):
    """One log line per attempt, plus an in-memory record for /metrics.
    Never logs prompts, keys or candidate data."""
    duration_ms = int((time.perf_counter() - started) * 1000)
    usage = usage or {}
    _call_records.append({
        "agent": agent, "provider": provider, "outcome": outcome, "duration_ms": duration_ms,
        "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens"),
    })
    logger.info(
        "llm_call agent=%s provider=%s attempt=%d outcome=%s duration_ms=%d "
        "input_tokens=%s output_tokens=%s%s",
        agent, provider, attempt, outcome, duration_ms,
        usage.get("input_tokens", "n/a"), usage.get("output_tokens", "n/a"),
        f" error={type(error).__name__}: {str(error)[:200]}" if error else "",
    )


# ---------------------------------------------------------------------------
# Usage statistics (observability): the last few thousand attempts, in memory
# ---------------------------------------------------------------------------
_call_records: deque[dict] = deque(maxlen=5000)


def usage_summary() -> dict:
    """Per agent and per provider: calls, failures, average/max duration and tokens (when reported)."""

    def summarize(records: list[dict]) -> dict:
        successes = [record for record in records if record["outcome"] == "success"]
        durations = [record["duration_ms"] for record in successes]
        tokens_in = [record["input_tokens"] for record in successes if record["input_tokens"] is not None]
        tokens_out = [record["output_tokens"] for record in successes if record["output_tokens"] is not None]
        return {
            "calls": len(successes),
            "failed_attempts": len(records) - len(successes),
            "avg_ms": round(sum(durations) / len(durations)) if durations else None,
            "max_ms": max(durations) if durations else None,
            "input_tokens": sum(tokens_in),
            "output_tokens": sum(tokens_out),
            "calls_without_token_report": len(successes) - len(tokens_in),
        }

    records = list(_call_records)
    return {
        "total": summarize(records),
        "by_agent": {agent: summarize([r for r in records if r["agent"] == agent])
                     for agent in sorted({r["agent"] for r in records})},
        "by_provider": {provider: summarize([r for r in records if r["provider"] == provider])
                        for provider in sorted({r["provider"] for r in records})},
    }


def reset_usage() -> None:
    _call_records.clear()