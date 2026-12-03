"""Tests for the Gemini -> Groq -> Cohere fallback service."""

import pytest
from langchain_core.messages import HumanMessage

from backend.config import get_settings
from backend.schemas import GeneratedQuestion
from backend.services import llm_service
from backend.services.llm_service import AllProvidersFailedError, generate_structured, is_recoverable

VALID = {
    "question": "What is a generator?",
    "question_type": "definition",
    "concept": "generators",
    "expected_key_points": ["yield", "lazy"],
}


class ProviderError(Exception):
    """Mimics SDK errors that carry an HTTP status code."""

    def __init__(self, status_code):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


class ScriptedChatModel:
    """Fake chat model: each call takes the next item from `script`.

    An item is either an exception (raised), a dict (returned as parsed output)
    or the string "bad" (output that fails schema validation).
    """

    def __init__(self, script):
        self.script = list(script)
        self.calls = 0
        self.last_messages = None

    def with_structured_output(self, schema, **kwargs):
        return self

    def invoke(self, messages):
        self.calls += 1
        self.last_messages = messages
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        if item == "bad":
            return {"raw": None, "parsed": {"question": "missing fields"}, "parsing_error": None}
        return {"raw": None, "parsed": item, "parsing_error": None}


MESSAGES = [HumanMessage(content="ask something")]


def test_primary_success_uses_no_fallback():
    gemini, groq = ScriptedChatModel([VALID]), ScriptedChatModel([VALID])
    result = generate_structured(MESSAGES, GeneratedQuestion, "test", providers=[("gemini", gemini), ("groq", groq)])
    assert isinstance(result, GeneratedQuestion)
    assert (gemini.calls, groq.calls) == (1, 0)


def test_rate_limit_is_retried_then_falls_back():
    retries = get_settings().llm_max_retries_per_provider
    gemini = ScriptedChatModel([ProviderError(429)] * (retries + 1))
    groq = ScriptedChatModel([VALID])
    result = generate_structured(MESSAGES, GeneratedQuestion, "test", providers=[("gemini", gemini), ("groq", groq)])
    assert result.concept == "generators"
    assert gemini.calls == retries + 1  # first try + retries
    assert groq.calls == 1


def test_recoverable_error_can_succeed_on_retry():
    gemini = ScriptedChatModel([ProviderError(503), VALID])
    groq = ScriptedChatModel([VALID])
    generate_structured(MESSAGES, GeneratedQuestion, "test", providers=[("gemini", gemini), ("groq", groq)])
    assert (gemini.calls, groq.calls) == (2, 0)


def test_invalid_api_key_is_not_retried():
    gemini = ScriptedChatModel([ProviderError(401)])
    groq = ScriptedChatModel([VALID])
    generate_structured(MESSAGES, GeneratedQuestion, "test", providers=[("gemini", gemini), ("groq", groq)])
    assert gemini.calls == 1  # permanent error: no retry
    assert groq.calls == 1


def test_full_chain_reaches_cohere():
    gemini = ScriptedChatModel([ProviderError(429)] * 5)
    groq = ScriptedChatModel([TimeoutError("timed out")] * 5)
    cohere = ScriptedChatModel([VALID])
    result = generate_structured(
        MESSAGES, GeneratedQuestion, "test",
        providers=[("gemini", gemini), ("groq", groq), ("cohere", cohere)],
    )
    assert isinstance(result, GeneratedQuestion)
    assert cohere.calls == 1


def test_invalid_output_retried_once_with_error_feedback():
    gemini = ScriptedChatModel(["bad", VALID])
    result = generate_structured(MESSAGES, GeneratedQuestion, "test", providers=[("gemini", gemini)])
    assert isinstance(result, GeneratedQuestion)
    assert gemini.calls == 2
    assert "did not match the required JSON schema" in gemini.last_messages[-1].content


def test_invalid_output_twice_falls_back():
    gemini = ScriptedChatModel(["bad", "bad"])
    groq = ScriptedChatModel([VALID])
    generate_structured(MESSAGES, GeneratedQuestion, "test", providers=[("gemini", gemini), ("groq", groq)])
    assert (gemini.calls, groq.calls) == (2, 1)


def test_all_providers_failing_raises():
    providers = [
        ("gemini", ScriptedChatModel([ProviderError(401)])),
        ("groq", ScriptedChatModel([ProviderError(400)])),
        ("cohere", ScriptedChatModel([ProviderError(403)])),
    ]
    with pytest.raises(AllProvidersFailedError) as error:
        generate_structured(MESSAGES, GeneratedQuestion, "test", providers=providers)
    assert "gemini" in str(error.value) and "cohere" in str(error.value)


def test_no_providers_configured_raises():
    with pytest.raises(AllProvidersFailedError):
        generate_structured(MESSAGES, GeneratedQuestion, "test", providers=[])


@pytest.mark.parametrize(
    "error, expected",
    [
        (ProviderError(429), True),
        (ProviderError(500), True),
        (ProviderError(503), True),
        (TimeoutError(), True),
        (ConnectionError(), True),
        (Exception("429 RESOURCE_EXHAUSTED: quota exceeded"), True),
        (ProviderError(400), False),
        (ProviderError(401), False),
        (ProviderError(404), False),
        (ValueError("bad config"), False),
    ],
)
def test_error_classification(error, expected):
    assert is_recoverable(error) is expected


def test_wrapped_error_status_is_found():
    try:
        try:
            raise ProviderError(429)
        except ProviderError as inner:
            raise RuntimeError("wrapper") from inner
    except RuntimeError as outer:
        assert is_recoverable(outer) is True


# ---------------------------------------------------------------------------
# Live tests: real API calls with your .env keys. Run with:  pytest -m live
# ---------------------------------------------------------------------------
@pytest.mark.live
@pytest.mark.parametrize("provider_name", ["gemini", "groq", "cohere"])
def test_live_provider_returns_valid_question(provider_name):
    chat_model = llm_service._create_chat_model(provider_name, get_settings())
    if chat_model is None:
        pytest.skip(f"No API key for {provider_name}")
    result = generate_structured(
        [HumanMessage(content="Write one easy interview question about Python lists with 3 expected key points.")],
        GeneratedQuestion, "live_test", providers=[(provider_name, chat_model)],
    )
    assert result.question and len(result.expected_key_points) >= 1


@pytest.mark.live
def test_live_fallback_from_broken_gemini_to_groq():
    settings = get_settings()
    broken_gemini = llm_service._create_chat_model(
        "gemini", settings.model_copy(update={"gemini_model": "gemini-does-not-exist"})
    )
    groq = llm_service._create_chat_model("groq", settings)
    if broken_gemini is None or groq is None:
        pytest.skip("Needs Gemini and Groq keys")
    result = generate_structured(
        [HumanMessage(content="Write one easy interview question about FastAPI with 3 expected key points.")],
        GeneratedQuestion, "live_fallback_test", providers=[("gemini", broken_gemini), ("groq", groq)],
    )
    assert isinstance(result, GeneratedQuestion)


def test_usage_summary_counts_calls_failures_and_tokens():
    llm_service.reset_usage()

    class WithUsage(ScriptedChatModel):
        def invoke(self, messages):
            result = super().invoke(messages)
            result["raw"] = type("Raw", (), {"usage_metadata": {"input_tokens": 120, "output_tokens": 30}})()
            return result

    providers = [("gemini", ScriptedChatModel([ProviderError(401)])), ("groq", WithUsage([VALID]))]
    generate_structured(MESSAGES, GeneratedQuestion, "planner", providers=providers)
    summary = llm_service.usage_summary()
    assert summary["by_provider"]["gemini"] == {**summary["by_provider"]["gemini"], "calls": 0, "failed_attempts": 1}
    assert summary["by_provider"]["groq"]["calls"] == 1
    assert summary["by_agent"]["planner"]["input_tokens"] == 120
    assert summary["by_agent"]["planner"]["output_tokens"] == 30
