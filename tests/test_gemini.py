import pytest

from google.genai.errors import APIError

from mizan.gemini import GeminiGenerationError, GeminiGenerator


class FakeResponse:
    def __init__(self, text):
        self.text = text


class FakeModels:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


class FakeClient:
    def __init__(self, response=None, error=None):
        self.models = FakeModels(response=response, error=error)
        self.closed = False

    def close(self):
        self.closed = True


def test_generator_uses_official_generate_content_configuration():
    client = FakeClient(FakeResponse("  إجابة عربية  "))
    generator = GeminiGenerator(
        model_name="gemini-3.5-flash-lite",
        temperature=0.25,
        max_output_tokens=128,
        client=client,
    )

    answer = generator.generate(
        "السؤال والسياق",
        system_instruction="التزم بالسياق.",
    )

    assert answer == "إجابة عربية"
    call = client.models.calls[0]
    assert call["model"] == "gemini-3.5-flash-lite"
    assert call["contents"] == "السؤال والسياق"
    assert call["config"].system_instruction == "التزم بالسياق."
    assert call["config"].temperature == 0.25
    assert call["config"].max_output_tokens == 128


def test_generator_requires_configured_api_key(monkeypatch):
    monkeypatch.delenv("RAG_TEST_GEMINI_KEY", raising=False)

    with pytest.raises(ValueError, match="RAG_TEST_GEMINI_KEY"):
        GeminiGenerator(
            model_name="gemini-3.5-flash-lite",
            api_key_env_var="RAG_TEST_GEMINI_KEY",
        )


def test_generator_wraps_gemini_api_errors():
    client = FakeClient(
        error=APIError(
            503,
            {"error": {"message": "service unavailable"}},
        )
    )
    generator = GeminiGenerator(
        model_name="gemini-3.5-flash-lite",
        client=client,
    )

    with pytest.raises(GeminiGenerationError, match="Gemini API request failed"):
        generator.generate("prompt", "system")


def test_generator_rejects_empty_model_response():
    generator = GeminiGenerator(
        model_name="gemini-3.5-flash-lite",
        client=FakeClient(FakeResponse("  ")),
    )

    with pytest.raises(GeminiGenerationError, match="empty text response"):
        generator.generate("prompt", "system")


def test_generator_does_not_hide_unexpected_client_errors():
    client = FakeClient(error=RuntimeError("unexpected client failure"))
    generator = GeminiGenerator(
        model_name="gemini-3.5-flash-lite",
        client=client,
    )

    with pytest.raises(RuntimeError, match="unexpected client failure"):
        generator.generate("prompt", "system")
