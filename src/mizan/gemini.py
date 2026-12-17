import math
import os
import re
import time

try:
    import httpx2 as _httpx
except ImportError:
    import httpx as _httpx

TRANSIENT_NETWORK_ERRORS = (
    _httpx.ConnectError,
    _httpx.TimeoutException,
)


class GeminiGenerationError(RuntimeError):
    """Raised when Gemini cannot provide a usable text response."""


_LAST_GEMINI_REQUEST_AT = 0.0
_MIN_GEMINI_REQUEST_INTERVAL = 4.2


def wait_for_gemini_quota() -> None:
    """Throttle calls below the observed 15 requests/minute free-tier cap."""
    global _LAST_GEMINI_REQUEST_AT
    now = time.monotonic()
    wait_seconds = _MIN_GEMINI_REQUEST_INTERVAL - (
        now - _LAST_GEMINI_REQUEST_AT
    )
    if wait_seconds > 0:
        time.sleep(wait_seconds)
    _LAST_GEMINI_REQUEST_AT = time.monotonic()


def retry_delay_seconds(error: Exception, attempt: int) -> float:
    """Honor Google's RetryInfo when present, with bounded backoff fallback."""
    details = getattr(error, "details", None)
    if isinstance(details, dict):
        error_payload = details.get("error", details)
        if isinstance(error_payload, dict):
            for detail in error_payload.get("details", []):
                if not isinstance(detail, dict):
                    continue
                value = detail.get("retryDelay")
                if isinstance(value, str):
                    match = re.fullmatch(r"(\d+(?:\.\d+)?)s", value)
                    if match:
                        return min(float(match.group(1)), 60.0)
    message = str(error)
    match = re.search(r"retry in ([0-9.]+)s", message, re.IGNORECASE)
    if match:
        return min(float(match.group(1)), 60.0)
    if getattr(error, "code", None) == 503:
        return min(15.0 * (2**attempt), 60.0)
    if isinstance(error, TRANSIENT_NETWORK_ERRORS):
        return float(2 ** (attempt + 1))
    return min(float(2**attempt), 30.0)


def is_retryable_gemini_error(error: Exception) -> bool:
    if getattr(error, "code", None) in {429, 500, 502, 503, 504}:
        return True
    return isinstance(error, TRANSIENT_NETWORK_ERRORS)


class GeminiGenerator:
    """Text generation client using Google's official Gen AI Python SDK."""

    def __init__(
        self,
        model_name: str,
        api_key_env_var: str = "GEMINI_API_KEY",
        temperature: float = 0.0,
        max_output_tokens: int = 512,
        client=None,
    ):
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        if not isinstance(api_key_env_var, str) or not api_key_env_var.strip():
            raise ValueError("api_key_env_var must be a non-empty string")
        if (
            not isinstance(temperature, (int, float))
            or isinstance(temperature, bool)
            or not math.isfinite(temperature)
            or not 0 <= temperature <= 2
        ):
            raise ValueError("temperature must be between 0 and 2")
        if (
            not isinstance(max_output_tokens, int)
            or isinstance(max_output_tokens, bool)
            or max_output_tokens <= 0
        ):
            raise ValueError("max_output_tokens must be a positive integer")

        self.model_name = model_name
        self.temperature = float(temperature)
        self.max_output_tokens = max_output_tokens
        self._owns_client = client is None

        if client is None:
            api_key = os.getenv(api_key_env_var)
            if not api_key:
                raise ValueError(
                    f"Environment variable {api_key_env_var} is required "
                    "for Gemini generation"
                )
            from google import genai

            client = genai.Client(api_key=api_key)
        self.client = client

    def generate(self, prompt: str, system_instruction: str) -> str:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if not isinstance(system_instruction, str) or not system_instruction.strip():
            raise ValueError("system_instruction must be a non-empty string")

        from google.genai import errors, types

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
        )
        response = None
        for attempt in range(3):
            try:
                wait_for_gemini_quota()
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=config,
                )
                break
            except (errors.APIError, *TRANSIENT_NETWORK_ERRORS) as error:
                retryable = is_retryable_gemini_error(error)
                if not retryable or attempt == 2:
                    raise GeminiGenerationError(
                        f"Gemini API request failed: {error}"
                    ) from error
                delay = retry_delay_seconds(error, attempt)
                print(
                    f"Gemini generation returned {error.code}; "
                    f"retrying in {delay:.1f}s ({attempt + 1}/2)."
                )
                time.sleep(delay)

        if response is None:
            raise GeminiGenerationError("Gemini returned no response")
        answer = response.text
        if not isinstance(answer, str) or not answer.strip():
            wait_for_gemini_quota()
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=config,
                )
            except (errors.APIError, *TRANSIENT_NETWORK_ERRORS) as error:
                raise GeminiGenerationError(
                    f"Gemini retry after empty response failed: {error}"
                ) from error
            answer = response.text
            if not isinstance(answer, str) or not answer.strip():
                raise GeminiGenerationError(
                    "Gemini returned an empty text response twice"
                )
        return answer.strip()

    def close(self) -> None:
        if self._owns_client:
            self.client.close()
