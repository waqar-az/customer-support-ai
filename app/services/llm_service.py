from dataclasses import dataclass
from time import perf_counter
from typing import Optional

from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
    OpenAIError,
    RateLimitError,
)

from app.config.settings import settings
from app.services.logger_service import logger as base_logger


@dataclass(frozen=True)
class LLMResponse:
    """Structured response returned by LLMService.generate_response."""

    answer: str
    tokens_used: int
    latency: float
    model: str


class LLMServiceError(Exception):
    """Base exception for LLMService failures."""


class LLMServiceTimeoutError(LLMServiceError):
    """Raised when the OpenAI request times out."""


class LLMServiceRateLimitError(LLMServiceError):
    """Raised when the OpenAI service responds with a rate limit error."""


class LLMServiceAPIError(LLMServiceError):
    """Raised for general API failures from OpenAI."""


class LLMServiceUnexpectedError(LLMServiceError):
    """Raised for unexpected errors during generation."""


class LLMService:
    """Production-ready OpenAI service wrapper using the latest OpenAI Python SDK."""

    def __init__(
        self,
        client: Optional[OpenAI] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        logger=None,
        timeout: float = 30.0,
    ) -> None:
        """Initialize the LLM service with injected dependencies.

        Args:
            client: Optional OpenAI client instance. If None, a default client is created.
            model: Model name to use for generation. Defaults to settings.openai_model.
            temperature: Sampling temperature for generation. Defaults to settings.temperature.
            logger: Logger instance to use for request logging.
            timeout: HTTP timeout in seconds for OpenAI calls.
        """
        self.logger = logger or base_logger.getChild("llm_service")
        self.model = model or settings.openai_model
        self.temperature = temperature if temperature is not None else settings.temperature
        self.client = client or OpenAI(api_key=settings.openai_api_key, timeout=timeout)

        self.logger.debug(
            "LLMService initialized with model=%s temperature=%s timeout=%s",
            self.model,
            self.temperature,
            timeout,
        )

    def _build_messages(self, user_message: str, system_prompt: Optional[str]) -> list[dict[str, str]]:
        """Build the chat message payload for the OpenAI API."""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_message})
        return messages

    def _extract_response(self, response: any) -> LLMResponse:
        """Extract structured response fields from the raw OpenAI response."""
        answer = response.choices[0].message.content.strip()
        tokens_used = getattr(response.usage, "total_tokens", None)
        if tokens_used is None:
            tokens_used = 0
        model = getattr(response, "model", self.model)
        return LLMResponse(
            answer=answer,
            tokens_used=int(tokens_used),
            latency=0.0,
            model=str(model),
        )

    def generate_response(self, user_message: str, system_prompt: Optional[str] = None) -> LLMResponse:
        """Generate a response from the OpenAI model.

        This method logs every request, measures latency, and returns a structured
        response object containing the answer, tokens used, latency, and model.

        Args:
            user_message: The user-provided prompt text.
            system_prompt: Optional system prompt to steer the model.

        Returns:
            LLMResponse: Parsed model answer with metadata.

        Raises:
            LLMServiceTimeoutError: On request timeout.
            LLMServiceRateLimitError: When rate limits are encountered.
            LLMServiceAPIError: For API-related failures.
            LLMServiceUnexpectedError: For all other exceptions.
        """
        messages = self._build_messages(user_message, system_prompt)
        self.logger.info(
            "Sending OpenAI request model=%s temperature=%s user_message=%s system_prompt=%s",
            self.model,
            self.temperature,
            user_message,
            bool(system_prompt),
        )

        start_time = perf_counter()
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=settings.max_tokens,
            )
            elapsed = perf_counter() - start_time
            result = self._extract_response(response)
            result = LLMResponse(
                answer=result.answer,
                tokens_used=result.tokens_used,
                latency=elapsed,
                model=result.model,
            )
            self.logger.info(
                "OpenAI request succeeded model=%s tokens=%s latency=%.3fs",
                result.model,
                result.tokens_used,
                result.latency,
            )
            return result

        except APITimeoutError as exc:
            self.logger.error("OpenAI request timed out: %s", exc, exc_info=True)
            raise LLMServiceTimeoutError("OpenAI request timed out") from exc
        except RateLimitError as exc:
            self.logger.warning("OpenAI rate limit hit: %s", exc, exc_info=True)
            raise LLMServiceRateLimitError("OpenAI rate limit exceeded") from exc
        except (APIConnectionError, APIStatusError, APIError, OpenAIError) as exc:
            self.logger.error("OpenAI API failure: %s", exc, exc_info=True)
            raise LLMServiceAPIError("OpenAI API failure occurred") from exc
        except Exception as exc:
            self.logger.exception("Unexpected error during OpenAI generation")
            raise LLMServiceUnexpectedError("Unexpected error during generation") from exc


# Default, injectable service instance for application code.
llm_service = LLMService()
