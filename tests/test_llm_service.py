import pytest
from unittest.mock import Mock

from app.services.llm_service import (
    LLMResponse,
    LLMService,
    LLMServiceAPIError,
    LLMServiceRateLimitError,
    LLMServiceTimeoutError,
)


class DummyUsage:
    total_tokens = 42


class DummyChoiceMessage:
    def __init__(self, content: str):
        self.content = content


class DummyChoice:
    def __init__(self, content: str):
        self.message = DummyChoiceMessage(content)


class DummyResponse:
    def __init__(self, text: str, model: str = "gpt-3.5-turbo"):
        self.choices = [DummyChoice(text)]
        self.usage = DummyUsage()
        self.model = model


def test_generate_response_success():
    """Test that LLMService returns a valid LLMResponse on success."""
    mock_client = Mock()
    mock_client.chat.completions.create.return_value = DummyResponse("Hello world")

    service = LLMService(client=mock_client, model="gpt-3.5-turbo", temperature=0.5)
    response = service.generate_response("Hello", system_prompt="You are helpful")

    assert isinstance(response, LLMResponse)
    assert response.answer == "Hello world"
    assert response.tokens_used == 42
    assert response.model == "gpt-3.5-turbo"
    assert response.latency >= 0
    mock_client.chat.completions.create.assert_called_once()


def test_generate_response_timeout():
    """Test that a timeout from OpenAI is converted into LLMServiceTimeoutError."""
    from openai import APITimeoutError

    mock_client = Mock()
    mock_client.chat.completions.create.side_effect = APITimeoutError("timeout")
    service = LLMService(client=mock_client)

    with pytest.raises(LLMServiceTimeoutError):
        service.generate_response("Hello")


def test_generate_response_api_failure():
    """Test that an API failure from OpenAI becomes LLMServiceAPIError."""
    from openai import APIError

    mock_client = Mock()
    mock_client.chat.completions.create.side_effect = APIError("api failure")
    service = LLMService(client=mock_client)

    with pytest.raises(LLMServiceAPIError):
        service.generate_response("Hello")
