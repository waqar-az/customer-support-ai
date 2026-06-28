import pytest
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_chat_success(monkeypatch):
    """Test that the /chat endpoint returns the expected payload on success."""
    class DummyResponse:
        def __init__(self, answer: str):
            self.answer = answer
            self.tokens_used = 5
            self.latency = 0.123
            self.model = "gpt-3.5-turbo"

    def fake_generate_response(message, system_prompt=None):
        assert message == "hello"
        assert system_prompt is None
        return DummyResponse("hi there")

    import app.main as main_module

    monkeypatch.setattr(main_module.llm_service, "generate_response", fake_generate_response)

    response = client.post("/chat", json={"message": "hello"})

    assert response.status_code == 200
    assert response.json() == {
        "response": "hi there",
        "latency": 0.123,
        "model": "gpt-3.5-turbo",
        "tokens": 5,
    }


def test_chat_empty_message():
    """Test validation rejects an empty chat message request."""
    response = client.post("/chat", json={"message": ""})
    assert response.status_code == 422


def test_chat_invalid_request():
    """Test that invalid JSON or missing fields returns 422."""
    response = client.post("/chat", json={})
    assert response.status_code == 422


def test_chat_llm_timeout(monkeypatch):
    """Test that an OpenAI timeout is translated into an HTTP 504 response."""
    from app.services.llm_service import LLMServiceTimeoutError

    def fake_generate_response(message, system_prompt=None):
        raise LLMServiceTimeoutError("timeout")

    import app.main as main_module
    monkeypatch.setattr(main_module.llm_service, "generate_response", fake_generate_response)

    response = client.post("/chat", json={"message": "hello"})
    assert response.status_code == 504
    assert response.json()["detail"] == "timeout"
