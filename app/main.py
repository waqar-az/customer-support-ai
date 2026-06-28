from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, constr

from app.config.settings import settings
from app.services.llm_service import (
    LLMServiceAPIError,
    LLMServiceError,
    LLMServiceRateLimitError,
    LLMServiceTimeoutError,
    LLMServiceUnexpectedError,
    llm_service,
)
from app.services.logger_service import logger
import uvicorn


class ChatRequest(BaseModel):
    """Request payload for the /chat endpoint."""

    message: constr(strip_whitespace=True, min_length=1)


class ChatResponse(BaseModel):
    """Successful response payload returned by the /chat endpoint."""

    response: str
    latency: float
    model: str
    tokens: int


app = FastAPI(title=settings.app_name, version=settings.app_version)


@app.exception_handler(LLMServiceError)
async def llm_service_exception_handler(request: Request, exc: LLMServiceError) -> JSONResponse:
    """Translate LLMService errors into appropriate HTTP responses."""
    if isinstance(exc, LLMServiceTimeoutError):
        status_code = 504
    elif isinstance(exc, LLMServiceRateLimitError):
        status_code = 429
    elif isinstance(exc, (LLMServiceAPIError, LLMServiceUnexpectedError)):
        status_code = 502
    else:
        status_code = 500

    logger.error("LLM service error: %s", exc, exc_info=True)
    return JSONResponse(
        status_code=status_code,
        content={"detail": str(exc) or "LLM service error"},
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch unexpected exceptions and return a generic error response."""
    logger.exception("Unhandled exception in API request")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """Handle chat requests by forwarding them to the LLM service."""
    logger.info("Received /chat request with message length=%d", len(request.message))

    try:
        result = llm_service.generate_response(request.message)
    except LLMServiceError as exc:
        raise exc
    except Exception as exc:
        logger.exception("Unexpected error while calling LLMService")
        raise HTTPException(status_code=500, detail="Internal server error") from exc

    logger.info(
        "Returning chat response model=%s tokens=%s latency=%.3fs",
        result.model,
        result.tokens_used,
        result.latency,
    )

    return ChatResponse(
        response=result.answer,
        latency=result.latency,
        model=result.model,
        tokens=result.tokens_used,
    )


async def __main__():
    """Entry point for starting the FastAPI application with Uvicorn."""
    uvicorn.run(app, host="localhost", port=8000)
