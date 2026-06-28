from pathlib import Path
from typing import Literal

from pydantic import Field, constr, conint, confloat, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # OpenAI API key for authenticating requests.
    openai_api_key: constr(strip_whitespace=True, min_length=1) = Field(
        ..., env="OPENAI_API_KEY", description="OpenAI API key from environment or .env file"
    )

    # OpenAI model name. Environment variable is OPENAI_MODEL.
    openai_model: constr(strip_whitespace=True, min_length=1) = Field(
        "gpt-3.5-turbo",
        env="OPENAI_MODEL",
        description="OpenAI model name or deployment identifier",
    )

    # Sampling temperature for the LLM. Valid values are between 0.0 and 2.0.
    temperature: confloat(ge=0.0, le=2.0) = Field(
        0.7,
        env="TEMPERATURE",
        description="Temperature for text generation, between 0.0 and 2.0",
    )

    # Maximum token budget for model responses.
    max_tokens: conint(gt=0, le=4096) = Field(
        1500,
        env="MAX_TOKENS",
        description="Maximum number of tokens to generate in a single response",
    )

    # Standard Python logging levels.
    log_level: Literal["CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG", "NOTSET"] = Field(
        "INFO",
        env="LOG_LEVEL",
        description="Logging level used by the application",
    )

    # Application metadata.
    app_name: constr(strip_whitespace=True, min_length=1) = Field(
        "customer-support-ai",
        env="APP_NAME",
        description="Application name used for logging and telemetry",
    )
    app_version: constr(strip_whitespace=True, min_length=1) = Field(
        "1.0.0",
        env="APP_VERSION",
        description="Application version in semantic versioning format",
    )

    # Load environment variables from the repository root .env file.
    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[2] / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        validate_assignment=True,
    )

    @field_validator("log_level", mode="before")
    def normalize_log_level(cls, value: str) -> str:
        """Normalize log level values so case-insensitive names work."""
        return str(value).upper()

    @field_validator("app_version", mode="before")
    def validate_app_version(cls, value: str) -> str:
        """Ensure the application version uses semantic versioning."""
        value_str = str(value).strip()
        if not value_str:
            raise ValueError("APP_VERSION must not be empty")
        if not __import__("re").fullmatch(r"^\d+\.\d+\.\d+(-[A-Za-z0-9.]+)?$", value_str):
            raise ValueError("APP_VERSION must be a semantic version like 1.2.3")
        return value_str


# Singleton instance used across the application.
settings = Settings()
