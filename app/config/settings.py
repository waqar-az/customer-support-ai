from pathlib import Path

from pydantic import BaseSettings


class Settings(BaseSettings):
    openai_api_key: str
    model_name: str = "gpt-3.5-turbo"

    class Config:
        env_file = Path(__file__).resolve().parents[2] / ".env"
        env_file_encoding = "utf-8"


settings = Settings()
