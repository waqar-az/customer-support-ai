from logging import getLogger
from pathlib import Path
from typing import Dict

from app.services.logger_service import logger as base_logger


class PromptNotFoundError(FileNotFoundError):
    """Exception raised when a prompt file cannot be found."""


class PromptService:
    """Service for loading prompt files from the app/prompts directory."""

    def __init__(self, prompt_dir: Path | str | None = None) -> None:
        """Initialize the service and validate the prompt directory."""
        self.prompt_dir = (
            Path(prompt_dir).resolve()
            if prompt_dir
            else Path(__file__).resolve().parents[1] / "prompts"
        )
        self.prompt_dir = self.prompt_dir.resolve()
        self.logger = base_logger.getChild("prompt_service")
        self._cache: Dict[Path, str] = {}

        self._validate_prompt_directory()

    def _validate_prompt_directory(self) -> None:
        """Ensure the prompt directory exists and is ready for prompt loading."""
        if not self.prompt_dir.exists():
            self.logger.warning(
                "Prompt directory does not exist, creating: %s", self.prompt_dir
            )
            self.prompt_dir.mkdir(parents=True, exist_ok=True)

        if not self.prompt_dir.is_dir():
            raise NotADirectoryError(
                f"Prompt directory must be a directory: {self.prompt_dir}"
            )

        self.logger.debug("PromptService initialized with directory: %s", self.prompt_dir)

    def _resolve_prompt_path(self, filename: str | Path) -> Path:
        """Resolve the requested filename inside the prompt directory safely."""
        prompt_path = (self.prompt_dir / filename).resolve()
        if self.prompt_dir not in prompt_path.parents and prompt_path != self.prompt_dir:
            raise PromptNotFoundError(
                f"Prompt '{filename}' is outside the prompt directory: {self.prompt_dir}"
            )
        return prompt_path

    def get_prompt(self, filename: str | Path) -> str:
        """Return the contents of a prompt file, loading it from disk if needed."""
        prompt_path = self._resolve_prompt_path(filename)

        if prompt_path in self._cache:
            self.logger.debug("Prompt loaded from cache: %s", prompt_path.name)
            return self._cache[prompt_path]

        if not prompt_path.exists() or not prompt_path.is_file():
            self.logger.error("Prompt file not found: %s", prompt_path)
            raise PromptNotFoundError(
                f"Prompt file '{filename}' does not exist in {self.prompt_dir}"
            )

        prompt_text = prompt_path.read_text(encoding="utf-8")
        self._cache[prompt_path] = prompt_text
        self.logger.info("Loaded prompt file: %s", prompt_path.name)
        return prompt_text

    def reload(self) -> None:
        """Clear the prompt cache so subsequent requests reload prompts from disk."""
        self._cache.clear()
        self.logger.info("Prompt cache cleared; prompts will reload on next request")


prompt_service = PromptService()
__all__ = ["PromptService", "PromptNotFoundError", "prompt_service"]
