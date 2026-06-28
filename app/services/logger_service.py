from logging import Formatter, StreamHandler, Logger, getLogger
from logging.handlers import RotatingFileHandler
from pathlib import Path

from app.config.settings import settings


# Define the log directory and the application log file path.
log_directory = Path("logs")
log_directory.mkdir(parents=True, exist_ok=True)
log_file_path = log_directory / "app.log"


# Create a reusable logger instance for the entire application.
logger: Logger = getLogger("customer_support_ai")
logger.setLevel(settings.log_level)
logger.propagate = False


# Common log formatter with timestamp and level.
formatter = Formatter(
    fmt="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


# Console handler for stdout logging.
console_handler = StreamHandler()
console_handler.setLevel(settings.log_level)
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)


# File handler for persistent logs in logs/app.log.
file_handler = RotatingFileHandler(
    filename=log_file_path,
    maxBytes=10 * 1024 * 1024,
    backupCount=5,
    encoding="utf-8",
)
file_handler.setLevel(settings.log_level)
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)
