import logging
import sys
from typing import Optional
from pathlib import Path
from config import LOG_LEVEL, LOG_FORMAT, ACCESS_LOG_FILE, ERROR_LOG_FILE


def setup_logger(
    name: str,
    log_file: Optional[str] = None,
    level: str = None,
    format_string: str = None
) -> logging.Logger:
    """Set up a logger with file and console handlers"""
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level or LOG_LEVEL))

    logger.handlers.clear()

    formatter = logging.Formatter(format_string or LOG_FORMAT)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Get an existing logger by name"""
    return logging.getLogger(name)


def log_exception(logger: logging.Logger, message: str, exc_info: bool = True):
    """Log an exception with full traceback"""
    logger.error(message, exc_info=exc_info)


def configure_app_logging():
    """Configure all application loggers"""
    app_logger = setup_logger(
        'chatsorter',
        log_file='chatsorter.log',
        level=LOG_LEVEL
    )

    access_logger = setup_logger(
        'access',
        log_file=ACCESS_LOG_FILE,
        level='INFO',
        format_string='%(asctime)s - %(message)s'
    )

    error_logger = setup_logger(
        'error',
        log_file=ERROR_LOG_FILE,
        level='ERROR'
    )

    return {
        'app': app_logger,
        'access': access_logger,
        'error': error_logger
    }


class LogContext:

    """Context manager for temporary log level changes"""
    def __init__(self, logger: logging.Logger, level: str):
        self.logger = logger
        self.new_level = getattr(logging, level)
        self.old_level = logger.level

    def __enter__(self):
        self.logger.setLevel(self.new_level)
        return self.logger

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.logger.setLevel(self.old_level)
