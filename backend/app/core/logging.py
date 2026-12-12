import logging
import re
from typing import Pattern

_REDACT_PATTERNS: list[tuple[Pattern[str], str]] = [
    (re.compile(r"Bearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE), "Bearer [REDACTED]"),
    (re.compile(r"(api[_-]?key|token|secret|password)\s*[=:]\s*['\"]?[^\s'\"]+", re.IGNORECASE), r"\1=[REDACTED]"),
    (re.compile(r"sk-[A-Za-z0-9\-_]{12,}"), "sk-[REDACTED]"),
    (re.compile(r"AIza[0-9A-Za-z\-_]{20,}"), "AIza[REDACTED]"),
    (re.compile(r"postgresql(?:\+\w+)?://[^@]+@"), "postgresql://[REDACTED]@"),
]


class SecretRedactingFilter(logging.Filter):
    """Sanitize log records so API keys, tokens, and credentials are never logged."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_secrets(arg) if isinstance(arg, str) else arg for arg in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: redact_secrets(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        return True


def redact_secrets(text: str) -> str:
    """Replace common secret and credential patterns with [REDACTED]."""
    sanitized = text
    for pattern, replacement in _REDACT_PATTERNS:
        sanitized = pattern.sub(replacement, sanitized)
    return sanitized


def configure_logging(level: str = "INFO") -> None:
    """Configure application-wide safe structured logging."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)

    if not root_logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )
        handler.setFormatter(formatter)
        handler.addFilter(SecretRedactingFilter())
        root_logger.addHandler(handler)
    else:
        for handler in root_logger.handlers:
            if not any(isinstance(f, SecretRedactingFilter) for f in handler.filters):
                handler.addFilter(SecretRedactingFilter())


def get_logger(name: str) -> logging.Logger:
    """Return a module logger protected by secret redaction."""
    return logging.getLogger(name)
