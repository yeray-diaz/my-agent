"""Structured logging setup (structlog).

Call ``setup_logging()`` once at startup, then get loggers anywhere with::

    import structlog
    log = structlog.get_logger()
    log.info("tool_call", tool="read_file", args={...})

Every event can carry context bound earlier with
``structlog.contextvars.bind_contextvars(...)`` (we bind session, model, and
workspace in the entry point, ``cli.py``).
"""
from __future__ import annotations

import logging
import sys

import structlog


def setup_logging(log_format: str = "console", log_level: str = "INFO") -> None:
    """Configure structlog.

    Args:
        log_format: "console" for readable key-value output,
                    "json" for one JSON object per line (production).
        log_level:  minimum level to emit: DEBUG/INFO/WARNING/ERROR.
    """
    level = getattr(logging, log_level.upper(), logging.INFO)

    processors: list = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.TimeStamper(fmt="iso", key="timestamp"),
        structlog.stdlib.add_log_level,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
    ]

    if log_format == "json":
        processors.append(structlog.processors.JSONRenderer())
    else:
        processors.append(
            structlog.dev.ConsoleRenderer(colors=sys.stdout.isatty())
        )

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=structlog.WriteLoggerFactory(),
        cache_logger_on_first_use=True,
    )