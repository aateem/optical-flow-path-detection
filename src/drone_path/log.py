from __future__ import annotations

import json
import logging
from typing import Any, Mapping

LOGGER_NAME = "drone_path"
HANDLER_NAME = "drone_path_handler"
DEFAULT_LEVEL = "INFO"


class Logger:
    def __init__(self, logger: logging.Logger) -> None:
        self._logger = logger

    def debug(self, event: str, **fields: Any) -> None:
        self._logger.debug(_format_event(event, fields))

    def info(self, event: str, **fields: Any) -> None:
        self._logger.info(_format_event(event, fields))

    def warning(self, event: str, **fields: Any) -> None:
        self._logger.warning(_format_event(event, fields))

    def error(self, event: str, **fields: Any) -> None:
        self._logger.error(_format_event(event, fields))

    def exception(self, event: str, **fields: Any) -> None:
        self._logger.exception(_format_event(event, fields))


def get_logger(name: str | None = None) -> Logger:
    logger_name = name or LOGGER_NAME
    return Logger(logging.getLogger(logger_name))


def configure_logging(level: str | None = None) -> None:
    numeric_level = _parse_level(level)
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(numeric_level)
    logger.propagate = False

    handler = _get_handler(logger)
    if handler is None:
        handler = logging.StreamHandler()
        handler.set_name(HANDLER_NAME)
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s %(levelname)s %(name)s %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logger.addHandler(handler)

    handler.setLevel(numeric_level)


def _parse_level(level: str | None) -> int:
    if not level:
        return logging.INFO
    normalized = level.strip().upper()
    if normalized.isdigit():
        return int(normalized)
    return logging._nameToLevel.get(normalized, logging.INFO)


def _get_handler(logger: logging.Logger) -> logging.Handler | None:
    for handler in logger.handlers:
        if handler.get_name() == HANDLER_NAME:
            return handler
    return None


def _format_event(event: str, fields: Mapping[str, Any]) -> str:
    if not fields:
        return event
    parts = [event]
    for key, value in fields.items():
        if value is None:
            continue
        parts.append(f"{key}={_format_value(value)}")
    return " ".join(parts)


def _format_value(value: Any) -> str:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, separators=(",", ":"))
    return str(value)
