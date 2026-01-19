import logging

import pytest

from drone_path.config import Settings
from drone_path.log import HANDLER_NAME, LOGGER_NAME, configure_logging

pytestmark = pytest.mark.logging


@pytest.fixture(autouse=True)
def reset_logger() -> None:
    logger = logging.getLogger(LOGGER_NAME)
    logger.handlers.clear()
    logger.setLevel(logging.NOTSET)
    logger.propagate = True
    yield
    logger.handlers.clear()
    logger.setLevel(logging.NOTSET)
    logger.propagate = True


def test_configure_logging_defaults_to_info() -> None:
    configure_logging()
    logger = logging.getLogger(LOGGER_NAME)
    assert logger.level == logging.INFO


def test_env_override_sets_debug_level(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRONE_PATH_LOG_LEVEL", "DEBUG")
    settings = Settings()
    configure_logging(settings.log_level)
    logger = logging.getLogger(LOGGER_NAME)
    assert logger.level == logging.DEBUG


def test_configure_logging_is_idempotent() -> None:
    configure_logging("INFO")
    configure_logging("INFO")
    logger = logging.getLogger(LOGGER_NAME)
    handler_names = [handler.get_name() for handler in logger.handlers]
    assert handler_names.count(HANDLER_NAME) == 1
