import pytest

from drone_path.cli import build_parser, parse_args, settings_from_args


def test_cli_env_used_when_no_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRONE_PATH_LOG_LEVEL", "DEBUG")
    args = parse_args([])
    settings = settings_from_args(args)
    assert settings.log_level == "DEBUG"


def test_cli_overrides_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRONE_PATH_LOG_LEVEL", "DEBUG")
    args = parse_args(["--log-level", "WARNING"])
    settings = settings_from_args(args)
    assert settings.log_level == "WARNING"


def test_help_contains_groups_and_flags() -> None:
    help_text = build_parser().format_help()
    assert "Input/output" in help_text
    assert "Calibration (Phase A)" in help_text
    assert "Optical flow tracking" in help_text
    assert "--telemetry-path" in help_text
    assert "--scale-percentile" in help_text
