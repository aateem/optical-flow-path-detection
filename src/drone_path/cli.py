from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from drone_path.config import Settings
from drone_path.runner import run


def _default_text(field_name: str) -> str:
    default = Settings.model_fields[field_name].default
    if isinstance(default, Path):
        return str(default)
    return str(default)


def _help(text: str, field_name: str) -> str:
    env_name = f"DRONE_PATH_{field_name.upper()}"
    default = _default_text(field_name)
    return f"{text} Env: {env_name}. Default: {default}."


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="drone-path-analyze",
        description=(
            "Drone path prediction from video + telemetry. "
            "CLI flags override env vars; env vars override built-in defaults."
        ),
        epilog=(
            "Examples:\n"
            "  drone-path-analyze --video-path input/video.mp4 "
            "--telemetry-path input/dji.srt\n"
            "  drone-path-analyze --print-config\n"
            "  DRONE_PATH_LOG_LEVEL=DEBUG drone-path-analyze\n"
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )

    parser.add_argument(
        "--print-config",
        action="store_true",
        help="Print the resolved config (after env + CLI merge) and exit.",
    )

    io_group = parser.add_argument_group("Input/output")
    io_group.add_argument(
        "--video-path",
        type=str,
        default=None,
        metavar="PATH",
        help=_help(
            "Input video path. If missing, runs simulation mode from telemetry.",
            "video_path",
        ),
    )
    io_group.add_argument(
        "--telemetry-path",
        type=str,
        default=None,
        metavar="PATH",
        help=_help(
            "DJI SRT telemetry file path. If missing or unreadable, analysis exits.",
            "telemetry_path",
        ),
    )
    io_group.add_argument(
        "--output-dir",
        type=str,
        default=None,
        metavar="DIR",
        help=_help(
            "Directory where the output map is written.",
            "output_dir",
        ),
    )
    io_group.add_argument(
        "--map-filename",
        type=str,
        default=None,
        metavar="NAME",
        help=_help(
            "Output HTML filename (inside output dir).",
            "map_filename",
        ),
    )

    logging_group = parser.add_argument_group("Logging")
    logging_group.add_argument(
        "--log-level",
        type=str,
        default=None,
        metavar="LEVEL",
        help=_help(
            "Logging level (DEBUG, INFO, WARNING, ERROR, or numeric).",
            "log_level",
        ),
    )

    calibration_group = parser.add_argument_group("Calibration (Phase A)")
    calibration_group.add_argument(
        "--calibration-period-sec",
        type=int,
        default=None,
        metavar="SEC",
        help=_help(
            "Duration in seconds to learn scale from telemetry.",
            "calibration_period_sec",
        ),
    )
    calibration_group.add_argument(
        "--min-flow-threshold",
        type=float,
        default=None,
        metavar="PX",
        help=_help(
            "Minimum optical flow magnitude (px/frame) for scale samples.",
            "min_flow_threshold",
        ),
    )
    calibration_group.add_argument(
        "--min-gps-speed",
        type=float,
        default=None,
        metavar="MPS",
        help=_help(
            "Minimum GPS horizontal speed (m/s) for scale samples.",
            "min_gps_speed",
        ),
    )
    calibration_group.add_argument(
        "--scale-percentile",
        type=int,
        default=None,
        metavar="P",
        help=_help(
            "Percentile over scale samples for robust final scale (50-95).",
            "scale_percentile",
        ),
    )

    flow_group = parser.add_argument_group("Optical flow tracking")
    flow_group.add_argument(
        "--target-width",
        type=int,
        default=None,
        metavar="PX",
        help=_help(
            "Resize frames to this width to control runtime; height scales.",
            "target_width",
        ),
    )
    flow_group.add_argument(
        "--feature-max-corners",
        type=int,
        default=None,
        metavar="N",
        help=_help(
            "Max Shi-Tomasi corners to track per refresh.",
            "feature_max_corners",
        ),
    )
    flow_group.add_argument(
        "--feature-quality-level",
        type=float,
        default=None,
        metavar="Q",
        help=_help(
            "Shi-Tomasi quality level (0-1).",
            "feature_quality_level",
        ),
    )
    flow_group.add_argument(
        "--feature-min-distance",
        type=float,
        default=None,
        metavar="PX",
        help=_help(
            "Minimum pixel distance between detected features.",
            "feature_min_distance",
        ),
    )
    flow_group.add_argument(
        "--feature-block-size",
        type=int,
        default=None,
        metavar="PX",
        help=_help(
            "Block size used for corner detection.",
            "feature_block_size",
        ),
    )
    flow_group.add_argument(
        "--lk-win-size",
        type=int,
        default=None,
        metavar="PX",
        help=_help(
            "Lucas-Kanade window size in pixels.",
            "lk_win_size",
        ),
    )
    flow_group.add_argument(
        "--lk-max-level",
        type=int,
        default=None,
        metavar="N",
        help=_help(
            "Lucas-Kanade pyramid max level.",
            "lk_max_level",
        ),
    )
    flow_group.add_argument(
        "--refresh-interval-frames",
        type=int,
        default=None,
        metavar="N",
        help=_help(
            "Force feature refresh every N frames.",
            "refresh_interval_frames",
        ),
    )
    flow_group.add_argument(
        "--min-track-count",
        type=int,
        default=None,
        metavar="N",
        help=_help(
            "Refresh features early if fewer than this count remain.",
            "min_track_count",
        ),
    )

    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    return parser.parse_args(argv)


def settings_from_args(args: argparse.Namespace) -> Settings:
    overrides = {
        key: value
        for key, value in vars(args).items()
        if value is not None
    }
    overrides.pop("print_config", None)
    return Settings(**overrides)


def _print_validation_error(exc: ValidationError) -> None:
    print("Configuration error:", file=sys.stderr)
    for err in exc.errors():
        loc = ".".join(str(item) for item in err.get("loc", []))
        msg = err.get("msg", "Invalid value")
        if loc:
            print(f"  {loc}: {msg}", file=sys.stderr)
        else:
            print(f"  {msg}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        settings = settings_from_args(args)
    except ValidationError as exc:
        _print_validation_error(exc)
        return 2

    if args.print_config:
        payload = settings.model_dump(mode="json")
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    return run(settings)
