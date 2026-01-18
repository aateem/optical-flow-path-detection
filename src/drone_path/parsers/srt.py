from __future__ import annotations

from pathlib import Path
import re

from drone_path.models import TelemetryFrame

TIME_RE = re.compile(r"(\d{2}):(\d{2}):(\d{2}),(\d{3})")
GPS_RE = re.compile(r"GPS \(([^)]+)\)")
HS_RE = re.compile(r"H\.S ([\-\d.]+)m/s")
VS_RE = re.compile(r"V\.S ([\-\d.]+)m/s")
H_RE = re.compile(r"(?<!\.)H ([\-\d.]+)m")


def _timestamp_to_seconds(line: str) -> float | None:
    match = TIME_RE.search(line)
    if not match:
        return None
    hours, minutes, seconds, millis = (int(value) for value in match.groups())
    return hours * 3600 + minutes * 60 + seconds + millis / 1000.0


def _assign_lat_lon(first: float, second: float) -> tuple[float, float]:
    if abs(first) > 90 and abs(second) <= 90:
        return second, first
    if abs(second) > 90 and abs(first) <= 90:
        return first, second
    if abs(first) >= abs(second):
        return first, second
    return second, first


def parse_srt(path: Path) -> list[TelemetryFrame]:
    if not path.exists():
        return []

    lines = path.read_text(errors="ignore").splitlines()
    frames: list[TelemetryFrame] = []
    idx = 0

    while idx < len(lines):
        line = lines[idx].strip()
        if "-->" not in line:
            idx += 1
            continue

        timestamp_sec = _timestamp_to_seconds(line)
        data_line = ""
        next_idx = idx + 1
        while next_idx < len(lines) and not lines[next_idx].strip():
            next_idx += 1
        if next_idx < len(lines):
            data_line = lines[next_idx].strip()

        gps_match = GPS_RE.search(data_line)
        hs_match = HS_RE.search(data_line)

        if gps_match and hs_match and timestamp_sec is not None:
            values = [float(value.strip()) for value in gps_match.group(1).split(",")]
            if len(values) >= 2:
                lat, lon = _assign_lat_lon(values[0], values[1])
                altitude = values[2] if len(values) > 2 else None
                v_speed_match = VS_RE.search(data_line)
                v_speed = float(v_speed_match.group(1)) if v_speed_match else None
                height_match = H_RE.search(data_line)
                height = float(height_match.group(1)) if height_match else None
                frames.append(
                    TelemetryFrame(
                        timestamp_sec=timestamp_sec,
                        lat=lat,
                        lon=lon,
                        h_speed=float(hs_match.group(1)),
                        v_speed=v_speed,
                        altitude=height or altitude,
                    )
                )

        idx = next_idx + 1

    return frames
