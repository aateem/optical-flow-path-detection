from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from drone_path.config import Settings
from drone_path.geo.projector import GeoProjector
from drone_path.models import PathPoint, TelemetryFrame
from drone_path.parsers.srt import parse_srt
from drone_path.vision.odometry import DeadReckoner, ScaleCalibrator
from drone_path.vision.optical_flow import OpticalFlowTracker
from drone_path.visualization.map_renderer import render_map


def _telemetry_index(frames: list[TelemetryFrame]) -> dict[int, TelemetryFrame]:
    return {int(frame.timestamp_sec): frame for frame in frames}


def _gps_points(frames: list[TelemetryFrame], calibration_period: int) -> list[PathPoint]:
    points: list[PathPoint] = []
    for frame in frames:
        phase = "A" if frame.timestamp_sec <= calibration_period else "B"
        points.append(
            PathPoint(
                timestamp_sec=frame.timestamp_sec,
                lat=frame.lat,
                lon=frame.lon,
                source="gps",
                phase=phase,
            )
        )
    return points


def _handover_point(points: list[PathPoint], calibration_period: int) -> PathPoint | None:
    for point in points:
        if point.timestamp_sec >= calibration_period:
            return point
    return points[-1] if points else None


def _resize_frame(frame: np.ndarray, target_width: int) -> np.ndarray:
    height, width = frame.shape[:2]
    if width == target_width:
        return frame
    scale = target_width / float(width)
    target_height = int(height * scale)
    return cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_AREA)


def _simulate_predicted(
    gps_points: list[PathPoint],
    calibration_period: int,
) -> list[PathPoint]:
    rng = np.random.default_rng(7)
    simulated: list[PathPoint] = []
    for point in gps_points:
        if point.timestamp_sec <= calibration_period:
            simulated.append(
                PathPoint(
                    timestamp_sec=point.timestamp_sec,
                    lat=point.lat,
                    lon=point.lon,
                    source="predicted",
                    phase="A",
                )
            )
            continue
        noise_east = float(rng.normal(loc=0.0, scale=1.2))
        noise_north = float(rng.normal(loc=0.0, scale=1.2))
        lat = point.lat + (noise_north / 111_132.0)
        lon = point.lon + (noise_east / (111_132.0 * np.cos(np.radians(point.lat))))
        simulated.append(
            PathPoint(
                timestamp_sec=point.timestamp_sec,
                lat=lat,
                lon=lon,
                source="predicted",
                phase="B",
            )
        )
    return simulated


def main() -> int:
    settings = Settings()
    telemetry_frames = parse_srt(settings.telemetry_path)

    if not telemetry_frames:
        print("Telemetry is missing or could not be parsed.")
        return 1

    gps_points = _gps_points(telemetry_frames, settings.calibration_period_sec)
    handover = _handover_point(gps_points, settings.calibration_period_sec)

    if not settings.video_path.exists():
        predicted_points = _simulate_predicted(gps_points, settings.calibration_period_sec)
        render_map(
            gps_points,
            predicted_points,
            settings.output_dir / settings.map_filename,
            handover_point=handover,
        )
        print("Simulation mode complete.")
        return 0

    cap = cv2.VideoCapture(str(settings.video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    optical_flow = OpticalFlowTracker(settings)
    calibrator = ScaleCalibrator(
        fps=fps,
        min_flow_threshold=settings.min_flow_threshold,
        min_gps_speed=settings.min_gps_speed,
        scale_percentile=settings.scale_percentile,
    )

    telemetry_by_second = _telemetry_index(telemetry_frames)
    predicted_points: list[PathPoint] = []
    last_predicted_second: int | None = None
    dead_reckoner: DeadReckoner | None = None
    projector: GeoProjector | None = None
    scale_final: float | None = None

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        frame = _resize_frame(frame, settings.target_width)
        flow = optical_flow.update(frame)
        timestamp_sec = frame_idx / fps
        phase = "A" if timestamp_sec <= settings.calibration_period_sec else "B"
        current_second = int(timestamp_sec)
        telemetry_frame = telemetry_by_second.get(current_second)

        if phase == "A":
            if telemetry_frame is not None:
                calibrator.update(
                    flow.magnitude, telemetry_frame.h_speed, telemetry_frame.altitude
                )
                if last_predicted_second != current_second:
                    predicted_points.append(
                        PathPoint(
                            timestamp_sec=telemetry_frame.timestamp_sec,
                            lat=telemetry_frame.lat,
                            lon=telemetry_frame.lon,
                            source="predicted",
                            phase="A",
                        )
                    )
                    last_predicted_second = current_second
        else:
            if scale_final is None:
                scale_final = calibrator.final_scale() or 0.0
                h_ref = calibrator.reference_height()
                if h_ref is None:
                    print(
                        "WARNING: No valid height samples collected during calibration. "
                        "Using fallback behavior (ratio=1.0)."
                    )
                    h_ref = 50.0
                height, width = frame.shape[:2]
                dead_reckoner = DeadReckoner(
                    scale=scale_final,
                    fps=fps,
                    min_flow_threshold=settings.min_flow_threshold,
                    frame_width=width,
                    frame_height=height,
                    reference_height=h_ref,
                )
                if handover is not None:
                    projector = GeoProjector(handover.lat, handover.lon)
                    predicted_points.append(
                        PathPoint(
                            timestamp_sec=handover.timestamp_sec,
                            lat=handover.lat,
                            lon=handover.lon,
                            source="predicted",
                            phase="B",
                        )
                    )
                    last_predicted_second = current_second

            if dead_reckoner is not None and projector is not None:
                current_height = (
                    telemetry_frame.altitude if telemetry_frame is not None else None
                )
                result = dead_reckoner.update(flow, current_height)
                if result is None:
                    if frame_idx % int(max(1, fps)) == 0:
                        print(
                            f"WARNING: No altitude data at t={timestamp_sec:.1f}s. "
                            "Halting dead reckoning."
                        )
                else:
                    east_m, north_m = result
                    if last_predicted_second != current_second:
                        lat, lon = projector.local_to_geo(east_m, north_m)
                        predicted_points.append(
                            PathPoint(
                                timestamp_sec=timestamp_sec,
                                lat=lat,
                                lon=lon,
                                source="predicted",
                                phase="B",
                            )
                        )
                        last_predicted_second = current_second

        if frame_idx % int(max(1, fps)) == 0:
            print(
                f"t={timestamp_sec:6.1f}s phase={phase} flow={flow.magnitude:6.3f} "
                f"scale={'n/a' if scale_final is None else f'{scale_final:.4f}'}"
            )

    cap.release()

    if not predicted_points:
        predicted_points = _simulate_predicted(gps_points, settings.calibration_period_sec)

    render_map(
        gps_points,
        predicted_points,
        settings.output_dir / settings.map_filename,
        handover_point=handover,
    )
    print(f"Map saved to {settings.output_dir / settings.map_filename}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
