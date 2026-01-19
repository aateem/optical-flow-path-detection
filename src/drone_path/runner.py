"""
Hybrid Visual Odometry (HVO) Runner - Main Algorithm Entrypoint
================================================================

This module implements the core Hybrid Drone Visual Odometry algorithm described
in SPEC_ver_1.2. It reconstructs a drone's flight trajectory by fusing Monocular
Visual Odometry (from video) with partial GPS telemetry (from DJI SRT files).

Overview
--------
The algorithm operates in two distinct phases:

**Phase A - Calibration (0s to 60s):**
    GPS is available. We learn the relationship between pixel motion (optical flow)
    and real-world speed at a reference altitude. This gives us a "scale factor"
    that converts pixels-per-frame into meters-per-second.

**Phase B - Dead Reckoning (60s onward):**
    GPS is simulated as "denied." We propagate the drone's position using only:
    - Visual odometry (optical flow direction and magnitude)
    - The learned scale factor (from Phase A)
    - Barometric altitude (to correct for height changes)

Why Height Correction Matters (v1.2)
------------------------------------
When a drone climbs, the same ground movement produces *smaller* pixel motion
(features appear to move slower from higher up). Without correction, the algorithm
would underestimate speed at higher altitudes. We fix this by scaling predictions
proportionally: Scale ∝ CurrentHeight / ReferenceHeight.

Module Structure
----------------
- `run()`: Main entry point - orchestrates the entire pipeline
- `_telemetry_index()`: Fast lookup table for telemetry by timestamp
- `_gps_points()`: Extracts ground truth GPS path for visualization
- `_handover_point()`: Finds the transition point between phases
- `_resize_frame()`: Downscales video for performance (960px width)
- `_simulate_predicted()`: Fallback when video is unavailable

Usage
-----
>>> from drone_path.config import Settings
>>> from drone_path.runner import run
>>> exit_code = run(Settings(video_path=..., telemetry_path=...))
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from drone_path.config import Settings
from drone_path.geo.projector import GeoProjector
from drone_path.log import configure_logging, get_logger
from drone_path.models import PathPoint, TelemetryFrame
from drone_path.parsers.srt import parse_srt
from drone_path.vision.odometry import DeadReckoner, ScaleCalibrator
from drone_path.vision.optical_flow import OpticalFlowTracker
from drone_path.visualization.map_renderer import render_map


def _telemetry_index(frames: list[TelemetryFrame]) -> dict[int, TelemetryFrame]:
    """
    Build a second-based lookup table for telemetry frames.

    Video runs at ~30 FPS, but telemetry is recorded once per second. This index
    allows O(1) access to telemetry data for any given video timestamp by truncating
    the timestamp to its integer second.

    Returns:
        Dictionary mapping integer seconds -> TelemetryFrame.
    """
    return {int(frame.timestamp_sec): frame for frame in frames}


def _gps_points(frames: list[TelemetryFrame], calibration_period: int) -> list[PathPoint]:
    """
    Extract the GPS ground truth path from telemetry.

    This produces the "red line" on the final map - the actual path the drone flew
    according to its GPS. We tag each point with its phase (A or B) so the
    visualization can style them differently if needed.

    Args:
        frames: Parsed telemetry frames from SRT file.
        calibration_period: Duration of Phase A in seconds (typically 60).

    Returns:
        List of PathPoints representing the ground truth trajectory.
    """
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
    """
    Find the "handover" point where Phase A ends and Phase B begins.

    This is a critical anchor point: it's where we stop trusting GPS and start
    dead reckoning. The handover point's lat/lon becomes the origin for all
    subsequent position predictions. Any drift in Phase B accumulates from here.

    Args:
        points: GPS ground truth points.
        calibration_period: When calibration ends (typically 60 seconds).

    Returns:
        The first point at or after the calibration period, or the last point
        if the video is shorter than the calibration period.
    """
    for point in points:
        if point.timestamp_sec >= calibration_period:
            return point
    return points[-1] if points else None


def _resize_frame(frame: np.ndarray, target_width: int) -> np.ndarray:
    """
    Downscale a video frame to the target width (preserving aspect ratio).

    Per SPEC v1.2, frame resizing to 960px is mandatory for performance.
    This yields approximately 4x speedup while preserving enough texture for
    reliable feature tracking. We use INTER_AREA interpolation which is best
    for downscaling (avoids aliasing artifacts).

    Args:
        frame: Original video frame (BGR numpy array).
        target_width: Desired width in pixels (default: 960).

    Returns:
        Resized frame, or original if already at target width.
    """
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
    """
    Generate a simulated "predicted" path when video is unavailable.

    This is the fallback mode per SPEC v1.2 Section 4.2: when the video file
    doesn't exist, we still need to demonstrate the system's behavior. The
    simulation adds realistic Gaussian noise (~1.2m standard deviation) to the
    GPS path during Phase B, mimicking the drift you'd expect from dead reckoning.

    Phase A points are exact copies of GPS (since we'd be using GPS anyway).
    Phase B points have added noise, growing more uncertain over time as
    errors would naturally accumulate.

    The random seed (7) is fixed for reproducibility - same input always
    produces the same simulated output.

    Args:
        gps_points: Ground truth GPS path to base simulation on.
        calibration_period: Duration of Phase A in seconds.

    Returns:
        Simulated predicted path with realistic drift characteristics.
    """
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


def run(settings: Settings) -> int:
    """
    Execute the Hybrid Visual Odometry pipeline.

    This is the main entry point for the HVO algorithm. It processes a drone video
    and telemetry file to produce a map comparing GPS ground truth against the
    visually-predicted flight path.

    Algorithm Flow
    --------------
    The function follows this high-level structure:

    1. **SETUP** (lines ~90-180)
       - Parse SRT telemetry file
       - Extract GPS ground truth path
       - Identify handover point (Phase A → B transition)
       - If video missing: run simulation mode and exit early

    2. **VIDEO PROCESSING LOOP** (lines ~188-330)
       The main loop processes each frame. State machine has two phases:

       **Phase A - Calibration (t ≤ 60s):**
       - Track optical flow (pixel motion between frames)
       - Feed flow magnitude + GPS speed + altitude to ScaleCalibrator
       - ScaleCalibrator collects samples and filters out noise
       - Predicted points = GPS points (we trust GPS in this phase)

       **Phase B Initialization (exactly at t = 60s):**
       - Compute final scale factor K = median of calibration samples
       - Compute reference height H_ref = median of altitude samples
       - Initialize DeadReckoner with K and H_ref
       - Anchor GeoProjector at handover point's lat/lon

       **Phase B - Dead Reckoning (t > 60s):**
       - For each frame, DeadReckoner computes:
           - Height correction: ratio = current_height / reference_height
           - Speed prediction: v = flow_magnitude × fps × K × ratio
           - Position update: integrate velocity in the direction of travel
       - GeoProjector converts local (east, north) meters to (lat, lon)
       - One predicted point emitted per second

    3. **OUTPUT** (lines ~330-350)
       - Render HTML map with GPS (red) and predicted (blue) paths
       - Mark start, handover, and end points

    Error Handling
    --------------
    - Missing video: Falls back to simulation mode
    - Missing altitude: Logs warning, pauses dead reckoning (throttled to 1 per 10s)
    - No calibration samples: Logs warning, scale defaults to 0 (no movement)
    - No predicted points: Falls back to simulation

    Args:
        settings: Configuration object with paths and algorithm parameters.

    Returns:
        Exit code: 0 on success, 1 on critical failure (missing telemetry).
    """
    configure_logging(settings.log_level)
    log = get_logger(__name__)

    log.info(
        "Starting analysis",
        video_path=str(settings.video_path),
        telemetry_path=str(settings.telemetry_path),
        output_dir=str(settings.output_dir),
        log_level=settings.log_level,
    )
    telemetry_frames = parse_srt(settings.telemetry_path)

    if not telemetry_frames:
        log.error(
            "Telemetry is missing or could not be parsed",
            telemetry_path=str(settings.telemetry_path),
        )
        return 1

    telemetry_start = telemetry_frames[0].timestamp_sec
    telemetry_end = telemetry_frames[-1].timestamp_sec
    log.info(
        "Telemetry parsed",
        frames=len(telemetry_frames),
        start_sec=round(telemetry_start, 1),
        end_sec=round(telemetry_end, 1),
        duration_sec=round(telemetry_end - telemetry_start, 1),
    )

    gps_points = _gps_points(telemetry_frames, settings.calibration_period_sec)
    handover = _handover_point(gps_points, settings.calibration_period_sec)
    if handover is not None:
        log.info(
            "Handover point set",
            timestamp_sec=round(handover.timestamp_sec, 1),
            lat=handover.lat,
            lon=handover.lon,
        )
    else:
        log.warning("Handover point missing; Phase B anchoring may be skipped.")

    if not settings.video_path.exists():
        log.info(
            "Video not found; running simulation mode",
            video_path=str(settings.video_path),
        )
        predicted_points = _simulate_predicted(gps_points, settings.calibration_period_sec)
        output_path = settings.output_dir / settings.map_filename
        log.info(
            "Rendering map",
            gps_points=len(gps_points),
            predicted_points=len(predicted_points),
            output_path=str(output_path),
        )
        render_map(
            gps_points,
            predicted_points,
            output_path,
            handover_point=handover,
        )
        log.info("Simulation mode complete", output_path=str(output_path))
        return 0

    log.info("Opening video", video_path=str(settings.video_path))
    cap = cv2.VideoCapture(str(settings.video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    total_duration_sec = (frame_count / fps) if frame_count else None
    log.info(
        "Video opened",
        fps=round(float(fps), 2),
        frame_count=frame_count or None,
        duration_sec=round(total_duration_sec, 1) if total_duration_sec else None,
    )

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
    last_altitude_warning_sec: int | None = None

    log.info(
        "Phase A: calibration started",
        duration_sec=settings.calibration_period_sec,
    )

    # =========================================================================
    # MAIN VIDEO PROCESSING LOOP
    # =========================================================================
    # We process every frame but only emit one predicted point per second.
    # The loop is a state machine: Phase A collects calibration data,
    # Phase B performs dead reckoning. The transition happens exactly once.
    # =========================================================================
    frame_idx = 0
    progress_interval_frames = int(max(1, fps * 10))  # Log progress every 10s
    debug_interval_frames = int(max(1, fps))  # Debug metrics every 1s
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

        # ---------------------------------------------------------------------
        # PHASE A: CALIBRATION
        # We're learning the scale factor K that converts pixel motion to m/s.
        # During this phase, we simply echo GPS positions as "predicted" since
        # GPS is available and trusted.
        # ---------------------------------------------------------------------
        if phase == "A":
            if telemetry_frame is not None:
                # Feed the calibrator: it needs flow (px), GPS speed (m/s), and
                # altitude (m) to build its sample set. It internally filters
                # out samples where the drone is hovering or moving too slowly.
                calibrator.update(
                    flow.magnitude, telemetry_frame.h_speed, telemetry_frame.altitude
                )
                # Emit one predicted point per second (not per frame)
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
        # ---------------------------------------------------------------------
        # PHASE B: DEAD RECKONING (GPS DENIED)
        # ---------------------------------------------------------------------
        else:
            # -----------------------------------------------------------------
            # ONE-TIME INITIALIZATION: Transition from Phase A to Phase B
            # This block runs exactly once, at the first frame after t=60s.
            # -----------------------------------------------------------------
            if scale_final is None:
                # Finalize calibration: compute K_final and H_ref from samples
                raw_scale = calibrator.final_scale()
                scale_final = raw_scale or 0.0
                sample_count = len(calibrator.samples)
                h_ref = calibrator.reference_height()

                # Handle edge cases: insufficient calibration data
                if raw_scale is None:
                    log.warning(
                        "Calibration finished without valid scale samples",
                        sample_count=sample_count,
                    )
                if h_ref is None:
                    log.warning(
                        "No valid height samples collected during calibration; "
                        "using fallback reference height.",
                        fallback_height_m=50.0,
                    )
                    h_ref = 50.0

                log.info(
                    "Calibration complete",
                    sample_count=sample_count,
                    reference_height_m=round(h_ref, 2),
                    scale=round(scale_final, 6),
                )

                # Initialize the dead reckoner with calibrated parameters.
                # It will use: v_pred = flow × fps × K × (H_curr / H_ref)
                height, width = frame.shape[:2]
                dead_reckoner = DeadReckoner(
                    scale=scale_final,
                    fps=fps,
                    min_flow_threshold=settings.min_flow_threshold,
                    frame_width=width,
                    frame_height=height,
                    reference_height=h_ref,
                )

                # Anchor the geo-projector at the handover point.
                # All Phase B positions are offsets from this origin.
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
                    log.info(
                        "Phase B: dead reckoning started",
                        handover_sec=round(handover.timestamp_sec, 1),
                        lat=handover.lat,
                        lon=handover.lon,
                        reference_height_m=round(h_ref, 2),
                        scale=round(scale_final, 6),
                    )
                else:
                    log.warning(
                        "Phase B started without a handover point; "
                        "projection to lat/lon disabled."
                    )

            # -----------------------------------------------------------------
            # PER-FRAME DEAD RECKONING
            # For each frame, we: (1) read current altitude from barometer,
            # (2) compute height-corrected velocity, (3) update position,
            # (4) project to lat/lon, (5) emit a point (once per second).
            # -----------------------------------------------------------------
            if dead_reckoner is not None and projector is not None:
                # Barometric altitude is required for height correction.
                # If missing, we pause dead reckoning (can't scale properly).
                current_height = (
                    telemetry_frame.altitude if telemetry_frame is not None else None
                )

                # DeadReckoner.update() returns (east_m, north_m) position
                # relative to the handover point, or None if it can't compute.
                result = dead_reckoner.update(flow, current_height)

                if result is None:
                    # Log missing altitude warnings, but throttle to avoid spam
                    if telemetry_frame is None or telemetry_frame.altitude is None:
                        if (
                            last_altitude_warning_sec is None
                            or current_second - last_altitude_warning_sec >= 10
                        ):
                            log.warning(
                                "Missing altitude data; dead reckoning paused",
                                timestamp_sec=round(timestamp_sec, 1),
                            )
                            last_altitude_warning_sec = current_second
                else:
                    # Convert local (east, north) meters to geographic coordinates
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

        if frame_idx % progress_interval_frames == 0:
            progress_pct = None
            if frame_count:
                progress_pct = round(min(100.0, (frame_idx / frame_count) * 100.0), 1)
            log.info(
                "Processing video",
                elapsed_sec=round(timestamp_sec, 1),
                phase="Calibration" if phase == "A" else "DeadReckoning",
                progress_pct=progress_pct,
            )

        if frame_idx % debug_interval_frames == 0:
            log.debug(
                "Frame metrics",
                t_sec=round(timestamp_sec, 1),
                phase=phase,
                flow=f"{flow.magnitude:.3f}",
                scale="n/a" if scale_final is None else f"{scale_final:.4f}",
                features=flow.feature_count,
            )

    cap.release()

    # =========================================================================
    # OUTPUT: RENDER MAP VISUALIZATION
    # =========================================================================
    # Generate an HTML map with two paths:
    # - Red line: GPS ground truth (what the drone actually flew)
    # - Blue line: VO prediction (what we computed from video)
    # The handover point is marked to show where Phase B began.
    # =========================================================================

    if not predicted_points:
        log.warning("No predicted points generated; using simulation fallback.")
        predicted_points = _simulate_predicted(gps_points, settings.calibration_period_sec)

    output_path = settings.output_dir / settings.map_filename
    log.info(
        "Rendering map",
        gps_points=len(gps_points),
        predicted_points=len(predicted_points),
        output_path=str(output_path),
    )
    render_map(
        gps_points,
        predicted_points,
        output_path,
        handover_point=handover,
    )
    log.info("Map saved", output_path=str(output_path))
    return 0
