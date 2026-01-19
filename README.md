# Drone Path Analyser

Drone path prediction script based on the Optical Flow algorithm. Analyzes drone video footage and telemetry data to reconstruct and predict the flight path.

## Installation

Install the project dependencies:

```bash
poetry install
```

## Usage

Run the analysis with:

```bash
poetry run drone-path-analyze
```

Configure behavior via environment variables with the `DRONE_PATH_` prefix:

```bash
DRONE_PATH_SCALE_PERCENTILE=80 poetry run drone-path-analyze
DRONE_PATH_VIDEO_PATH=input/video.mp4 poetry run drone-path-analyze
DRONE_PATH_LOG_LEVEL=DEBUG poetry run drone-path-analyze
```

### Configuration Options

All settings can be configured via environment variables:

- `DRONE_PATH_CALIBRATION_PERIOD_SEC` (default: 60) - Calibration period in seconds
- `DRONE_PATH_TARGET_WIDTH` (default: 960) - Target frame width
- `DRONE_PATH_MIN_FLOW_THRESHOLD` (default: 0.5) - Minimum optical flow threshold
- `DRONE_PATH_MIN_GPS_SPEED` (default: 0.1) - Minimum GPS speed
- `DRONE_PATH_FEATURE_MAX_CORNERS` (default: 1200) - Maximum feature corners
- `DRONE_PATH_FEATURE_QUALITY_LEVEL` (default: 0.01) - Feature quality level
- `DRONE_PATH_FEATURE_MIN_DISTANCE` (default: 7.0) - Minimum feature distance
- `DRONE_PATH_FEATURE_BLOCK_SIZE` (default: 7) - Feature block size
- `DRONE_PATH_LK_WIN_SIZE` (default: 21) - Lucas-Kanade window size
- `DRONE_PATH_LK_MAX_LEVEL` (default: 3) - Lucas-Kanade max pyramid level
- `DRONE_PATH_REFRESH_INTERVAL_FRAMES` (default: 30) - Feature refresh interval
- `DRONE_PATH_MIN_TRACK_COUNT` (default: 100) - Minimum track count
- `DRONE_PATH_SCALE_PERCENTILE` (default: 70) - Scale calibration percentile (50-95)
- `DRONE_PATH_LOG_LEVEL` (default: INFO) - Logging level (DEBUG, INFO, WARNING, ERROR)
- `DRONE_PATH_VIDEO_PATH` (default: input/video1.mp4) - Path to input video
- `DRONE_PATH_TELEMETRY_PATH` (default: input/dji.srt) - Path to telemetry SRT file
- `DRONE_PATH_OUTPUT_DIR` (default: output) - Output directory
- `DRONE_PATH_MAP_FILENAME` (default: map.html) - Output map filename

## Hybrid Visual Odometry (POC): How the math works

This POC reconstructs a drone path by combining **monocular optical flow** (video) with **partial telemetry** (DJI SRT). Monocular video does *not* provide metric scale on its own, so we first **learn a pixels→meters conversion from telemetry**, then switch to **dead reckoning** when GPS (position + speed) is assumed unavailable, while the barometric height `H` remains available. This design follows the intent in `spec/PRD.md` and is specified in detail in `spec/SPEC_ver_1_2.md`.

- **References**: [`spec/PRD.md`](spec/PRD.md), [`spec/SPEC_ver_1_2.md`](spec/SPEC_ver_1_2.md)

### Optical flow building blocks (what we compute per frame)
At a high level we estimate “how many pixels the ground moved” between consecutive frames, robustly:

- **Frame normalization**: Resize to a fixed width (`DRONE_PATH_TARGET_WIDTH`, default 960) to keep runtime predictable while preserving texture.
- **Feature detection**: `cv2.goodFeaturesToTrack` (Shi–Tomasi corners) finds trackable points (high local gradients).
- **Feature tracking**: `cv2.calcOpticalFlowPyrLK` (pyramidal Lucas–Kanade) tracks those points into the next frame.
- **Outlier rejection + robust aggregation**: Discard failed tracks (LK `status`). Compute the **median** displacement over all surviving tracks and turn it into a scalar flow magnitude (`phi_flow`, px/frame).
  - **Why median**: A few bad tracks (motion blur, moving cars/trees, specular highlights) should not dominate the motion estimate. Median is robust, but it also “compresses” multi-modal motion (e.g., parallax), which is a tradeoff.
- **Refresh strategy**: Re-detect features periodically (or when too few tracks remain) to avoid track degeneration over time.
- **Why this OpenCV pipeline (vs deep learning) for a POC**: It’s CPU-only, interpretable, and quick to tune/iterate. The downside is reduced robustness in hard conditions (blur, low texture, rapid yaw) compared to learned estimators.

### Phase A (telemetry-assisted calibration): turning pixels into meters
During an initial calibration window (`DRONE_PATH_CALIBRATION_PERIOD_SEC`, default 60s), we use telemetry as **crutches** to learn scale.

- **Telemetry used (the crutches)**:
  - **GPS horizontal speed** (`V_gps`, m/s) — used to fit scale.
  - **Barometric height** (`H`, m) — used to normalize scale to a reference height and later correct scale when altitude changes.
  - **GPS lat/lon** — in this POC, the “predicted” path in Phase A is intentionally kept aligned with GPS on the map; the real value of Phase A is learning a stable scale before the handover.

- **Scale per sample** (from `spec/SPEC_ver_1_2.md`): we only learn scale when the drone is actually moving and the optical flow is above noise (`V_gps >= DRONE_PATH_MIN_GPS_SPEED`, default 0.1 m/s; `phi_flow >= DRONE_PATH_MIN_FLOW_THRESHOLD`, default 0.5 px/frame).
  - `phi_flow` = optical flow magnitude (px/frame)
  - `FPS` = frames/sec
  - `V_gps` = GPS speed (m/s)

  Then:
  - **Raw scale at the current height**: `K_raw = V_gps / (phi_flow * FPS)` (≈ meters per pixel at the current height)
  - **Reference height**: `H_ref = median(H_samples)`

- **Height normalization (v1.2 idea)**: for a nadir/fixed camera over roughly planar ground, meters-per-pixel grows approximately **linearly with altitude**. So we normalize each sample to the reference height:
  - `K_norm = K_raw * (H_ref / H_sample)`

- **Robust aggregation**: the spec describes using a median; the implementation uses a configurable percentile (`DRONE_PATH_SCALE_PERCENTILE`, default 70) over `K_norm` to reduce the impact of outliers and “optimistic” scale estimates. To avoid unstable near-ground scaling, the current POC ignores calibration samples with missing altitude or very low altitude (currently `< 10m`).

### Phase B (barometric dead reckoning): propagate without GPS
After the handover point (end of calibration window), GPS is treated as unavailable and we dead-reckon forward.

- **Anchor at handover**: we start Phase B exactly at the last known GPS coordinate and integrate relative motion from there.
- **Barometric height reference**: `H_ref` is the median height observed during Phase A.
- **Dynamic scale correction**: at time `t`, read the current barometric height `H_curr` and compute:
  - `ratio_alt = clamp(H_curr, H_min, H_max) / H_ref`
  - This prevents pathological scaling near takeoff/landing or when telemetry glitches (in the current code `H_min` is 10m and the ratio is capped at 5×).

- **Convert flow to speed** (from the spec and current implementation):
  - `V_pred = (phi_flow * FPS) * K_final * ratio_alt`
  - Per-frame distance is then `d = V_pred / FPS = phi_flow * K_final * ratio_alt`

- **Direction / heading estimate (where “VO” enters)**:
  - We estimate a **relative rotation** from the tracked point correspondences via an essential matrix (`cv2.findEssentialMat` + `cv2.recoverPose`) and accumulate it over time.
  - That rotation is used to rotate the forward step `d` into the running local frame before projecting to lat/lon (relative heading changes, not absolute yaw).
  - Tradeoff: the camera intrinsics are approximated (focal length ~ frame width), which is acceptable for a POC but is not a substitute for calibration.

### Assumptions (what must be true for this to work)
These are explicit in `spec/SPEC_ver_1_2.md` and are also implied by how the POC is implemented:

- **Locked gimbal / fixed camera angle**: the camera should be nadir-facing or maintain a stable oblique angle; large pitch/roll/yaw changes will bias flow and rotation estimates.
- **Barometer available after handover**: Phase B requires a usable height measurement to compute `ratio_alt` (per `spec/SPEC_ver_1_2.md`, the explicit `H` tag is the authoritative height). If altitude is missing, the current implementation cannot safely update dead reckoning for that time span.
- **Ground “planar enough” + mostly rigid scene**: the height-based scale correction assumes the dominant motion is camera translation over a roughly planar surface with limited parallax; heavy parallax or many moving objects will degrade accuracy.

### What stakeholders should expect: drift and failure modes
This is intentionally a **POC**, optimized for clarity and a clean handover story rather than full SLAM-grade accuracy. The most important consequence is **accumulated error** after the switch:

- **Accumulated directional error (yaw/heading drift)**:
  - Once GPS is gone, there is no absolute heading correction. Small per-frame rotation bias integrates into a growing heading error, which bends/rotates the path over time.
  - In practice, the Phase B track is best interpreted as a **relative trajectory shape**; absolute direction can drift unless you fuse IMU/compass or add map/loop-closure constraints.

- **Scale/altitude error**:
  - If barometric height drifts or becomes biased, scale drifts with it because `ratio_alt` directly scales meters-per-pixel.
  - The min/max clamps prevent catastrophic blow-ups but can reduce fidelity near ground or in aggressive altitude changes.

- **Optical-flow fragility** (expected for any classical OF pipeline):
  - Low texture, motion blur, rolling shutter, fast yaw, specular surfaces, or large moving objects can corrupt tracks; median aggregation helps but cannot fully remove bias.

- **Projection approximation**:
  - Lat/lon is computed with a local flat-earth approximation anchored at the handover point; this is suitable for small areas but not for long-range geodesic accuracy.

### How to read the output map (`output/map.html`)
- **Red polyline**: predicted path (GPS-pinned in Phase A, dead-reckoned in Phase B).
- **Blue polyline**: telemetry path (GPS).
- **Markers**: Start (green), Handover (orange), End (red).
- **Visualization note**: when both paths are present, the GPS path is intentionally offset by ~1.5m so the two lines don’t perfectly overlap during Phase A.

## Development

### Running tests

```bash
poetry run pytest
```

### Linting and formatting

```bash
poetry run ruff check .
poetry run ruff format .
```

## License

MIT
