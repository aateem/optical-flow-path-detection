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
- `DRONE_PATH_VIDEO_PATH` (default: input/video1.mp4) - Path to input video
- `DRONE_PATH_TELEMETRY_PATH` (default: input/dji.srt) - Path to telemetry SRT file
- `DRONE_PATH_OUTPUT_DIR` (default: output) - Output directory
- `DRONE_PATH_MAP_FILENAME` (default: map.html) - Output map filename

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
