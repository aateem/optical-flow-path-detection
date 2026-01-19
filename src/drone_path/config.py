from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    calibration_period_sec: int = Field(default=60, ge=1)
    target_width: int = Field(default=960, ge=320)
    min_flow_threshold: float = Field(default=0.5, ge=0.0)
    min_gps_speed: float = Field(default=0.1, ge=0.0)
    feature_max_corners: int = Field(default=1200, ge=100)
    feature_quality_level: float = Field(default=0.01, gt=0.0, lt=1.0)
    feature_min_distance: float = Field(default=7.0, ge=0.0)
    feature_block_size: int = Field(default=7, ge=1)
    lk_win_size: int = Field(default=21, ge=5)
    lk_max_level: int = Field(default=3, ge=0)
    refresh_interval_frames: int = Field(default=30, ge=1)
    min_track_count: int = Field(default=100, ge=1)
    scale_percentile: int = Field(default=70, ge=50, le=95)
    log_level: str = Field(default="INFO")
    video_path: Path = Field(default=Path("input/video1.mp4"))
    telemetry_path: Path = Field(default=Path("input/dji.srt"))
    output_dir: Path = Field(default=Path("output"))
    map_filename: str = Field(default="map.html")

    model_config = SettingsConfigDict(env_prefix="DRONE_PATH_", extra="ignore")
