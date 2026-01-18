from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict


class TelemetryFrame(BaseModel):
    timestamp_sec: float
    lat: float
    lon: float
    h_speed: float
    v_speed: float | None = None
    altitude: float | None = None


class FlowResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    magnitude: float
    angle: float
    feature_count: int
    prev_points: np.ndarray | None = None
    next_points: np.ndarray | None = None
    status: np.ndarray | None = None


class PathPoint(BaseModel):
    timestamp_sec: float
    lat: float
    lon: float
    source: Literal["gps", "predicted"]
    phase: Literal["A", "B"] | None = None
