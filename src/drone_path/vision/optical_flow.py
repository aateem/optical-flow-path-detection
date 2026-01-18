from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from drone_path.config import Settings
from drone_path.models import FlowResult


class FlowState(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    prev_gray: np.ndarray | None = None
    prev_points: np.ndarray | None = None
    frame_idx: int = Field(default=0, ge=0)


class OpticalFlowTracker:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._state = FlowState()
        self._feature_params: dict[str, Any] = {
            "maxCorners": settings.feature_max_corners,
            "qualityLevel": settings.feature_quality_level,
            "minDistance": settings.feature_min_distance,
            "blockSize": settings.feature_block_size,
        }
        self._lk_params: dict[str, Any] = {
            "winSize": (settings.lk_win_size, settings.lk_win_size),
            "maxLevel": settings.lk_max_level,
            "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        }

    def _detect_features(self, gray: np.ndarray) -> np.ndarray | None:
        return cv2.goodFeaturesToTrack(gray, mask=None, **self._feature_params)

    def _should_refresh(self, point_count: int) -> bool:
        if self._state.frame_idx % self._settings.refresh_interval_frames == 0:
            return True
        return point_count < self._settings.min_track_count

    def update(self, frame_bgr: np.ndarray) -> FlowResult:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        state = self._state
        state.frame_idx += 1

        if state.prev_gray is None:
            state.prev_gray = gray
            state.prev_points = self._detect_features(gray)
            return FlowResult(magnitude=0.0, angle=0.0, feature_count=0)

        if state.prev_points is None or self._should_refresh(len(state.prev_points)):
            state.prev_points = self._detect_features(state.prev_gray)

        if state.prev_points is None:
            state.prev_gray = gray
            return FlowResult(magnitude=0.0, angle=0.0, feature_count=0)

        next_points, status, _ = cv2.calcOpticalFlowPyrLK(
            state.prev_gray,
            gray,
            state.prev_points,
            None,
            **self._lk_params,
        )

        if next_points is None or status is None:
            state.prev_gray = gray
            state.prev_points = self._detect_features(gray)
            return FlowResult(magnitude=0.0, angle=0.0, feature_count=0)

        good_mask = status.reshape(-1) == 1
        prev_good = state.prev_points[good_mask]
        next_good = next_points[good_mask]

        if prev_good.size == 0 or next_good.size == 0:
            state.prev_gray = gray
            state.prev_points = self._detect_features(gray)
            return FlowResult(magnitude=0.0, angle=0.0, feature_count=0)

        flow = next_good - prev_good
        dx = np.median(flow[:, 0, 0])
        dy = np.median(flow[:, 0, 1])
        magnitude = float(np.hypot(dx, dy))
        angle = float(np.arctan2(dy, dx))

        state.prev_gray = gray
        state.prev_points = next_good.reshape(-1, 1, 2)

        return FlowResult(
            magnitude=magnitude,
            angle=angle,
            feature_count=int(next_good.shape[0]),
            prev_points=prev_good.reshape(-1, 2),
            next_points=next_good.reshape(-1, 2),
            status=status,
        )
