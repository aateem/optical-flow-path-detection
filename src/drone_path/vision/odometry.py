from __future__ import annotations

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from drone_path.models import FlowResult


class ScaleCalibrator(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    fps: float
    min_flow_threshold: float
    min_gps_speed: float
    samples: list[tuple[float, float]] = Field(default_factory=list)  # (scale, height) pairs

    def update(
        self, flow_magnitude: float, gps_speed: float, height: float | None = None
    ) -> float | None:
        if self.fps <= 0:
            return None
        if gps_speed < self.min_gps_speed or flow_magnitude < self.min_flow_threshold:
            return None
        if height is None or height < 10.0:
            return None
        
        # Compute raw scale at current height
        scale = gps_speed / (flow_magnitude * self.fps)
        self.samples.append((scale, height))
        return scale

    def final_scale(self) -> float | None:
        """Returns scale normalized to reference height using 75th percentile."""
        if not self.samples:
            return None
        
        h_ref = self.reference_height()
        if h_ref is None:
            # Fallback: no height normalization, use 75th percentile
            return float(np.percentile([s for s, h in self.samples], 75))
        
        # Normalize all scale samples to reference height
        # K_normalized = K_raw × (H_ref / H_sample)
        normalized_scales = [scale * (h_ref / height) for scale, height in self.samples]
        # Use 75th percentile instead of median to bias towards larger scales
        return float(np.percentile(normalized_scales, 75))

    def reference_height(self) -> float | None:
        if not self.samples:
            return None
        heights = [height for _, height in self.samples]
        return float(np.median(heights))


MIN_ALTITUDE_CLAMP = 10.0  # Clamp very low/negative altitudes to reasonable minimum
MAX_ALTITUDE_RATIO = 5.0  # Allow significant altitude changes (up to 5x reference height)
USE_HEIGHT_CORRECTION = True  # Enable height correction for real altitude changes


class DeadReckoner(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    scale: float
    fps: float
    min_flow_threshold: float
    frame_width: int
    frame_height: int
    reference_height: float
    position: np.ndarray = Field(default_factory=lambda: np.array([0.0, 0.0]))
    rotation: np.ndarray = Field(default_factory=lambda: np.eye(3))
    camera_matrix: np.ndarray | None = None

    def model_post_init(self, __context: object) -> None:
        focal = max(1.0, float(self.frame_width))
        cx = self.frame_width / 2.0
        cy = self.frame_height / 2.0
        self.camera_matrix = np.array(
            [[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def update(
        self, flow: FlowResult, current_height: float | None = None
    ) -> tuple[float, float] | None:
        if current_height is None:
            return None

        if self.fps <= 0:
            return float(self.position[0]), float(self.position[1])
        if flow.magnitude < self.min_flow_threshold:
            return float(self.position[0]), float(self.position[1])

        clamped_height = max(current_height, MIN_ALTITUDE_CLAMP)
        altitude_ratio = clamped_height / self.reference_height
        altitude_ratio = min(altitude_ratio, MAX_ALTITUDE_RATIO)
        
        if not USE_HEIGHT_CORRECTION:
            altitude_ratio = 1.0

        speed = flow.magnitude * self.fps * self.scale * altitude_ratio
        distance = speed / self.fps

        rotation = self._estimate_rotation(flow)
        if rotation is not None:
            self.rotation = self.rotation @ rotation

        translation = self.rotation @ np.array([0.0, 0.0, distance])
        self.position[0] += float(translation[0])
        self.position[1] += float(translation[2])

        return float(self.position[0]), float(self.position[1])

    def _estimate_rotation(self, flow: FlowResult) -> np.ndarray | None:
        if flow.prev_points is None or flow.next_points is None:
            return None
        if flow.prev_points.shape[0] < 8 or flow.next_points.shape[0] < 8:
            return None

        prev_points = flow.prev_points.astype(np.float64)
        next_points = flow.next_points.astype(np.float64)

        camera_matrix = self.camera_matrix
        if camera_matrix is None:
            return None
        essential, _ = cv2.findEssentialMat(
            next_points,
            prev_points,
            camera_matrix,
            method=cv2.RANSAC,
            prob=0.999,
            threshold=1.0,
        )
        if essential is None:
            return None

        _, rotation, _, _ = cv2.recoverPose(
            essential,
            next_points,
            prev_points,
            camera_matrix,
        )
        return rotation
