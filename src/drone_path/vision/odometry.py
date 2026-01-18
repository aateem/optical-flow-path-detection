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
    samples: list[float] = Field(default_factory=list)

    def update(self, flow_magnitude: float, gps_speed: float) -> float | None:
        if self.fps <= 0:
            return None
        if gps_speed < self.min_gps_speed or flow_magnitude < self.min_flow_threshold:
            return None
        scale = gps_speed / (flow_magnitude * self.fps)
        self.samples.append(scale)
        return scale

    def final_scale(self) -> float | None:
        if not self.samples:
            return None
        return float(np.median(self.samples))


class DeadReckoner(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    scale: float
    fps: float
    min_flow_threshold: float
    frame_width: int
    frame_height: int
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

    def update(self, flow: FlowResult) -> tuple[float, float]:
        if self.fps <= 0:
            return float(self.position[0]), float(self.position[1])
        if flow.magnitude < self.min_flow_threshold:
            return float(self.position[0]), float(self.position[1])

        speed = flow.magnitude * self.fps * self.scale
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
