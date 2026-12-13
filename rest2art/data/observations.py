from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class CameraView:
    """A pinhole camera a view was rendered from."""

    intrinsics: np.ndarray          # (3, 3)
    extrinsics: np.ndarray          # (4, 4) world -> camera
    height: int
    width: int

    def project(self, points_world: np.ndarray) -> np.ndarray:
        """Project (N, 3) world points to (N, 2) pixels (OpenCV; z <= 0 -> sentinel (-1, -1))."""
        pts = np.asarray(points_world, dtype=np.float64)
        cam = pts @ self.extrinsics[:3, :3].T + self.extrinsics[:3, 3]
        img = cam @ self.intrinsics.T
        uv = np.full((len(pts), 2), -1.0)
        front = cam[:, 2] > 1e-8
        uv[front] = img[front, :2] / img[front, 2:3]
        return uv


@dataclass
class ViewRasterization:
    """Mesh rasterized into one view."""

    view_id: int
    face_ids: np.ndarray            # (H, W) int32, -1 = background
    camera: CameraView | None = None
    image_path: Path | None = None  # rendered RGB this view was rasterized from
    depth: np.ndarray | None = None  # rasterized depth, if available

    @property
    def shape(self) -> tuple[int, int]:
        return self.face_ids.shape[:2]


@dataclass
class PartObservation:
    """One detection of one part in one view."""

    view_id: int
    mask: np.ndarray                # (H, W) bool
    bbox: tuple[int, int, int, int] | None = None   # x1, y1, x2, y2
    confidence: float = 1.0
    prompt_points: list[tuple[int, int]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.mask = np.asarray(self.mask, dtype=bool)
        if self.bbox is None and self.mask.any():
            ys, xs = np.nonzero(self.mask)
            self.bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)

    @property
    def area(self) -> int:
        return int(self.mask.sum())
