from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rest2art.data.observations import CameraView


@dataclass
class ViewImage:

    view_id: int
    path: Path
    camera: CameraView | None = None
    # rasterized depth
    depth: np.ndarray | None = None

    @property
    def intrinsics(self) -> np.ndarray | None:
        return self.camera.intrinsics if self.camera else None

    @property
    def extrinsics(self) -> np.ndarray | None:
        return self.camera.extrinsics if self.camera else None


@dataclass
class Detection:

    view_id: int
    label: str
    masks: np.ndarray | None            # (N, H, W) bool
    boxes: np.ndarray | None            # (N, 4)
    scores: np.ndarray | None           # (N,)
    expected: int
    nodes: list[dict] = field(default_factory=list)
    # set when the count disagreed and no revision resolved it
    unresolved_excess: bool = False

    @property
    def count(self) -> int:
        return 0 if self.masks is None else len(self.masks)

    @property
    def agrees(self) -> bool:
        return self.count == self.expected

    @property
    def excess(self) -> bool:
        return self.count > self.expected

    @property
    def mean_score(self) -> float:
        return float(self.scores.mean()) if self.scores is not None and len(self.scores) else 0.0


@dataclass
class Reference:

    label: str
    view_id: int
    detection: Detection


@dataclass
class MaskRecord:

    part_id: int
    view_id: int
    mask: np.ndarray                    # (H, W) bool
    score: float
    source: str                         # how it was decided
    bbox: tuple[int, int, int, int] | None = None

    @property
    def area(self) -> int:
        return int(self.mask.sum())


@dataclass
class CorefineResult:

    tree: list[dict]
    records: list[MaskRecord]
    rounds: int
    prompts_3d: dict[int, np.ndarray] = field(default_factory=dict)
    stats: dict = field(default_factory=dict)
