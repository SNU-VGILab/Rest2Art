from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rest2art.data.observations import PartObservation, ViewRasterization


@dataclass
class PartNode:
    """One node in the articulated part hierarchy."""

    name: str
    part_id: int
    parent: int | None = None
    children: list[int] = field(default_factory=list)
    observations: list[PartObservation] = field(default_factory=list)

    @property
    def is_base(self) -> bool:
        return self.name.lower() == "base" or self.part_id == 0

    def observation(self, view_id: int) -> PartObservation | None:
        for obs in self.observations:
            if obs.view_id == view_id:
                return obs
        return None


@dataclass
class SceneState:
    """Everything the pipeline knows about one object, updated stage by stage."""

    scene_id: str
    work_dir: Path

    # inputs
    source_path: Path | None = None                          # multi-view dataset dir
    image_path: Path | None = None
    mesh_path: Path | None = None

    # hierarchy + rasterized views
    graph: list[PartNode] = field(default_factory=list)
    views: dict[int, ViewRasterization] = field(default_factory=dict)

    # segmentation
    face_labels: Any = None                                  # (F,) int32, index into `graph`
    segmented_mesh_path: Path | None = None
    part_meshes: dict[int, Path] = field(default_factory=dict)

    # video conditioning, synthesis, tracking
    overlay_path: Path | None = None
    prompt: str | None = None
    video_paths: list[Path] = field(default_factory=list)
    tracks: dict[int, Any] = field(default_factory=dict)     # part_id -> 2D trajectories

    # joints + outputs
    joints: dict[int, dict] = field(default_factory=dict)    # part_id -> {type, origin, axis, ...}
    completed_meshes: dict[int, Path] = field(default_factory=dict)
    urdf_path: Path | None = None

    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.work_dir = Path(self.work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_input(cls, scene_id: str, work_dir: str | Path, **inputs: Any) -> SceneState:
        return cls(scene_id=scene_id, work_dir=Path(work_dir), **inputs)
