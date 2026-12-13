from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, get_args

BBoxMode = Literal["ring_band", "full_bbox"]
DistanceMode = Literal["euclidean", "hop"]


def _check(value: str, allowed, field_name: str) -> None:

    options = get_args(allowed)
    if value not in options:
        raise ValueError(f"{field_name} must be one of {options}, got {value!r}")


@dataclass
class HierarchyConfig:
    aggregate_children: bool = True
    child_suffixes: tuple[str, ...] = ("handle", "knob", "pull", "leg", "foot", "arm", "back")
    orphan_child_labels: tuple[str, ...] = ("handle", "knob", "pull", "button")
    orphan_parent_labels: tuple[str, ...] = ("drawer", "door", "cabinet_door", "shelf")


@dataclass
class ViewSelectionConfig:
    max_views_per_part: int = 5
    log_area_weight: bool = True
    child_view_bonus: float = 0.6


@dataclass
class EvidenceConfig:

    use_bbox: bool = True
    bbox_alpha: float = 0.1
    bbox_mode: BBoxMode = "ring_band"
    band_dilate: int = 15
    min_confidence: float = 0.0
    normalize: bool = True
    mask_erode_ratio: float = 0.0

    def __post_init__(self) -> None:
        _check(self.bbox_mode, BBoxMode, "bbox_mode")


@dataclass
class RefinementConfig:

    unassign_base_fragments: bool = True
    unassign_part_fragments: bool = True
    min_component_size: int = 5
    keep_largest_only: bool = True

    distance_mode: DistanceMode = "euclidean"
    rescue_edge_multiple: float = 3.0

    verify_by_projection: bool = True
    mask_dilate: int = 5
    max_candidates: int = 10
    use_normal_gate: bool = False
    normal_gate_tau: float = -0.2

    use_depth_gate: bool = False
    occlusion_slack: float = 1.05

    base_vote_weight: float = 0.5

    recover_base_faces: bool = True
    recover_min_score: float = 0.0
    prune_small_components: bool = True
    small_component_faces: int = 50
    small_component_neighbors: int = 8

    def __post_init__(self) -> None:
        _check(self.distance_mode, DistanceMode, "distance_mode")


@dataclass
class SegmentationConfig:
    hierarchy: HierarchyConfig = field(default_factory=HierarchyConfig)
    views: ViewSelectionConfig = field(default_factory=ViewSelectionConfig)
    evidence: EvidenceConfig = field(default_factory=EvidenceConfig)
    refine: RefinementConfig = field(default_factory=RefinementConfig)
