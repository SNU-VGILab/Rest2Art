from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class VLMConfig:
    """OpenAI vision model that proposes and revises the part tree."""

    model: str = "gpt-5.2"
    # proposal sampling temperature
    temperature: float = 0.4
    # revision temperature
    refine_temperature: float = 0.2
    max_tokens: int = 8192
    # square size the image is resized to before encoding
    image_size: int = 224


@dataclass
class GroundingConfig:
    """SAM 3 text grounding and point prompting."""

    # drop a detection that duplicates a higher-scoring one above this IoU
    duplicate_iou: float = 0.85


@dataclass
class VerificationConfig:
    """Cross-model count check that drives VLM re-inference (paper Fig. 4)."""

    # excess must recur in at least this many views to re-query the VLM
    min_overdetection_views: int = 2
    # max refinement rounds
    max_rounds: int = 2
    # reject a revised tree that inflates a label past 1.5x + 1 of the original
    inflation_cap_slope: float = 1.5
    inflation_cap_bias: int = 1
    depth_aware_keys: bool = True


@dataclass
class CrossViewConfig:
    """Reconciling text-grounded and point-prompted masks per view."""

    assignment: str = "greedy"
    # a point mask counts as matching a text mask above this IoU
    match_iou: float = 0.1
    # keep the point mask when its area is within [lower, upper] x the text mask
    area_ratio_lower: float = 0.7
    area_ratio_upper: float = 1.3
    # below this reference area a part is "small"; prefer the text mask
    small_part_area: int = 500
    # a 3D prompt is occluded when it sits this factor behind the z-buffer
    occlusion_slack: float = 1.05
    # a child mask must overlap its parent at least this much to be kept
    parent_containment: float = 0.5
    # unused
    parent_near_iou: float = 0.3
    # drop a clipped child when less than this fraction survives inside the parent
    parent_clip_retain: float = 0.3


@dataclass
class ViewFilterConfig:
    """Final per-part view pruning."""

    # Tukey fence multiplier for dropping mask-area outlier views
    iqr_multiplier: float = 1.5
    # never prune below this many views, however scattered the areas
    min_views: int = 4


@dataclass
class CorefineConfig:
    vlm: VLMConfig = field(default_factory=VLMConfig)
    grounding: GroundingConfig = field(default_factory=GroundingConfig)
    verification: VerificationConfig = field(default_factory=VerificationConfig)
    cross_view: CrossViewConfig = field(default_factory=CrossViewConfig)
    view_filter: ViewFilterConfig = field(default_factory=ViewFilterConfig)
