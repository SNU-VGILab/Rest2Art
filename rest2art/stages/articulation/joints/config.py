from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class FitConfig:
    max_frames: int = 20
    max_points: int = 200
    min_valid_points: int = 10
    lambda_penetration: float = 30.0
    window_drop_ratio: float = 0.0


@dataclass
class SelectionConfig:
    tau: float = 1.5
    run_both: bool = False
    reflection_max_error_ratio: float = 2.0
    reflection_lambda_dir: float = 100.0


@dataclass
class PenetrationConfig:
    far_percentile: float = 70.0
    min_far_points: int = 10
    probe_angle_clamp_deg: float = 30.0
    probe_angle_min_deg: float = 3.0


@dataclass
class RefineConfig:
    enabled: bool = True
    seam_quantile: float = 0.20
    trim_ratio: float = 0.20
    refine_direction: bool = True

    max_correction_deg: float = 60.0
    obb_snap_threshold_deg: float = 20.0


@dataclass
class JointConfig:
    fit: FitConfig = field(default_factory=FitConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    penetration: PenetrationConfig = field(default_factory=PenetrationConfig)
    refine: RefineConfig = field(default_factory=RefineConfig)
