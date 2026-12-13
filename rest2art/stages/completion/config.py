from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SolidifyConfig:
    thickness: float = 0.015
    smooth_rings: int = 3
    smooth_iterations: int = 3
    min_component_ratio: float = 0.01
    neighbour_gap_fraction: float = 0.45
    min_thickness: float = 0.0005


@dataclass
class DrawerTrayConfig:
    enabled: bool = True
    width_ratio: float = 0.95
    height_ratio: float = 0.75
    depth_ratio: float = 0.70
    fallback_depth_multiple: float = 3.0


@dataclass
class CompletionConfig:
    solidify: SolidifyConfig = field(default_factory=SolidifyConfig)
    drawer_tray: DrawerTrayConfig = field(default_factory=DrawerTrayConfig)
    drawer_label: str = "drawer"
    default_color: tuple[int, int, int] = (200, 200, 200)
