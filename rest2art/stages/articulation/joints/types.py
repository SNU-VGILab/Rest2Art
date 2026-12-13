from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Joint:
    part_id: int
    label: str
    kind: str
    axis: np.ndarray | None = None
    origin: np.ndarray | None = None
    motion_range: tuple[float, float] | None = None
    reprojection_error: float | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def is_articulated(self) -> bool:
        return self.kind in ("revolute", "prismatic")

    def to_dict(self) -> dict:
        d: dict[str, Any] = {"part_id": self.part_id, "label": self.label, "type": self.kind}
        if self.axis is not None:
            d["axis"] = {"direction": self.axis.tolist(), "origin": self.origin.tolist()}
        if self.motion_range is not None:
            d["range"] = list(self.motion_range)
        if self.reprojection_error is not None:
            d["reprojection_error_px"] = float(self.reprojection_error)
        if self.diagnostics:
            d["diagnostics"] = self.diagnostics
        return d
