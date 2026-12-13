from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import trimesh
from scipy.sparse import csr_matrix

from rest2art.data.observations import ViewRasterization
from rest2art.data.scene_state import PartNode


@dataclass
class SegmentationInput:
    mesh: trimesh.Trimesh
    parts: list[PartNode]
    views: dict[int, ViewRasterization]
    base_index: int

    @property
    def num_faces(self) -> int:
        return len(self.mesh.faces)

    @property
    def num_vertices(self) -> int:
        return len(self.mesh.vertices)

    @property
    def num_parts(self) -> int:
        return len(self.parts)


@dataclass
class ViewRanking:
    part_index: int
    scores: dict[int, float] = field(default_factory=dict)      # view_id -> score
    selected: list[int] = field(default_factory=list)           # score-ordered, capped

    @property
    def best(self) -> int | None:
        return self.selected[0] if self.selected else None

    def weight(self, view_id: int) -> float:
        """This view's contribution relative to the part's best view."""
        if not self.selected:
            return 0.0
        best = self.scores.get(self.selected[0], 0.0)
        return self.scores.get(view_id, 0.0) / (best + 1e-8)


@dataclass
class Evidence:
    face_scores: np.ndarray                                     # (F, P) float32


@dataclass
class SegmentationResult:
    face_labels: np.ndarray                                     # (F,) int32
    face_confidences: np.ndarray                                # (F,) float32
    vertex_labels: np.ndarray                                   # (V,) int32
    face_scores: np.ndarray                                     # (F, P) float32
    parts: list[PartNode]
    base_index: int
    stats: dict[str, Any] = field(default_factory=dict)


@dataclass
class MeshGraph:
    face_adjacency: csr_matrix
    face_graph: csr_matrix
    vertex_graph: csr_matrix
