from __future__ import annotations

import numpy as np
import trimesh

from rest2art.data.observations import ViewRasterization
from rest2art.data.scene_state import PartNode
from rest2art.stages.segmentation import evidence as lifting
from rest2art.stages.segmentation.config import SegmentationConfig
from rest2art.stages.segmentation.hierarchy import PartHierarchy
from rest2art.stages.segmentation.refine import refine
from rest2art.stages.segmentation.topology import (
    bridge_islands,
    build_face_adjacency,
    build_vertex_adjacency,
)
from rest2art.stages.segmentation.types import (
    MeshGraph,
    SegmentationInput,
    SegmentationResult,
)
from rest2art.utils.logging import get_logger

log = get_logger(__name__)

BASE_LABEL = "base"


class MeshSegmenter:

    def __init__(self, config: SegmentationConfig | None = None) -> None:
        self.config = config or SegmentationConfig()

    def __call__(self, *args, **kwargs) -> SegmentationResult:
        return self.run(*args, **kwargs)

    def run(
        self,
        mesh: trimesh.Trimesh,
        parts: list[PartNode],
        views: dict[int, ViewRasterization],
    ) -> SegmentationResult:
        data = self._prepare(mesh, parts, views)
        cfg = self.config

        hierarchy = PartHierarchy(data.parts, data.base_index, cfg.hierarchy)
        graph = self._build_graph(data, cfg.refine.distance_mode == "euclidean")

        from rest2art.stages.segmentation.views import rank_views

        rankings = rank_views(data, hierarchy, cfg.views)
        acc = lifting.lift_masks(data, hierarchy, rankings, cfg.evidence)
        face_labels, confidences = lifting.assign_labels(acc, data.base_index)

        face_labels, vertex_labels, stats = refine(
            data, graph, hierarchy, rankings, acc, face_labels, cfg.refine
        )

        for index in range(data.num_parts):
            log.info("  %-20s %6d faces (%.1f%%)", data.parts[index].name,
                     int((face_labels == index).sum()),
                     100.0 * (face_labels == index).sum() / data.num_faces)

        return SegmentationResult(
            face_labels=face_labels,
            face_confidences=confidences,
            vertex_labels=vertex_labels,
            face_scores=acc.face_scores,
            parts=data.parts,
            base_index=data.base_index,
            stats=stats,
        )

    def _prepare(
        self,
        mesh: trimesh.Trimesh,
        parts: list[PartNode],
        views: dict[int, ViewRasterization],
    ) -> SegmentationInput:
        if not views:
            raise ValueError("segmentation needs at least one rasterized view")

        parts, base_index = resolve_parts(parts)

        for view in views.values():
            if view.face_ids.size == 0:
                continue
            if view.face_ids.max() >= len(mesh.faces):
                raise ValueError(
                    f"view {view.view_id} rasterizes face {int(view.face_ids.max())} "
                    f"but the mesh has {len(mesh.faces)} faces -- mismatched mesh"
                )

        log.info("segmenting %d faces / %d vertices into %d parts from %d views",
                 len(mesh.faces), len(mesh.vertices), len(parts), len(views))
        return SegmentationInput(mesh=mesh, parts=parts, views=views, base_index=base_index)

    def _build_graph(self, data: SegmentationInput, weighted: bool) -> MeshGraph:
        faces = build_face_adjacency(data.mesh)
        vertices = build_vertex_adjacency(data.mesh, weighted)
        return MeshGraph(
            face_adjacency=faces,
            face_graph=bridge_islands(faces, data.mesh.triangles_center, False, "face graph"),
            vertex_graph=bridge_islands(vertices, data.mesh.vertices, weighted, "vertex graph"),
        )


def resolve_parts(parts: list[PartNode]) -> tuple[list[PartNode], int]:

    parts = list(parts)
    base_index = next(
        (i for i, p in enumerate(parts) if p.is_base),
        None,
    )
    if base_index is None:
        log.warning("no base part in the hierarchy, inserting one")
        parts.insert(0, PartNode(name=BASE_LABEL, part_id=0))
        base_index = 0
    return parts, base_index


def split_mesh(mesh: trimesh.Trimesh, face_labels: np.ndarray) -> dict[int, trimesh.Trimesh]:

    out = {}
    for label in np.unique(face_labels):
        faces = np.where(face_labels == label)[0]
        if len(faces):
            out[int(label)] = mesh.submesh([faces], append=True, repair=False)
    return out
