from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh

from rest2art.stages.completion import solidify as solid
from rest2art.stages.completion.config import CompletionConfig
from rest2art.stages.completion.drawer import _get_front_normal, make_inner_tray
from rest2art.utils.logging import get_logger

log = get_logger(__name__)


@dataclass
class PartMesh:
    part_id: int
    label: str
    mesh: trimesh.Trimesh
    is_base: bool = False


class MeshCompleter:
    def __init__(self, config: CompletionConfig | None = None) -> None:
        self.cfg = config or CompletionConfig()

    def complete(self, parts: list[PartMesh]) -> dict[int, trimesh.Trimesh]:
        avg_rgb = self._average_colour(parts)
        base_verts = self._base_vertices(parts)
        others = {p.part_id: np.asarray(p.mesh.vertices, dtype=np.float64)
                  for p in parts if not p.is_base}

        out: dict[int, trimesh.Trimesh] = {}
        for part in parts:
            try:
                out[part.part_id] = self._complete_one(part, avg_rgb, base_verts, others)
            except Exception as exc:
                log.warning("part %d (%s): completion failed (%s)",
                            part.part_id, part.label, exc)
        log.info("completed %d/%d part(s)", len(out), len(parts))
        return out

    def _complete_one(self, part, avg_rgb, base_verts, others) -> trimesh.Trimesh:
        cfg = self.cfg.solidify
        mesh = solid.remove_small_components(part.mesh, cfg.min_component_ratio)
        if mesh.is_watertight:
            log.info("part %d (%s): already watertight", part.part_id, part.label)
            return mesh

        per_vertex = None if part.is_base else self._adaptive_thickness(mesh, part.part_id, others)
        thick = solid.solidify(
            mesh, thickness=cfg.thickness,
            smooth_boundary_normals=not part.is_base,
            smooth_rings=cfg.smooth_rings, smooth_iterations=cfg.smooth_iterations,
            per_vertex_thickness=per_vertex,
        )
        solid.recover_colors(thick, part.mesh, avg_rgb=avg_rgb)

        tray_cfg = self.cfg.drawer_tray
        if tray_cfg.enabled and part.label == self.cfg.drawer_label:
            tray = make_inner_tray(
                thick, base_verts, wall_thickness=cfg.thickness,
                width_ratio=tray_cfg.width_ratio, height_ratio=tray_cfg.height_ratio,
                depth_ratio=tray_cfg.depth_ratio,
                fallback_depth_multiple=tray_cfg.fallback_depth_multiple,
                front_normal=_get_front_normal(mesh),
            )
            if tray is not None:
                thick = self._attach_tray(thick, tray, part.mesh, avg_rgb)

        log.info("part %d (%s): %d verts, watertight=%s",
                 part.part_id, part.label, len(thick.vertices), thick.is_watertight)
        return thick

    def _adaptive_thickness(self, mesh, part_id, others) -> np.ndarray | None:
        from scipy.spatial import cKDTree

        neighbours = [v for pid, v in others.items() if pid != part_id]
        if not neighbours:
            return None
        cfg = self.cfg.solidify
        dist = cKDTree(np.concatenate(neighbours)).query(mesh.vertices, k=1)[0]
        cap = np.maximum(dist * cfg.neighbour_gap_fraction, cfg.min_thickness)
        per_vertex = np.minimum(cfg.thickness, cap).astype(np.float32)
        clamped = int((per_vertex < cfg.thickness).sum())
        if clamped:
            log.info("  adaptive thickness: %d/%d vert(s) thinned (min %.4fm)",
                     clamped, len(mesh.vertices), float(per_vertex.min()))
        return per_vertex

    def _attach_tray(self, thick, tray, original, avg_rgb) -> trimesh.Trimesh:
        colour = self._part_colour(original, avg_rgb)
        tray.visual = trimesh.visual.ColorVisuals(
            tray, vertex_colors=np.tile(colour, (len(tray.vertices), 1)))
        log.info("  drawer tray: +%d verts", len(tray.vertices))
        return trimesh.util.concatenate([thick, tray])

    def _average_colour(self, parts) -> tuple[int, int, int]:
        samples = [np.asarray(vc)[:, :3].mean(axis=0)
                   for p in parts
                   if (vc := _vertex_colors(p.mesh)) is not None]
        if not samples:
            return self.cfg.default_color
        return tuple(np.clip(np.mean(samples, axis=0), 0, 255).astype(int).tolist())

    def _base_vertices(self, parts) -> np.ndarray | None:
        if not (self.cfg.drawer_tray.enabled
                and any(p.label == self.cfg.drawer_label for p in parts)):
            return None
        base = next((p for p in parts if p.is_base), None)
        return np.asarray(base.mesh.vertices, dtype=np.float64) if base is not None else None

    def _part_colour(self, mesh, avg_rgb) -> np.ndarray:
        vc = _vertex_colors(mesh)
        rgb = np.asarray(vc)[:, :3].mean(axis=0) if vc is not None else np.asarray(avg_rgb)
        return np.array([*np.clip(rgb, 0, 255).astype(np.uint8), 255], dtype=np.uint8)


def _vertex_colors(mesh) -> np.ndarray | None:
    vc = getattr(getattr(mesh, "visual", None), "vertex_colors", None)
    return vc if vc is not None and len(vc) > 0 else None
