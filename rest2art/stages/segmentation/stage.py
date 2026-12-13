from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh

from rest2art.data.scene_state import PartNode, SceneState
from rest2art.stages.base import RunContext, Stage
from rest2art.stages.segmentation.config import SegmentationConfig
from rest2art.stages.segmentation.segmenter import (
    MeshSegmenter,
    resolve_parts,
    split_mesh,
)
from rest2art.stages.segmentation.types import SegmentationResult
from rest2art.utils.fingerprint import digest, file_stamp, slug

LABELS_FILE = "face_labels.npy"
META_FILE = "segmentation.json"


class MeshSegmentationStage(Stage):

    cacheable = True

    def __init__(
        self,
        config: SegmentationConfig | None = None,
        write_parts: bool = True,
        debug: bool = False,
        name: str | None = None,
    ) -> None:
        super().__init__(name)
        self.segmenter = MeshSegmenter(config)
        self.write_parts = write_parts
        self.debug = debug

    def _out_dir(self, ctx: RunContext) -> Path:
        return ctx.work_dir / "segmentation"

    def run(self, state: SceneState, ctx: RunContext) -> SceneState:
        if state.mesh_path is None:
            raise ValueError("MeshSegmentationStage needs state.mesh_path")
        if not state.graph:
            raise ValueError("MeshSegmentationStage needs state.graph (run the mask stage first)")
        if not state.views:
            raise ValueError("MeshSegmentationStage needs state.views (per-view rasterizations)")

        mesh = trimesh.load(state.mesh_path, process=False)
        result = self.segmenter.run(mesh, state.graph, state.views)

        state.graph = result.parts
        state.face_labels = result.face_labels
        state.extra["segmentation_stats"] = result.stats

        out = self._out_dir(ctx)
        out.mkdir(parents=True, exist_ok=True)
        if self.write_parts:
            state.part_meshes = self._write_parts(mesh, result, out)
        if self.debug:
            state.segmented_mesh_path = self._write_colored(mesh, result, out)

        return state

    def cache_key(self, state: SceneState, ctx: RunContext) -> str | None:
        graph = [(p.part_id, p.name, p.parent, list(p.children),
                  [(o.view_id, o.mask, o.bbox, o.confidence) for o in p.observations])
                 for p in state.graph]
        views = [(v.view_id, v.face_ids, v.depth, v.camera.intrinsics, v.camera.extrinsics)
                 for _, v in sorted(state.views.items()) if v.camera is not None]
        return digest(Path(state.mesh_path), graph, views, self.segmenter.config, self.write_parts)

    def load_cache(self, state: SceneState, ctx: RunContext) -> SceneState | None:
        out = self._out_dir(ctx)
        labels_path, meta_path = out / LABELS_FILE, out / META_FILE
        if not (labels_path.exists() and meta_path.exists()) or state.mesh_path is None:
            return None

        meta = json.loads(meta_path.read_text())
        if meta.get("mesh") != _fingerprint(state.mesh_path):
            self.log.info("cached labelling is for a different mesh, recomputing")
            return None

        parts, _ = resolve_parts(state.graph)
        labels = np.load(labels_path)
        if labels.size and int(labels.max()) >= len(parts):
            self.log.info("cached labelling has more parts than the graph, recomputing")
            return None

        mesh = trimesh.load(state.mesh_path, process=False)
        if labels.size != len(mesh.faces):
            self.log.info("cached labelling covers %d faces, mesh has %d, recomputing",
                          labels.size, len(mesh.faces))
            return None

        if self.write_parts:
            # parts that ended with no faces (e.g. handles merged into their door) have no file
            present = set(np.unique(labels).tolist()) if labels.size else set()
            paths = self._expected_part_paths(parts, out, present)
            missing = [pid for pid, p in paths.items() if not p.exists()]
            if missing:
                self.log.info("cached segmentation is missing part mesh(es) %s, recomputing",
                              sorted(missing))
                return None
            state.part_meshes = paths

        state.graph = parts
        state.face_labels = labels
        state.extra["segmentation_stats"] = meta.get("stats", {})
        if self.debug:
            colored = out / "segmented_mesh.ply"
            state.segmented_mesh_path = colored if colored.exists() else None
        return state

    def save_cache(self, state: SceneState, ctx: RunContext) -> None:
        if state.face_labels is None or state.mesh_path is None:
            return
        out = self._out_dir(ctx)
        np.save(out / LABELS_FILE, state.face_labels)
        (out / META_FILE).write_text(json.dumps({
            "mesh": _fingerprint(state.mesh_path),
            "stats": state.extra.get("segmentation_stats", {}),
        }, indent=1, default=float))

    def _write_parts(self, mesh, result: SegmentationResult, out: Path) -> dict[int, Path]:
        parts_dir = out / "parts"
        parts_dir.mkdir(exist_ok=True)
        for stale in parts_dir.glob("*.ply"):
            stale.unlink()
        paths: dict[int, Path] = {}
        for index, submesh in split_mesh(mesh, result.face_labels).items():
            part = result.parts[index]
            path = parts_dir / _part_filename(index, part)
            submesh.export(path)
            paths[part.part_id] = path
            self.log.info("wrote %s (%d faces)", path.name, len(submesh.faces))
        return paths

    def _expected_part_paths(self, parts: list[PartNode], out: Path,
                             present: set[int]) -> dict[int, Path]:
        parts_dir = out / "parts"
        return {part.part_id: parts_dir / _part_filename(index, part)
                for index, part in enumerate(parts) if index in present}

    def _write_colored(self, mesh, result: SegmentationResult, out: Path) -> Path:
        colored = mesh.copy()
        colored.visual.face_colors = _palette(len(result.parts))[result.face_labels]
        path = out / "segmented_mesh.ply"
        colored.export(path)
        return path


def _part_filename(index: int, part: PartNode) -> str:
    return f"{index:02d}_{slug(part.name)}.ply"


def _fingerprint(path: Path) -> str:
    return file_stamp(path)


def _palette(n: int) -> np.ndarray:
    import matplotlib.pyplot as plt

    colors = (np.array(plt.get_cmap("tab20")(np.arange(n) % 20)) * 255).astype(np.uint8)
    colors[0] = (180, 180, 180, 255)
    return colors
