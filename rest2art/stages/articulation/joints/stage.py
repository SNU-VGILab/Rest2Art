from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh

from rest2art.data.scene_state import SceneState
from rest2art.stages.articulation.joints.config import JointConfig
from rest2art.stages.articulation.joints.estimator import JointEstimator, PartInput
from rest2art.stages.articulation.joints.types import Joint
from rest2art.stages.base import RunContext, Stage
from rest2art.utils.fingerprint import digest, video_fingerprint

JOINTS_FILE = "joints.json"


class JointEstimationStage(Stage):

    cacheable = True

    def __init__(
        self,
        config: JointConfig | None = None,
        front_view_id: int = 0,
        name: str | None = None,
    ) -> None:
        super().__init__(name)
        self.config = config or JointConfig()
        self.front_view_id = front_view_id

    def _out_dir(self, ctx: RunContext) -> Path:
        return ctx.work_dir / "joints"

    def run(self, state: SceneState, ctx: RunContext) -> SceneState:
        if not state.tracks:
            raise ValueError("JointEstimationStage needs state.tracks (run the tracking stage first)")

        view = state.views.get(self.front_view_id)
        if view is None or view.camera is None or view.depth is None:
            raise ValueError(
                f"front view {self.front_view_id} needs a camera and depth buffer; "
                "run the rasterization stage first"
            )

        vertices = self._part_vertices(state)
        parents = self._parent_map(state)
        parts = self._assemble(state, vertices, parents)
        if not parts:
            raise ValueError("no tracked part could be assembled for joint estimation")

        estimator = JointEstimator(
            intrinsics=view.camera.intrinsics,
            extrinsics=view.camera.extrinsics,
            depth=view.depth,
            cam_hw=(view.camera.height, view.camera.width),
            config=self.config,
        )
        joints = estimator.estimate(parts)

        state.joints = {pid: j.to_dict() for pid, j in joints.items()}
        self._log_summary(joints)
        self._save(state, joints, self._out_dir(ctx))
        return state

    def _assemble(self, state, vertices, parents) -> list[PartInput]:
        video_hw = self._video_hw(state)
        parts = []
        for part_id, entries in state.tracks.items():
            videos = [(e["tracks"], e["visibility"], e.get("query_frame", 0)) for e in entries]
            parent_id = parents.get(part_id)
            parts.append(PartInput(
                part_id=part_id,
                label=self._label(state, part_id),
                videos=videos,
                video_hw=video_hw,
                vertices_world=vertices.get(part_id),
                parent_vertices_world=vertices.get(parent_id) if parent_id is not None else None,
            ))
        return parts

    def _part_vertices(self, state) -> dict[int, np.ndarray]:
        out = {}
        for part_id, path in state.part_meshes.items():
            try:
                out[part_id] = np.asarray(trimesh.load(path, process=False).vertices)
            except Exception as exc:                                # noqa: BLE001
                self.log.warning("could not load part %d mesh (%s)", part_id, exc)
        return out

    def _parent_map(self, state) -> dict[int, int]:
        return {p.part_id: p.parent for p in state.graph if p.parent is not None}

    def _label(self, state, part_id) -> str:
        for p in state.graph:
            if p.part_id == part_id:
                return p.name
        return str(part_id)

    def _video_hw(self, state) -> tuple[int, int]:
        import imageio.v3 as iio

        meta = iio.immeta(state.video_paths[0], plugin="pyav")
        size = meta.get("size")
        if size:
            return int(size[1]), int(size[0])           # (H, W)
        frame = iio.imread(state.video_paths[0], index=0, plugin="pyav")
        return frame.shape[0], frame.shape[1]

    def _log_summary(self, joints: dict[int, Joint]) -> None:
        for j in joints.values():
            extent = f" range {tuple(round(x, 1) for x in j.motion_range)}" if j.motion_range else ""
            self.log.info("  part %d (%s): %s%s", j.part_id, j.label, j.kind, extent)

    def _video_fingerprint(self, state: SceneState) -> list[str]:
        return video_fingerprint(state.video_paths)

    def cache_key(self, state: SceneState, ctx: RunContext) -> str | None:
        view = state.views[self.front_view_id]
        tracks = [(pid, [(e["video"], e["tracks"], e["visibility"], e.get("query_frame", 0))
                         for e in entries]) for pid, entries in sorted(state.tracks.items())]
        meshes = [(pid, Path(path)) for pid, path in sorted(state.part_meshes.items())]
        graph = [(p.part_id, p.name, p.parent) for p in state.graph]
        return digest(tracks, meshes, graph, view.camera.intrinsics, view.camera.extrinsics,
                      view.depth, self._video_hw(state), self.config)

    def _save(self, state: SceneState, joints: dict[int, Joint], out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        (out / JOINTS_FILE).write_text(json.dumps({
            "videos": self._video_fingerprint(state),
            "joints": {str(pid): j.to_dict() for pid, j in joints.items()},
        }, indent=1))

    def load_cache(self, state: SceneState, ctx: RunContext) -> SceneState | None:
        path = self._out_dir(ctx) / JOINTS_FILE
        if not path.exists():
            return None
        payload = json.loads(path.read_text())
        raw = payload.get("joints", payload)
        if "joints" in payload and payload.get("videos") != self._video_fingerprint(state):
            self.log.info("cached joints are for different videos, recomputing")
            return None
        state.joints = {int(k): v for k, v in raw.items()}
        return state
