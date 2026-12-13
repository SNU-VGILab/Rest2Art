from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from rest2art.data.scene_state import SceneState
from rest2art.stages.articulation.tracking.tracker import DEFAULT_GRID_SIZE, PartTracker
from rest2art.stages.base import RunContext, Stage
from rest2art.utils.fingerprint import digest, video_fingerprint
from rest2art.utils.gpu import empty_cuda_cache
from rest2art.utils.masks import part_face_masks


class PartTrackingStage(Stage):
    cacheable = True

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        grid_size: int = DEFAULT_GRID_SIZE,
        query_frame: int = 0,
        backward: bool = True,
        front_view_id: int = 0,
        mask_erode_px: int = 1,
        name: str | None = None,
    ) -> None:
        super().__init__(name)
        self.checkpoint = checkpoint
        self.grid_size = grid_size
        self.query_frame = query_frame
        self.backward = backward
        self.front_view_id = front_view_id
        self.mask_erode_px = mask_erode_px
        self._tracker: PartTracker | None = None

    def _out_dir(self, ctx: RunContext) -> Path:
        return ctx.work_dir / "tracking"

    def run(self, state: SceneState, ctx: RunContext) -> SceneState:
        if not state.video_paths:
            raise ValueError("PartTrackingStage needs state.video_paths (run the video stage first)")
        if state.face_labels is None:
            raise ValueError("PartTrackingStage needs state.face_labels (run segmentation first)")

        masks = self._part_masks(state)
        if not masks:
            raise ValueError("no movable part is visible in the front view; nothing to track")

        import imageio.v3 as iio

        self._tracker = PartTracker(self.checkpoint, device=ctx.device)
        out = self._out_dir(ctx)
        out.mkdir(parents=True, exist_ok=True)
        state.tracks = {}

        for video_idx, video_path in enumerate(state.video_paths):
            video = iio.imread(video_path, plugin="pyav")     # (T, H, W, 3)
            self.log.info("tracking %d part(s) in %s (%d frames)",
                          len(masks), Path(video_path).name, len(video))
            for part_id, mask in masks.items():
                mask = self._fit_mask(mask, video.shape[1:3])
                tracks, visibility = self._tracker.track(
                    video, mask, grid_size=self.grid_size,
                    query_frame=self.query_frame, backward=self.backward,
                )
                if tracks.shape[1] == 0:
                    self.log.warning("  part %d: 0 points landed in the mask, skipping this video",
                                     part_id)
                    continue
                state.tracks.setdefault(part_id, []).append({
                    "video": video_idx,
                    "tracks": tracks,               # (T, N, 2) pixels
                    "visibility": visibility,       # (T, N) bool
                    "query_frame": self.query_frame,
                })
                self.log.info("  part %d: %d point(s) over %d frame(s)",
                              part_id, tracks.shape[1], tracks.shape[0])

        self._save(state, out)
        return state

    def teardown(self) -> None:
        self._tracker = None
        empty_cuda_cache()

    def _part_masks(self, state: SceneState) -> dict[int, np.ndarray]:
        import cv2

        view = state.views.get(self.front_view_id)
        if view is None or view.face_ids is None or view.face_ids.size == 0:
            raise ValueError(
                f"front view {self.front_view_id} has no rasterization; "
                "run the rasterization stage first"
            )
        face_masks = part_face_masks(state.graph, view.face_ids, state.face_labels)
        kernel = np.ones((3, 3), np.uint8)
        masks: dict[int, np.ndarray] = {}
        for node in state.graph:
            if node.part_id not in face_masks:
                continue
            obs = node.observation(self.front_view_id)
            own = obs.mask if obs is not None and obs.mask is not None else None
            mask = own if own is not None and own.shape == face_masks[node.part_id].shape \
                and own.any() else face_masks[node.part_id]
            if self.mask_erode_px > 0:
                eroded = cv2.erode(mask.astype(np.uint8), kernel,
                                   iterations=self.mask_erode_px).astype(bool)
                mask = eroded if eroded.any() else mask
            masks[node.part_id] = mask
        return masks

    def cache_key(self, state: SceneState, ctx: RunContext) -> str | None:
        masks = self._part_masks(state)
        return digest(video_fingerprint(state.video_paths), sorted(masks.items()),
                      self.grid_size, self.query_frame, self.backward, self.checkpoint)

    def _fit_mask(self, mask: np.ndarray, video_hw: tuple[int, int]) -> np.ndarray:
        if mask.shape == tuple(video_hw):
            return mask
        import cv2

        resized = cv2.resize(mask.astype(np.uint8), (video_hw[1], video_hw[0]),
                             interpolation=cv2.INTER_NEAREST)
        return resized.astype(bool)

    def _index_path(self, out: Path) -> Path:
        return out / "tracks.npz"

    def _video_fingerprint(self, state: SceneState) -> list[str]:
        return video_fingerprint(state.video_paths)

    def _save(self, state: SceneState, out: Path) -> None:
        flat: dict[str, Any] = {}
        for part_id, entries in state.tracks.items():
            for e in entries:
                key = f"{part_id}_{e['video']}"
                flat[f"{key}_tracks"] = e["tracks"]
                flat[f"{key}_vis"] = e["visibility"]
        np.savez_compressed(self._index_path(out), query_frame=self.query_frame,
                            videos=np.array(self._video_fingerprint(state)), **flat)

    def load_cache(self, state: SceneState, ctx: RunContext) -> SceneState | None:
        path = self._index_path(self._out_dir(ctx))
        if not path.exists():
            return None
        data = np.load(path)
        if "videos" in data.files and list(data["videos"]) != self._video_fingerprint(state):
            self.log.info("cached tracks are for different videos, recomputing")
            return None
        qf = int(data["query_frame"])
        tracks: dict[int, list] = {}
        keys = {k.rsplit("_", 1)[0] for k in data.files if k.endswith("_tracks")}
        for key in sorted(keys, key=lambda s: tuple(int(x) for x in s.split("_"))):
            part_id, video_idx = (int(x) for x in key.split("_"))
            tracks.setdefault(part_id, []).append({
                "video": video_idx,
                "tracks": data[f"{key}_tracks"],
                "visibility": data[f"{key}_vis"],
                "query_frame": qf,
            })
        state.tracks = tracks
        return state
