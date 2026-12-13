from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from rest2art.data.scene_state import SceneState
from rest2art.stages.base import RunContext, Stage
from rest2art.utils import overlay
from rest2art.utils.fingerprint import digest
from rest2art.utils.masks import part_face_masks

MASK_SOURCES = ("observations", "faces")


class PartOverlayStage(Stage):
    """Colour each movable part on the front render to condition the video model."""

    cacheable = True

    def __init__(
        self,
        alpha: float = 0.35,
        front_view_id: int = 0,
        mask_source: str = "observations",
        name: str | None = None,
    ) -> None:
        super().__init__(name)
        if mask_source not in MASK_SOURCES:
            raise ValueError(f"mask_source must be one of {MASK_SOURCES}, got {mask_source!r}")
        self.alpha = alpha
        self.front_view_id = front_view_id
        self.mask_source = mask_source

    def _out_path(self, ctx: RunContext) -> Path:
        return ctx.work_dir / "wan" / "overlay.png"

    def _observation_masks(self, state: SceneState) -> list[np.ndarray]:
        masks = []
        for part in state.graph:
            if part.is_base:
                continue
            obs = part.observation(self.front_view_id)
            if obs is not None and obs.mask.any():
                masks.append(obs.mask)
        return masks

    def _face_masks(self, state: SceneState) -> list[np.ndarray]:
        if state.face_labels is None:
            raise ValueError("PartOverlayStage needs state.face_labels (run segmentation first)")
        view = state.views.get(self.front_view_id)
        if view is None or view.face_ids is None or view.face_ids.size == 0:
            raise ValueError(
                f"front view {self.front_view_id} has no rasterization; "
                "run the rasterization stage first"
            )
        return list(part_face_masks(state.graph, view.face_ids, state.face_labels).values())

    def _masks(self, state: SceneState) -> list[np.ndarray]:
        if self.mask_source == "observations":
            masks = self._observation_masks(state)
            if masks:
                return masks
            self.log.warning("no part masks in front view %d, drawing from the segmentation",
                             self.front_view_id)
        return self._face_masks(state)

    def run(self, state: SceneState, ctx: RunContext) -> SceneState:
        if state.image_path is None:
            raise ValueError("PartOverlayStage needs state.image_path (the front render)")

        masks = self._masks(state)
        image = cv2.imread(str(state.image_path))
        if image is None:
            raise RuntimeError(f"could not read the front render at {state.image_path}")
        masks = [_fit(m, image.shape[:2]) for m in masks]

        out = overlay.draw_masks(
            state.image_path, masks, self._out_path(ctx),
            alpha=self.alpha, contrast_aware=False,
        )
        if out is None:
            raise RuntimeError(f"could not read the front render at {state.image_path}")
        state.overlay_path = out
        self.log.info("wrote part overlay with %d part(s) -> %s", len(masks), out.name)
        return state

    def cache_key(self, state: SceneState, ctx: RunContext) -> str | None:
        masks = self._masks(state)
        return digest(Path(state.image_path), masks, self.mask_source, self.alpha)

    def load_cache(self, state: SceneState, ctx: RunContext) -> SceneState | None:
        out = self._out_path(ctx)
        if not out.exists():
            return None
        state.overlay_path = out
        return state


def _fit(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Resize a mask to the render's size if the two differ."""
    mask = np.asarray(mask, dtype=bool)
    if mask.shape == shape:
        return mask
    resized = cv2.resize(mask.astype(np.uint8), (shape[1], shape[0]),
                         interpolation=cv2.INTER_NEAREST)
    return resized.astype(bool)
