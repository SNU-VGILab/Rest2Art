from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from rest2art.stages.corefine.config import GroundingConfig
from rest2art.utils.logging import get_logger

log = get_logger(__name__)

_MAX_SILENT_PROMPT_FAILURES = 5


class PartGrounder:
    """SAM 3 wrapped for tree-conditioned part detection."""

    def __init__(self, cfg: GroundingConfig | None = None, device: str = "cuda") -> None:
        self.cfg = cfg or GroundingConfig()
        self.device = device
        self._model = None
        self._processor = None
        self._prompt_calls = 0
        self._prompt_failures = 0

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        log.info("loading SAM 3 (with point interactivity) on %s", self.device)
        self._model = build_sam3_image_model(
            enable_inst_interactivity=True, device=self.device)
        self._processor = Sam3Processor(self._model)

    def ground(self, image_path: str, label: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Every instance of ``label`` as ``(masks, boxes, scores)``, or None if none."""
        self._ensure_loaded()
        state = self._processor.set_image(Image.open(image_path))
        out = self._processor.set_text_prompt(state=state, prompt=f"{label.lower()}.")

        masks, boxes, scores = (_to_numpy(out[k]) for k in ("masks", "boxes", "scores"))
        if masks is None or len(masks) == 0:
            return None
        if masks.ndim == 4:
            masks = masks.squeeze(1)
        masks = masks.astype(bool)

        if len(masks) > 1:
            masks, boxes, scores = self._drop_duplicates(masks, boxes, scores)
        return masks, boxes, scores

    def prompt(self, image_path: str, points_2d: np.ndarray) -> np.ndarray | None:
        """Mask around the given foreground points, or None if the query fails."""
        self._ensure_loaded()
        self._prompt_calls += 1
        try:
            state = self._processor.set_image(Image.open(image_path))
            masks, scores, _ = self._model.predict_inst(
                state,
                point_coords=points_2d,
                point_labels=np.ones(len(points_2d), dtype=int),
                multimask_output=True,
            )
            return np.asarray(masks[int(np.argmax(scores))]).astype(bool)
        except Exception as exc:                                    # noqa: BLE001
            self._prompt_failures += 1
            if self._prompt_failures == self._prompt_calls >= _MAX_SILENT_PROMPT_FAILURES:
                raise RuntimeError(
                    f"SAM 3 point prompting failed on all {self._prompt_calls} calls; last error: {exc}"
                ) from exc
            log.warning("point prompt failed: %s", exc)
            return None

    def _drop_duplicates(self, masks, boxes, scores):
        """Greedy NMS over masks to collapse duplicate detections."""
        flat = masks.reshape(len(masks), -1)
        inter = flat.astype(np.float32) @ flat.astype(np.float32).T
        areas = flat.sum(axis=1)
        union = areas[:, None] + areas[None, :] - inter
        iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)

        keep, removed = [], set()
        for i in np.argsort(-scores):
            if i in removed:
                continue
            keep.append(i)
            removed.update(j for j in range(len(masks))
                           if j != i and iou[i, j] >= self.cfg.duplicate_iou)
        keep = sorted(keep)
        if len(keep) < len(masks):
            log.debug("dropped %d duplicate mask(s)", len(masks) - len(keep))
        return masks[keep], boxes[keep], scores[keep]


# below this many mask pixels, use only the median pixel as the prompt
_MIN_MASK_PIXELS_FOR_QUARTILES = 10


def lift_mask_to_3d(
    mask: np.ndarray,
    depth: np.ndarray | None,
    intrinsics: np.ndarray | None,
    extrinsics: np.ndarray | None,
) -> np.ndarray | None:
    """A few world-space points on the surface a mask covers."""
    if depth is None or intrinsics is None:
        return None
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None

    mx, my = np.median(xs), np.median(ys)
    nearest = int(np.argmin((xs - mx) ** 2 + (ys - my) ** 2))
    samples = [(int(xs[nearest]), int(ys[nearest]))]
    # add quartile prompts only when the mask is large enough for distinct pixels
    if len(xs) > _MIN_MASK_PIXELS_FOR_QUARTILES:
        samples += [(int(xs[len(xs) // 4]), int(ys[len(ys) // 4])),
                    (int(xs[3 * len(xs) // 4]), int(ys[3 * len(ys) // 4]))]

    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    points = [[(x - cx) * depth[y, x] / fx, (y - cy) * depth[y, x] / fy, depth[y, x]]
              for x, y in samples if depth[y, x] > 0]
    if not points:
        return None

    points = np.asarray(points, dtype=np.float64)
    if extrinsics is None:
        return points
    cam_to_world = np.linalg.inv(extrinsics)
    homo = np.hstack([points, np.ones((len(points), 1))])
    return (cam_to_world @ homo.T).T[:, :3]


def camera_depths(points_3d: np.ndarray, extrinsics: np.ndarray) -> np.ndarray:
    """Camera-space z of each world point."""
    homo = np.concatenate([np.asarray(points_3d), np.ones((len(points_3d), 1))], axis=1)
    return (extrinsics @ homo.T).T[:, 2]


def _to_numpy(x):
    if x is None:
        return None
    if torch.is_tensor(x):
        return x.detach().cpu().float().numpy()
    return np.asarray(x)
