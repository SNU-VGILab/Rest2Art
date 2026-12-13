from __future__ import annotations

import cv2
import numpy as np

from rest2art.data.observations import PartObservation, ViewRasterization
from rest2art.stages.segmentation.config import EvidenceConfig
from rest2art.stages.segmentation.hierarchy import PartHierarchy
from rest2art.stages.segmentation.types import Evidence, SegmentationInput, ViewRanking
from rest2art.utils.logging import get_logger

log = get_logger(__name__)


def lift_masks(
    data: SegmentationInput,
    hierarchy: PartHierarchy,
    rankings: dict[int, ViewRanking],
    cfg: EvidenceConfig,
) -> Evidence:
    """Accumulate mask (and optionally box) evidence into an (F, P) score array."""
    scores = np.zeros((data.num_faces, data.num_parts), dtype=np.float32)

    for index, part in enumerate(data.parts):
        if index == data.base_index or hierarchy.is_child(index):
            continue
        ranking = rankings[index]
        touched = 0

        for view_id in ranking.selected:
            obs = part.observation(view_id)
            view = data.views.get(view_id)
            if obs is None or view is None or obs.confidence < cfg.min_confidence:
                continue

            mask = _prepare_mask(obs, view, data, hierarchy, index, cfg)
            if mask is None:
                continue

            weight = obs.confidence * ranking.weight(view_id)
            mask_support = _face_support(view.face_ids, mask)
            box_support = (
                _face_support(view.face_ids, _box_region(obs, mask, view.shape, cfg))
                if cfg.use_bbox and obs.bbox else {}
            )
            _accumulate(scores[:, index], weight, mask_support, box_support, cfg)
            touched += len(mask_support)

        log.info("part '%s': %d views lifted, %d face hits", part.name,
                 len(ranking.selected), touched)

    return Evidence(face_scores=scores)


def assign_labels(
    evidence: Evidence, base_index: int, min_score: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Argmax over accumulated evidence. Faces no view supported fall to base."""
    scores = evidence.face_scores
    labels = np.argmax(scores, axis=1).astype(np.int32)
    best = scores.max(axis=1)

    unseen = best <= min_score
    labels[unseen] = base_index

    peak = scores.max() if scores.size and scores.max() > 0 else 1.0
    confidences = np.clip(best / (peak + 1e-8), 0.0, 1.0).astype(np.float32)
    confidences[unseen] = 0.0

    log.info("%d/%d faces had no evidence -> base", int(unseen.sum()), len(labels))
    return labels, confidences


def _prepare_mask(
    obs: PartObservation,
    view: ViewRasterization,
    data: SegmentationInput,
    hierarchy: PartHierarchy,
    index: int,
    cfg: EvidenceConfig,
) -> np.ndarray | None:
    mask = obs.mask
    if mask.shape != view.shape:
        log.warning("view %d: mask %s != raster %s, skipping",
                    obs.view_id, mask.shape, view.shape)
        return None

    if cfg.mask_erode_ratio > 0:
        mask = _erode(mask, cfg.mask_erode_ratio)

    # a part owns its children's surface -> union their masks in
    for child in hierarchy.children_of(index):
        child_obs = data.parts[child].observation(obs.view_id)
        if child_obs is not None and child_obs.mask.shape == mask.shape:
            mask = mask | child_obs.mask

    return mask


def _face_support(face_ids: np.ndarray, region: np.ndarray) -> dict[int, int]:
    """Pixel count per face inside ``region``."""
    hit = face_ids[region]
    hit = hit[hit >= 0]
    if hit.size == 0:
        return {}
    faces, counts = np.unique(hit, return_counts=True)
    return dict(zip(faces.tolist(), counts.tolist()))


def _box_region(
    obs: PartObservation, mask: np.ndarray, shape: tuple[int, int], cfg: EvidenceConfig
) -> np.ndarray:
    """Where box evidence applies: by default a band just outside the mask,
    where a tight mask under-covers the part."""
    h, w = shape
    x1, y1, x2, y2 = obs.bbox
    box = np.zeros((h, w), dtype=bool)
    box[max(0, y1):min(h, y2), max(0, x1):min(w, x2)] = True

    if cfg.bbox_mode == "full_bbox" or cfg.band_dilate <= 0:
        return box

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                  (2 * cfg.band_dilate + 1,) * 2)
    ring = cv2.dilate(mask.astype(np.uint8), k).astype(bool) & ~mask
    return box & ring


def _accumulate(
    column: np.ndarray,
    weight: float,
    mask_support: dict[int, int],
    box_support: dict[int, int],
    cfg: EvidenceConfig,
) -> None:
    """Add one view's contribution to one part's score column, in place."""
    if not mask_support:
        return

    norm = 1.0
    if cfg.normalize:
        total = sum(mask_support.values()) + sum(box_support.values())
        norm = 1.0 / (total + 1e-8)

    faces = np.fromiter(mask_support.keys(), dtype=np.int64, count=len(mask_support))
    pixels = np.fromiter(mask_support.values(), dtype=np.float32, count=len(mask_support))
    np.add.at(column, faces, weight * norm * pixels)

    # box evidence only reinforces faces the mask already saw
    box_faces = [f for f in box_support if f in mask_support]
    if box_faces:
        pixels = np.array([box_support[f] for f in box_faces], dtype=np.float32)
        np.add.at(column, np.array(box_faces, dtype=np.int64),
                  cfg.bbox_alpha * weight * norm * pixels)


def _erode(mask: np.ndarray, ratio: float) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return mask
    short = min(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1)
    px = max(1, int(round(short * ratio)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1,) * 2)
    return cv2.erode(mask.astype(np.uint8), k).astype(bool)
