from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from rest2art.utils.logging import get_logger

log = get_logger(__name__)

PALETTE: tuple[tuple[int, int, int], ...] = (
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
    (255, 0, 255), (0, 255, 255), (255, 128, 0), (128, 0, 255),
    (0, 255, 128), (128, 255, 0), (255, 0, 128), (0, 128, 255),
    (192, 192, 0), (192, 0, 192), (0, 192, 192), (255, 192, 0),
    (192, 255, 0), (0, 255, 192), (255, 0, 192), (192, 0, 255),
)

MIN_CONTRAST = 100.0


def draw_masks(
    image_path: str | Path,
    masks,
    out_path: str | Path,
    *,
    alpha: float = 0.5,
    contrast_aware: bool = True,
) -> Path | None:
    """Blend ``masks`` over the image and save it."""
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        log.error("cannot read %s", image_path)
        return None

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    overlay = rgb.copy()

    index = 0
    for mask in masks:
        mask = np.asarray(mask, dtype=bool)
        if not mask.any():
            index += 1
            continue
        if contrast_aware:
            colour, index = _contrasting(rgb[mask].mean(axis=0), index)
        else:
            colour = PALETTE[index % len(PALETTE)]
        overlay[mask] = colour
        index += 1

    blended = cv2.addWeighted(rgb, 1 - alpha, overlay, alpha, 0)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(blended, cv2.COLOR_RGB2BGR))
    return out_path


def _contrasting(region_mean: np.ndarray, start: int) -> tuple[tuple[int, int, int], int]:
    """First palette colour far enough from the region's own colour."""
    for offset in range(len(PALETTE)):
        candidate = PALETTE[(start + offset) % len(PALETTE)]
        if float(np.linalg.norm(np.asarray(candidate) - region_mean)) > MIN_CONTRAST:
            return candidate, start + offset
    return PALETTE[start % len(PALETTE)], start
