from __future__ import annotations

import numpy as np


def part_face_masks(graph, face_ids: np.ndarray, face_labels) -> dict[int, np.ndarray]:
    """One boolean mask per movable part, from the front view's face buffer."""
    labels = np.asarray(face_labels)
    if labels.size == 0:
        return {}
    pixel_label = np.where(face_ids >= 0, labels[face_ids.clip(min=0)], -1)
    base_index = next((i for i, p in enumerate(graph) if p.is_base), 0)
    masks: dict[int, np.ndarray] = {}
    for index, part in enumerate(graph):
        if index == base_index:
            continue
        mask = pixel_label == index
        if mask.any():
            masks[part.part_id] = mask
    return masks
