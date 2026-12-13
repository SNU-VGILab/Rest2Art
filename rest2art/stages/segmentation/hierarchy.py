from __future__ import annotations

import numpy as np

from rest2art.data.scene_state import PartNode
from rest2art.stages.segmentation.config import HierarchyConfig
from rest2art.utils.logging import get_logger

log = get_logger(__name__)


class PartHierarchy:
    """Parent/child relations over a part list, resolved once and queried often.

    Indices are positions in the part list (the label space), not part ids.
    """

    def __init__(self, parts: list[PartNode], base_index: int, cfg: HierarchyConfig) -> None:
        self.parts = parts
        self.base_index = base_index
        self._parent: dict[int, int] = {}
        self._children: dict[int, list[int]] = {}

        if cfg.aggregate_children:
            self._resolve(cfg)

    def parent_of(self, index: int) -> int | None:
        return self._parent.get(index)

    def children_of(self, index: int) -> list[int]:
        return self._children.get(index, [])

    def is_child(self, index: int) -> bool:
        return index in self._parent

    @property
    def child_indices(self) -> set[int]:
        """Parts merged into a parent; they never appear as a face label."""
        return set(self._parent)

    def _attach(self, child: int, parent: int, how: str) -> None:
        self._parent[child] = parent
        self._children.setdefault(parent, []).append(child)
        log.info("  %s -> %s (%s)", self.parts[child].name, self.parts[parent].name, how)

    def _resolve(self, cfg: HierarchyConfig) -> None:
        id_to_index = {p.part_id: i for i, p in enumerate(self.parts)}
        base_id = self.parts[self.base_index].part_id

        # 1. tree: a part parented to the base is independent; only one hanging
        #    off another movable part gets merged.
        on_base: set[int] = set()
        for i, part in enumerate(self.parts):
            if i == self.base_index or part.parent is None:
                continue
            if part.parent == base_id:
                on_base.add(i)
                continue
            parent_index = id_to_index.get(part.parent)
            if parent_index is not None and parent_index != self.base_index:
                self._attach(i, parent_index, "tree")

        settled = set(self._parent) | on_base | {self.base_index}
        label_to_index = {p.name.lower(): i for i, p in enumerate(self.parts)}

        # 2. label pattern: "drawer_handle" -> "drawer"
        for i, part in enumerate(self.parts):
            if i in settled:
                continue
            parent_label = _strip_child_suffix(part.name, cfg.child_suffixes)
            parent_index = label_to_index.get(parent_label) if parent_label else None
            if parent_index is not None and parent_index != self.base_index:
                self._attach(i, parent_index, "label")

        settled |= set(self._parent)

        # 3. image-space proximity: attach an unattached child to the candidate
        #    parent nearest in mean bbox height.
        heights = {i: h for i, h in ((i, _mean_bbox_y(p)) for i, p in enumerate(self.parts))
                   if h is not None}
        candidates = [
            i for i, p in enumerate(self.parts)
            if i != self.base_index and p.name.lower() in cfg.orphan_parent_labels and i in heights
        ]
        for i, part in enumerate(self.parts):
            if i in settled or i not in heights:
                continue
            if part.name.lower() not in cfg.orphan_child_labels or not candidates:
                continue
            nearest = min(candidates, key=lambda c: abs(heights[i] - heights[c]))
            self._attach(i, nearest, f"proximity, dy={abs(heights[i] - heights[nearest]):.0f}px")


def _strip_child_suffix(label: str, suffixes: tuple[str, ...]) -> str | None:
    tokens = label.lower().split("_")
    if len(tokens) >= 2 and tokens[-1] in suffixes:
        return "_".join(tokens[:-1])
    return None


def _mean_bbox_y(part: PartNode) -> float | None:
    ys = [(o.bbox[1] + o.bbox[3]) / 2.0 for o in part.observations if o.bbox]
    return float(np.mean(ys)) if ys else None
