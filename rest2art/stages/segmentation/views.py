from __future__ import annotations

import numpy as np

from rest2art.stages.segmentation.config import ViewSelectionConfig
from rest2art.stages.segmentation.hierarchy import PartHierarchy
from rest2art.stages.segmentation.types import SegmentationInput, ViewRanking
from rest2art.utils.logging import get_logger

log = get_logger(__name__)


def rank_views(
    data: SegmentationInput,
    hierarchy: PartHierarchy,
    cfg: ViewSelectionConfig,
) -> dict[int, ViewRanking]:
    rankings: dict[int, ViewRanking] = {}

    for index, part in enumerate(data.parts):
        ranking = ViewRanking(part_index=index)
        rankings[index] = ranking
        if index == data.base_index or hierarchy.is_child(index):
            continue

        scores = {
            obs.view_id: _score(obs.confidence, obs.area, cfg.log_area_weight)
            for obs in part.observations
            if obs.view_id in data.views and obs.area > 0
        }
        if not scores:
            log.warning("part '%s' has no usable view", part.name)
            continue

        child_views = [
            {o.view_id for o in data.parts[c].observations}
            for c in hierarchy.children_of(index)
        ]
        if child_views and cfg.child_view_bonus > 0:
            scores = {
                v: s * (1.0 + cfg.child_view_bonus
                        * sum(v in seen for seen in child_views) / len(child_views))
                for v, s in scores.items()
            }

        ordered = sorted(scores, key=scores.get, reverse=True)
        if cfg.max_views_per_part > 0:
            ordered = ordered[: cfg.max_views_per_part]

        ranking.scores = scores
        ranking.selected = ordered
        log.info("part '%s': %d/%d views, best=%d (score %.2f)",
                 part.name, len(ordered), len(scores), ordered[0], scores[ordered[0]])

    return rankings


def _score(confidence: float, area: int, log_weight: bool) -> float:
    return float(confidence * (np.log1p(area) if log_weight else area))
