from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from rest2art.stages.corefine import grounding
from rest2art.stages.corefine.config import CorefineConfig, CrossViewConfig
from rest2art.stages.corefine.tree import group_by_depth, sanitize, union_trees
from rest2art.stages.corefine.types import (
    CorefineResult,
    Detection,
    MaskRecord,
    Reference,
    ViewImage,
)
from rest2art.utils import overlay
from rest2art.utils.logging import get_logger

log = get_logger(__name__)

# transparency of the excess-detection overlay shown to the VLM for revision
_REVISION_OVERLAY_ALPHA = 0.3


class CoRefiner:
    """Runs the verification loop over one object's views."""

    def __init__(
        self,
        grounder: grounding.PartGrounder,
        vlm=None,
        config: CorefineConfig | None = None,
        debug_dir: Path | None = None,
    ) -> None:
        self.cfg = config or CorefineConfig()
        self.grounder = grounder
        self.vlm = vlm
        self.debug_dir = debug_dir
        self._scratch: Path | None = None

    def _det_key(self, depth: int, label: str):
        return (depth, label) if self.cfg.verification.depth_aware_keys else label

    def _overlay_scratch(self) -> Path:
        if self.debug_dir is not None:
            self.debug_dir.mkdir(parents=True, exist_ok=True)
            return self.debug_dir
        if self._scratch is None:
            import tempfile
            self._scratch = Path(tempfile.mkdtemp(prefix="rest2art_corefine_"))
        return self._scratch

    def cleanup(self) -> None:
        """Remove the temp dir of revision overlays, if one was created."""
        if self._scratch is not None:
            import shutil
            shutil.rmtree(self._scratch, ignore_errors=True)
            self._scratch = None

    def run(self, tree: list[dict], views: list[ViewImage]) -> CorefineResult:
        if not views:
            raise ValueError("co-refinement needs at least one view")

        tree = sanitize(tree)
        stats: dict = {}
        rounds = 0
        detections: dict[int, dict] = {}
        for rounds in range(1, max(1, self.cfg.verification.max_rounds) + 1):
            log.info("=== verification round %d/%d ===", rounds, self.cfg.verification.max_rounds)
            detections, revised = self._verify(tree, views, final=rounds == self.cfg.verification.max_rounds)
            if revised is None:
                break
            log.info("tree revised, restarting verification")
            tree = sanitize(revised)

        references = self._select_references(detections)
        records, prompts = self._anchor(tree, references, views)
        records += self._fill_views(tree, detections, references, prompts, views, records)

        records = self._prune(records, stats)
        stats["rounds"] = rounds
        stats["masks"] = len(records)
        return CorefineResult(tree=tree, records=records, rounds=rounds,
                              prompts_3d=prompts, stats=stats)

    def _verify(
        self, tree: list[dict], views: list[ViewImage], final: bool
    ) -> tuple[dict[int, dict], list[dict] | None]:
        """Ground every label in every view; return detections and, if the tree
        looks incomplete, a VLM-revised tree to restart with."""
        levels = group_by_depth(tree)
        detections: dict[int, dict] = defaultdict(dict)
        excess_views: dict = defaultdict(list)

        for view in views:
            for depth in sorted(levels):
                for label, nodes in levels[depth].items():
                    found = self.grounder.ground(str(view.path), label)
                    det = Detection(
                        view_id=view.view_id, label=label,
                        masks=found[0] if found else None,
                        boxes=found[1] if found else None,
                        scores=found[2] if found else None,
                        expected=len(nodes), nodes=nodes,
                    )
                    key = self._det_key(depth, label)
                    detections[view.view_id][key] = det
                    if det.excess:
                        excess_views[key].append((view.view_id, det))

        revised = None if final else self._revise(tree, views, excess_views)
        if revised is None:
            for entries in excess_views.values():
                for _, det in entries:
                    det.unresolved_excess = True
        return detections, revised

    def _revise(
        self, tree: list[dict], views: list[ViewImage],
        excess: dict[str, list[tuple[int, Detection]]],
    ) -> list[dict] | None:
        """Ask the VLM to correct the tree for the first label that over-detects
        across at least ``min_overdetection_views`` views."""
        if self.vlm is None:
            return None
        threshold = self.cfg.verification.min_overdetection_views

        for entries in excess.values():
            view_id, det = entries[0]
            label = det.label
            if len(entries) < threshold:
                log.info("'%s': excess in %d view(s) < %d, not revising",
                         label, len(entries), threshold)
                continue

            view = next(v for v in views if v.view_id == view_id)
            shot = overlay.draw_masks(
                view.path, det.masks,
                self._overlay_scratch() / f"excess_{label}_view{view_id}.png",
                alpha=_REVISION_OVERLAY_ALPHA,
            )
            if shot is None:
                # no overlay means no image to revise against
                log.error("'%s': could not render the overlay, skipping revision", label)
                continue

            log.info("'%s': excess in %d views -> asking VLM to revise", label, len(entries))
            try:
                proposed = self.vlm.revise(
                    str(views[0].path), str(shot), tree, label,
                    detected=max(d.count for _, d in entries), expected=det.expected,
                )
            except Exception as exc:                                # noqa: BLE001
                log.error("VLM revision failed (%s), keeping tree", exc)
                return None

            if not any(n["name"] != "base" for n in proposed):
                # a parts-less revision is a malformed reply; keep the tree
                log.warning("VLM revision returned no parts, keeping tree")
                return None

            merged = union_trees(tree, proposed, self.cfg.verification)
            if _census(merged) == _census(tree):
                log.info("revision left the tree unchanged")
                return None
            return merged
        return None

    def _select_references(self, detections: dict[int, dict]) -> dict:
        """The view where the count agrees and confidence is highest."""
        keys = {k for view in detections.values() for k in view}
        references: dict = {}

        for key in sorted(keys, key=str):
            candidates = [d[key] for d in detections.values() if key in d and d[key].count]
            if not candidates:
                log.warning("'%s': not detected in any view", key)
                continue
            agreeing = [d for d in candidates if d.agrees and not d.unresolved_excess]
            if agreeing:                       # all agree on the count -> most confident wins
                best = max(agreeing, key=lambda d: d.mean_score)
            else:                              # none agree -> the view that saw the most, then score
                best = max(candidates, key=lambda d: (d.count, d.mean_score))
            references[key] = Reference(label=best.label, view_id=best.view_id, detection=best)
            log.info("'%s': reference view %d (%d/%d, score %.3f)%s", best.label, best.view_id,
                     best.count, best.expected, best.mean_score,
                     "" if agreeing else " [fallback]")
        return references

    def _anchor(
        self, tree: list[dict], references: dict[str, Reference], views: list[ViewImage]
    ) -> tuple[list[MaskRecord], dict[int, np.ndarray]]:
        """Assign the reference view's masks to concrete parts, then lift each to 3D.

        Same-label instances are matched left-to-right by box centre.
        """
        by_view = {v.view_id: v for v in views}
        records: list[MaskRecord] = []
        prompts: dict[int, np.ndarray] = {}
        levels = group_by_depth(tree)

        for depth in sorted(levels):
            for label in levels[depth]:
                ref = references.get(self._det_key(depth, label))
                if ref is None:
                    continue
                det, view = ref.detection, by_view[ref.view_id]
                order = _left_to_right(det.boxes)
                nodes = sorted(det.nodes, key=lambda n: n["id"])

                for slot in range(min(det.count, det.expected)):
                    idx, node = order[slot], nodes[slot]
                    mask = det.masks[idx]
                    records.append(MaskRecord(
                        part_id=node["id"], view_id=view.view_id, mask=mask,
                        score=float(det.scores[idx]), source="reference",
                        bbox=_bbox(mask),
                    ))
                    lifted = grounding.lift_mask_to_3d(
                        mask, view.depth, view.intrinsics, view.extrinsics)
                    if lifted is not None:
                        prompts[node["id"]] = lifted

        log.info("anchored %d reference mask(s), lifted %d to 3D", len(records), len(prompts))
        return records, prompts

    def _fill_views(
        self,
        tree: list[dict],
        detections: dict[int, dict[str, Detection]],
        references: dict[str, Reference],
        prompts: dict[int, np.ndarray],
        views: list[ViewImage],
        anchored: list[MaskRecord],
    ) -> list[MaskRecord]:
        """Recover each part in the views its reference did not cover."""
        by_id = {n["id"]: n for n in tree}
        parent_masks = {(r.part_id, r.view_id): r.mask for r in anchored}
        levels = group_by_depth(tree)
        cfg = self.cfg.cross_view
        ref_area = {r.part_id: r.area for r in anchored}
        out: list[MaskRecord] = []

        for depth in sorted(levels):
            for label in levels[depth]:
                ref = references.get(self._det_key(depth, label))
                if ref is None:
                    continue
                for view in views:
                    if view.view_id == ref.view_id:
                        continue
                    det = detections.get(view.view_id, {}).get(self._det_key(depth, label))
                    nodes = sorted(ref.detection.nodes, key=lambda n: n["id"])
                    pmasks = {n["id"]: self._point_mask(n["id"], prompts, view, cfg)
                              for n in nodes}
                    forced = (self._hungarian_match(nodes, pmasks, det, cfg)
                              if cfg.assignment == "hungarian" else {})
                    claimed: set[int] = set()

                    for node in nodes:
                        record = self._resolve_one(
                            node, by_id, det, pmasks[node["id"]], forced.get(node["id"]),
                            view, claimed, parent_masks, ref_area.get(node["id"], 0), cfg,
                        )
                        if record is not None:
                            out.append(record)
                            parent_masks[(node["id"], view.view_id)] = record.mask
        log.info("cross-view fill produced %d mask(s)", len(out))
        return out

    def _resolve_one(
        self, node: dict, by_id: dict[int, dict], det: Detection | None,
        point_mask: np.ndarray | None, forced_idx: int | None,
        view: ViewImage, claimed: set[int],
        parent_masks: dict, ref_area: int, cfg: CrossViewConfig,
    ) -> MaskRecord | None:
        part_id = node["id"]

        text_masks = det.masks if det is not None else None
        text_scores = det.scores if det is not None else None
        mask, score, source = None, 0.0, ""

        if point_mask is not None and text_masks is not None and len(text_masks):
            if cfg.assignment == "hungarian":
                idx = forced_idx if (forced_idx is not None and forced_idx not in claimed) else None
                iou = _iou(text_masks[idx], point_mask) if idx is not None else 0.0
            else:
                idx, iou = _best_match(text_masks, point_mask, claimed)
            if idx is not None and iou > cfg.match_iou:
                claimed.add(idx)
                text_mask = text_masks[idx]
                score = float(text_scores[idx])
                point_area = int(point_mask.sum())
                ratio = (int(text_mask.sum()) / point_area) if point_area else float("inf")

                if 0 < ref_area < cfg.small_part_area:
                    # small parts have noisy 3D prompts; the text mask wins
                    mask, source = text_mask, "text (small part)"
                elif cfg.area_ratio_lower <= ratio <= cfg.area_ratio_upper:
                    mask, source = point_mask, "point (corroborated)"
                else:
                    mask, source = text_mask, "text (area mismatch)"

        if mask is None and text_masks is not None and len(text_masks):
            parent_mask = self._parent_mask(node, by_id, parent_masks, view.view_id)
            idx = _pick_text(text_masks, text_scores, claimed, parent_mask, cfg)
            if idx is not None:
                claimed.add(idx)
                mask, score, source = text_masks[idx], float(text_scores[idx]), "text"

        if mask is None:
            return None

        parent_mask = self._parent_mask(node, by_id, parent_masks, view.view_id)
        if parent_mask is not None:
            mask = _clip_to_parent(mask, parent_mask, cfg)
            if mask is None:
                return None

        return MaskRecord(part_id=part_id, view_id=view.view_id, mask=mask,
                          score=score, source=source, bbox=_bbox(mask))

    def _hungarian_match(
        self, nodes: list[dict], point_masks: dict[int, np.ndarray | None],
        det: Detection | None, cfg: CrossViewConfig,
    ) -> dict[int, int]:
        rows = [n["id"] for n in nodes if point_masks.get(n["id"]) is not None]
        if not rows or det is None or det.masks is None or not len(det.masks):
            return {}
        iou = np.array([[_iou(point_masks[pid], t) for t in det.masks] for pid in rows])

        from scipy.optimize import linear_sum_assignment
        r, c = linear_sum_assignment(iou, maximize=True)
        return {rows[i]: int(j) for i, j in zip(r, c) if iou[i, j] > cfg.match_iou}

    def _point_mask(self, part_id: int, prompts: dict[int, np.ndarray],
                    view: ViewImage, cfg: CrossViewConfig) -> np.ndarray | None:
        """Prompt SAM at this part's 3D points, dropping ones the surface hides."""
        points = prompts.get(part_id)
        if points is None or view.intrinsics is None or view.extrinsics is None:
            return None

        uv = view.camera.project(points).astype(int)
        h, w = (view.depth.shape if view.depth is not None
                else (view.camera.height, view.camera.width))
        keep = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)

        if view.depth is not None and keep.any():
            depths = grounding.camera_depths(points, view.extrinsics)
            for i in np.where(keep)[0]:
                z = view.depth[uv[i, 1], uv[i, 0]]
                if z > 0 and depths[i] > z * cfg.occlusion_slack:
                    keep[i] = False

        return self.grounder.prompt(str(view.path), uv[keep]) if keep.any() else None

    def _parent_mask(self, node: dict, by_id: dict[int, dict],
                     parent_masks: dict, view_id: int) -> np.ndarray | None:
        parent = node.get("parent", -1)
        if parent in (-1, 0) or parent not in by_id:
            return None
        return parent_masks.get((parent, view_id))

    def _prune(self, records: list[MaskRecord], stats: dict) -> list[MaskRecord]:
        """Drop empty masks, uncorroborated point guesses, and area outliers."""
        before = len(records)
        records = [r for r in records if r.area > 0]
        by_part: dict[int, list[MaskRecord]] = defaultdict(list)
        for r in records:
            by_part[r.part_id].append(r)

        cfg = self.cfg.view_filter
        kept: list[MaskRecord] = []
        for part_id, group in by_part.items():
            if len(group) >= cfg.min_views:
                areas = np.array([r.area for r in group], dtype=float)
                q1, q3 = np.percentile(areas, [25, 75])
                span = q3 - q1
                lo, hi = q1 - cfg.iqr_multiplier * span, q3 + cfg.iqr_multiplier * span
                survivors = [r for r, a in zip(group, areas) if lo <= a <= hi]
                if len(survivors) < len(group):
                    log.info("part %d: dropped %d area-outlier view(s)",
                             part_id, len(group) - len(survivors))
                group = survivors
            kept += group

        stats["pruned"] = before - len(kept)
        log.info("validation kept %d/%d mask(s)", len(kept), before)
        return kept



def _left_to_right(boxes: np.ndarray | None) -> list[int]:
    if boxes is None or not len(boxes):
        return []
    return list(np.argsort((boxes[:, 0] + boxes[:, 2]) / 2.0))


def _bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _best_match(text_masks, point_mask, claimed) -> tuple[int | None, float]:
    """Unclaimed text mask with the highest IoU against the prompted mask."""
    free = [i for i in range(len(text_masks)) if i not in claimed]
    if not free:
        return None, 0.0
    cand = text_masks[free]
    inter = (cand & point_mask).reshape(len(free), -1).sum(axis=1)
    union = (cand | point_mask).reshape(len(free), -1).sum(axis=1)
    iou = np.divide(inter, union, out=np.zeros(len(free), float), where=union > 0)
    best = int(iou.argmax())
    return (free[best], float(iou[best])) if iou[best] > 0 else (None, 0.0)


def _pick_text(text_masks, text_scores, claimed, parent_mask, cfg) -> int | None:
    """Best unclaimed text mask: nearest the parent if there is one, else top score."""
    free = [i for i in range(len(text_masks)) if i not in claimed]
    if not free:
        return None
    if parent_mask is not None:
        scored = [(i, _containment(text_masks[i], parent_mask)) for i in free]
        scored = [(i, v) for i, v in scored if v >= cfg.parent_containment]
        if scored:
            return max(scored, key=lambda t: t[1])[0]
        return None
    return max(free, key=lambda i: float(text_scores[i]))


def _clip_to_parent(mask, parent_mask, cfg) -> np.ndarray | None:
    """Clip a child to its parent; None if almost nothing survives."""
    area = int(mask.sum())
    if area == 0:
        return None
    if _containment(mask, parent_mask) < cfg.parent_containment:
        return None
    clipped = mask & parent_mask
    if int(clipped.sum()) / area < cfg.parent_clip_retain:
        return None
    return clipped


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def _containment(child: np.ndarray, parent: np.ndarray) -> float:
    area = child.sum()
    return float(np.logical_and(child, parent).sum() / area) if area else 0.0


def _census(tree: list[dict]) -> dict[str, int]:
    """Part counts by label."""
    counts: dict[str, int] = defaultdict(int)
    for node in tree:
        if node["name"] != "base":
            counts[node["name"]] += 1
    return dict(counts)
