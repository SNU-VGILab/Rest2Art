from __future__ import annotations

from collections import defaultdict

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import KDTree

from rest2art.stages.segmentation.config import RefinementConfig
from rest2art.stages.segmentation.hierarchy import PartHierarchy
from rest2art.stages.segmentation.topology import label_components
from rest2art.stages.segmentation.types import (
    Evidence,
    MeshGraph,
    SegmentationInput,
    ViewRanking,
)
from rest2art.utils.logging import get_logger

log = get_logger(__name__)

UNASSIGNED = -1


def refine(
    data: SegmentationInput,
    graph: MeshGraph,
    hierarchy: PartHierarchy,
    rankings: dict[int, ViewRanking],
    evidence: Evidence,
    face_labels: np.ndarray,
    cfg: RefinementConfig,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return refined ``(face_labels, vertex_labels, stats)``."""
    stats: dict = {}

    vertex_labels, unassigned = _pool(data, graph, face_labels, cfg, stats)
    vertex_labels, candidates = _propagate(
        data, graph, vertex_labels, unassigned, rankings, cfg, stats
    )
    rejected = np.empty(0, dtype=np.int64)
    if cfg.verify_by_projection:
        vertex_labels = _verify(
            data, hierarchy, rankings, vertex_labels, unassigned, candidates, cfg, stats
        )
        rejected = np.array([v for v in candidates if vertex_labels[v] == data.base_index],
                            dtype=np.int64)

    labels = _transfer_to_faces(data, vertex_labels, face_labels, cfg)

    if cfg.recover_base_faces:
        labels = _recover_base_faces(data, labels, evidence, cfg, stats, rejected)
    if cfg.prune_small_components:
        labels = _prune_small_components(data, graph, labels, cfg, stats)

    stats["face_counts"] = [int((labels == i).sum()) for i in range(data.num_parts)]
    return labels, vertex_labels, stats


def _pool(
    data: SegmentationInput,
    graph: MeshGraph,
    face_labels: np.ndarray,
    cfg: RefinementConfig,
    stats: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Seed vertex labels from the faces, then release fragmented components."""
    vertex_labels = _vote_vertices(data, face_labels)
    released: set[int] = set()

    targets = []
    if cfg.unassign_base_fragments:
        targets.append(data.base_index)
    if cfg.unassign_part_fragments:
        targets += [i for i in range(data.num_parts) if i != data.base_index]

    for part_index in targets:
        released |= _release_fragments(data, graph, face_labels, vertex_labels, part_index, cfg)

    unassigned = np.array(sorted(released), dtype=np.int64)
    stats["pool"] = {
        "unassigned": len(unassigned),
        "fraction": float(len(unassigned) / max(1, data.num_vertices)),
    }
    log.info("pool: %d/%d vertices released (%.1f%%)", len(unassigned),
             data.num_vertices, 100.0 * len(unassigned) / max(1, data.num_vertices))
    return vertex_labels, unassigned


def _vote_vertices(data: SegmentationInput, face_labels: np.ndarray) -> np.ndarray:
    """Vertex label = majority over its incident non-base faces, else base."""
    labels = np.full(data.num_vertices, data.base_index, dtype=np.int32)
    movable = np.where(face_labels != data.base_index)[0]
    if len(movable) == 0:
        return labels

    votes = np.zeros((data.num_vertices, data.num_parts), dtype=np.int32)
    np.add.at(votes,
              (data.mesh.faces[movable].ravel(), np.repeat(face_labels[movable], 3)),
              1)
    voted = votes.sum(axis=1) > 0
    votes[:, data.base_index] = -1
    labels[voted] = votes[voted].argmax(axis=1)
    return labels


def _release_fragments(
    data: SegmentationInput,
    graph: MeshGraph,
    face_labels: np.ndarray,
    vertex_labels: np.ndarray,
    part_index: int,
    cfg: RefinementConfig,
) -> set[int]:
    ids, comp = label_components(graph.face_graph, face_labels, part_index)
    if len(ids) == 0:
        return set()

    sizes = np.bincount(comp)
    largest = int(np.argmax(sizes))
    if len(sizes) == 1 and not cfg.keep_largest_only:
        return set()

    drop = np.array([
        c != largest and (cfg.keep_largest_only or sizes[c] < cfg.min_component_size)
        for c in range(len(sizes))
    ])
    if not drop.any():
        return set()

    verts = data.mesh.faces[ids[drop[comp]]].ravel()
    released = np.unique(verts[vertex_labels[verts] == part_index])
    vertex_labels[released] = UNASSIGNED
    return set(released.tolist())


def _propagate(
    data: SegmentationInput,
    graph: MeshGraph,
    vertex_labels: np.ndarray,
    unassigned: np.ndarray,
    rankings: dict[int, ViewRanking],
    cfg: RefinementConfig,
    stats: dict,
) -> tuple[np.ndarray, dict[int, list[tuple[int, float]]]]:
    
    labels = vertex_labels.copy()
    if len(unassigned) == 0:
        log.info("propagate: nothing to do")
        return labels, {}

    seeds: dict[int, list[int]] = defaultdict(list)
    for vid in np.where(labels != UNASSIGNED)[0]:
        label = int(labels[vid])
        if label != data.base_index:
            seeds[label].append(vid)

    if not seeds:
        log.warning("propagate: no movable seeds, leaving pool at base")
        labels[unassigned] = data.base_index
        return labels, {}

    label_ids = sorted(seeds)
    distances = np.stack([
        _distance_to_seeds(graph.vertex_graph, seeds[lab], data.num_vertices) for lab in label_ids
    ])                                                          # (P, V)

    quality = np.array([
        max(rankings[lab].scores.values(), default=0.0) for lab in label_ids
    ], dtype=np.float64)
    keys = distances[:, unassigned] - 1e-9 * quality[:, None]
    order = np.argsort(keys, axis=0)

    candidates: dict[int, list[tuple[int, float]]] = {}
    unreachable: list[int] = []
    for col, vid in enumerate(unassigned):
        ranked = [
            (label_ids[int(p)], float(distances[int(p), vid]))
            for p in order[:, col]
            if np.isfinite(distances[int(p), vid])
        ]
        if not ranked:
            unreachable.append(int(vid))
            continue
        candidates[int(vid)] = ranked
        labels[vid] = ranked[0][0]

    rescued = _rescue_disconnected(data, labels, unreachable, candidates, cfg)

    stats["propagate"] = {
        "assigned": len(candidates),
        "unreachable": len(unreachable),
        "rescued": rescued,
        "labels": len(label_ids),
    }
    log.info("propagate: %d assigned over %d labels (%d unreachable, %d rescued)",
             len(candidates), len(label_ids), len(unreachable), rescued)
    return labels, candidates


def _distance_to_seeds(adjacency: csr_matrix, seeds: list[int], n: int) -> np.ndarray:
    """Shortest-path distance from a virtual source joined to every seed."""
    coo = adjacency.tocoo()
    seed_arr = np.asarray(seeds, dtype=np.int32)
    virtual = n

    rows = np.concatenate([coo.row, np.full(len(seed_arr), virtual), seed_arr])
    cols = np.concatenate([coo.col, seed_arr, np.full(len(seed_arr), virtual)])
    vals = np.concatenate([coo.data.astype(np.float64), np.zeros(2 * len(seed_arr))])

    augmented = csr_matrix((vals, (rows, cols)), shape=(n + 1, n + 1), dtype=np.float64)
    return dijkstra(augmented, directed=False, indices=virtual)[:n].astype(np.float32)


def _rescue_disconnected(
    data: SegmentationInput,
    labels: np.ndarray,
    unreachable: list[int],
    candidates: dict[int, list[tuple[int, float]]],
    cfg: RefinementConfig,
) -> int:

    if not unreachable:
        return 0

    anchors = np.where((labels != data.base_index) & (labels != UNASSIGNED))[0]
    anchors = np.setdiff1d(anchors, np.asarray(unreachable))
    if len(anchors) == 0:
        labels[unreachable] = data.base_index
        return 0

    edges = data.mesh.vertices[data.mesh.edges_unique]
    limit = cfg.rescue_edge_multiple * np.linalg.norm(edges[:, 0] - edges[:, 1], axis=1).mean()

    dists, nn = KDTree(data.mesh.vertices[anchors]).query(data.mesh.vertices[unreachable], k=1)
    rescued = 0
    for i, vid in enumerate(unreachable):
        if dists[i] <= limit:
            label = int(labels[anchors[nn[i]]])
            labels[vid] = label
            candidates[vid] = [(label, float(dists[i]))]
            rescued += 1
        else:
            labels[vid] = data.base_index
    return rescued


def _verify(
    data: SegmentationInput,
    hierarchy: PartHierarchy,
    rankings: dict[int, ViewRanking],
    vertex_labels: np.ndarray,
    unassigned: np.ndarray,
    candidates: dict[int, list[tuple[int, float]]],
    cfg: RefinementConfig,
    stats: dict,
) -> np.ndarray:

    labels = vertex_labels.copy()
    if len(unassigned) == 0:
        return labels

    points = data.mesh.vertices[unassigned]
    normals = data.mesh.vertex_normals[unassigned] if cfg.use_normal_gate else None
    inside = {
        index: hit
        for index in range(data.num_parts)
        if index != data.base_index
        for hit in [_project_into_mask(data, hierarchy, rankings, index, points, normals, cfg)]
        if hit is not None
    }

    row = {int(vid): i for i, vid in enumerate(unassigned)}
    passed = 0
    for vid, ranked in candidates.items():
        for label, _ in ranked[: cfg.max_candidates]:
            if label in inside and inside[label][row[vid]]:
                labels[vid] = label
                passed += 1
                break
        else:
            labels[vid] = data.base_index

    stats["verify"] = {
        "checked": len(candidates),
        "passed": passed,
        "rejected": len(candidates) - passed,
        "parts_with_camera": len(inside),
    }
    log.info("verify: %d/%d propagated labels confirmed across %d parts",
             passed, len(candidates), len(inside))
    return labels


def _project_into_mask(
    data: SegmentationInput,
    hierarchy: PartHierarchy,
    rankings: dict[int, ViewRanking],
    index: int,
    points: np.ndarray,
    normals: np.ndarray | None,
    cfg: RefinementConfig,
) -> np.ndarray | None:

    view_id = _verification_view(data, hierarchy, rankings, index)
    if view_id is None:
        return None
    view = data.views[view_id]
    if view.camera is None:
        return None

    masks = [data.parts[index].observation(view_id).mask]
    masks += [
        obs.mask for c in hierarchy.children_of(index)
        if (obs := data.parts[c].observation(view_id)) is not None
    ]
    if cfg.mask_dilate > 0:
        k = np.ones((2 * cfg.mask_dilate + 1,) * 2, dtype=np.uint8)
        masks = [cv2.dilate(m.astype(np.uint8), k).astype(bool) for m in masks]

    uv = np.round(view.camera.project(points)).astype(np.int32)
    valid = ((uv[:, 0] >= 0) & (uv[:, 0] < view.camera.width)
             & (uv[:, 1] >= 0) & (uv[:, 1] < view.camera.height))

    if cfg.use_depth_gate and view.depth is not None:
        cam_z = (points @ view.camera.extrinsics[:3, :3].T
                 + view.camera.extrinsics[:3, 3])[:, 2]
        buf = np.zeros(len(points), dtype=np.float32)
        vi = np.where(valid)[0]
        buf[vi] = view.depth[uv[vi, 1], uv[vi, 0]]
        valid &= (buf > 0) & (cam_z <= buf * cfg.occlusion_slack)

    if normals is not None:
        eye = np.linalg.inv(view.camera.extrinsics)[:3, 3]
        towards = eye - points
        towards /= np.linalg.norm(towards, axis=1, keepdims=True) + 1e-8
        valid &= (normals * towards).sum(axis=1) >= cfg.normal_gate_tau

    hit = np.zeros(len(points), dtype=bool)
    idx = np.where(valid)[0]
    for mask in masks:
        hit[idx] |= mask[uv[idx, 1], uv[idx, 0]]
    return hit


def _verification_view(
    data: SegmentationInput,
    hierarchy: PartHierarchy,
    rankings: dict[int, ViewRanking],
    index: int,
) -> int | None:

    children = hierarchy.children_of(index)
    selected = rankings[index].selected
    for view_id in selected:
        if data.parts[index].observation(view_id) is None:
            continue
        if all(data.parts[c].observation(view_id) is not None for c in children):
            return view_id
    return selected[0] if selected else None
def _transfer_to_faces(
    data: SegmentationInput,
    vertex_labels: np.ndarray,
    face_labels: np.ndarray,
    cfg: RefinementConfig,
) -> np.ndarray:

    labels = face_labels.copy().astype(np.int32)
    per_face = vertex_labels[data.mesh.faces]                    # (F, 3)

    known = ~np.all(per_face == UNASSIGNED, axis=1)
    sentinel = data.num_parts
    per_face = np.where(per_face == UNASSIGNED, sentinel, per_face)

    unanimous = ((per_face[:, 0] == per_face[:, 1]) & (per_face[:, 1] == per_face[:, 2])
                 & known & (per_face[:, 0] != sentinel))
    labels[unanimous] = per_face[unanimous, 0]

    mixed = np.where(known & ~unanimous)[0]
    if len(mixed) == 0:
        return labels

    votes = np.zeros((len(mixed), data.num_parts), dtype=np.float32)
    for label in range(data.num_parts):
        weight = cfg.base_vote_weight if label == data.base_index else 1.0
        votes[:, label] = (per_face[mixed] == label).sum(axis=1) * weight
        if label != data.base_index:
            votes[:, label] += 1e-6      # exact ties resolve to a movable part
    labels[mixed] = votes.argmax(axis=1).astype(np.int32)
    return labels


def _recover_base_faces(
    data: SegmentationInput,
    face_labels: np.ndarray,
    evidence: Evidence,
    cfg: RefinementConfig,
    stats: dict,
    rejected_vertices: np.ndarray | None = None,
) -> np.ndarray:

    scores = evidence.face_scores.copy()
    scores[:, data.base_index] = -np.inf
    eligible = (face_labels == data.base_index) & (scores.max(axis=1) > cfg.recover_min_score)
    if rejected_vertices is not None and len(rejected_vertices):
        demoted = np.zeros(data.num_vertices, dtype=bool)
        demoted[rejected_vertices] = True
        eligible &= ~demoted[data.mesh.faces].any(axis=1)
    targets = np.where(eligible)[0]
    anchors = np.where(face_labels != data.base_index)[0]
    if len(targets) == 0 or len(anchors) == 0:
        stats["recover"] = {"recovered": 0}
        return face_labels

    centroids = data.mesh.triangles_center
    _, nn = KDTree(centroids[anchors]).query(centroids[targets], k=1)

    labels = face_labels.copy()
    labels[targets] = face_labels[anchors[nn]]
    stats["recover"] = {"recovered": int(len(targets))}
    log.info("recover: %d base faces re-promoted from evidence", len(targets))
    return labels


def _prune_small_components(
    data: SegmentationInput,
    graph: MeshGraph,
    face_labels: np.ndarray,
    cfg: RefinementConfig,
    stats: dict,
) -> np.ndarray:

    labels = face_labels.copy()
    tree = KDTree(data.mesh.triangles_center)
    kept = reassigned = 0

    for part_index in range(data.num_parts):
        ids, comp = label_components(graph.face_adjacency, face_labels, part_index)
        if len(ids) == 0:
            continue
        for c, size in enumerate(np.bincount(comp)):
            if size >= cfg.small_component_faces:
                continue
            faces = ids[comp == c]
            _, nn = tree.query(data.mesh.triangles_center[faces].mean(axis=0),
                               k=min(len(labels), cfg.small_component_neighbors + len(faces)))
            outside = [i for i in np.atleast_1d(nn) if i not in set(faces.tolist())]
            if not outside:
                continue
            values, counts = np.unique(face_labels[outside[: cfg.small_component_neighbors]],
                                       return_counts=True)
            majority = int(values[counts.argmax()])
            if majority == part_index:
                kept += 1
            else:
                labels[faces] = majority
                reassigned += 1

    stats["prune"] = {"kept": kept, "reassigned": reassigned}
    log.info("prune: kept %d fragments, absorbed %d specks", kept, reassigned)
    return labels
