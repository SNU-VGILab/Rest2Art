from __future__ import annotations

import numpy as np
import trimesh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import KDTree

from rest2art.utils.logging import get_logger

log = get_logger(__name__)

MIN_ISLAND_SIZE = 10
_MIN_BRIDGE_WEIGHT = 1e-6


def _undirected(rows, cols, weights, n) -> csr_matrix:
    return csr_matrix(
        (np.concatenate([weights, weights]),
         (np.concatenate([rows, cols]), np.concatenate([cols, rows]))),
        shape=(n, n),
        dtype=np.float32,
    )


def build_face_adjacency(mesh: trimesh.Trimesh) -> csr_matrix:
    faces = mesh.faces
    n = len(faces)

    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
    edges = np.sort(edges, axis=1)
    face_of_edge = np.tile(np.arange(n), 3)

    num_verts = int(edges.max()) + 1
    keys = edges[:, 0].astype(np.int64) * num_verts + edges[:, 1].astype(np.int64)

    order = np.argsort(keys, kind="mergesort")
    keys, face_of_edge = keys[order], face_of_edge[order]

    shared = keys[:-1] == keys[1:]
    pairs = shared.copy()
    pairs[:-1] &= ~shared[1:]          # skip the middle of a 3-face fan
    idx = np.where(pairs)[0]

    return _undirected(face_of_edge[idx], face_of_edge[idx + 1],
                       np.ones(len(idx), dtype=np.float32), n)


def build_vertex_adjacency(mesh: trimesh.Trimesh, weighted: bool) -> csr_matrix:

    faces = mesh.faces
    n = len(mesh.vertices)

    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
    edges = np.sort(edges, axis=1)
    keys = edges[:, 0].astype(np.int64) * n + edges[:, 1].astype(np.int64)
    edges = edges[np.unique(keys, return_index=True)[1]]

    rows, cols = edges[:, 0], edges[:, 1]
    if weighted:
        w = np.linalg.norm(mesh.vertices[rows] - mesh.vertices[cols], axis=1).astype(np.float32)
    else:
        w = np.ones(len(rows), dtype=np.float32)

    return _undirected(rows, cols, w, n)


def bridge_islands(
    adjacency: csr_matrix,
    positions: np.ndarray,
    weighted: bool,
    label: str = "graph",
) -> csr_matrix:

    n_comp, comp = connected_components(adjacency, directed=False)
    if n_comp == 1:
        log.debug("%s: fully connected", label)
        return adjacency

    sizes = np.bincount(comp)
    main = int(np.argmax(sizes))
    n_large = int((sizes >= MIN_ISLAND_SIZE).sum()) - 1
    if n_large <= 0:
        log.info("%s: %d components, all islands tiny -- not bridging", label, n_comp)
        return adjacency

    main_ids = np.where(comp == main)[0]
    tree = KDTree(positions[main_ids])

    rows, cols, weights = [], [], []
    for c in range(n_comp):
        if c == main:
            continue
        ids = np.where(comp == c)[0]
        dists, nn = tree.query(positions[ids], k=1)
        best = int(np.argmin(dists))
        rows.append(int(ids[best]))
        cols.append(int(main_ids[nn[best]]))
        weights.append(max(float(dists[best]), _MIN_BRIDGE_WEIGHT) if weighted else 1.0)

    log.info("%s: %d components -> bridged %d islands (%d large)",
             label, n_comp, len(rows), n_large)
    bridge = _undirected(np.array(rows), np.array(cols),
                         np.array(weights, dtype=np.float32), adjacency.shape[0])
    return adjacency + bridge


def label_components(
    adjacency: csr_matrix, labels: np.ndarray, label: int
) -> tuple[np.ndarray, np.ndarray]:

    ids = np.where(labels == label)[0]
    if len(ids) == 0:
        return ids, np.empty(0, dtype=np.int32)
    sub = adjacency[ids, :][:, ids]
    _, comp = connected_components(sub, directed=False)
    return ids, comp
