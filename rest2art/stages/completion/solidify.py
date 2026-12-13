from __future__ import annotations

from collections import deque

import numpy as np
import trimesh
from scipy.spatial import cKDTree


def _get_boundary_edges(mesh: trimesh.Trimesh) -> np.ndarray:
    faces = np.asarray(mesh.faces, dtype=np.int64)
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges_sorted = np.sort(edges, axis=1)
    uniq, counts = np.unique(edges_sorted, axis=0, return_counts=True)
    return uniq[counts == 1]


def _get_boundary_vertex_set(mesh: trimesh.Trimesh) -> set[int]:
    be = _get_boundary_edges(mesh)
    if len(be) == 0:
        return set()
    return set(be.flatten().tolist())


def _build_vertex_adjacency(mesh: trimesh.Trimesh) -> list[list[int]]:
    n = len(mesh.vertices)
    adj = [[] for _ in range(n)]
    for a, b, c in mesh.faces:
        adj[a].extend((b, c))
        adj[b].extend((a, c))
        adj[c].extend((a, b))
    for i in range(n):
        adj[i] = list(set(adj[i]))
    return adj


def _boundary_distance_bfs(
    n_verts: int,
    adj: list[list[int]],
    boundary_verts: set[int],
) -> np.ndarray:
    dist = np.full(n_verts, np.inf)
    queue = deque()
    for v in boundary_verts:
        dist[v] = 0.0
        queue.append(v)
    while queue:
        v = queue.popleft()
        d = dist[v] + 1.0
        for u in adj[v]:
            if d < dist[u]:
                dist[u] = d
                queue.append(u)
    return dist


def remove_small_components(
    mesh: trimesh.Trimesh,
    min_face_ratio: float = 0.01,
) -> trimesh.Trimesh:
    components = mesh.split(only_watertight=False)
    if len(components) <= 1:
        return mesh

    total_faces = len(mesh.faces)
    min_faces = max(int(total_faces * min_face_ratio), 10)

    kept = [c for c in components if len(c.faces) >= min_faces]
    if not kept:
        kept = [max(components, key=lambda c: len(c.faces))]

    if len(kept) == 1:
        return kept[0]
    return trimesh.util.concatenate(kept)


def _smooth_normals_near_boundary(
    mesh: trimesh.Trimesh,
    smooth_rings: int = 3,
    iterations: int = 3,
) -> np.ndarray:
    boundary_verts = _get_boundary_vertex_set(mesh)
    if not boundary_verts:
        return mesh.vertex_normals.copy()

    adj = _build_vertex_adjacency(mesh)
    bdist = _boundary_distance_bfs(len(mesh.vertices), adj, boundary_verts)

    normals = mesh.vertex_normals.copy()

    smooth_mask = bdist <= smooth_rings
    smooth_indices = np.where(smooth_mask)[0]

    if len(smooth_indices) == 0:
        return normals

    for _ in range(iterations):
        new_normals = normals.copy()
        for v in smooth_indices:
            neighbors = adj[v]
            if not neighbors:
                continue
            avg_n = np.mean(normals[neighbors], axis=0)
            norm = np.linalg.norm(avg_n)
            if norm > 1e-10:
                avg_n /= norm

            t = bdist[v] / smooth_rings
            new_normals[v] = (1 - t) * avg_n + t * normals[v]

            nn = np.linalg.norm(new_normals[v])
            if nn > 1e-10:
                new_normals[v] /= nn

        normals = new_normals

    return normals



def solidify(
    mesh: trimesh.Trimesh,
    thickness: float = 0.015,
    smooth_boundary_normals: bool = True,
    smooth_rings: int = 3,
    smooth_iterations: int = 3,
    per_vertex_thickness: np.ndarray | None = None,
) -> trimesh.Trimesh:

    mesh = mesh.copy()
    if per_vertex_thickness is not None:
        referenced = np.zeros(len(mesh.vertices), dtype=bool)
        referenced[np.asarray(mesh.faces).reshape(-1)] = True
        if not referenced.all():
            per_vertex_thickness = np.asarray(per_vertex_thickness)[referenced]
    mesh.remove_unreferenced_vertices()

    if not mesh.is_winding_consistent:
        trimesh.repair.fix_winding(mesh)
    trimesh.repair.fix_normals(mesh, multibody=True)

    V = mesh.vertices.copy()
    F = mesh.faces.copy().astype(np.int64)
    n_outer = len(V)

    if smooth_boundary_normals:
        vnorm = _smooth_normals_near_boundary(
            mesh, smooth_rings=smooth_rings, iterations=smooth_iterations
        )
    else:
        vnorm = mesh.vertex_normals.copy()

    if per_vertex_thickness is not None:
        V_inner = V - per_vertex_thickness[:, None] * vnorm
    else:
        V_inner = V - thickness * vnorm

    F_inner = F[:, ::-1] + n_outer
    boundary_edges = _get_boundary_edges(mesh)
    side_faces = []
    for a, b in boundary_edges:
        a_in = a + n_outer
        b_in = b + n_outer
        side_faces.append([a, b, b_in])
        side_faces.append([a, b_in, a_in])

    if side_faces:
        F_side = np.array(side_faces, dtype=np.int64)
    else:
        F_side = np.zeros((0, 3), dtype=np.int64)

    V_all = np.vstack([V, V_inner])
    F_all = np.vstack([F, F_inner, F_side])

    thick = trimesh.Trimesh(vertices=V_all, faces=F_all, process=False)

    sorted_f = np.sort(thick.faces, axis=1)
    _, unique_idx = np.unique(sorted_f, axis=0, return_index=True)
    if len(unique_idx) < len(thick.faces):
        mask = np.zeros(len(thick.faces), dtype=bool)
        mask[unique_idx] = True
        thick.update_faces(mask)

    trimesh.repair.fix_inversion(thick, multibody=True)
    trimesh.repair.fix_normals(thick, multibody=True)

    return thick



def recover_colors(
    thick: trimesh.Trimesh,
    original: trimesh.Trimesh,
    avg_rgb: tuple[int, int, int] = (200, 200, 200),
) -> None:
    fallback = np.array([*avg_rgb, 255], dtype=np.uint8)
    N = len(original.vertices)

    orig_colors = None
    vis = getattr(original, "visual", None)
    if vis is not None:
        vc = getattr(vis, "vertex_colors", None)
        if vc is not None and len(vc) == N:
            orig_colors = np.asarray(vc, dtype=np.uint8)
            if orig_colors.shape[-1] == 3:
                alpha = np.full((N, 1), 255, dtype=np.uint8)
                orig_colors = np.hstack([orig_colors, alpha])

    if orig_colors is None:
        thick.visual = trimesh.visual.ColorVisuals(
            thick, vertex_colors=np.tile(fallback, (len(thick.vertices), 1))
        )
        return

    tree = cKDTree(original.vertices)
    dists, idx = tree.query(thick.vertices, k=1)
    all_colors = orig_colors[idx].copy()

    bbox_diag = np.linalg.norm(original.bounds[1] - original.bounds[0])
    far_mask = dists > bbox_diag * 0.1
    all_colors[far_mask] = fallback

    thick.visual = trimesh.visual.ColorVisuals(
        thick, vertex_colors=all_colors
    )
