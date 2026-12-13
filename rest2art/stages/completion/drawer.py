from __future__ import annotations

import numpy as np
import trimesh

from rest2art.utils.logging import get_logger

log = get_logger(__name__)


def _create_drawer_tray(
    width: float,
    height: float,
    depth: float,
    wall_thickness: float = 0.005,
) -> trimesh.Trimesh:
    W, H, D, t = width, height, depth, wall_thickness
    hw, hh = W / 2, H / 2

    vertices = np.array([
        [-hw,   0,  -hh],
        [ hw,   0,  -hh],
        [ hw,   0,   hh],
        [-hw,   0,   hh],

        [-hw,   D,  -hh],
        [ hw,   D,  -hh],
        [ hw,   D,   hh],
        [-hw,   D,   hh],
        
        [-hw+t, 0,  -hh+t],
        [ hw-t, 0,  -hh+t],
        [ hw-t, 0,   hh],
        [-hw+t, 0,   hh],

        [-hw+t, D-t, -hh+t],
        [ hw-t, D-t, -hh+t],
        [ hw-t, D-t,  hh],
        [-hw+t, D-t,  hh],
    ], dtype=np.float64)

    quads = [
        # Outer walls
        (0, 4, 5, 1),   # bottom outer
        (4, 7, 6, 5),   # back outer
        (0, 3, 7, 4),   # left outer
        (1, 5, 6, 2),   # right outer

        # Inner walls
        (8, 9, 13, 12),    # bottom inner
        (12, 13, 14, 15),  # back inner
        (8, 12, 15, 11),   # left inner
        (9, 10, 14, 13),   # right inner

        # Front rim
        (0, 1, 9, 8),     # bottom front rim
        (0, 8, 11, 3),    # left front rim
        (1, 2, 10, 9),    # right front rim

        # Top rim
        (3, 11, 15, 7),   # left top rim
        (2, 6, 14, 10),   # right top rim
        (7, 15, 14, 6),   # back top rim

        # Front-top corner rim
        (3, 2, 10, 11),
    ]

    faces = []
    for a, b, c, d in quads:
        faces.append([a, b, c])
        faces.append([a, c, d])
    faces = np.array(faces, dtype=np.int64)

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    trimesh.repair.fix_normals(mesh, multibody=True)
    return mesh


def _get_front_normal(mesh: trimesh.Trimesh) -> np.ndarray:
    normals = mesh.face_normals
    areas = mesh.area_faces
    weighted = np.sum(normals * areas[:, None], axis=0)
    n = np.linalg.norm(weighted)
    if n < 1e-10:
        return np.array([0.0, -1.0, 0.0])
    return weighted / n


def make_inner_tray(
    drawer_mesh: trimesh.Trimesh,
    base_vertices: np.ndarray | None,
    wall_thickness: float = 0.005,
    width_ratio: float = 0.95,
    height_ratio: float = 0.75,
    depth_ratio: float = 0.70,
    fallback_depth_multiple: float = 3.0,
    front_normal: np.ndarray | None = None,
) -> trimesh.Trimesh | None:
    # 1. Local coordinate frame from drawer front normal
    if front_normal is None:
        front_normal = _get_front_normal(drawer_mesh)
    depth_dir = -front_normal  # points into furniture

    up_world = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(depth_dir, up_world)) > 0.95:
        up_world = np.array([0.0, 1.0, 0.0])

    right = np.cross(up_world, depth_dir)
    right /= np.linalg.norm(right)
    up = np.cross(depth_dir, right)
    up /= np.linalg.norm(up)

    # 2. Drawer dimensions in local frame
    verts = drawer_mesh.vertices
    proj_r = verts @ right
    proj_d = verts @ depth_dir
    proj_u = verts @ up

    drawer_w = proj_r.max() - proj_r.min()
    drawer_h = proj_u.max() - proj_u.min()
    drawer_back_d = proj_d.max()

    center_r = (proj_r.max() + proj_r.min()) / 2
    center_u = (proj_u.max() + proj_u.min()) / 2

    # 3. Available depth from base
    if base_vertices is not None and len(base_vertices):
        base_back_d = float((base_vertices @ depth_dir).max())

        available = base_back_d - drawer_back_d
        inner_depth = available * depth_ratio
        if inner_depth < 0.01:
            log.warning("drawer tray: no room behind the drawer "
                        "(back=%.4f, base back=%.4f)", drawer_back_d, base_back_d)
            return None
    else:
        drawer_thickness = proj_d.max() - proj_d.min()
        inner_depth = drawer_thickness * fallback_depth_multiple
        log.warning("drawer tray: base bounds unavailable, using fallback depth")

    inner_w = drawer_w * width_ratio
    inner_h = drawer_h * height_ratio

    if inner_w < 1e-4 or inner_h < 1e-4:
        log.warning("drawer tray too small: w=%.4f h=%.4f", inner_w, inner_h)
        return None

    log.info("drawer tray: w=%.4f h=%.4f d=%.4f", inner_w, inner_h, inner_depth)

    # 4. Create tray in canonical space
    tray = _create_drawer_tray(inner_w, inner_h, inner_depth, wall_thickness)

    # 5. Transform to world: rotate + translate
    R = np.eye(4)
    R[:3, 0] = right
    R[:3, 1] = depth_dir
    R[:3, 2] = up

    # Attachment: center of drawer back face in world coords
    attach = right * center_r + depth_dir * drawer_back_d + up * center_u
    R[:3, 3] = attach

    tray.apply_transform(R)
    return tray
