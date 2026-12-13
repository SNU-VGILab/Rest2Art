from __future__ import annotations

import numpy as np


def scale_tracks(tracks: np.ndarray, video_hw: tuple[int, int], cam_hw: tuple[int, int]) -> np.ndarray:
    """Rescale (T, N, 2) pixel tracks from video resolution to camera resolution."""
    (h_vid, w_vid), (h_cam, w_cam) = video_hw, cam_hw
    out = tracks.astype(np.float64).copy()
    out[..., 0] *= w_cam / w_vid
    out[..., 1] *= h_cam / h_vid
    return out


def unproject(
    tracks_cam: np.ndarray,
    depth: np.ndarray,
    intrinsics: np.ndarray,
    visibility: np.ndarray,
    frame: int,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = depth.shape
    pts = tracks_cam[frame]
    coords = np.round(pts).astype(int)
    in_bounds = ((coords[:, 0] >= 0) & (coords[:, 0] < w)
                 & (coords[:, 1] >= 0) & (coords[:, 1] < h))

    cx, cy = np.clip(coords[:, 0], 0, w - 1), np.clip(coords[:, 1], 0, h - 1)
    z = depth[cy, cx]
    valid = in_bounds & (z > 0) & visibility[frame]

    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    px, py = intrinsics[0, 2], intrinsics[1, 2]
    points = np.full((len(pts), 3), np.nan, dtype=np.float64)
    if valid.any():
        u, v = pts[valid, 0], pts[valid, 1]
        zz = z[valid].astype(np.float64)
        points[valid] = np.stack([(u - px) * zz / fx, (v - py) * zz / fy, zz], axis=1)
    return points, valid


def camera_to_world(
    direction_cam: np.ndarray,
    origin_cam: np.ndarray,
    extrinsics: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rot, trans = extrinsics[:3, :3], extrinsics[:3, 3]
    direction = rot.T @ direction_cam
    direction /= np.linalg.norm(direction) + 1e-12
    origin = rot.T @ (origin_cam - trans)
    return direction, origin


def snap_to_obb_axis(
    direction: np.ndarray,
    vertices: np.ndarray,
    threshold_deg: float = 20.0,
) -> tuple[np.ndarray, float]:
    centered = vertices - vertices.mean(axis=0)
    eigvecs = np.linalg.eigh(centered.T @ centered)[1]

    best, best_angle = direction, 180.0
    for i in range(3):
        axis = eigvecs[:, i]
        angle = np.degrees(np.arccos(min(abs(np.dot(direction, axis)), 1.0)))
        if angle < best_angle:
            best_angle = angle
            best = axis * (1.0 if np.dot(direction, axis) >= 0 else -1.0)
    if best_angle <= threshold_deg:
        return best / (np.linalg.norm(best) + 1e-12), best_angle
    return direction, best_angle
