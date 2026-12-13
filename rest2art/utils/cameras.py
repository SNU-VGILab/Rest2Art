import math
from types import SimpleNamespace

import numpy as np


def _as_numpy(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)

def compute_pose_matrix(camera_pos, look_at, up):
    camera_pos = np.array(camera_pos)
    look_at = np.array(look_at)
    up = np.array(up)
    
    look_at = look_at - camera_pos
    look_at /= np.linalg.norm(look_at)
    up = up / np.linalg.norm(up)          # use the caller's up, not a fixed world-Z
    right = np.cross(look_at, up)
    right /= np.linalg.norm(right)
    up_new = np.cross(right, look_at)
    up_new /= np.linalg.norm(up_new)
    cam_rot = np.array([right, up_new, -look_at]).transpose()
    
    camera_trans = np.vstack([np.hstack([cam_rot, camera_pos.reshape(-1, 1)]), np.array([0, 0, 0, 1])])
    return camera_trans


def _factor_close_to_square(n: int):
    if n <= 0:
        return 0, 0
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    return rows, cols

def find_cameras_near_initial(
    initial_camera,
    total_frames,
    look_at=(0, 0, 0),
    up_vector=(0, 0, 1),
    *,
    theta_span=math.radians(60.0),
    phi_span=math.radians(30.0),
    phi_margin=math.radians(2.0)
):
    C0 = _as_numpy(initial_camera.camera_center).reshape(3,)
    x, y, z = C0
    radius = float(np.linalg.norm(C0))
    if radius <= 1e-8:
        raise ValueError("Camera center radius is ~0; cannot form a sweep.")

    theta0 = float(np.arctan2(y, x) + np.pi/2.0)
    phi0   = float(np.arcsin(np.clip(z / radius, -1.0, 1.0)))

    phi_min = max(-math.pi/2 + phi_margin, phi0 - phi_span/2)
    phi_max = min( math.pi/2 - phi_margin, phi0 + phi_span/2)

    camera_poses = [initial_camera.orig_transform]
    camera_R     = [initial_camera.R]
    camera_T     = [initial_camera.T]

    def _append_from_spherical(theta, phi):
        rxy = radius * math.cos(phi)
        elev = radius * math.sin(phi)
        camera_loc = [rxy * math.sin(theta), -rxy * math.cos(theta), elev]

        c2w = compute_pose_matrix(camera_loc, look_at, up_vector)

        c2w_cv = c2w.copy()
        c2w_cv[:3, 1:3] *= -1

        w2c = np.linalg.inv(c2w_cv)
        R = w2c[:3, :3].T
        T = w2c[:3, 3]
        camera_poses.append(c2w)
        camera_R.append(R)
        camera_T.append(T)

    first_k = min(total_frames, 10)
    if first_k > 1:
        phi_vals = np.linspace(phi_min, phi_max, num=first_k, endpoint=True, dtype=np.float32)

        closest_idx = int(np.argmin(np.abs(phi_vals - phi0)))
        add_list = [float(p) for i, p in enumerate(phi_vals) if i != closest_idx]
        add_list = add_list[:first_k - 1]

        for phi in add_list:
            _append_from_spherical(theta0, phi)

    if total_frames <= 10:
        return camera_poses, camera_R, camera_T

    remain = total_frames - first_k
    if remain <= 0:
        return camera_poses, camera_R, camera_T

    rows, cols = _factor_close_to_square(remain)
    theta_min = theta0 - theta_span/2
    theta_max = theta0 + theta_span/2

    theta_values = np.linspace(theta_min, theta_max, num=max(1, cols), dtype=np.float32)
    phi_values   = np.linspace(phi_min,   phi_max,   num=max(1, rows), dtype=np.float32)

    eps = 1e-3
    theta_values = np.array([t if abs(t - theta0) > 1e-8 else (t + eps) for t in theta_values], dtype=np.float32)

    count = 0
    for phi in phi_values:
        for theta in theta_values:
            if count >= remain:
                break
            _append_from_spherical(float(theta), float(phi))
            count += 1
        if count >= remain:
            break

    return camera_poses, camera_R, camera_T

def _sort_cameras_by_spiral_from_initial(
    camera_data,
    initial_theta,
    initial_phi,
    initial_to_prev_weight=0.6,
    prev_weight=0.4,
):
    def spherical_distance(theta1, phi1, theta2, phi2):
        dtheta = theta1 - theta2
        while dtheta > math.pi:
            dtheta -= 2 * math.pi
        while dtheta < -math.pi:
            dtheta += 2 * math.pi
        
        dphi = phi1 - phi2
        
        distance = math.sqrt(dtheta**2 + dphi**2)
        return distance
    
    if not camera_data:
        return []
    
    sorted_cameras = []
    remaining = list(camera_data)
    
    distances_to_initial = [
        (i, spherical_distance(cam[0], cam[1], initial_theta, initial_phi))
        for i, cam in enumerate(remaining)
    ]
    first_idx = min(distances_to_initial, key=lambda x: x[1])[0]
    first_cam = remaining.pop(first_idx)
    sorted_cameras.append(first_cam)
    
    prev_theta, prev_phi = first_cam
    
    while remaining:
        best_idx = None
        best_score = float('inf')
        
        for i, cam in enumerate(remaining):
            theta, phi = cam
            
            dist_to_initial = spherical_distance(theta, phi, initial_theta, initial_phi)
            
            dist_to_prev = spherical_distance(theta, phi, prev_theta, prev_phi)
            
            score = initial_to_prev_weight * dist_to_initial + prev_weight * dist_to_prev
            
            if score < best_score:
                best_score = score
                best_idx = i
        
        if best_idx is not None:
            selected_cam = remaining.pop(best_idx)
            sorted_cameras.append(selected_cam)
            prev_theta, prev_phi = selected_cam
    
    return sorted_cameras

def find_cameras_sphere_fibonacci(
    initial_camera,
    total_frames: int,
    look_at=(0, 0, 0),
    up_vector=(0, 0, 1),
    *,
    hemisphere: str = "full",
    radius: float | None = None,
    phi_margin: float = math.radians(5.0),
    phi_min: float = math.radians(-90),
    include_initial: bool = True,
):
    C0 = _as_numpy(initial_camera.camera_center).reshape(3,)
    if radius is None:
        radius = float(np.linalg.norm(C0))
    if radius <= 1e-8:
        raise ValueError("Camera center radius is ~0; cannot form a sphere.")

    x0, y0, z0 = C0
    initial_theta = float(np.arctan2(y0, x0) + np.pi/2.0)
    initial_phi = float(np.arcsin(np.clip(z0 / radius, -1.0, 1.0)))

    camera_poses = []
    camera_R = []
    camera_T = []

    if include_initial:
        camera_poses.append(initial_camera.orig_transform)
        camera_R.append(initial_camera.R)
        camera_T.append(initial_camera.T)

    def _append_from_spherical(theta, phi):
        rxy = radius * math.cos(phi)
        elev = radius * math.sin(phi)
        camera_loc = [rxy * math.sin(theta), -rxy * math.cos(theta), elev]

        c2w = compute_pose_matrix(camera_loc, look_at, up_vector)
        c2w_cv = c2w.copy()
        c2w_cv[:3, 1:3] *= -1

        w2c = np.linalg.inv(c2w_cv)
        R = w2c[:3, :3].T
        T = w2c[:3, 3]

        return c2w, R, T

    def _is_in_hemisphere(theta, phi, hemi):
        if hemi == "full":
            return True
        elif hemi == "front":
            return -math.pi / 2 <= theta <= math.pi / 2
        elif hemi == "back":
            return theta < -math.pi / 2 or theta > math.pi / 2
        elif hemi == "upper":
            return phi >= 0
        elif hemi == "lower":
            return phi <= 0
        return True

    num_to_generate = total_frames - (1 if include_initial else 0)
    if num_to_generate <= 0:
        return camera_poses, camera_R, camera_T

    multiplier = 4 if hemisphere != "full" else 2
    n_samples = num_to_generate * multiplier * 2

    golden_ratio = (1 + math.sqrt(5)) / 2
    phi_min_limit = max(phi_min, -math.pi / 2 + phi_margin)
    phi_max_limit = math.pi / 2 - phi_margin

    candidates = []
    for i in range(n_samples):
        phi = math.asin(2 * i / (n_samples - 1) - 1) if n_samples > 1 else 0
        theta = 2 * math.pi * i / golden_ratio

        theta = theta % (2 * math.pi)
        if theta > math.pi:
            theta -= 2 * math.pi

        if phi < phi_min_limit or phi > phi_max_limit:
            continue

        if not _is_in_hemisphere(theta, phi, hemisphere):
            continue

        candidates.append((float(theta), float(phi)))

    if len(candidates) > num_to_generate:
        step = len(candidates) / num_to_generate
        selected = [candidates[int(i * step)] for i in range(num_to_generate)]
    else:
        selected = candidates

    sorted_coords = _sort_cameras_by_spiral_from_initial(
        selected, initial_theta, initial_phi
    )

    for theta, phi in sorted_coords:
        c2w, R, T = _append_from_spherical(theta, phi)
        camera_poses.append(c2w)
        camera_R.append(R)
        camera_T.append(T)

    return camera_poses, camera_R, camera_T


def build_camera_poses(
    total_frames: int,
    obj_type: str = "furniture",
    front_phi_deg: float = 30.0,
    front_radius: float = 4.5,
) -> list[dict]:
    """A front camera plus views sampled around it, as plain pose entries.

    Returns one dict per view with ``name``, ``orig_transform`` (4x4 c2w) and the
    OpenCV world-to-camera factors ``R`` (transpose of the w2c rotation) and ``T``.
    """
    if total_frames < 1:
        raise ValueError(f"total_frames must be >= 1, got {total_frames}")
    if front_radius <= 0:
        raise ValueError(f"front_radius must be > 0, got {front_radius}")
    phi = math.radians(front_phi_deg)
    camera_loc = [0.0, -front_radius * math.cos(phi), front_radius * math.sin(phi)]
    pose = compute_pose_matrix(camera_loc, [0, 0, 0], [0, 0, 1])

    c2w = pose.copy()
    c2w[:3, 1:3] *= -1
    w2c = np.linalg.inv(c2w)
    initial = SimpleNamespace(
        orig_transform=pose,
        R=np.transpose(w2c[:3, :3]),
        T=w2c[:3, 3],
        camera_center=np.asarray(camera_loc, dtype=np.float64),
    )

    sampler = (find_cameras_sphere_fibonacci if obj_type == "general"
               else find_cameras_near_initial)
    poses, rs, ts = sampler(initial, total_frames=total_frames)

    return [
        {
            "name": f"{i:03d}",
            "orig_transform": np.asarray(poses[i]).tolist(),
            "R": np.asarray(rs[i]).tolist(),
            "T": np.asarray(ts[i]).tolist(),
        }
        for i in range(len(poses))
    ]


def extrinsics_from_spec(entry: dict) -> np.ndarray:
    """The OpenCV 4x4 world-to-camera matrix for a :func:`build_camera_poses` entry."""
    w2c = np.eye(4)
    w2c[:3, :3] = np.asarray(entry["R"]).T
    w2c[:3, 3] = np.asarray(entry["T"])
    return w2c
