from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from rest2art.stages.articulation.joints._screw import rodrigues as _rodrigues
from rest2art.stages.articulation.joints._screw import skew as skew_np


@dataclass
class RevoluteFitResult:
    omega: np.ndarray          # (3,) unit axis direction in camera frame
    q: np.ndarray              # (3,) point on axis in camera frame
    theta_t: np.ndarray        # (T,) angles per frame (radians), theta[frame0]=0
    reprojection_error: float  # median reprojection error (pixels)
    mean_error: float          # mean reprojection error (pixels)
    cost: float                # final optimizer cost
    success: bool
    num_inliers: int
    diagnostics: dict = field(default_factory=dict)


def _spherical_to_vec(azim: float, elev: float) -> np.ndarray:
    """Convert spherical angles to unit 3-vector."""
    return np.array([
        np.cos(elev) * np.cos(azim),
        np.cos(elev) * np.sin(azim),
        np.sin(elev),
    ])


def _vec_to_spherical(v: np.ndarray) -> tuple[float, float]:
    """Convert unit 3-vector to (azimuth, elevation)."""
    v = v / (np.linalg.norm(v) + 1e-12)
    elev = np.arcsin(np.clip(v[2], -1, 1))
    azim = np.arctan2(v[1], v[0])
    return float(azim), float(elev)


def _rodrigues_rotate(pts: np.ndarray, omega: np.ndarray, theta: float) -> np.ndarray:
    """Rotate (N,3) points by angle theta about unit axis omega (at origin)."""
    K = skew_np(omega)
    R = _rodrigues(K, theta)
    return (R @ pts.T).T


def _project_cam(pts: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Project (N,3) camera-frame points to (N,2) pixels.

    u = fx * X/Z + cx,  v = fy * Y/Z + cy
    """
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    Z = pts[:, 2]
    u = fx * pts[:, 0] / Z + cx
    v = fy * pts[:, 1] / Z + cy
    return np.stack([u, v], axis=1)



def _revolute_residuals(
    params: np.ndarray,
    P0: np.ndarray,
    tracks_obs: np.ndarray,
    valid_mask: np.ndarray,
    K: np.ndarray,
    lambda_smooth: float,
    direction_prior: np.ndarray | None = None,
    lambda_dir: float = 0.0,
    origin_prior: np.ndarray | None = None,
    lambda_origin: float = 0.0,
    boundary_vertices: np.ndarray | None = None,
    lambda_geom: float = 0.0,
    pen_data: dict | None = None,
) -> np.ndarray:
    
    F = tracks_obs.shape[0]
    omega = _spherical_to_vec(params[0], params[1])
    q = params[2:5]
    thetas = params[5:5 + F]

    residuals = []
    P0_centered = P0 - q  # (N, 3)

    for t in range(F):
        mask_t = valid_mask[t]
        if mask_t.sum() == 0:
            continue
        P0c_valid = P0_centered[mask_t]  # (M, 3)
        # Rotate
        P_rot = _rodrigues_rotate(P0c_valid, omega, thetas[t])
        P_t = P_rot + q  # (M, 3)
        # Project
        proj = _project_cam(P_t, K)  # (M, 2)
        diff = proj - tracks_obs[t, mask_t]  # (M, 2)
        residuals.append(diff.ravel())

    # Temporal smoothness on theta
    if F > 1 and lambda_smooth > 0:
        dtheta = np.diff(thetas) * lambda_smooth
        residuals.append(dtheta)

    # Direction prior
    if direction_prior is not None and lambda_dir > 0:
        dir_diff = np.array([
            params[0] - direction_prior[0],
            params[1] - direction_prior[1],
        ]) * lambda_dir
        residuals.append(dir_diff)

    # Origin prior
    if origin_prior is not None and lambda_origin > 0:
        origin_diff = (q - origin_prior) * lambda_origin
        residuals.append(origin_diff)

    # Boundary proximity
    if boundary_vertices is not None and lambda_geom > 0:
        dists_sq = np.sum((boundary_vertices - q) ** 2, axis=1)
        nearest_idx = np.argmin(dists_sq)
        b_star = boundary_vertices[nearest_idx]
        geom_diff = (q - b_star) * lambda_geom
        residuals.append(geom_diff)

    # Anti-penetration
    if pen_data is not None:
        probe_cam = pen_data['probe_cam']       # (M_pen, 3)
        toward_parent = pen_data['toward_parent']  # (M_pen, 3)
        test_fi = pen_data['test_frame_idx']    # int
        lam_pen = pen_data['lambda_pen']        # float

        theta_test = thetas[test_fi] if test_fi < F else 0.0
        P_centered = probe_cam - q
        velocity = np.cross(omega, P_centered)  # (M_pen, 3)
        displacement = theta_test * velocity     # (M_pen, 3)
        # Positive alignment = moving toward parent = bad
        alignment = np.sum(displacement * toward_parent, axis=1)  # (M_pen,)
        pen_residuals = np.maximum(0.0, alignment) * lam_pen
        residuals.append(pen_residuals)

    return np.concatenate(residuals)



def _init_revolute(
    P0: np.ndarray,
    tracks_2d: np.ndarray,
    visibility: np.ndarray,
    K: np.ndarray,
    frame0: int,
    frame_indices: list,
) -> np.ndarray:

    T, N = tracks_2d.shape[:2]
    F = len(frame_indices)

    vis0 = visibility[frame0]
    best_t, best_score, best_med = frame_indices[-1], 0.0, 0.0
    for t in frame_indices:
        mask = vis0 & visibility[t]
        n_vis = mask.sum()
        if n_vis < 5:
            continue
        d = np.linalg.norm(tracks_2d[t, mask] - tracks_2d[frame0, mask], axis=1)
        med = np.median(d)
        score = med * np.sqrt(n_vis)
        if score > best_score:
            best_score = score
            best_med = med
            best_t = t

    mask_peak = vis0 & visibility[best_t]
    P0_valid = P0[mask_peak]  # (M, 3)
    centroid = P0.mean(axis=0)

    radial = P0_valid - centroid  # (M, 3)

    if radial.shape[0] >= 3:
        _, _, Vt = np.linalg.svd(radial - radial.mean(axis=0), full_matrices=False)
        omega_init = Vt[-1]
    else:
        omega_init = np.array([0.0, 1.0, 0.0])

    disp_2d = tracks_2d[best_t, mask_peak] - tracks_2d[frame0, mask_peak]
    disp_mag = np.linalg.norm(disp_2d, axis=1)

    Z = np.clip(P0_valid[:, 2], 0.1, None)
    focal = K[0, 0]
    disp_3d = disp_mag * Z / focal
    if P0_valid.shape[0] >= 10 and disp_3d.std() > 0.001:
        A = np.column_stack([P0_valid, np.ones(len(P0_valid))])
        sol, _, _, _ = np.linalg.lstsq(A, disp_3d, rcond=None)
        grad_3d = sol[:3]
        grad_norm = np.linalg.norm(grad_3d)
        if grad_norm > 1e-6:
            grad_3d = grad_3d / grad_norm
            surface_normal = Vt[-1]
            axis_candidate = np.cross(grad_3d, surface_normal)
            axis_len = np.linalg.norm(axis_candidate)
            if axis_len > 0.1:
                omega_init = axis_candidate / axis_len

    if omega_init[1] < 0:
        omega_init = -omega_init

    azim, elev = _vec_to_spherical(omega_init)

    if len(disp_3d) > 0:
        q_init = P0_valid[np.argmin(disp_3d)].copy()
    else:
        q_init = centroid.copy()


    radii = np.linalg.norm(radial, axis=1)
    avg_radius = max(np.median(radii), 0.01)
    peak_disp_px = best_med
    avg_depth = max(P0_valid[:, 2].mean(), 0.1)
    focal = K[0, 0]
    est_angle = peak_disp_px * avg_depth / (focal * avg_radius + 1e-8)
    est_angle = np.clip(est_angle, -np.pi / 2, np.pi / 2)

    theta_init = np.zeros(F)
    for i, t in enumerate(frame_indices):
        frac = (t - frame0) / max(best_t - frame0, 1)
        theta_init[i] = est_angle * frac

    params = np.zeros(5 + F)
    params[0] = azim
    params[1] = elev
    params[2:5] = q_init
    params[5:] = theta_init
    return params



def _revolute_jac_sparsity(
    F: int, N_global: int, valid_mask: np.ndarray, lambda_smooth: float,
    has_dir_prior: bool = False, has_origin_prior: bool = False,
    has_geom_prior: bool = False,
    n_pen_probes: int = 0, pen_test_frame_idx: int = 0,
) -> lil_matrix:

    # Count residuals per frame
    counts = []
    for t in range(F):
        n_vis = int(valid_mask[t].sum())
        if n_vis > 0:
            counts.append((t, n_vis * 2))
    n_reproj = sum(c for _, c in counts)
    n_smooth = (F - 1) if (F > 1 and lambda_smooth > 0) else 0
    n_dir_prior = 2 if has_dir_prior else 0
    n_origin_prior = 3 if has_origin_prior else 0
    n_geom_prior = 3 if has_geom_prior else 0
    n_residuals = (n_reproj + n_smooth + n_dir_prior + n_origin_prior
                   + n_geom_prior + n_pen_probes)
    n_params = 5 + F

    J = lil_matrix((n_residuals, n_params), dtype=bool)

    # Reprojection residuals
    row = 0
    for t, nr in counts:
        J[row:row + nr, :5] = True
        J[row:row + nr, 5 + t] = True
        row += nr

    if n_smooth > 0:
        for i in range(F - 1):
            J[row, 5 + i] = True
            J[row, 5 + i + 1] = True
            row += 1

    # Direction prior
    if has_dir_prior:
        J[row, 0] = True
        J[row + 1, 1] = True
        row += 2

    # Origin prior
    if has_origin_prior:
        J[row, 2] = True
        J[row + 1, 3] = True
        J[row + 2, 4] = True
        row += 3

    # Boundary proximity
    if has_geom_prior:
        J[row, 2] = True
        J[row + 1, 3] = True
        J[row + 2, 4] = True
        row += 3

    # Anti-penetration
    if n_pen_probes > 0:
        J[row:row + n_pen_probes, :5] = True  # omega and q
        if pen_test_frame_idx < F:
            J[row:row + n_pen_probes, 5 + pen_test_frame_idx] = True
        row += n_pen_probes

    return J



def _subsample_frames(
    frame_indices: list, max_frames: int,
) -> list:
    
    if len(frame_indices) <= max_frames:
        return frame_indices
    n = max_frames
    step = (len(frame_indices) - 1) / (n - 1)
    sampled = [frame_indices[int(round(i * step))] for i in range(n)]
    seen = set()
    result = []
    for t in sampled:
        if t not in seen:
            seen.add(t)
            result.append(t)
    return result


def fit_revolute_joint(
    P0_cam: np.ndarray,
    tracks_2d: np.ndarray,
    visibility: np.ndarray,
    K: np.ndarray,
    frame0: int = 0,
    loss: str = "soft_l1",
    f_scale: float = 5.0,
    max_nfev: int = 500,
    lambda_smooth: float = 1.0,
    trim_ratio: float = 0.20,
    max_frames: int = 20,
    direction_prior: np.ndarray | None = None,
    lambda_dir: float = 0.0,
    origin_prior: np.ndarray | None = None,
    lambda_origin: float = 0.0,
    boundary_vertices: np.ndarray | None = None,
    lambda_geom: float = 0.0,
    parent_mesh_cam: np.ndarray | None = None,
    lambda_penetration: float = 0.0,
    init_direction: np.ndarray | None = None,
) -> RevoluteFitResult:

    T, N = tracks_2d.shape[:2]

    dir_prior_sph = None
    has_dir_prior = direction_prior is not None and lambda_dir > 0
    if has_dir_prior:
        azim_p, elev_p = _vec_to_spherical(direction_prior)
        dir_prior_sph = np.array([azim_p, elev_p])

    has_origin_prior = origin_prior is not None and lambda_origin > 0
    has_geom_prior = boundary_vertices is not None and lambda_geom > 0

    all_frame_indices = [t for t in range(T) if t != frame0]
    frame_indices = _subsample_frames(all_frame_indices, max_frames)
    F = len(frame_indices)
    tracks_obs = tracks_2d[frame_indices]  # (F, N, 2)
    vis_obs = np.zeros((F, N), dtype=bool)
    vis0 = visibility[frame0]
    for fi, t in enumerate(frame_indices):
        vis_obs[fi] = vis0 & visibility[t]

    params0 = _init_revolute(P0_cam, tracks_2d, visibility, K, frame0, frame_indices)

    if init_direction is not None:
        azim_i, elev_i = _vec_to_spherical(init_direction)
        params0[0], params0[1] = azim_i, elev_i

    if has_dir_prior:
        params0[0] = dir_prior_sph[0]
        params0[1] = dir_prior_sph[1]
    if has_origin_prior:
        params0[2:5] = origin_prior

    pen_data = None
    n_pen_probes = 0
    pen_test_fi = 0
    if parent_mesh_cam is not None and lambda_penetration > 0:
        omega_init = _spherical_to_vec(params0[0], params0[1])
        q_init = params0[2:5]
        delta = P0_cam - q_init
        cross = np.cross(delta, omega_init)
        axis_dist = np.linalg.norm(cross, axis=1)
        if len(axis_dist) > 10:
            threshold = np.percentile(axis_dist, 70)
            far_mask = axis_dist >= threshold
            probe_indices = np.where(far_mask)[0]
            if len(probe_indices) > 30:
                rng = np.random.RandomState(42)
                probe_indices = rng.choice(probe_indices, 30, replace=False)
            if len(probe_indices) >= 5:
                probe_cam = P0_cam[probe_indices]
                parent_centroid = parent_mesh_cam.mean(axis=0)
                toward = parent_centroid - probe_cam
                toward_norms = np.linalg.norm(toward, axis=1, keepdims=True)
                toward_parent = toward / (toward_norms + 1e-12)
                best_fi = F - 1
                best_med = 0.0
                for fi, t in enumerate(frame_indices):
                    mask = vis0 & visibility[t]
                    if mask.sum() < 5:
                        continue
                    d = np.linalg.norm(
                        tracks_2d[t, mask] - tracks_2d[frame0, mask], axis=1)
                    med = float(np.median(d))
                    if med > best_med:
                        best_med = med
                        best_fi = fi
                pen_data = {
                    'probe_cam': probe_cam,
                    'toward_parent': toward_parent,
                    'test_frame_idx': best_fi,
                    'lambda_pen': lambda_penetration,
                }
                n_pen_probes = len(probe_cam)
                pen_test_fi = best_fi

    jac_sp = _revolute_jac_sparsity(F, N, vis_obs, lambda_smooth,
                                     has_dir_prior, has_origin_prior,
                                     has_geom_prior,
                                     n_pen_probes, pen_test_fi)

    result = least_squares(
        _revolute_residuals,
        params0,
        args=(P0_cam, tracks_obs, vis_obs, K, lambda_smooth,
              dir_prior_sph, lambda_dir,
              origin_prior, lambda_origin,
              boundary_vertices, lambda_geom,
              pen_data),
        jac_sparsity=jac_sp,
        loss=loss,
        f_scale=f_scale,
        max_nfev=max_nfev,
        method="trf",
    )

    if trim_ratio > 0 and P0_cam.shape[0] > 20:
        omega = _spherical_to_vec(result.x[0], result.x[1])
        q = result.x[2:5]
        thetas = result.x[5:5 + F]
        P0_centered = P0_cam - q

        point_errors = np.zeros(N)
        point_counts = np.zeros(N)
        for fi in range(F):
            mask = vis_obs[fi]
            if mask.sum() == 0:
                continue
            P_rot = _rodrigues_rotate(P0_centered[mask], omega, thetas[fi])
            P_t = P_rot + q
            proj = _project_cam(P_t, K)
            err = np.linalg.norm(proj - tracks_obs[fi, mask], axis=1)
            point_errors[mask] += err ** 2
            point_counts[mask] += 1

        valid = point_counts > 0
        rms = np.full(N, np.inf)
        rms[valid] = np.sqrt(point_errors[valid] / point_counts[valid])

        n_keep = max(10, int(N * (1 - trim_ratio)))
        keep_idx = np.argsort(rms)[:n_keep]
        keep_mask = np.zeros(N, dtype=bool)
        keep_mask[keep_idx] = True

        vis_trim = vis_obs.copy()
        vis_trim[:, ~keep_mask] = False

        jac_sp_trim = _revolute_jac_sparsity(F, N, vis_trim, lambda_smooth,
                                              has_dir_prior, has_origin_prior,
                                              has_geom_prior,
                                              n_pen_probes, pen_test_fi)

        result = least_squares(
            _revolute_residuals,
            result.x,
            args=(P0_cam, tracks_obs, vis_trim, K, lambda_smooth,
                  dir_prior_sph, lambda_dir,
                  origin_prior, lambda_origin,
                  boundary_vertices, lambda_geom,
                  pen_data),
            jac_sparsity=jac_sp_trim,
            loss=loss,
            f_scale=f_scale,
            max_nfev=max_nfev,
            method="trf",
        )
        n_inliers = int(keep_mask.sum())
    else:
        n_inliers = N

    if boundary_vertices is not None and len(boundary_vertices) >= 3:
        omega_s2 = _spherical_to_vec(result.x[0], result.x[1])
        q_s2 = result.x[2:5].copy()

        bv_rel = boundary_vertices - q_s2
        along = np.dot(bv_rel, omega_s2)[:, None] * omega_s2
        perp = bv_rel - along
        dists_to_axis = np.linalg.norm(perp, axis=1)
        nearest_bv = boundary_vertices[np.argmin(dists_to_axis)]

        params_bnd = result.x.copy()
        params_bnd[2:5] = nearest_bv

        vis_refit = vis_trim if trim_ratio > 0 and P0_cam.shape[0] > 20 else vis_obs
        jac_sp_bnd = _revolute_jac_sparsity(F, N, vis_refit, lambda_smooth,
                                              has_dir_prior, has_origin_prior,
                                              has_geom_prior,
                                              n_pen_probes, pen_test_fi)

        result_bnd = least_squares(
            _revolute_residuals,
            params_bnd,
            args=(P0_cam, tracks_obs, vis_refit, K, lambda_smooth,
                  dir_prior_sph, lambda_dir,
                  origin_prior, lambda_origin,
                  boundary_vertices, lambda_geom,
                  pen_data),
            jac_sparsity=jac_sp_bnd,
            loss=loss,
            f_scale=f_scale,
            max_nfev=max_nfev,
            method="trf",
        )

        if result_bnd.cost <= result.cost * 1.1:
            result = result_bnd

    pca_snapped = False
    if boundary_vertices is not None and len(boundary_vertices) >= 10:
        omega_cur = _spherical_to_vec(result.x[0], result.x[1])

        bv_centered = boundary_vertices - boundary_vertices.mean(axis=0)
        _, S_bv, Vt_bv = np.linalg.svd(bv_centered, full_matrices=False)

        best_align = 0.0
        best_pca_dir = None
        for i in range(min(3, len(Vt_bv))):
            align = abs(np.dot(omega_cur, Vt_bv[i]))
            if align > best_align:
                best_align = align
                sign = np.sign(np.dot(omega_cur, Vt_bv[i]))
                best_pca_dir = Vt_bv[i] * sign

        sv_ratio = S_bv[0] / (S_bv[-1] + 1e-12)

        if (best_pca_dir is not None
                and best_align > np.cos(np.radians(20.0))
                and sv_ratio > 2.0):
            azim_snap, elev_snap = _vec_to_spherical(best_pca_dir)
            result.x[0] = azim_snap
            result.x[1] = elev_snap
            pca_snapped = True

    omega = _spherical_to_vec(result.x[0], result.x[1])
    q = result.x[2:5].copy()

    centroid = P0_cam.mean(axis=0)
    q = q + omega * np.dot(omega, centroid - q)

    if pca_snapped:
        from scipy.optimize import minimize_scalar
        P0_c = P0_cam - q
        vis0 = visibility[frame0]
        thetas = np.zeros(F)
        for fi, t in enumerate(frame_indices):
            mask = vis0 & visibility[t]
            if mask.sum() < 5:
                continue
            P0c_m = P0_c[mask]
            obs = tracks_2d[t, mask]

            def _cost_1d(theta, _P=P0c_m, _obs=obs, _q=q, _K=K, _w=omega):
                P_rot = _rodrigues_rotate(_P, _w, theta)
                proj = _project_cam(P_rot + _q, _K)
                return float(np.sum((proj - _obs) ** 2))

            res_1d = minimize_scalar(
                _cost_1d, bounds=(-np.pi, np.pi), method="bounded")
            thetas[fi] = res_1d.x
    else:
        thetas = result.x[5:5 + F].copy()

    theta_full = np.zeros(T)
    for fi, t in enumerate(frame_indices):
        theta_full[t] = thetas[fi]

    all_errors = []
    P0_centered = P0_cam - q
    for fi in range(F):
        mask = vis_obs[fi]
        if mask.sum() == 0:
            continue
        P_rot = _rodrigues_rotate(P0_centered[mask], omega, thetas[fi])
        P_t = P_rot + q
        proj = _project_cam(P_t, K)
        err = np.linalg.norm(proj - tracks_obs[fi, mask], axis=1)
        all_errors.append(err)

    if all_errors:
        all_errors = np.concatenate(all_errors)
        median_err = float(np.median(all_errors))
        mean_err = float(np.mean(all_errors))
    else:
        median_err = float("inf")
        mean_err = float("inf")

    return RevoluteFitResult(
        omega=omega,
        q=q,
        theta_t=theta_full,
        reprojection_error=median_err,
        mean_error=mean_err,
        cost=float(result.cost),
        success=result.success,
        num_inliers=n_inliers,
        diagnostics={
            "optimizer_message": result.message,
            "nfev": result.nfev,
            "angle_range_deg": [float(np.degrees(theta_full.min())),
                                float(np.degrees(theta_full.max()))],
            "fit_range_deg": [float(np.degrees(theta_full.min())),
                              float(np.degrees(theta_full.max()))],
        },
    )



def compute_full_range_thetas(
    omega: np.ndarray,
    q: np.ndarray,
    P0_cam: np.ndarray,
    tracks_2d: np.ndarray,
    visibility: np.ndarray,
    K: np.ndarray,
    frame0: int = 0,
) -> np.ndarray:

    from scipy.optimize import minimize_scalar

    T, N = tracks_2d.shape[:2]
    vis0 = visibility[frame0]
    P0_c = P0_cam - q  # centered rest-pose

    thetas = np.zeros(T)

    for t in range(T):
        if t == frame0:
            continue
        mask = vis0 & visibility[t]
        if mask.sum() < 5:
            continue

        P0c_m = P0_c[mask]
        obs = tracks_2d[t, mask]

        def _cost(theta, _P=P0c_m, _obs=obs, _q=q, _K=K, _omega=omega):
            P_rot = _rodrigues_rotate(_P, _omega, theta)
            proj = _project_cam(P_rot + _q, _K)
            return float(np.sum((proj - _obs) ** 2))

        res = minimize_scalar(_cost, bounds=(-np.pi, np.pi), method="bounded")
        thetas[t] = res.x

    return thetas
