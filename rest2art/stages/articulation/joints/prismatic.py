from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from rest2art.stages.articulation.joints.revolute import (
    _project_cam,
    _spherical_to_vec,
    _vec_to_spherical,
)


@dataclass
class PrismaticFitResult:
    v_hat: np.ndarray           # (3,) unit translation direction in camera frame
    d_t: np.ndarray             # (T,) displacement per frame (meters), d[frame0]=0
    reprojection_error: float   # median reprojection error (pixels)
    mean_error: float           # mean reprojection error (pixels)
    cost: float                 # final optimizer cost
    success: bool
    num_inliers: int
    diagnostics: dict = field(default_factory=dict)



def _prismatic_residuals(
    params: np.ndarray,
    P0: np.ndarray,
    tracks_obs: np.ndarray,
    valid_mask: np.ndarray,
    K: np.ndarray,
    lambda_smooth: float,
    direction_prior: np.ndarray | None = None,
    lambda_dir: float = 0.0,
) -> np.ndarray:
    F = tracks_obs.shape[0]
    v = _spherical_to_vec(params[0], params[1])
    displacements = params[2:2 + F]

    residuals = []
    for t in range(F):
        mask_t = valid_mask[t]
        if mask_t.sum() == 0:
            continue
        P_t = P0[mask_t] + displacements[t] * v[np.newaxis, :]  # (M, 3)
        proj = _project_cam(P_t, K)  # (M, 2)
        diff = proj - tracks_obs[t, mask_t]  # (M, 2)
        residuals.append(diff.ravel())

    # Temporal smoothness on d
    if F > 1 and lambda_smooth > 0:
        dd = np.diff(displacements) * lambda_smooth
        residuals.append(dd)

    # Direction prior
    if direction_prior is not None and lambda_dir > 0:
        dir_diff = np.array([
            params[0] - direction_prior[0],
            params[1] - direction_prior[1],
        ]) * lambda_dir
        residuals.append(dir_diff)

    return np.concatenate(residuals)



def _init_prismatic(
    P0: np.ndarray,
    tracks_2d: np.ndarray,
    visibility: np.ndarray,
    K: np.ndarray,
    frame0: int,
    frame_indices: list,
) -> np.ndarray:

    F = len(frame_indices)
    vis0 = visibility[frame0]

    # Find peak frame within provided frame_indices
    best_t, best_med = frame_indices[-1], 0.0
    for t in frame_indices:
        mask = vis0 & visibility[t]
        if mask.sum() < 5:
            continue
        d = np.linalg.norm(tracks_2d[t, mask] - tracks_2d[frame0, mask], axis=1)
        med = np.median(d)
        if med > best_med:
            best_med = med
            best_t = t

    # Mean displacement direction at peak frame
    mask_peak = vis0 & visibility[best_t]
    if mask_peak.sum() >= 3:
        disp_2d = (tracks_2d[best_t, mask_peak] - tracks_2d[frame0, mask_peak]).mean(axis=0)
    else:
        disp_2d = np.array([1.0, 0.0])

    # Lift 2D direction to 3D using average depth
    avg_depth = max(P0[:, 2].mean(), 0.1)
    fx, fy = K[0, 0], K[1, 1]
    v_3d = np.array([
        disp_2d[0] * avg_depth / fx,
        disp_2d[1] * avg_depth / fy,
        0.0,
    ])
    v_norm = np.linalg.norm(v_3d)
    if v_norm < 1e-8:
        v_3d = np.array([1.0, 0.0, 0.0])
    else:
        v_3d = v_3d / v_norm

    azim, elev = _vec_to_spherical(v_3d)

    # Estimate d_t for subsampled frames
    d_init = np.zeros(F)
    for fi, t in enumerate(frame_indices):
        mask = vis0 & visibility[t]
        if mask.sum() < 3:
            if fi > 0:
                d_init[fi] = d_init[fi - 1]
            continue
        mean_disp_2d = (tracks_2d[t, mask] - tracks_2d[frame0, mask]).mean(axis=0)
        disp_3d_approx = np.array([
            mean_disp_2d[0] * avg_depth / fx,
            mean_disp_2d[1] * avg_depth / fy,
            0.0,
        ])
        d_init[fi] = np.dot(disp_3d_approx, v_3d)

    params = np.zeros(2 + F)
    params[0] = azim
    params[1] = elev
    params[2:] = d_init
    return params




def _prismatic_jac_sparsity(
    F: int, N_global: int, valid_mask: np.ndarray, lambda_smooth: float,
    has_dir_prior: bool = False,
) -> lil_matrix:

    counts = []
    for t in range(F):
        n_vis = int(valid_mask[t].sum())
        if n_vis > 0:
            counts.append((t, n_vis * 2))
    n_reproj = sum(c for _, c in counts)
    n_smooth = (F - 1) if (F > 1 and lambda_smooth > 0) else 0
    n_dir_prior = 2 if has_dir_prior else 0
    n_residuals = n_reproj + n_smooth + n_dir_prior
    n_params = 2 + F

    J = lil_matrix((n_residuals, n_params), dtype=bool)

    row = 0
    for t, nr in counts:
        J[row:row + nr, :2] = True
        J[row:row + nr, 2 + t] = True
        row += nr

    if n_smooth > 0:
        for i in range(F - 1):
            J[row, 2 + i] = True
            J[row, 2 + i + 1] = True
            row += 1

    if has_dir_prior:
        J[row, 0] = True
        J[row + 1, 1] = True
        row += 2

    return J




def fit_prismatic_joint(
    P0_cam: np.ndarray,
    tracks_2d: np.ndarray,
    visibility: np.ndarray,
    K: np.ndarray,
    frame0: int = 0,
    loss: str = "soft_l1",
    f_scale: float = 5.0,
    max_nfev: int = 300,
    lambda_smooth: float = 1.0,
    trim_ratio: float = 0.20,
    max_frames: int = 20,
    direction_prior: np.ndarray | None = None,
    lambda_dir: float = 0.0,
) -> PrismaticFitResult:

    from rest2art.stages.articulation.joints.revolute import _subsample_frames

    T, N = tracks_2d.shape[:2]

    # Convert direction prior to spherical angles
    dir_prior_sph = None
    has_dir_prior = direction_prior is not None and lambda_dir > 0
    if has_dir_prior:
        azim_p, elev_p = _vec_to_spherical(direction_prior)
        dir_prior_sph = np.array([azim_p, elev_p])

    all_frame_indices = [t for t in range(T) if t != frame0]
    frame_indices = _subsample_frames(all_frame_indices, max_frames)
    F = len(frame_indices)
    tracks_obs = tracks_2d[frame_indices]  # (F, N, 2)
    vis_obs = np.zeros((F, N), dtype=bool)
    vis0 = visibility[frame0]
    for fi, t in enumerate(frame_indices):
        vis_obs[fi] = vis0 & visibility[t]

    # Initial parameters
    params0 = _init_prismatic(P0_cam, tracks_2d, visibility, K, frame0, frame_indices)

    # Bias initialization toward prior
    if has_dir_prior:
        params0[0] = dir_prior_sph[0]
        params0[1] = dir_prior_sph[1]

    # Build Jacobian sparsity pattern
    jac_sp = _prismatic_jac_sparsity(F, N, vis_obs, lambda_smooth, has_dir_prior)

    # First fit
    result = least_squares(
        _prismatic_residuals,
        params0,
        args=(P0_cam, tracks_obs, vis_obs, K, lambda_smooth,
              dir_prior_sph, lambda_dir),
        jac_sparsity=jac_sp,
        loss=loss,
        f_scale=f_scale,
        max_nfev=max_nfev,
        method="trf",
    )

    # Trimmed refit
    if trim_ratio > 0 and P0_cam.shape[0] > 20:
        v = _spherical_to_vec(result.x[0], result.x[1])
        displacements = result.x[2:2 + F]

        point_errors = np.zeros(N)
        point_counts = np.zeros(N)
        for fi in range(F):
            mask = vis_obs[fi]
            if mask.sum() == 0:
                continue
            P_t = P0_cam[mask] + displacements[fi] * v[np.newaxis, :]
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

        jac_sp_trim = _prismatic_jac_sparsity(F, N, vis_trim, lambda_smooth,
                                               has_dir_prior)

        result = least_squares(
            _prismatic_residuals,
            result.x,
            args=(P0_cam, tracks_obs, vis_trim, K, lambda_smooth,
                  dir_prior_sph, lambda_dir),
            jac_sparsity=jac_sp_trim,
            loss=loss,
            f_scale=f_scale,
            max_nfev=max_nfev,
            method="trf",
        )
        n_inliers = int(keep_mask.sum())
    else:
        n_inliers = N

    # Extract final parameters
    v_hat = _spherical_to_vec(result.x[0], result.x[1])
    disps = result.x[2:2 + F].copy()

    # Build full d array
    d_full = np.zeros(T)
    for fi, t in enumerate(frame_indices):
        d_full[t] = disps[fi]

    # Compute final reprojection errors
    all_errors = []
    for fi in range(F):
        mask = vis_obs[fi]
        if mask.sum() == 0:
            continue
        P_t = P0_cam[mask] + disps[fi] * v_hat[np.newaxis, :]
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

    return PrismaticFitResult(
        v_hat=v_hat,
        d_t=d_full,
        reprojection_error=median_err,
        mean_error=mean_err,
        cost=float(result.cost),
        success=result.success,
        num_inliers=n_inliers,
        diagnostics={
            "optimizer_message": result.message,
            "nfev": result.nfev,
            "translation_range": [float(d_full.min()), float(d_full.max())],
        },
    )
