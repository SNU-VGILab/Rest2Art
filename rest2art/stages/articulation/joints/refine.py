from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)



def bbox_diag(points: np.ndarray) -> float:
    return float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))


def robust_trimmed_mean(points: np.ndarray, trim: float = 0.2) -> np.ndarray:
    if len(points) <= 3:
        return np.asarray(points.mean(axis=0))
    med = np.median(points, axis=0)
    d = np.linalg.norm(points - med, axis=1)
    keep = np.argsort(d)[: max(3, int(len(points) * (1 - trim)))]
    return np.asarray(points[keep].mean(axis=0))




def _extract_seam_quantile(
    Vc: np.ndarray,
    dc: np.ndarray,
    seam_quantile: float,
    min_points: int = 20,
) -> tuple[np.ndarray, np.ndarray, float]:

    tau = float(np.percentile(dc, seam_quantile * 100))
    mask = dc <= tau
    if mask.sum() < min_points:
        # Relax to include at least min_points
        idx = np.argsort(dc)[:min_points]
        mask = np.zeros(len(dc), dtype=bool)
        mask[idx] = True
        tau = float(dc[idx[-1]])
    return Vc[mask], dc[mask], tau


def _extract_seam_threshold(
    Vc: np.ndarray,
    dc: np.ndarray,
    tau_ratio: float,
    tau_ratio_max: float,
    child_diag: float,
    min_points: int = 20,
) -> tuple[np.ndarray, np.ndarray, float]:

    tau = tau_ratio * child_diag
    mask = dc <= tau
    # Relax if too few
    while mask.sum() < min_points and tau < tau_ratio_max * child_diag:
        tau *= 1.5
        mask = dc <= tau
    if mask.sum() < min_points:
        idx = np.argsort(dc)[:min_points]
        mask = np.zeros(len(dc), dtype=bool)
        mask[idx] = True
        tau = float(dc[idx[-1]])
    return Vc[mask], dc[mask], tau


def _lineness_ratio(
    points: np.ndarray,
    omega: np.ndarray,
) -> float:

    if len(points) < 3:
        return 0.0
    pts_perp = points - omega * (points @ omega)[:, np.newaxis]
    cov = np.cov(pts_perp.T)
    eigvals = np.sort(np.linalg.eigvalsh(cov))[::-1]
    return float(eigvals[1] / (eigvals[0] + 1e-15))



def _refine_direction(
    seam_pts: np.ndarray,
    omega_orig: np.ndarray,
    rot_range_deg: float = 0.0,
    reproj_error_px: float = 3.0,
    max_correction_cap: float = 60.0,
) -> tuple[np.ndarray, dict[str, Any]]:

    info: dict[str, Any] = {}

    if len(seam_pts) < 10:
        info["dir_skipped"] = "too_few_points"
        return omega_orig.copy(), info

    c = seam_pts.mean(axis=0)
    _, svals, Vt = np.linalg.svd(seam_pts - c, full_matrices=False)
    omega_seam = Vt[0]

    if np.dot(omega_seam, omega_orig) < 0:
        omega_seam = -omega_seam

    spread = float(svals[1] / (svals[0] + 1e-15))
    info["seam_spread_ratio"] = spread
    info["seam_singular_values"] = svals.tolist()

    theta_half_rad = np.radians(max(rot_range_deg, 0.0) / 2.0)
    sin_half = max(np.sin(theta_half_rad), np.sin(np.radians(2.5)))
    sigma_fit = max(reproj_error_px / sin_half, 2.0)

    sigma_seam = max(np.degrees(np.arctan(spread)), 1.0)

    var_fit = sigma_fit ** 2
    var_seam = sigma_seam ** 2
    lambda_eff = var_fit / (var_fit + var_seam + 1e-10)

    max_correction_deg = min(max_correction_cap, 2.0 * sigma_fit)

    info["sigma_fit_deg"] = sigma_fit
    info["sigma_seam_deg"] = sigma_seam
    info["direction_lambda_eff"] = lambda_eff
    info["max_correction_deg"] = max_correction_deg

    if lambda_eff < 1e-6:
        info["dir_skipped"] = "lambda_near_zero"
        return omega_orig.copy(), info

    omega_blend = (1.0 - lambda_eff) * omega_orig + lambda_eff * omega_seam
    norm = np.linalg.norm(omega_blend)
    if norm < 1e-12:
        info["dir_skipped"] = "degenerate_blend"
        return omega_orig.copy(), info
    omega_blend /= norm

    cos_angle = np.clip(float(np.dot(omega_blend, omega_orig)), -1.0, 1.0)
    angle_deg = float(np.degrees(np.arccos(cos_angle)))
    info["direction_correction_deg"] = angle_deg

    if angle_deg > max_correction_deg:
        t = max_correction_deg / (angle_deg + 1e-15)
        omega_blend = (1.0 - t) * omega_orig + t * omega_blend
        omega_blend /= np.linalg.norm(omega_blend)
        cos_clamped = np.clip(float(np.dot(omega_blend, omega_orig)), -1.0, 1.0)
        info["direction_correction_deg"] = float(np.degrees(np.arccos(cos_clamped)))
        info["direction_clamped"] = True

    return omega_blend, info



def _snap_to_part_edge(
    child_verts: np.ndarray,
    omega: np.ndarray,
    q0: np.ndarray,
    edge_quantile: float = 0.05,
    trim_ratio: float = 0.2,
) -> tuple[np.ndarray, dict[str, Any]]:
    
    info: dict[str, Any] = {}
    omega_hat = omega / (np.linalg.norm(omega) + 1e-15)

    child_perp = child_verts - omega_hat * (child_verts @ omega_hat)[:, np.newaxis]
    mean_cp = child_perp.mean(axis=0)
    _, _, Vt = np.linalg.svd(child_perp - mean_cp, full_matrices=False)
    lat_dir = Vt[0]

    lat_coords = child_verts @ lat_dir
    q0_lat = float(q0 @ lat_dir)
    lat_min_val = float(lat_coords.min())
    lat_max_val = float(lat_coords.max())

    n_edge = max(10, int(len(child_verts) * edge_quantile))
    if abs(q0_lat - lat_min_val) < abs(q0_lat - lat_max_val):
        edge_idx = np.argsort(lat_coords)[:n_edge]
        info["edge_side"] = "min"
    else:
        edge_idx = np.argsort(lat_coords)[-n_edge:]
        info["edge_side"] = "max"

    edge_pts = child_verts[edge_idx]
    info["lat_range"] = [lat_min_val, lat_max_val]
    info["q0_lat"] = q0_lat
    info["n_edge_pts"] = len(edge_pts)

    edge_perp = edge_pts - omega_hat * (edge_pts @ omega_hat)[:, np.newaxis]
    c_perp = robust_trimmed_mean(edge_perp, trim_ratio)

    alpha = float(np.dot(omega_hat, q0))
    q_new = c_perp + omega_hat * alpha

    return q_new, info



@dataclass
class RefineResult:
    node_id: int
    q_prev: np.ndarray
    q_new: np.ndarray
    method: str
    status: str
    origin_shift: float = 0.0
    omega_orig: np.ndarray | None = None
    omega_refined: np.ndarray | None = None
    direction_correction_deg: float = 0.0
    diagnostics: dict[str, Any] = field(default_factory=dict)


def refine_one_revolute(
    node: dict[str, Any],
    child_verts: np.ndarray,
    V_parent: np.ndarray | None,
    seam_mode: str = "quantile",
    seam_quantile: float = 0.20,
    seam_quantile_min: float = 0.05,
    tau_ratio: float = 0.02,
    tau_ratio_max: float = 0.05,
    target_lineness_ratio: float = 0.25,
    trim_ratio: float = 0.20,
    refine_direction: bool = True,
    max_correction_cap: float = 60.0,
    log: logging.Logger | None = None,
) -> RefineResult:
    _log = log or logger
    joint = node["joint"]
    omega = np.array(joint["axis"]["direction"], dtype=np.float64)
    q0 = np.array(joint["axis"]["origin"], dtype=np.float64)

    if np.linalg.norm(omega) < 1e-8:
        return RefineResult(
            node_id=node["id"], q_prev=q0, q_new=q0,
            method="skipped", status="skipped",
            diagnostics={"reason": "zero_direction"},
        )
    omega_hat = omega / np.linalg.norm(omega)
    child_diag = bbox_diag(child_verts)
    info: dict[str, Any] = {"child_bbox_diag": child_diag, "child_n_verts": len(child_verts)}

    range_deg = joint.get("range", [0, 0])
    rot_span = abs(range_deg[1] - range_deg[0]) if len(range_deg) >= 2 else 0
    fs = joint.get("fit_stats", {})
    reproj_error_px = fs.get("median_reproj_error_px", 3.0)

    omega_refined = omega_hat
    direction_updated = False
    parent_tree = None

    if V_parent is not None:
        info["parent_n_verts"] = len(V_parent)

        from scipy.spatial import cKDTree
        parent_tree = cKDTree(V_parent)
        dc, _ = parent_tree.query(child_verts, k=1)

        info["parent_dist_min"] = float(dc.min())
        info["parent_dist_p10"] = float(np.percentile(dc, 10))
        info["parent_dist_median"] = float(np.median(dc))

        info["seam_mode"] = seam_mode
        if seam_mode == "threshold":
            seam_pts, seam_dc, tau_used = _extract_seam_threshold(
                child_verts, dc, tau_ratio, tau_ratio_max, child_diag)
            info["tau_ratio_final"] = tau_used / child_diag
        else:
            cur_q = seam_quantile
            seam_pts, seam_dc, tau_used = _extract_seam_quantile(child_verts, dc, cur_q)
            info["seam_quantile_initial"] = cur_q

        info["seam_n_initial"] = len(seam_pts)
        info["seam_tau"] = tau_used
        _log.info(f"  seam: {len(seam_pts)} pts (tau={tau_used:.5f}m), "
                  f"parent_dist median={np.median(seam_dc):.5f}m")
        
        if len(seam_pts) >= 5:
            lr = _lineness_ratio(seam_pts, omega_hat)
            info["seam_lineness_initial"] = lr
            _log.info(f"  lineness ratio: {lr:.4f} (target <= {target_lineness_ratio})")

            if seam_mode == "quantile" and lr > target_lineness_ratio:
                for tighter_q in [seam_quantile * 0.5, seam_quantile_min]:
                    if tighter_q < seam_quantile_min:
                        tighter_q = seam_quantile_min
                    pts_t, dc_t, tau_t = _extract_seam_quantile(child_verts, dc, tighter_q)
                    if len(pts_t) < 10:
                        break
                    lr_t = _lineness_ratio(pts_t, omega_hat)
                    _log.info(f"  tighten q={tighter_q:.2f}: {len(pts_t)} pts, lineness={lr_t:.4f}")
                    seam_pts, seam_dc, tau_used, lr = pts_t, dc_t, tau_t, lr_t
                    if lr <= target_lineness_ratio:
                        break

            info["seam_lineness_final"] = lr

            if refine_direction and len(seam_pts) >= 10:
                omega_candidate, dir_info = _refine_direction(
                    seam_pts, omega_hat,
                    rot_range_deg=rot_span,
                    reproj_error_px=reproj_error_px,
                    max_correction_cap=max_correction_cap,
                )
                info.update(dir_info)
                correction = float(np.degrees(np.arccos(
                    np.clip(np.dot(omega_candidate, omega_hat), -1.0, 1.0))))
                if correction > 1e-4:
                    omega_refined = omega_candidate
                    direction_updated = True
                    _log.info(f"  direction refined: {correction:.3f} deg "
                              f"(λ={dir_info.get('direction_lambda_eff', 0):.3f}, "
                              f"σ_fit={dir_info.get('sigma_fit_deg', 0):.1f}°, "
                              f"σ_seam={dir_info.get('sigma_seam_deg', 0):.1f}°)")
                else:
                    _log.info(f"  direction: unchanged "
                              f"({dir_info.get('dir_skipped', 'correction<0.001deg')})")
    else:
        _log.info("  no parent mesh — skipping direction refinement")

    q_new, edge_info = _snap_to_part_edge(
        child_verts, omega_refined, q0,
        edge_quantile=0.05,
        trim_ratio=trim_ratio,
    )
    info.update({f"edge_{k}": v for k, v in edge_info.items()})
    _log.info(f"  part-edge snap: side={edge_info.get('edge_side', '?')}, "
              f"n_pts={edge_info.get('n_edge_pts', 0)}")

    shift = float(np.linalg.norm(q_new - q0))
    if np.any(np.isnan(q_new)) or shift > child_diag:
        _log.warning(f"  reverting: shift {shift:.4f} > diag {child_diag:.4f}")
        return RefineResult(
            node_id=node["id"], q_prev=q0, q_new=q0,
            method="reverted", status="fallback", diagnostics=info,
        )

    if parent_tree is not None:
        t_vals = np.linspace(-0.3, 0.3, 20)
        ax_pts_old = q0 + omega_hat * t_vals[:, None]
        ax_pts_new = q_new + omega_refined * t_vals[:, None]
        d_old, _ = parent_tree.query(ax_pts_old)
        d_new, _ = parent_tree.query(ax_pts_new)
        info["axis_parent_dist_before"] = float(np.median(d_old))
        info["axis_parent_dist_after"] = float(np.median(d_new))

    info["origin_shift"] = shift

    dir_corr = float(np.degrees(np.arccos(
        np.clip(np.dot(omega_refined, omega_hat), -1.0, 1.0))))
    info["direction_correction_deg"] = dir_corr

    return RefineResult(
        node_id=node["id"], q_prev=q0, q_new=q_new,
        method="part_edge_snap", status="ok",
        origin_shift=shift,
        omega_orig=omega_hat if direction_updated else None,
        omega_refined=omega_refined if direction_updated else None,
        direction_correction_deg=dir_corr,
        diagnostics=info,
    )

