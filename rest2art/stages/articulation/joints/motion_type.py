from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class MotionTypeResult:
    motion_type: str          # "revolute", "prismatic", "static", "ambiguous"
    displacement_cv: float    # coefficient of variation of displacement magnitudes
    direction_dispersion: float  # circular variance of displacement directions
    median_displacement: float   # median displacement in pixels at analysis frame
    peak_frame: int
    valid_frame_range: int       # number of usable frames (before visibility drop)
    num_points_used: int
    diagnostics: dict = field(default_factory=dict)



def _find_valid_range(
    visibility: np.ndarray,
    frame0: int = 0,
    drop_ratio: float = 0.5,
    min_points: int = 20,
) -> tuple[int, list]:
    T = visibility.shape[0]
    vis0 = visibility[frame0]
    n0 = int(vis0.sum())
    threshold = max(int(n0 * drop_ratio), min_points)

    last_valid = frame0
    valid_frames = [frame0]
    first_drop_seen = False
    for t in range(T):
        if t == frame0:
            continue
        n_both = int((vis0 & visibility[t]).sum())
        if n_both >= threshold:
            valid_frames.append(t)
            if not first_drop_seen:
                last_valid = t
        else:
            first_drop_seen = True

    return last_valid, valid_frames


def _find_peak_frame(
    tracks: np.ndarray,
    visibility: np.ndarray,
    frame0: int = 0,
    last_frame: int = -1,
) -> int:
    T = tracks.shape[0]
    if last_frame < 0:
        last_frame = T - 1
    best_t, best_med = frame0, 0.0
    ref = tracks[frame0]
    vis0 = visibility[frame0]

    for t in range(T):
        if t == frame0 or t > last_frame:
            continue
        mask = vis0 & visibility[t]
        if mask.sum() < 5:
            continue
        disp = np.linalg.norm(tracks[t, mask] - ref[mask], axis=1)
        med = np.median(disp)
        if med > best_med:
            best_med = med
            best_t = t

    return best_t



def _multi_frame_cv(
    tracks: np.ndarray,
    visibility: np.ndarray,
    frame0: int,
    last_frame: int,
    n_samples: int = 5,
) -> float:
    T = tracks.shape[0]
    if last_frame <= frame0:
        return 0.0

    candidates = list(range(frame0 + 1, min(last_frame + 1, T)))
    if len(candidates) <= n_samples:
        sample_frames = candidates
    else:
        step = len(candidates) / n_samples
        sample_frames = [candidates[int(i * step)] for i in range(n_samples)]

    vis0 = visibility[frame0]
    ref = tracks[frame0]
    cvs = []

    for t in sample_frames:
        mask = vis0 & visibility[t]
        if mask.sum() < 10:
            continue
        mags = np.linalg.norm(tracks[t, mask] - ref[mask], axis=1)
        mean_m = mags.mean()
        if mean_m < 1.0:  # skip near-zero frames
            continue
        cvs.append(float(mags.std() / (mean_m + 1e-8)))

    if not cvs:
        return 0.0
    return float(np.median(cvs))



def _curvature_score(
    tracks: np.ndarray,
    visibility: np.ndarray,
    frame0: int,
    last_frame: int,
    early_frac: float = 0.30,
    late_frac: float = 0.70,
) -> float:

    if last_frame <= frame0 + 2:
        return 0.0

    vis0 = visibility[frame0]
    ref_all = tracks[frame0]

    med_disps = []  # (frame_idx, median_disp)
    for t in range(frame0 + 1, last_frame + 1):
        mask_t = vis0 & visibility[t]
        if mask_t.sum() < 10:
            med_disps.append((t, 0.0))
            continue
        disp_t = np.linalg.norm(tracks[t, mask_t] - ref_all[mask_t], axis=1)
        med_disps.append((t, float(np.median(disp_t))))

    if not med_disps:
        return 0.0

    peak_disp = max(d for _, d in med_disps)
    if peak_disp < 3.0:  # barely any motion
        return 0.0

    t_early = None
    for t, d in med_disps:
        if d >= early_frac * peak_disp:
            t_early = t
            break

    t_late = None
    for t, d in med_disps:
        if d >= late_frac * peak_disp:
            t_late = t
            break

    if t_early is None or t_late is None or t_early >= t_late:
        return 0.0

    mask = vis0 & visibility[t_early] & visibility[t_late]
    if mask.sum() < 10:
        return 0.0

    ref = tracks[frame0, mask]
    disp_early = tracks[t_early, mask] - ref
    disp_late = tracks[t_late, mask] - ref

    mag_early = np.linalg.norm(disp_early, axis=1)
    mag_late = np.linalg.norm(disp_late, axis=1)

    min_disp = max(2.0, early_frac * peak_disp * 0.5)
    big = (mag_early > min_disp) & (mag_late > min_disp)
    if big.sum() < 10:
        return 0.0

    dir_early = disp_early[big] / mag_early[big, None]
    dir_late = disp_late[big] / mag_late[big, None]

    dots = np.sum(dir_early * dir_late, axis=1)
    dots = np.clip(dots, -1.0, 1.0)
    angles = np.arccos(dots)  # radians

    return float(np.median(angles))



def estimate_motion_type_2d(
    tracks: np.ndarray,
    visibility: np.ndarray,
    frame0: int = 0,
    static_threshold: float = 2.0,
    cv_threshold: float = 0.35,
    curvature_threshold: float = 0.15,  # ~8.6 degrees
    vis_drop_ratio: float = 0.5,
) -> MotionTypeResult:
    """Classify motion as static/prismatic/revolute/ambiguous from 2D tracks."""
    T, N = tracks.shape[:2]

    # 1. Find valid frame range (stops at first visibility drop)
    last_frame, valid_frames = _find_valid_range(visibility, frame0, vis_drop_ratio)
    valid_range = last_frame - frame0

    # 2. Peak frame, and points visible at both frame0 and it
    t_peak = _find_peak_frame(tracks, visibility, frame0, last_frame)
    vis0 = visibility[frame0]
    mask = vis0 & visibility[t_peak]
    n_valid = int(mask.sum())

    if n_valid < 5:
        return MotionTypeResult(
            motion_type="static",
            displacement_cv=0.0,
            direction_dispersion=0.0,
            median_displacement=0.0,
            peak_frame=t_peak,
            valid_frame_range=valid_range,
            num_points_used=n_valid,
            diagnostics={"reason": "too_few_visible_points"},
        )

    disp = tracks[t_peak, mask] - tracks[frame0, mask]
    magnitudes = np.linalg.norm(disp, axis=1)
    median_disp = float(np.median(magnitudes))

    if median_disp < static_threshold:
        return MotionTypeResult(
            motion_type="static",
            displacement_cv=0.0,
            direction_dispersion=0.0,
            median_displacement=median_disp,
            peak_frame=t_peak,
            valid_frame_range=valid_range,
            num_points_used=n_valid,
            diagnostics={"reason": "below_static_threshold"},
        )

    # 3. Multi-frame CV
    cv = _multi_frame_cv(tracks, visibility, frame0, last_frame)

    # 4. Direction dispersion at peak frame
    big_enough = magnitudes > 1.0
    if big_enough.sum() >= 5:
        directions = disp[big_enough] / (magnitudes[big_enough, None] + 1e-8)
        mean_vec = directions.mean(axis=0)
        direction_dispersion = 1.0 - float(np.linalg.norm(mean_vec))
    else:
        direction_dispersion = 0.0

    # 5. Curvature score
    curvature = _curvature_score(tracks, visibility, frame0, last_frame)

    # 6. Decision
    is_high_cv = cv >= cv_threshold
    is_curved = curvature >= curvature_threshold

    cv_margin = cv_threshold * 0.3  # ambiguity zone around threshold
    near_cv = abs(cv - cv_threshold) < cv_margin

    if is_high_cv:
        motion_type = "revolute"
    elif near_cv:
        motion_type = "revolute" if is_curved else "ambiguous"
    else:
        motion_type = "prismatic"

    return MotionTypeResult(
        motion_type=motion_type,
        displacement_cv=cv,
        direction_dispersion=direction_dispersion,
        median_displacement=median_disp,
        peak_frame=t_peak,
        valid_frame_range=valid_range,
        num_points_used=n_valid,
        diagnostics={
            "last_valid_frame": last_frame,
            "valid_frames": valid_frames,
            "curvature_rad": curvature,
            "curvature_deg": float(np.degrees(curvature)),
            "is_high_cv": bool(is_high_cv),
            "is_curved": bool(is_curved),
        },
    )
