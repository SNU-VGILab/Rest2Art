from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from rest2art.stages.articulation.joints import geometry
from rest2art.stages.articulation.joints.config import JointConfig
from rest2art.stages.articulation.joints.motion_type import (
    _find_valid_range,
    estimate_motion_type_2d,
)
from rest2art.stages.articulation.joints.prismatic import fit_prismatic_joint
from rest2art.stages.articulation.joints.refine import refine_one_revolute
from rest2art.stages.articulation.joints.revolute import (
    compute_full_range_thetas,
    fit_revolute_joint,
)
from rest2art.stages.articulation.joints.types import Joint
from rest2art.utils.logging import get_logger

log = get_logger(__name__)


@dataclass
class PartInput:
    part_id: int
    label: str
    # per video: (tracks (T, N, 2), visibility (T, N), query_frame)
    videos: list[tuple[np.ndarray, np.ndarray, int]]
    video_hw: tuple[int, int]
    vertices_world: np.ndarray | None = None
    parent_vertices_world: np.ndarray | None = None


def _majority(labels: list[str]) -> str:
    order = {"static": 0, "prismatic": 1, "revolute": 2, "ambiguous": 3}
    moving = [lab for lab in labels if lab != "static"]
    if not moving:
        return "static"
    counts = Counter(moving)
    top = max(counts.values())
    return min((lab for lab, c in counts.items() if c == top), key=lambda lab: order.get(lab, 9))


def _subsample(n: int, cap: int) -> np.ndarray:
    if n <= cap:
        return np.arange(n)
    idx = np.random.RandomState(42).choice(n, cap, replace=False)
    idx.sort()
    return idx


class JointEstimator:
    def __init__(
        self,
        intrinsics: np.ndarray,
        extrinsics: np.ndarray,
        depth: np.ndarray,
        cam_hw: tuple[int, int],
        config: JointConfig | None = None,
    ) -> None:
        self.cfg = config or JointConfig()
        self.K = np.asarray(intrinsics, dtype=np.float64)
        self.extrinsics = np.asarray(extrinsics, dtype=np.float64)
        self.depth = np.asarray(depth)
        self.cam_hw = cam_hw

    def estimate(self, parts: list[PartInput]) -> dict[int, Joint]:
        return {p.part_id: self._estimate_part(p) for p in parts}

    def _estimate_part(self, part: PartInput) -> Joint:
        log.info("part %d (%s): %d video(s)", part.part_id, part.label, len(part.videos))
        videos = [(geometry.scale_tracks(t, part.video_hw, self.cam_hw), v, f)
                  for t, v, f in part.videos]

        tracks0, vis0, frame = videos[0]
        p0, valid = geometry.unproject(tracks0, self.depth, self.K, vis0, frame)
        if int(valid.sum()) < self.cfg.fit.min_valid_points:
            return Joint(part.part_id, part.label, "insufficient_data")

        idx = _subsample(int(valid.sum()), self.cfg.fit.max_points)
        cols = np.where(valid)[0][idx]
        p0 = p0[cols]

        prepared = []
        for t, v, f in videos:
            tc, vc = t[:, cols, :], v[:, cols]
            last = _find_valid_range(vc, f, drop_ratio=self.cfg.fit.window_drop_ratio)[0]
            prepared.append((tc[:last + 1], vc[:last + 1], f))
        labels = [estimate_motion_type_2d(t, v, f).motion_type for t, v, f in prepared]
        predicted = _majority(labels)
        if predicted == "static":
            return Joint(part.part_id, part.label, "static")
        prepared = [pv for pv, lab in zip(prepared, labels) if lab != "static"]

        tracks, vis, frame = self._stack(p0, prepared)
        rev = self._fit_revolute(part, p0, tracks, vis, frame, predicted, len(prepared))
        pri = self._fit_prismatic(part, p0, tracks, vis, frame, predicted, len(prepared))
        kind, fit = self._select(predicted, rev, pri)
        if fit is None:
            return Joint(part.part_id, part.label, "fit_failed")
        if kind == "revolute":
            self._attach_full_range(fit, p0, *prepared[0])
        joint = self._to_world_joint(part, kind, fit, centroid_cam=p0.mean(axis=0))
        joint.diagnostics["videos"] = len(prepared)
        return joint


    def _stack(self, p0, prepared):
        if len(prepared) == 1:
            return prepared[0]

        n = len(p0)
        tracks_out = [prepared[0][0][prepared[0][2]][None]]
        vis_out = [np.ones((1, n), dtype=bool)]
        for tracks, vis, frame in prepared:
            others = [t for t in range(tracks.shape[0]) if t != frame]
            tracks_out.append(tracks[others])
            vis_out.append(vis[others])
        return np.concatenate(tracks_out, axis=0), np.concatenate(vis_out, axis=0), 0

    def _fit_revolute(self, part, p0, tracks, vis, frame, predicted, n_videos=1):
        if predicted not in ("revolute", "ambiguous") and not self.cfg.selection.run_both:
            return None
        cfg = self.cfg.fit
        parent_cam = self._parent_in_camera(part) if cfg.lambda_penetration > 0 else None
        max_frames = cfg.max_frames * max(1, n_videos)

        inits: list[np.ndarray | None] = [None]
        seam = self._seam_direction_cam(part)
        if seam is not None:
            inits += [seam, seam * np.array([1.0, 1.0, -1.0])]
        inits += self._box_axes_cam(part)

        best = None
        for init_dir in inits:
            try:
                fit = fit_revolute_joint(
                    p0, tracks, vis, self.K, frame, max_frames=max_frames,
                    parent_mesh_cam=parent_cam,
                    lambda_penetration=cfg.lambda_penetration,
                    init_direction=init_dir,
                )
            except Exception as exc:
                log.warning("  revolute fit failed (%s init): %s",
                            "data" if init_dir is None else "mesh-axis", exc)
                continue
            if fit.success and (best is None
                                or fit.reprojection_error < best.reprojection_error):
                best = fit
        if best is None:
            return None
        return self._resolve_depth_ambiguity(part, best, p0, tracks, vis, frame, parent_cam)

    def _seam_direction_cam(self, part) -> np.ndarray | None:
        """Camera-frame direction of the part-parent contact seam (hinge-edge hint)."""
        child, parent = part.vertices_world, part.parent_vertices_world
        if child is None or parent is None or len(child) < 10 or len(parent) < 10:
            return None
        from scipy.spatial import cKDTree

        dist, _ = cKDTree(parent).query(child)
        seam = child[dist <= np.percentile(dist, 20)]
        if len(seam) < 10:
            return None
        _, _, vt = np.linalg.svd(seam - seam.mean(axis=0), full_matrices=False)
        omega_cam = self.extrinsics[:3, :3] @ vt[0]
        norm = np.linalg.norm(omega_cam)
        return omega_cam / norm if norm > 1e-9 else None

    def _box_axes_cam(self, part) -> list[np.ndarray]:
        if part.vertices_world is None or len(part.vertices_world) < 10:
            return []
        centered = part.vertices_world - part.vertices_world.mean(axis=0)
        axes = np.linalg.eigh(centered.T @ centered)[1]
        return [self.extrinsics[:3, :3] @ axes[:, i] for i in range(3)]

    def _fit_prismatic(self, part, p0, tracks, vis, frame, predicted, n_videos=1):
        if predicted not in ("prismatic", "ambiguous") and not self.cfg.selection.run_both:
            return None
        max_frames = self.cfg.fit.max_frames * max(1, n_videos)
        try:
            return fit_prismatic_joint(p0, tracks, vis, self.K, frame, max_frames=max_frames)
        except Exception as exc:
            log.warning("  prismatic fit failed: %s", exc)
            return None

    def _select(self, predicted, rev, pri):
        if rev is None and pri is None:
            return "fit_failed", None
        if rev is None:
            return "prismatic", pri
        if pri is None:
            return "revolute", rev

        tau = self.cfg.selection.tau
        if predicted == "revolute":
            return ("revolute", rev) if rev.reprojection_error <= tau * pri.reprojection_error \
                else ("prismatic", pri)
        if predicted == "prismatic":
            return ("prismatic", pri) if pri.reprojection_error <= tau * rev.reprojection_error \
                else ("revolute", rev)
        return ("revolute", rev) if rev.reprojection_error <= pri.reprojection_error \
            else ("prismatic", pri)

    def _to_world_joint(self, part, kind, fit, centroid_cam) -> Joint:
        if kind == "revolute":
            direction, origin = geometry.camera_to_world(fit.omega, fit.q, self.extrinsics)
            joint = Joint(
                part.part_id, part.label, "revolute",
                axis=direction, origin=origin,
                motion_range=tuple(fit.diagnostics.get("angle_range_deg", [0.0, 0.0])),
                reprojection_error=fit.reprojection_error,
            )
            return self._refine_origin(part, joint)

        direction, origin = geometry.camera_to_world(fit.v_hat, centroid_cam, self.extrinsics)
        if part.vertices_world is not None:
            direction, snap = geometry.snap_to_obb_axis(
                direction, part.vertices_world,
                threshold_deg=self.cfg.refine.obb_snap_threshold_deg)
            log.info("  prismatic axis snapped %.1f deg to a box edge", snap)
        return Joint(
            part.part_id, part.label, "prismatic",
            axis=direction, origin=origin,
            motion_range=tuple(fit.diagnostics.get("translation_range", [0.0, 0.0])),
            reprojection_error=fit.reprojection_error,
        )

    def _refine_origin(self, part, joint: Joint) -> Joint:
        if not self.cfg.refine.enabled or part.vertices_world is None:
            return joint
        node = {"id": part.part_id, "joint": {
            "axis": {"direction": joint.axis.tolist(), "origin": joint.origin.tolist()},
            "range": list(joint.motion_range or (0.0, 0.0)),
            "fit_stats": ({"median_reproj_error_px": float(joint.reprojection_error)}
                          if joint.reprojection_error is not None else {}),
        }}
        try:
            result = refine_one_revolute(
                node, part.vertices_world, part.parent_vertices_world,
                seam_quantile=self.cfg.refine.seam_quantile,
                trim_ratio=self.cfg.refine.trim_ratio,
                refine_direction=self.cfg.refine.refine_direction,
                max_correction_cap=self.cfg.refine.max_correction_deg,
            )
        except Exception as exc:
            log.warning("  origin refinement failed: %s", exc)
            return joint
        if result.status not in ("skipped", "failed"):
            joint.origin = np.asarray(result.q_new, dtype=np.float64)
            if result.omega_refined is not None:
                joint.axis = np.asarray(result.omega_refined, dtype=np.float64)
            joint.diagnostics["origin_refine"] = result.method
            log.info("  origin refined (%s)", result.method)
        return joint


    def _parent_in_camera(self, part: PartInput) -> np.ndarray | None:
        if part.parent_vertices_world is None:
            return None
        rot, trans = self.extrinsics[:3, :3], self.extrinsics[:3, 3]
        return (rot @ part.parent_vertices_world.T).T + trans

    def _attach_full_range(self, fit, p0, tracks, vis, frame) -> None:
        try:
            thetas = compute_full_range_thetas(fit.omega, fit.q, p0, tracks, vis, self.K, frame)
            fit.theta_t = thetas
            fit.diagnostics["angle_range_deg"] = [float(np.degrees(thetas.min())),
                                                  float(np.degrees(thetas.max()))]
        except Exception as exc:
            log.warning("  full-range theta recompute failed (%s); range from the fit subset", exc)

    def _resolve_depth_ambiguity(self, part, fit, p0, tracks, vis, frame, parent_cam):
        if part.vertices_world is None or part.parent_vertices_world is None:
            return fit
        penetration_a = self._penetration(part, fit)
        if penetration_a <= 0:
            return fit

        reflected = fit.omega * np.array([1.0, 1.0, -1.0])
        reflected /= np.linalg.norm(reflected) + 1e-12
        try:
            alt = fit_revolute_joint(
                p0, tracks, vis, self.K, frame,
                direction_prior=reflected,
                lambda_dir=self.cfg.selection.reflection_lambda_dir,
                parent_mesh_cam=parent_cam,
                lambda_penetration=self.cfg.fit.lambda_penetration,
            )
        except Exception as exc:
            log.warning("  depth-mirror re-fit failed (%s); keeping original axis", exc)
            return fit
        if not alt.success or (alt.reprojection_error
                               > self.cfg.selection.reflection_max_error_ratio
                               * max(fit.reprojection_error, 0.01)):
            return fit

        penetration_b = self._penetration(part, alt)
        if penetration_b < penetration_a:
            log.info("  depth-mirror axis kept (penetration %.4f -> %.4f)",
                     penetration_a, penetration_b)
            return alt
        return fit

    def _penetration(self, part, fit) -> float:
        nonzero = fit.theta_t[fit.theta_t != 0]
        if len(nonzero) == 0:
            return 0.0
        omega_w = self.extrinsics[:3, :3].T @ fit.omega
        omega_w /= np.linalg.norm(omega_w) + 1e-12
        origin_w = self.extrinsics[:3, :3].T @ (fit.q - self.extrinsics[:3, 3])

        pcfg = self.cfg.penetration
        child, parent = part.vertices_world, part.parent_vertices_world
        axis_dist = np.linalg.norm(np.cross(child - origin_w, omega_w), axis=1)
        far = child[axis_dist >= np.percentile(axis_dist, pcfg.far_percentile)]
        if len(far) < pcfg.min_far_points:
            return 0.0

        clamp = np.radians(pcfg.probe_angle_clamp_deg)
        floor = np.radians(pcfg.probe_angle_min_deg)
        theta = float(np.clip(np.median(nonzero), -clamp, clamp))
        if abs(theta) < floor:
            theta = np.sign(theta or 1.0) * floor
        from scipy.spatial import cKDTree

        tree = cKDTree(parent)
        before = tree.query(far)[0].mean()
        after = tree.query(_rotate(far, omega_w, origin_w, theta))[0].mean()
        return float(before - after)


def _rotate(points: np.ndarray, axis: np.ndarray, origin: np.ndarray, theta: float) -> np.ndarray:
    from rest2art.stages.articulation.joints._screw import rodrigues, skew

    return (rodrigues(skew(axis), theta) @ (points - origin).T).T + origin
