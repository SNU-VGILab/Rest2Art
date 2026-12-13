from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh

from rest2art.data.scene_state import SceneState
from rest2art.stages.base import RunContext, Stage
from rest2art.utils.fingerprint import digest, file_stamp
from rest2art.utils.gpu import empty_cuda_cache


class MeshRasterizationStage(Stage):
    """Fills in ``face_ids`` and ``depth`` on every view the mesh stage rendered."""

    cacheable = True

    def _out_dir(self, ctx: RunContext) -> Path:
        return ctx.work_dir / "raster"

    def run(self, state: SceneState, ctx: RunContext) -> SceneState:
        if state.mesh_path is None:
            raise ValueError("MeshRasterizationStage needs state.mesh_path")
        if not state.views:
            raise ValueError(
                "MeshRasterizationStage needs state.views with cameras "
                "(run the mesh stage first)"
            )

        posed = [v for v in state.views.values() if v.camera is not None]
        if not posed:
            raise RuntimeError(
                "no view could be rasterized -- none carries a camera; "
                "the mesh stage should have attached them"
            )
        if len(posed) < len(state.views):
            self.log.warning("%d view(s) have no camera and will be skipped",
                             len(state.views) - len(posed))

        mesh = trimesh.load(state.mesh_path, process=False)
        rasterizer = _Rasterizer(mesh, ctx.device)
        for view in posed:
            view.face_ids, view.depth = rasterizer(
                view.camera, (view.camera.height, view.camera.width))

        self.log.info("rasterized %d view(s) of %d faces", len(posed), len(mesh.faces))
        return state

    def teardown(self) -> None:
        empty_cuda_cache()

    def cache_key(self, state: SceneState, ctx: RunContext) -> str | None:
        cams = [(v.view_id, v.camera.intrinsics, v.camera.extrinsics, v.camera.height, v.camera.width)
                for _, v in sorted(state.views.items()) if v.camera is not None]
        return digest(Path(state.mesh_path), cams)

    def _stamp(self, ctx: RunContext) -> Path:
        return self._out_dir(ctx) / "mesh.txt"

    def load_cache(self, state: SceneState, ctx: RunContext) -> SceneState | None:
        out = self._out_dir(ctx)
        if not out.is_dir() or not state.views or state.mesh_path is None:
            return None
        # stale if the mesh changed -> recompute
        stamp = self._stamp(ctx)
        if not stamp.exists() or stamp.read_text() != _fingerprint(state.mesh_path):
            return None
        for view in state.views.values():
            f = out / f"view_{view.view_id:03d}.npz"
            if not f.exists():
                return None
            payload = np.load(f)
            view.face_ids, view.depth = payload["face_ids"], payload["depth"]
        return state

    def save_cache(self, state: SceneState, ctx: RunContext) -> None:
        out = self._out_dir(ctx)
        out.mkdir(parents=True, exist_ok=True)
        if state.mesh_path is not None:
            self._stamp(ctx).write_text(_fingerprint(state.mesh_path))
        for view in state.views.values():
            if view.face_ids is not None and view.face_ids.size:
                np.savez_compressed(out / f"view_{view.view_id:03d}.npz",
                                    face_ids=view.face_ids, depth=view.depth)


class _Rasterizer:
    """PyTorch3D mesh rasterizer, loaded once and reused across views."""

    def __init__(self, mesh: trimesh.Trimesh, device: str) -> None:
        import torch
        from pytorch3d.structures import Meshes

        self.torch = torch
        self.device = device
        self.mesh = Meshes(
            verts=[torch.as_tensor(mesh.vertices, dtype=torch.float32, device=device)],
            faces=[torch.as_tensor(mesh.faces, dtype=torch.int64, device=device)],
        )

    def __call__(self, camera, hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        import torch
        from pytorch3d.renderer import MeshRasterizer, RasterizationSettings
        from pytorch3d.utils import cameras_from_opencv_projection

        h, w = hw
        extrinsics = np.asarray(camera.extrinsics, dtype=np.float32)
        cameras = cameras_from_opencv_projection(
            R=torch.as_tensor(extrinsics[None, :3, :3], device=self.device),
            tvec=torch.as_tensor(extrinsics[None, :3, 3], device=self.device),
            camera_matrix=torch.as_tensor(
                np.asarray(camera.intrinsics, dtype=np.float32)[None], device=self.device),
            image_size=torch.tensor([[h, w]], dtype=torch.float32, device=self.device),
        ).to(self.device)

        rasterizer = MeshRasterizer(
            cameras=cameras,
            raster_settings=RasterizationSettings(
                image_size=(h, w), blur_radius=0.0, faces_per_pixel=1),
        )
        with torch.amp.autocast("cuda", enabled=False):
            fragments = rasterizer(self.mesh)

        face_ids = fragments.pix_to_face[0, ..., 0].cpu().numpy().astype(np.int32)
        depth = fragments.zbuf[0, ..., 0].cpu().numpy().astype(np.float32)
        depth[~np.isfinite(depth)] = 0.0
        depth[face_ids < 0] = 0.0
        return face_ids, depth


def _fingerprint(path) -> str:
    """Cheap identity for the mesh the buffers were rasterized against."""
    return file_stamp(path)
