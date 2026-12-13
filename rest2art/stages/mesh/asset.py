from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import trimesh

from rest2art.data.observations import CameraView, ViewRasterization
from rest2art.data.scene_state import SceneState
from rest2art.stages.base import RunContext
from rest2art.stages.mesh.base import MeshStage
from rest2art.stages.mesh.render import (
    normalize_mesh,
    render_mesh_views,
    to_canonical_frame,
    yaw,
)
from rest2art.utils.cameras import build_camera_poses, extrinsics_from_spec
from rest2art.utils.gpu import empty_cuda_cache

MESH_FILE = "normalized.ply"
RENDER_DIR = "renders"
CAMERAS_FILE = "cameras.json"
FINGERPRINT_FILE = "input.json"


class AssetMeshStage(MeshStage):
    cacheable = True

    def __init__(
        self,
        mesh_path: str | None = None,
        total_frames: int = 12,
        obj_type: str = "furniture",
        front_phi_deg: float = 30.0,
        front_radius: float = 4.5,
        image_size: int = 800,
        fov_deg: float = 35.5,
        up_axis: str = "z",
        front_axis: str = "-y",
        yaw_deg: float = 0.0,
        normalize: bool = True,
        target_extent: float = 1.2,
        name: str | None = None,
    ) -> None:
        super().__init__(name)
        self.mesh_path = mesh_path
        self.total_frames = total_frames
        self.obj_type = obj_type
        self.front_phi_deg = front_phi_deg
        self.front_radius = front_radius
        self.image_size = image_size
        self.fov_deg = fov_deg
        # input mesh axes
        self.up_axis = up_axis
        self.front_axis = front_axis
        self.yaw_deg = yaw_deg
        self.normalize = normalize
        self.target_extent = target_extent

    def _out_dir(self, ctx: RunContext) -> Path:
        return ctx.work_dir / "mesh"

    def _fingerprint(self, src) -> dict:
        stamp = None
        if src is not None:
            try:
                st = Path(src).stat()
                stamp = f"{Path(src).name}:{st.st_size}:{st.st_mtime_ns}"
            except OSError:
                stamp = str(src)
        return {
            "source": stamp,
            "total_frames": self.total_frames, "obj_type": self.obj_type,
            "front_phi_deg": self.front_phi_deg, "front_radius": self.front_radius,
            "image_size": self.image_size, "fov_deg": self.fov_deg,
            "up_axis": self.up_axis, "front_axis": self.front_axis,
            "yaw_deg": self.yaw_deg, "normalize": self.normalize,
            "target_extent": self.target_extent,
        }

    def run(self, state: SceneState, ctx: RunContext) -> SceneState:
        src = self.mesh_path or state.mesh_path
        if src is None:
            raise ValueError(
                "AssetMeshStage needs a mesh: set state.mesh_path (--mesh) "
                "or the stage's mesh_path in the config"
            )
        mesh = trimesh.load(src, process=False, force="mesh")
        mesh = to_canonical_frame(mesh, self.up_axis, self.front_axis)
        mesh = yaw(mesh, self.yaw_deg)
        if self.normalize:
            mesh = normalize_mesh(mesh, self.target_extent)

        out = self._out_dir(ctx)
        (out / RENDER_DIR).mkdir(parents=True, exist_ok=True)

        mesh_out = out / MESH_FILE
        self._export_with_colors(mesh, mesh_out)
        state.mesh_path = mesh_out

        spec = build_camera_poses(self.total_frames, self.obj_type,
                                  self.front_phi_deg, self.front_radius)
        cameras = [self._camera(entry) for entry in spec]
        images = render_mesh_views(mesh, cameras, ctx.device)

        state.views = {}
        for i, (cam, img) in enumerate(zip(cameras, images)):
            img_path = out / RENDER_DIR / f"{i:05d}.png"
            self._write_png(img, img_path)
            state.views[i] = ViewRasterization(
                view_id=i,
                face_ids=np.empty((0, 0), dtype=np.int32),   # filled by rasterization stage
                camera=cam,
                image_path=img_path,
            )
        state.image_path = state.views[0].image_path
        self._save_cameras(out, cameras)
        (out / FINGERPRINT_FILE).write_text(json.dumps(self._fingerprint(src)))

        self._check_outputs(state)
        self.log.info("mesh: %s; rendered %d view(s)", state.mesh_path, len(state.views))
        return state

    def teardown(self) -> None:
        empty_cuda_cache()

    def _intrinsics(self) -> np.ndarray:
        f = 0.5 * self.image_size / math.tan(0.5 * math.radians(self.fov_deg))
        c = self.image_size / 2.0
        return np.array([[f, 0.0, c], [0.0, f, c], [0.0, 0.0, 1.0]])

    def _camera(self, entry: dict) -> CameraView:
        return CameraView(
            intrinsics=self._intrinsics(),
            extrinsics=extrinsics_from_spec(entry),
            height=self.image_size,
            width=self.image_size,
        )

    def _export_with_colors(self, mesh: trimesh.Trimesh, path: Path) -> None:
        export = mesh.copy()
        try:
            export.visual = mesh.visual.to_color()
        except Exception as exc:                                # noqa: BLE001
            self.log.debug("baking vertex colours failed (%s); exporting original visual", exc)
        n_faces = len(export.faces)
        export.merge_vertices(merge_tex=True, merge_norm=True)
        if len(export.faces) != n_faces:
            raise RuntimeError("vertex welding changed the face count; face ids would not match")
        export.export(path)

    def _write_png(self, img: np.ndarray, path: Path) -> None:
        import imageio.v3 as iio

        iio.imwrite(path, img)

    def _save_cameras(self, out: Path, cameras: list[CameraView]) -> None:
        payload = [
            {"view_id": i, "intrinsics": c.intrinsics.tolist(),
             "extrinsics": c.extrinsics.tolist(), "height": c.height, "width": c.width}
            for i, c in enumerate(cameras)
        ]
        (out / CAMERAS_FILE).write_text(json.dumps(payload))

    def load_cache(self, state: SceneState, ctx: RunContext) -> SceneState | None:
        out = self._out_dir(ctx)
        mesh_out, cams_file = out / MESH_FILE, out / CAMERAS_FILE
        if not mesh_out.exists() or not cams_file.exists():
            return None
        fp_file = out / FINGERPRINT_FILE
        src = self.mesh_path or state.mesh_path
        if not fp_file.exists() or json.loads(fp_file.read_text()) != self._fingerprint(src):
            self.log.info("cached mesh is for a different input/config, recomputing")
            return None
        renders = out / RENDER_DIR
        views = {}
        for entry in json.loads(cams_file.read_text()):
            img = renders / f"{entry['view_id']:05d}.png"
            if not img.exists():
                return None
            views[entry["view_id"]] = ViewRasterization(
                view_id=entry["view_id"],
                face_ids=np.empty((0, 0), dtype=np.int32),
                camera=CameraView(
                    intrinsics=np.asarray(entry["intrinsics"]),
                    extrinsics=np.asarray(entry["extrinsics"]),
                    height=entry["height"], width=entry["width"]),
                image_path=img,
            )
        if not views:
            return None
        state.mesh_path = mesh_out
        state.views = views
        state.image_path = views[min(views)].image_path
        return state
