from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from rest2art.data.observations import CameraView, ViewRasterization
from rest2art.data.scene_state import SceneState
from rest2art.stages.base import RunContext
from rest2art.stages.mesh.base import MeshStage
from rest2art.utils.cameras import build_camera_poses, extrinsics_from_spec


class GaussianSplattingMeshStage(MeshStage):
    cacheable = True

    def __init__(
        self,
        gs_root: str = "submodules/2d-gaussian-splatting",
        iterations: int = 30000,
        total_frames: int = 12,
        obj_type: str = "furniture",
        front_phi_deg: float = 30.0,
        front_radius: float = 4.5,
        white_background: bool = True,
        name: str | None = None,
    ) -> None:
        super().__init__(name)
        self.gs_root = gs_root
        self.iterations = iterations
        self.total_frames = total_frames
        self.obj_type = obj_type
        self.front_phi_deg = front_phi_deg
        self.front_radius = front_radius
        self.white_background = white_background

    def _gs_dir(self, ctx: RunContext) -> Path:
        p = Path(self.gs_root)
        if p.is_absolute():
            return p
        repo_root = Path(__file__).resolve().parents[3]
        return repo_root / p

    def _model_dir(self, ctx: RunContext) -> Path:
        return ctx.work_dir / "2dgs"

    def _mesh_path(self, ctx: RunContext) -> Path | None:
        train_dir = self._model_dir(ctx) / "train" / f"ours_{self.iterations}"
        for name in ("fuse_post.ply", "fuse.ply", "fuse_unbounded_post.ply", "fuse_unbounded.ply"):
            p = train_dir / name
            if p.exists():
                return p
        return None

    def _front_dir(self, ctx: RunContext) -> Path:
        return self._model_dir(ctx) / "front"

    def _front_image(self, ctx: RunContext) -> Path | None:
        renders = self._front_dir(ctx) / "renders"
        imgs = sorted(renders.glob("*.png")) if renders.exists() else []
        return imgs[0] if imgs else None

    def _camera_spec(self) -> list[dict]:
        return build_camera_poses(self.total_frames, self.obj_type,
                                  self.front_phi_deg, self.front_radius)

    def _views(self, ctx: RunContext, spec: list[dict]) -> dict[int, ViewRasterization]:
        cameras_file = self._model_dir(ctx) / "cameras.json"
        if not cameras_file.exists():
            self.log.warning("no cameras.json; downstream stages get no views")
            return {}
        reference = json.loads(cameras_file.read_text())[0]
        width, height = int(reference["width"]), int(reference["height"])
        fx, fy = float(reference["fx"]), float(reference["fy"])

        renders = {p.stem: p for p in (self._front_dir(ctx) / "renders").glob("*.png")}
        if renders:
            from PIL import Image

            with Image.open(next(iter(renders.values()))) as im:
                rw, rh = im.size
            if (rw, rh) != (width, height):
                self.log.info("renders are %dx%d, cameras.json says %dx%d; rescaling intrinsics",
                              rw, rh, width, height)
                fx, fy = fx * rw / width, fy * rh / height
                width, height = rw, rh
        intrinsics = np.array([[fx, 0.0, width / 2.0],
                               [0.0, fy, height / 2.0],
                               [0.0, 0.0, 1.0]])

        views: dict[int, ViewRasterization] = {}
        for i, entry in enumerate(spec):
            image = renders.get(f"{i:05d}")
            if image is None:
                self.log.warning("no render for view %d (%s); skipping", i, entry["name"])
                continue
            w2c = extrinsics_from_spec(entry)      # 2DGS stores R transposed; this undoes it
            views[i] = ViewRasterization(
                view_id=i,
                face_ids=np.empty((0, 0), dtype=np.int32),   # filled by rasterization stage
                camera=CameraView(intrinsics=intrinsics, extrinsics=w2c,
                                  height=height, width=width),
                image_path=image,
            )
        return views

    def _run(self, cmd: list[str]) -> None:
        self.log.info("$ %s", " ".join(cmd))
        subprocess.run(cmd, check=True)

    def _trained(self, ctx: RunContext) -> bool:
        m = self._model_dir(ctx)
        return (m / "cfg_args").exists() and (
            m / "point_cloud" / f"iteration_{self.iterations}" / "point_cloud.ply"
        ).exists()

    def _fingerprint(self, state: SceneState) -> dict:
        return {
            "source": str(state.source_path),
            "iterations": self.iterations,
            "total_frames": self.total_frames,
            "obj_type": self.obj_type,
            "front_phi_deg": self.front_phi_deg,
            "front_radius": self.front_radius,
            "white_background": self.white_background,
        }

    _TRAIN_KEYS = ("source", "iterations", "white_background")

    def _training_matches(self, ctx: RunContext, state: SceneState) -> bool:
        for name in ("train.json", "input.json"):
            fp = self._model_dir(ctx) / name
            if fp.exists():
                try:
                    stored = json.loads(fp.read_text())
                except (json.JSONDecodeError, OSError):
                    return False
                cur = self._fingerprint(state)
                return all(stored.get(k) == cur.get(k) for k in self._TRAIN_KEYS)
        return False

    def _write_training_stamp(self, ctx: RunContext, state: SceneState) -> None:
        cur = self._fingerprint(state)
        (self._model_dir(ctx) / "train.json").write_text(
            json.dumps({k: cur[k] for k in self._TRAIN_KEYS}))

    def load_cache(self, state: SceneState, ctx: RunContext) -> SceneState | None:
        mesh = self._mesh_path(ctx)
        if mesh is None:
            return None
        spec_file = self._model_dir(ctx) / "cameras_spec.json"
        cameras_file = self._model_dir(ctx) / "cameras.json"
        front = self._front_image(ctx)
        if not (spec_file.exists() and cameras_file.exists() and front is not None):
            return None
        fp_file = self._model_dir(ctx) / "input.json"
        if not fp_file.exists() or json.loads(fp_file.read_text()) != self._fingerprint(state):
            self.log.info("cached 2DGS is for a different input/config, recomputing")
            return None
        spec = json.loads(spec_file.read_text())["cameras"]
        views = self._views(ctx, spec)
        if len(views) != len(spec):
            self.log.info("cached 2DGS is missing renders (%d/%d), recomputing",
                          len(views), len(spec))
            return None
        state.mesh_path = mesh
        state.image_path = self._front_conditioning(state, front)
        state.views = views
        return state

    def _front_conditioning(self, state: SceneState, front: Path | None) -> Path | None:
        """The front render (view 0)."""
        if front is None:
            return state.image_path
        if state.image_path is not None and Path(state.image_path) != front:
            self.log.warning("using the front render %s instead of --image %s "
                             "(part masks are defined in the rendered front view)",
                             front.name, state.image_path)
        return front

    def run(self, state: SceneState, ctx: RunContext) -> SceneState:
        if state.source_path is None:
            raise ValueError(
                "GaussianSplattingMeshStage needs state.source_path "
                "(a multi-view dataset directory)"
            )
        gs, model_dir = self._gs_dir(ctx), self._model_dir(ctx)
        if not (gs / "train.py").exists():
            raise FileNotFoundError(
                f"2DGS fork not found at {gs}. The multi-view (--source) path needs the "
                "2d-gaussian-splatting submodule: run from a recursive clone installed with "
                "setup.sh, or point $REST2ART_2DGS_ROOT / gs_root at an absolute checkout."
            )
        model_dir.mkdir(parents=True, exist_ok=True)
        src = str(state.source_path)

        trained = self._trained(ctx) and self._training_matches(ctx, state)
        if trained:
            self.log.info("reusing existing 2DGS training at %s", model_dir)
        else:
            train = [sys.executable, str(gs / "train.py"),
                     "--source_path", src, "--model_path", str(model_dir),
                     "--iterations", str(self.iterations),
                     "--save_iterations", str(self.iterations)]
            if self.white_background:
                train.append("--white_background")
            self._run(train)
            self._write_training_stamp(ctx, state)
        if not trained or self._mesh_path(ctx) is None:
            self._run([sys.executable, str(gs / "render.py"),
                       "--source_path", src, "--model_path", str(model_dir),
                       "--iteration", str(self.iterations),
                       "--skip_train", "--skip_test"])

        spec = self._camera_spec()
        spec_path = model_dir / "cameras_spec.json"
        spec_path.write_text(json.dumps({"cameras": spec}, indent=1))
        self.log.info("wrote %d camera pose(s) to %s", len(spec), spec_path.name)
        self._run([sys.executable, str(gs / "render_cameras.py"),
                   "--source_path", src, "--model_path", str(model_dir),
                   "--iteration", str(self.iterations),
                   "--cameras", str(spec_path), "--out", str(self._front_dir(ctx))])

        state.mesh_path = self._mesh_path(ctx)
        state.image_path = self._front_conditioning(state, self._front_image(ctx))
        state.views = self._views(ctx, spec)
        (model_dir / "input.json").write_text(json.dumps(self._fingerprint(state)))
        self.log.info("handing %d view(s) downstream", len(state.views))
        self._check_outputs(state)
        self.log.info("mesh: %s", state.mesh_path)
        return state
