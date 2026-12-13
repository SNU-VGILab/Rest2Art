from __future__ import annotations

import json
import random
from pathlib import Path

from rest2art.data.scene_state import SceneState
from rest2art.stages.articulation.video.wan import WanVideoGenerator
from rest2art.stages.base import RunContext, Stage
from rest2art.utils.gpu import empty_cuda_cache


class VideoGenStage(Stage):
    cacheable = True

    def __init__(
        self,
        model_subpath: str = "Wan-AI/Wan2.2-I2V-A14B",
        config_subpath: str = "rest2art-models/wan2.2-i2v-loras/config.local.json",
        num_seeds: int = 2,
        name: str | None = None,
    ) -> None:
        super().__init__(name)
        self.model_subpath = model_subpath
        self.config_subpath = config_subpath
        self.num_seeds = num_seeds
        self._generator: WanVideoGenerator | None = None

    def _video_dir(self, ctx: RunContext) -> Path:
        d = ctx.work_dir / "videos"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _seed_path(self, ctx: RunContext, seed: int) -> Path:
        return self._video_dir(ctx) / f"{self.name}_seed{seed}.mp4"

    def _seeds(self, ctx: RunContext) -> list[int]:
        rng = random.Random(ctx.seed)
        return [rng.randint(0, 2**32 - 1) for _ in range(self.num_seeds)]

    def _input_image(self, state: SceneState) -> str | None:
        overlay = getattr(state, "overlay_path", None)
        return str(overlay) if overlay else (str(state.image_path) if state.image_path else None)

    def _manifest_path(self, ctx: RunContext) -> Path:
        return self._video_dir(ctx) / "manifest.json"

    def _image_stamp(self, state: SceneState) -> str | None:
        img = self._input_image(state)
        if img is None:
            return None
        try:
            import hashlib
            return hashlib.sha256(Path(img).read_bytes()).hexdigest()
        except OSError:
            return None

    def _fingerprint(self, state: SceneState, ctx: RunContext) -> dict:
        seeds = self._seeds(ctx)
        return {
            "prompt": state.prompt,
            "image": self._input_image(state),
            "image_stamp": self._image_stamp(state),
            "model": self.model_subpath,
            "config": self.config_subpath,
            "seeds": seeds,
            "outputs": [self._seed_path(ctx, s).name for s in seeds],
        }

    def load_cache(self, state: SceneState, ctx: RunContext) -> SceneState | None:
        paths = [self._seed_path(ctx, s) for s in self._seeds(ctx)]
        mf = self._manifest_path(ctx)
        if not all(p.exists() for p in paths) or not mf.exists():
            return None
        try:
            cached = json.loads(mf.read_text())
        except (json.JSONDecodeError, OSError):
            return None
        if cached != self._fingerprint(state, ctx):
            return None
        state.video_paths = paths
        return state

    def save_cache(self, state: SceneState, ctx: RunContext) -> None:
        self._manifest_path(ctx).write_text(json.dumps(self._fingerprint(state, ctx)))

    def run(self, state: SceneState, ctx: RunContext) -> SceneState:
        if state.prompt is None:
            raise ValueError("VideoGenStage requires state.prompt (run the prompt stage first)")
        if state.image_path is None:
            raise ValueError("VideoGenStage requires state.image_path")

        if self._generator is None:
            self._generator = WanVideoGenerator(
                model_path=ctx.ckpt_root / self.model_subpath,
                config_json=ctx.ckpt_root / self.config_subpath,
            )

        image = self._input_image(state)
        state.video_paths = []
        for seed in self._seeds(ctx):
            out = self._seed_path(ctx, seed)
            self.log.info("generating video (seed=%d) -> %s", seed, out.name)
            self._generator.generate(
                image_path=image, prompt=state.prompt, save_path=out, seed=seed
            )
            state.video_paths.append(out)
        return state

    def teardown(self) -> None:
        self._generator = None
        empty_cuda_cache()
