from __future__ import annotations

from pathlib import Path

from rest2art.data.scene_state import SceneState
from rest2art.stages.articulation.video.prompt import (
    DEFAULT_MODEL,
    ArticulationPromptModel,
)
from rest2art.stages.base import RunContext, Stage
from rest2art.utils.fingerprint import digest
from rest2art.utils.gpu import empty_cuda_cache, purge_huggingface_modules

PROMPT_FILE = "prompt.txt"


class ArticulationPromptStage(Stage):

    cacheable = True

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        max_new_tokens: int = 384,
        name: str | None = None,
    ) -> None:
        super().__init__(name)
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self._model: ArticulationPromptModel | None = None

    def _prompt_path(self, ctx: RunContext) -> Path:
        return ctx.work_dir / "wan" / PROMPT_FILE

    def run(self, state: SceneState, ctx: RunContext) -> SceneState:
        if state.prompt:
            self.log.info("using the pre-set prompt; skipping the VLM")
            self._write_prompt(ctx, state.prompt)
            return state

        image = state.overlay_path or state.image_path
        if image is None:
            raise ValueError(
                "ArticulationPromptStage needs an image "
                "(state.overlay_path from the overlay stage, or state.image_path)"
            )

        self._model = ArticulationPromptModel(self.model_id, self.max_new_tokens)
        state.prompt = self._model.generate(image, seed=ctx.seed)
        self._write_prompt(ctx, state.prompt)
        return state

    def _write_prompt(self, ctx: RunContext, text: str) -> None:
        out = self._prompt_path(ctx)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)

    def teardown(self) -> None:
        if self._model is not None:
            self._model.unload()
            self._model = None
        purge_huggingface_modules()
        empty_cuda_cache()

    def cache_key(self, state: SceneState, ctx: RunContext) -> str | None:
        image = state.overlay_path or state.image_path
        source = ("cli", state.prompt) if state.prompt else (
            "vlm", Path(image) if image else None, self.model_id, self.max_new_tokens, ctx.seed)
        return digest(source)

    def load_cache(self, state: SceneState, ctx: RunContext) -> SceneState | None:
        if state.prompt:
            return None
        out = self._prompt_path(ctx)
        if not out.exists():
            return None
        state.prompt = out.read_text()
        return state
