from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from rest2art.data.scene_state import SceneState
from rest2art.stages.base import RunContext, Stage
from rest2art.utils.logging import get_logger

logger = get_logger("rest2art.pipeline")


class Rest2ArtPipeline:
    """Runs a list of stages in order, threading one ``SceneState`` through them."""

    def __init__(
        self,
        stages: Sequence[Stage],
        ckpt_root: str | Path = "ckpt",
        device: str = "cuda",
        use_cache: bool = True,
    ) -> None:
        self.stages = list(stages)
        self.ckpt_root = Path(ckpt_root)
        self.device = device
        self.use_cache = use_cache

    def run(
        self,
        state: SceneState,
        stages: Sequence[str] | None = None,
        seed: int = 42,
    ) -> SceneState:
        """Execute the pipeline. ``stages`` optionally restricts to a subset by name."""
        ctx = RunContext(
            ckpt_root=self.ckpt_root,
            work_dir=state.work_dir,
            device=self.device,
            use_cache=self.use_cache,
            seed=seed,
        )
        for stage in self.stages:
            if stages is not None and stage.name not in stages:
                if stage.cacheable:
                    hydrated = stage.try_cache(state, ctx)
                    if hydrated is not None:
                        state = hydrated
                        logger.info("skip %s (state loaded from cache)", stage.name)
                    else:
                        logger.info("skip %s (no cache to load)", stage.name)
                else:
                    logger.info("skip %s", stage.name)
                continue
            try:
                state = stage(state, ctx)
            finally:
                stage.teardown()
        logger.info("pipeline complete for scene '%s'", state.scene_id)
        return state
