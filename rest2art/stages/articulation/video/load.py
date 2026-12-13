from __future__ import annotations

from pathlib import Path

from rest2art.data.scene_state import SceneState
from rest2art.stages.base import RunContext, Stage


class VideoLoadStage(Stage):
    cacheable = True

    def __init__(
        self,
        video_dir: str = "videos/{scene_id}",
        pattern: str = "*.mp4",
        name: str | None = None,
    ) -> None:
        super().__init__(name)
        self.video_dir = video_dir
        self.pattern = pattern

    def run(self, state: SceneState, ctx: RunContext) -> SceneState:
        directory = Path(self.video_dir.format(scene_id=state.scene_id))
        paths = sorted(directory.glob(self.pattern))
        if not paths:
            raise FileNotFoundError(
                f"no videos matching '{self.pattern}' in {directory}. "
                "Download the released videos, or use a config with VideoGenStage."
            )
        self.log.info("using %d pre-generated video(s) from %s", len(paths), directory)
        state.video_paths = paths
        return state

    def load_cache(self, state: SceneState, ctx: RunContext) -> SceneState | None:
        try:
            return self.run(state, ctx)
        except FileNotFoundError:
            return None
