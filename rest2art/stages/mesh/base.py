from __future__ import annotations

from abc import abstractmethod

from rest2art.data.scene_state import SceneState
from rest2art.stages.base import RunContext, Stage


class MeshStage(Stage):
    @abstractmethod
    def run(self, state: SceneState, ctx: RunContext) -> SceneState:
        raise NotImplementedError

    def _check_outputs(self, state: SceneState) -> None:
        if state.mesh_path is None or not state.mesh_path.exists():
            raise RuntimeError(f"{self.name} did not produce a mesh (state.mesh_path)")
