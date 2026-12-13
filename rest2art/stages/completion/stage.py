from __future__ import annotations

from pathlib import Path

import trimesh

from rest2art.data.scene_state import SceneState
from rest2art.stages.base import RunContext, Stage
from rest2art.stages.completion.completer import MeshCompleter, PartMesh
from rest2art.stages.completion.config import CompletionConfig
from rest2art.utils.fingerprint import digest, slug


class MeshCompletionStage(Stage):

    cacheable = True

    def __init__(
        self,
        config: CompletionConfig | None = None,
        allow_partial: bool = False,
        name: str | None = None,
    ) -> None:
        super().__init__(name)
        self.completer = MeshCompleter(config)
        self.allow_partial = allow_partial

    def _out_dir(self, ctx: RunContext) -> Path:
        return ctx.work_dir / "final_mesh"

    def run(self, state: SceneState, ctx: RunContext) -> SceneState:
        if not state.part_meshes:
            raise ValueError("MeshCompletionStage needs state.part_meshes (run segmentation first)")

        parts = self._load(state)
        solids = self.completer.complete(parts)
        self._check_complete(parts, solids)

        out = self._out_dir(ctx)
        out.mkdir(parents=True, exist_ok=True)
        for stale in [*out.glob("*.ply"), *out.glob("*.obj")]:   # parts of an earlier run
            stale.unlink()
        state.completed_meshes = {}
        for part in parts:
            mesh = solids.get(part.part_id)
            if mesh is None:
                continue
            path = out / f"{part.part_id:02d}_{slug(part.label)}.ply"
            mesh.export(path)
            mesh.export(path.with_suffix(".obj"))
            state.completed_meshes[part.part_id] = path
        self.log.info("wrote %d completed part(s) to %s",
                      len(state.completed_meshes), out.name)
        return state

    def cache_key(self, state: SceneState, ctx: RunContext) -> str | None:
        meshes = [(pid, Path(path)) for pid, path in sorted(state.part_meshes.items())]
        graph = [(p.part_id, p.name, p.is_base) for p in state.graph]
        return digest(meshes, graph, self.completer.cfg, self.allow_partial)

    def _check_complete(self, parts: list[PartMesh], solids: dict) -> None:
        missing = [p.part_id for p in parts if p.part_id not in solids]
        if not missing:
            return
        base_missing = [p.part_id for p in parts if p.is_base and p.part_id not in solids]
        if base_missing:
            raise RuntimeError(f"completion failed for the base part(s) {base_missing}")
        if not self.allow_partial:
            raise RuntimeError(
                f"completion failed for part(s) {missing}; pass allow_partial=True "
                "to export a URDF without them"
            )
        self.log.warning("completion dropped part(s) %s; URDF will omit them", missing)


    def _load(self, state: SceneState) -> list[PartMesh]:
        label = {p.part_id: p.name for p in state.graph}
        base_ids = {p.part_id for p in state.graph if p.is_base}
        parts = []
        for part_id, path in sorted(state.part_meshes.items()):
            parts.append(PartMesh(
                part_id=part_id,
                label=label.get(part_id, str(part_id)),
                mesh=trimesh.load(path, process=False),
                is_base=part_id in base_ids,
            ))
        return parts


    def load_cache(self, state: SceneState, ctx: RunContext) -> SceneState | None:
        out = self._out_dir(ctx)
        if not out.is_dir():
            return None
        meshes = {int(p.stem.split("_")[0]): p for p in sorted(out.glob("*.ply"))}
        if not meshes:
            return None
        expected = set(state.part_meshes)
        if expected and not self.allow_partial and set(meshes) != expected:
            self.log.info("cached completion is missing part(s) %s, recomputing",
                          sorted(expected - set(meshes)))
            return None

        base_ids = {p.part_id for p in state.graph if p.is_base}
        if expected and base_ids and not (base_ids & set(meshes)):
            self.log.info("cached completion has no base mesh, recomputing")
            return None
        state.completed_meshes = meshes
        return state

