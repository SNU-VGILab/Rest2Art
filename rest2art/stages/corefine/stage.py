from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rest2art.data.observations import PartObservation
from rest2art.data.scene_state import PartNode, SceneState
from rest2art.stages.base import RunContext, Stage
from rest2art.stages.corefine.config import CorefineConfig
from rest2art.stages.corefine.grounding import PartGrounder
from rest2art.stages.corefine.loop import CoRefiner
from rest2art.stages.corefine.types import CorefineResult, ViewImage
from rest2art.stages.corefine.vlm import VLMTreePredictor
from rest2art.utils.fingerprint import digest
from rest2art.utils.gpu import empty_cuda_cache

TREE_FILE = "tree.json"
MASKS_FILE = "masks.npz"


class CoRefinementStage(Stage):
    cacheable = True

    def __init__(
        self,
        config: CorefineConfig | None = None,
        tree: str | Path | None = None,
        allow_revision: bool = True,
        debug: bool = False,
        name: str | None = None,
    ) -> None:
        super().__init__(name)
        self.config = config or CorefineConfig()
        self.tree_path = Path(tree) if tree else None
        self.allow_revision = allow_revision
        self.debug = debug
        self._grounder: PartGrounder | None = None
        self._refiner: CoRefiner | None = None

    def _out_dir(self, ctx: RunContext) -> Path:
        return ctx.work_dir / "corefine"

    def run(self, state: SceneState, ctx: RunContext) -> SceneState:
        views = self._views(state)
        if not views:
            raise ValueError("CoRefinementStage needs rendered views (state.views)")

        vlm = VLMTreePredictor(self.config.vlm)
        tree = self._initial_tree(views, vlm)

        out = self._out_dir(ctx)
        self._grounder = PartGrounder(self.config.grounding, device=ctx.device)
        refiner = CoRefiner(
            grounder=self._grounder,
            vlm=vlm if self.allow_revision else None,
            config=self.config,
            debug_dir=out if self.debug else None,
        )
        self._refiner = refiner
        result = refiner.run(tree, views)

        state.graph = _to_part_nodes(result)
        state.extra["corefine_stats"] = result.stats
        self.log.info("verified %d part(s) over %d round(s)",
                      len(state.graph), result.rounds)

        if self.debug:
            self._dump(result, out)
        return state

    def _views(self, state: SceneState) -> list[ViewImage]:
        views: list[ViewImage] = []
        for view_id, raster in sorted(state.views.items()):
            if raster.image_path is None:
                self.log.warning("view %d has no rendered image, skipping", view_id)
                continue
            views.append(ViewImage(view_id=view_id, path=Path(raster.image_path),
                                   camera=raster.camera, depth=raster.depth))
        return views

    def _initial_tree(self, views: list[ViewImage], vlm: VLMTreePredictor) -> list[dict]:
        if self.tree_path is not None:
            self.log.info("using supplied tree %s", self.tree_path)
            return _load_tree(self.tree_path)
        self.log.info("querying VLM for the initial part tree")
        return vlm.propose(str(views[0].path))

    def cache_key(self, state: SceneState, ctx: RunContext) -> str | None:
        views = [(v.view_id, Path(v.image_path), v.camera.intrinsics, v.camera.extrinsics, v.depth)
                 for _, v in sorted(state.views.items()) if v.image_path is not None]
        tree = Path(self.tree_path) if self.tree_path is not None else "vlm"
        return digest(views, tree, self.allow_revision, self.config)

    def load_cache(self, state: SceneState, ctx: RunContext) -> SceneState | None:
        path = self._out_dir(ctx) / TREE_FILE
        masks_file = self._out_dir(ctx) / MASKS_FILE
        if not path.exists() or not masks_file.exists():
            return None
        payload = json.loads(path.read_text())
        packed = np.load(masks_file)
        graph = []
        for node in payload["tree"]:
            obs = []
            for entry in payload["observations"].get(str(node["id"]), []):
                if entry["mask"] not in packed.files:
                    return None
                shape = tuple(entry["shape"])
                mask = np.unpackbits(packed[entry["mask"]], count=int(np.prod(shape))).reshape(shape)
                obs.append(PartObservation(
                    view_id=entry["view_id"], mask=mask.astype(bool),
                    bbox=tuple(entry["bbox"]) if entry["bbox"] else None,
                    confidence=entry["score"]))
            graph.append(PartNode(
                name=node["name"], part_id=node["id"],
                parent=None if node["parent"] == -1 else node["parent"],
                children=list(node["children"]), observations=obs))
        state.graph = graph
        state.extra["corefine_stats"] = payload.get("stats", {})
        return state

    def teardown(self) -> None:
        if self._refiner is not None:
            self._refiner.cleanup()
            self._refiner = None
        self._grounder = None
        empty_cuda_cache()

    def save_cache(self, state: SceneState, ctx: RunContext) -> None:
        if not state.graph:
            return
        out = self._out_dir(ctx)
        out.mkdir(parents=True, exist_ok=True)

        tree, observations, packed = [], {}, {}
        for part in state.graph:
            tree.append({"id": part.part_id, "name": part.name,
                         "parent": -1 if part.parent is None else part.parent,
                         "children": list(part.children)})
            entries = []
            for obs in part.observations:
                key = f"part{part.part_id}_view{obs.view_id}"
                mask = np.asarray(obs.mask, dtype=bool)
                packed[key] = np.packbits(mask.ravel())
                entries.append({"view_id": obs.view_id, "mask": key, "shape": list(mask.shape),
                                "bbox": list(obs.bbox) if obs.bbox else None,
                                "score": float(obs.confidence)})
            observations[str(part.part_id)] = entries
        np.savez_compressed(out / MASKS_FILE, **packed)

        (out / TREE_FILE).write_text(json.dumps(
            {"tree": tree, "observations": observations,
             "stats": state.extra.get("corefine_stats", {})}, indent=1, default=float))

    def _dump(self, result: CorefineResult, out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "corefine_debug.json").write_text(json.dumps({
            "tree": result.tree,
            "rounds": result.rounds,
            "records": [{"part_id": r.part_id, "view_id": r.view_id,
                         "area": r.area, "score": r.score, "source": r.source}
                        for r in result.records],
        }, indent=1, default=float))


def _to_part_nodes(result: CorefineResult) -> list[PartNode]:
    """Fold the loop's flat mask records into the pipeline's part hierarchy."""
    by_part: dict[int, list] = {}
    for record in result.records:
        by_part.setdefault(record.part_id, []).append(record)

    nodes = []
    for node in result.tree:
        observations = [
            PartObservation(view_id=r.view_id, mask=r.mask, bbox=r.bbox,
                            confidence=r.score)
            for r in sorted(by_part.get(node["id"], []), key=lambda r: r.view_id)
        ]
        nodes.append(PartNode(
            name=node["name"], part_id=node["id"],
            parent=None if node["parent"] == -1 else node["parent"],
            children=list(node.get("children", [])),
            observations=observations,
        ))
    return nodes


def _load_tree(path: Path) -> list[dict]:
    """Accept either a raw node list or the object_info wrapper around one."""
    payload = json.loads(Path(path).read_text())
    if isinstance(payload, list):
        return payload
    for key in ("tree", "diffuse_tree"):
        if key in payload:
            nodes = payload[key]
            return [{"id": n["id"], "parent": n["parent"],
                     "name": n.get("name", n.get("label")),
                     "children": list(n.get("children", []))} for n in nodes]
    raise ValueError(f"no part tree in {path}")
