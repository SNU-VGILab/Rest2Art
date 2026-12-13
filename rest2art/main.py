from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from rest2art.config import instantiate, load_config
from rest2art.data.scene_state import SceneState
from rest2art.utils.logging import get_logger

log = get_logger("rest2art.main")

CONFIG_DIR = Path(__file__).resolve().parent / "configs"


def _resolve_config(config: str | None, mesh_only: bool) -> Path:
    if config is None:
        return CONFIG_DIR / ("mesh_input.yaml" if mesh_only else "pipeline.yaml")
    path = Path(config)
    if path.exists():
        return path
    bundled = CONFIG_DIR / config
    return bundled if bundled.exists() else path


def main() -> None:
    ap = argparse.ArgumentParser(prog="rest2art")
    ap.add_argument("--config", default=None,
                    help="pipeline config; defaults to mesh_input.yaml for --mesh, "
                         "else pipeline.yaml")
    ap.add_argument("--source", default=None,
                    help="multi-view dataset dir (transforms_train.json + images) "
                         "for the Gaussian-splatting mesh stage")
    ap.add_argument("--image", default=None, help="rest-state front-view image")
    ap.add_argument("--mesh", default=None, help="ready-made surface mesh (scan or image-to-3D)")
    ap.add_argument("--prompt", default=None,
                    help="override the articulation prompt (a changed prompt "
                         "regenerates its videos automatically)")
    ap.add_argument("--out", default="outputs/demo", help="work dir for this scene")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stages", nargs="*", default=None, help="restrict to these stage names")
    ap.add_argument("--no-cache", action="store_true",
                    help="ignore stage-level caches under --out and rerun the same run "
                         "(an existing 2DGS training may still be reused); for different "
                         "inputs/config/checkpoints use a fresh --out")
    ap.add_argument("--force", action="store_true",
                    help="overwrite an --out that was built from a different input")
    ap.add_argument("--env", default=None,
                    help="path to an .env file (e.g. holding OPENAI_API_KEY) to load ")
    args = ap.parse_args()

    if args.env:
        env_path = Path(args.env).expanduser()
        if not env_path.is_file():
            ap.error(f"--env file not found: {env_path}")
        from dotenv import load_dotenv

        load_dotenv(env_path, override=True)
        os.environ["REST2ART_ENV"] = str(env_path)

    if not (args.source or args.mesh or args.config):
        ap.error("give --source (multi-view dataset) or --mesh (ready-made mesh); "
                 "--image alone is not a complete input")

    config = _resolve_config(args.config, mesh_only=bool(args.mesh and not args.source))

    run_id = {"source": args.source, "mesh": args.mesh, "image": args.image, "config": str(config)}
    stamp = Path(args.out) / "run.json"
    if stamp.exists() and json.loads(stamp.read_text()) != run_id and not args.force:
        ap.error(f"{args.out} was built from a different input; use a new --out or --force")
    stamp.parent.mkdir(parents=True, exist_ok=True)
    stamp.write_text(json.dumps(run_id))

    pipeline = instantiate(load_config(str(config)))
    if args.no_cache:
        pipeline.use_cache = False

    state = SceneState.from_input(
        scene_id=Path(args.out).name,
        work_dir=args.out,
        source_path=Path(args.source) if args.source else None,
        image_path=Path(args.image) if args.image else None,
        mesh_path=Path(args.mesh) if args.mesh else None,
        prompt=args.prompt,
    )
    state = pipeline.run(state, stages=args.stages, seed=args.seed)
    log.info("done: %s -> %s", state.scene_id, state.work_dir)


if __name__ == "__main__":
    main()
