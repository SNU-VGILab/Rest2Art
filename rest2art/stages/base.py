from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from rest2art.data.scene_state import SceneState
from rest2art.utils.logging import get_logger


@dataclass
class RunContext:
    """Shared context passed to every stage."""

    ckpt_root: Path
    work_dir: Path
    device: str = "cuda"
    dtype: torch.dtype = torch.bfloat16
    use_cache: bool = True
    seed: int = 42
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.ckpt_root = Path(self.ckpt_root)
        self.work_dir = Path(self.work_dir)


class Stage(ABC):
    """Base class for a pipeline phase."""

    cacheable: bool = False

    def __init__(self, name: str | None = None) -> None:
        self.name = name or self.__class__.__name__
        self.log = get_logger(f"rest2art.{self.name}")

    @abstractmethod
    def run(self, state: SceneState, ctx: RunContext) -> SceneState:
        """Do the work and return the updated state."""

    def load_cache(self, state: SceneState, ctx: RunContext) -> SceneState | None:
        """Return a state populated from cache, or None if unavailable."""
        return None

    def save_cache(self, state: SceneState, ctx: RunContext) -> None:
        """Persist this stage's outputs under ctx.work_dir."""

    def cache_key(self, state: SceneState, ctx: RunContext) -> str | None:
        return None

    def teardown(self) -> None:
        """Release GPU resources this stage holds."""

    def _key_path(self, ctx: RunContext) -> Path:
        return ctx.work_dir / ".cache_keys" / f"{self.name}.txt"

    def _input_key(self, state: SceneState, ctx: RunContext) -> tuple[bool, str | None]:
        try:
            return True, self.cache_key(state, ctx)
        except Exception as exc:                                    # noqa: BLE001
            self.log.debug("cache key unavailable (%s)", exc)
            return False, None

    def _key_matches(self, ctx: RunContext, key: str | None) -> bool:
        if key is None:
            return True
        path = self._key_path(ctx)
        if path.exists() and path.read_text() == key:
            return True
        if path.exists():
            self.log.info("inputs changed since the cached result, recomputing")
        return False

    def try_cache(self, state: SceneState, ctx: RunContext) -> SceneState | None:
        if not self.cacheable:
            return None
        ok, key = self._input_key(state, ctx)
        if not ok or not self._key_matches(ctx, key):
            return None
        return self.load_cache(state, ctx)

    def __call__(self, state: SceneState, ctx: RunContext) -> SceneState:
        if not self.cacheable:
            self.log.info("running")
            return self.run(state, ctx)
        ok, key = self._input_key(state, ctx)
        if ctx.use_cache and ok and self._key_matches(ctx, key):
            cached = self.load_cache(state, ctx)
            if cached is not None:
                self.log.info("using cached result")
                return cached
        self.log.info("running")
        state = self.run(state, ctx)
        self.save_cache(state, ctx)
        if ok and key is not None:
            path = self._key_path(ctx)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(key)
        return state
