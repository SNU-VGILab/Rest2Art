from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from rest2art.utils.logging import get_logger

log = get_logger(__name__)

DEFAULT_GRID_SIZE = 100


class PartTracker:
    def __init__(self, checkpoint: str | Path | None = None, device: str = "cuda") -> None:
        self.checkpoint = checkpoint
        self.device = device
        self._device = device
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from cotracker.predictor import CoTrackerPredictor

        ckpt = self.checkpoint
        if ckpt is None or not Path(ckpt).exists():
            from huggingface_hub import hf_hub_download

            ckpt = hf_hub_download(repo_id="facebook/cotracker3",
                                   filename="scaled_offline.pth")

        self._device = self.device if (self.device != "cpu" and torch.cuda.is_available()) else "cpu"
        log.info("loading CoTracker3 on %s: %s", self._device, ckpt)
        self._model = CoTrackerPredictor(checkpoint=str(ckpt)).to(self._device)

    def track(
        self,
        video: np.ndarray,
        mask: np.ndarray,
        grid_size: int = DEFAULT_GRID_SIZE,
        query_frame: int = 0,
        backward: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        self._ensure_loaded()
        frames = torch.from_numpy(video).permute(0, 3, 1, 2)[None].float()
        segm = torch.from_numpy((mask > 0).astype(np.uint8))[None, None]
        frames = frames.to(self._device)
        segm = segm.to(self._device)

        tracks, visibility = self._model(
            frames, grid_size=grid_size, grid_query_frame=query_frame,
            backward_tracking=backward, segm_mask=segm,
        )
        return tracks[0].cpu().numpy(), visibility[0].cpu().numpy()

    def unload(self) -> None:
        self._model = None
