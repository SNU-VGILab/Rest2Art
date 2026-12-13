from __future__ import annotations

import gc
import sys

from rest2art.utils.logging import get_logger

log = get_logger(__name__)


def empty_cuda_cache() -> None:
    """Drop Python garbage, then return cached blocks to the driver."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except ImportError:
        pass


def purge_huggingface_modules() -> None:
    """Unload ``transformers``/``accelerate`` so their global hooks do not persist."""
    stale = [name for name in sys.modules
             if name.startswith(("transformers", "accelerate"))]
    for name in stale:
        del sys.modules[name]
    if stale:
        log.info("unloaded %d transformers/accelerate module(s)", len(stale))

    try:
        import torch

        torch.set_default_dtype(torch.float32)
    except ImportError:
        pass
