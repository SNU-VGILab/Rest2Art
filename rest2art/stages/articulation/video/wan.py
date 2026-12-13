from __future__ import annotations

import json
import tempfile
from pathlib import Path

import torch

from rest2art.utils.logging import get_logger

logger = get_logger("rest2art.stages.articulation.video.wan")

# Discourage rotation / camera motion; keep the object identity stable.
NEGATIVE_PROMPT = (
    "物体旋转，整体旋转，自转，物体自转，转动，旋转，360度旋转，"
    "转盘效果，旋转展示，物体围绕中心旋转，物体方向改变，物体姿态变化，"
    "camera motion, 镜头晃动，镜头旋转，环绕镜头，镜头围绕物体，"
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，"
    "静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，"
    "画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，"
    "静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)

_PATCHED = False


def _patch_lightx2v_dtype() -> None:
    """Force all LightX2V inference to run in bfloat16 (FlashAttention needs bf16)."""
    global _PATCHED
    if _PATCHED:
        return
    _PATCHED = True

    from lightx2v.common.ops.attn.flash_attn import FlashAttn2Weight, FlashAttn3Weight
    from lightx2v.common.ops.conv.conv3d import Conv3dWeight
    from lightx2v.common.ops.mm.mm_weight import MMWeight
    from lightx2v.utils.envs import GET_DTYPE

    infer_dtype = GET_DTYPE()  # torch.bfloat16

    def _cast_weighted(orig_apply):
        def apply(self, input_tensor):
            if input_tensor.dtype != infer_dtype:
                input_tensor = input_tensor.to(infer_dtype)
            if self.weight is not None and self.weight.dtype != infer_dtype:
                self.weight = self.weight.to(infer_dtype)
            if getattr(self, "bias", None) is not None and self.bias.dtype != infer_dtype:
                self.bias = self.bias.to(infer_dtype)
            return orig_apply(self, input_tensor)
        return apply

    MMWeight.apply = _cast_weighted(MMWeight.apply)
    Conv3dWeight.apply = _cast_weighted(Conv3dWeight.apply)

    def _cast_attn(orig_apply):
        def apply(self, q, k, v, **kwargs):
            q, k, v = (t.to(infer_dtype) if t.dtype != infer_dtype else t for t in (q, k, v))
            return orig_apply(self, q, k, v, **kwargs)
        return apply

    FlashAttn2Weight.apply = _cast_attn(FlashAttn2Weight.apply)
    FlashAttn3Weight.apply = _cast_attn(FlashAttn3Weight.apply)
    try:  # the non-FlashAttention fallback backend
        from lightx2v.common.ops.attn.torch_sdpa import TorchSDPAWeight

        TorchSDPAWeight.apply = _cast_attn(TorchSDPAWeight.apply)
    except ImportError:
        pass

    def _wrap_flash_func(orig_func):
        def safe(*args, **kwargs):
            args = tuple(
                a.to(infer_dtype)
                if isinstance(a, torch.Tensor) and a.is_floating_point() and a.dtype != infer_dtype
                else a
                for a in args
            )
            return orig_func(*args, **kwargs)
        safe._dtype_patched = True
        return safe

    try:
        import flash_attn_interface
        flash_attn_interface.flash_attn_func = _wrap_flash_func(flash_attn_interface.flash_attn_func)
    except ImportError:
        pass

    import sys
    for mod_name in (
        "lightx2v.models.networks.wan.infer.matrix_game2.transformer_infer",
        "lightx2v.common.ops.attn.flash_attn",
        "lightx2v.models.networks.wan.infer.audio.transformer_infer",
    ):
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        for attr in ("flash_attn_func", "flash_attn_varlen_func", "flash_attn_varlen_func_v3"):
            orig = getattr(mod, attr, None)
            if orig is not None and not getattr(orig, "_dtype_patched", False):
                setattr(mod, attr, _wrap_flash_func(orig))


_ATTN_KEYS = ("self_attn_1_type", "cross_attn_1_type", "cross_attn_2_type")


def _available_attention() -> str:
    """Best attention backend installed: FA3 (Hopper build), else FA2, else PyTorch SDPA."""
    try:
        import flash_attn_interface  # noqa: F401
        return "flash_attn3"
    except ImportError:
        pass
    try:
        import flash_attn  # noqa: F401
        return "flash_attn2"
    except ImportError:
        return "torch_sdpa"


def _config_for_this_machine(config_json: Path) -> Path:
    """Replace FlashAttention-3 in the config with the best installed backend."""
    cfg = json.loads(Path(config_json).read_text())
    if not any(cfg.get(k) == "flash_attn3" for k in _ATTN_KEYS):
        return Path(config_json)
    backend = _available_attention()
    if backend == "flash_attn3":
        return Path(config_json)
    logger.warning("FlashAttention-3 is not installed; Wan2.2 attention falls back to %s "
                   "(outputs can differ slightly from the FA3 reference)", backend)
    if backend == "torch_sdpa":
        logger.warning("torch_sdpa ignores LightX2V's varlen text masks; install flash-attn 2 "
                       "for the closest match on non-Hopper GPUs")
    for k in _ATTN_KEYS:
        if cfg.get(k) == "flash_attn3":
            cfg[k] = backend
    fd, path = tempfile.mkstemp(prefix="wan_config_", suffix=".json")
    with open(fd, "w") as f:
        json.dump(cfg, f, indent=4)
    return Path(path)


class WanVideoGenerator:
    """Distilled Wan2.2-I2V generator: one image + prompt -> one video."""

    def __init__(self, model_path: str | Path, config_json: str | Path, task: str = "i2v") -> None:
        from lightx2v import LightX2VPipeline

        _patch_lightx2v_dtype()
        logger.info("loading Wan2.2 (%s) from %s", task, model_path)
        self._pipe = LightX2VPipeline(
            model_path=str(model_path), model_cls="wan2.2_moe_distill", task=task
        )
        self._pipe.create_generator(config_json=str(_config_for_this_machine(Path(config_json))))
        logger.info("Wan2.2 ready")

    def generate(
        self,
        image_path: str | Path,
        prompt: str,
        save_path: str | Path,
        seed: int = 42,
        negative_prompt: str = NEGATIVE_PROMPT,
    ) -> Path:
        """Synthesize a video and write it to ``save_path``; return that path."""
        self._pipe.generate(
            seed=seed,
            image_path=str(image_path),
            prompt=prompt,
            negative_prompt=negative_prompt,
            save_result_path=str(save_path),
        )
        return Path(save_path)
