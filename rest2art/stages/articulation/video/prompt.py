from __future__ import annotations

from pathlib import Path

from rest2art.utils.logging import get_logger

log = get_logger(__name__)

DEFAULT_MODEL = "Qwen/Qwen3-VL-8B-Instruct"

ENFORCE_SUFFIX = (
    " Object body and camera are both rigidly fixed in world space. "
    "Only articulated joints move."
)

INSTRUCTION = """You are an expert in articulated object reasoning and motion-aware prompt generation.

Given a single image of an object, write ONE WAN2.2 video-generation prompt that forces ALL articulated parts to move simultaneously while BOTH the camera AND the object's rigid base remain absolutely fixed in world space.

ABSOLUTE NON-NEGOTIABLE CONSTRAINTS — repeat these forcefully in the prompt, multiple times if needed:
1. The OBJECT IS NOT ROTATING. Not even slightly. The whole-object pose (the rigid base, body, frame) MUST stay at the IDENTICAL world position and orientation in EVERY frame. No yaw, no pitch, no roll. No turntable. No spin. No drift. No re-orientation.
2. The CAMERA IS NOT MOVING. Locked intrinsics and extrinsics across all frames, identical framing, no pan, no tilt, no roll, no zoom, no dolly, no parallax, no stabilization drift.
3. ARTICULATED PARTS — and ONLY those parts — move relative to the static base, hinging or sliding through their joints. If you cannot show meaningful articulation without rotating the whole object, KEEP THE OBJECT COMPLETELY STATIC instead.

Requirements:
- All articulated/functional parts move at the same time (not sequentially): drawers slide outward together, doors/panels swing open together if present, and handles move only with their attached parts. Motions are synchronized, smooth, mechanically plausible, moderate range (partially open), gravity-consistent, and collision-free.
- Preserve the exact object identity and geometry; do not add/remove/duplicate parts or introduce new objects. Keep textures, patterns, background, lighting, and subtle shadows consistent across frames.
- Photorealistic, soft studio lighting, stable geometry, cinematic clarity, 4K detail.

Do NOT mention segmentation masks, colors, or annotations.
Output only the final WAN2.2 prompt text."""


class ArticulationPromptModel:
    """Qwen3-VL, wrapped to turn an overlay image into one Wan2.2 prompt."""

    def __init__(self, model_id: str = DEFAULT_MODEL, max_new_tokens: int = 384) -> None:
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._processor = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        log.info("loading %s", self.model_id)
        for attn in ("flash_attention_3", "flash_attention_2", "sdpa", "eager"):
            try:
                self._model = AutoModelForImageTextToText.from_pretrained(
                    self.model_id,
                    dtype=torch.bfloat16,
                    attn_implementation=attn,
                    device_map="auto",
                )
                log.info("using attn_implementation=%s", attn)
                break
            except (ImportError, ValueError) as exc:
                log.info("attn_implementation=%s unavailable (%s); trying next", attn, exc)
        if self._model is None:
            raise RuntimeError(f"could not load {self.model_id} with any attention backend")
        self._processor = AutoProcessor.from_pretrained(self.model_id)

    def generate(self, image_path: str | Path, seed: int | None = None) -> str:
        self._ensure_loaded()
        if seed is not None:
            from transformers import set_seed

            set_seed(seed)
        messages = [{"role": "user", "content": [
            {"type": "image", "image": str(image_path)},
            {"type": "text", "text": INSTRUCTION},
        ]}]

        inputs = self._processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).to(self._model.device)

        generated = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated)]
        text = self._processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False,
        )[0].rstrip()

        if ENFORCE_SUFFIX.strip() not in text:
            text += ENFORCE_SUFFIX
        log.info("articulation prompt: %s", text)
        return text

    def unload(self) -> None:
        self._model = None
        self._processor = None
