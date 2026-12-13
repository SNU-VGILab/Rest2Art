from __future__ import annotations

import base64
import json
import os
import re
from io import BytesIO

from PIL import Image

from rest2art.stages.corefine import prompts
from rest2art.stages.corefine.config import VLMConfig
from rest2art.stages.corefine.tree import nested_to_flat
from rest2art.utils.logging import get_logger

log = get_logger(__name__)


class VLMTreePredictor:
    """OpenAI-backed part-tree proposer and reviser."""

    def __init__(self, cfg: VLMConfig | None = None) -> None:
        self.cfg = cfg or VLMConfig()
        self._client = None

    def propose(self, image_path: str) -> list[dict]:
        """Initial part tree from the front view."""
        messages = [{"role": "system", "content": [{"type": "text", "text": prompts.system_prompt}]}]
        for ex in prompts.examples:
            messages.append({"role": "user", "content": ex["prompt"]})
            messages.append({"role": "assistant", "content": ex["assistant"]})
        messages.append({"role": "user", "content": [self._image(image_path)]})

        content = self._call(messages, self.cfg.temperature)
        return nested_to_flat(_extract_json(content))

    def revise(
        self,
        image_path: str,
        overlay_path: str,
        original_tree: list[dict],
        label: str,
        detected: int,
        expected: int,
    ) -> list[dict]:
        """Corrected tree, given the image beside a SAM overlay of the excess."""
        prompt = prompts.REFINEMENT_PROMPT.format(
            original_tree_json=_tree_summary(original_tree),
            overdetected_label=label,
            detected=detected,
            expected=expected,
            format_instructions=prompts.REFINEMENT_FORMAT,
        )
        messages = [
            {"role": "system", "content": [{"type": "text", "text": prompt}]},
            {"role": "user", "content": [
                {"type": "text", "text": (
                    "Image 1: Original object image. Image 2: SAM segmentation overlay "
                    "(colored masks = detected parts). Please verify and correct the part graph.")},
                self._image(image_path),
                self._image(overlay_path),
            ]},
        ]
        content = self._call(messages, self.cfg.refine_temperature)
        return nested_to_flat(_extract_json(content))

    @property
    def client(self):
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(api_key=_api_key())
        return self._client

    def _call(self, messages: list, temperature: float) -> str:
        completion = self.client.chat.completions.create(
            model=self.cfg.model,
            messages=messages,
            response_format={"type": "text"},
            temperature=temperature,
            max_completion_tokens=self.cfg.max_tokens,
            top_p=1,
            frequency_penalty=0,
            presence_penalty=0,
        )
        return completion.choices[0].message.content

    def _image(self, path: str) -> dict:
        img = Image.open(path).convert("RGB").resize((self.cfg.image_size, self.cfg.image_size))
        buf = BytesIO()
        img.save(buf, format="PNG")
        data = base64.b64encode(buf.getvalue()).decode("utf-8")
        return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}


def _api_key() -> str:
    """The OpenAI key, from the environment or the repo's ``.env``."""
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        from dotenv import find_dotenv, load_dotenv

        env_file = (os.getenv("REST2ART_ENV") or find_dotenv(usecwd=True)
                    or str(_repo_root() / ".env"))
        load_dotenv(env_file, override=False)
        key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise ValueError(
            "OPENAI_API_KEY not set. Put it in .env at the repo root, export it, "
            "or point REST2ART_ENV at the file that has it."
        )
    return key


def _repo_root():
    from pathlib import Path

    return Path(__file__).resolve().parents[3]


def _extract_json(text: str) -> dict:
    """Pull the connectivity dict out of the model's reply.
    """
    fenced = re.search(r"```json\s*\n(.*?)\n```", text, re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1).strip())
        except json.JSONDecodeError:
            log.warning("fenced JSON block did not parse, trying brace span")

    first, last = text.find("{"), text.rfind("}")
    if first != -1 and last > first:
        return json.loads(text[first:last + 1])
    raise ValueError(f"no JSON object in model output: {text[:200]!r}")


def _tree_summary(tree: list[dict]) -> str:
    """Part census for the revision prompt, e.g. ``base + [drawer x3, handle x1]``."""
    counts: dict[str, int] = {}
    for node in tree:
        if node["name"] != "base":
            counts[node["name"]] = counts.get(node["name"], 0) + 1
    parts = ", ".join(f"{label} x{n}" for label, n in sorted(counts.items()))
    return f"base + [{parts}]"
