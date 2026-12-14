"""ONNX Runtime adapter for PixAI Tagger v1.0."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from nekotagger.errors import ModelError
from nekotagger.taggers.assets import cached_model_file, model_file, read_json
from nekotagger.taggers.onnx_runtime import create_session
from nekotagger.types import TagPrediction

MODEL_REPO = "nocturna/pixai-tagger-v1.0-onnx"
MODEL_REVISION = "2d0a6a9e85c0152212e07d0c6529bda4ccac21f4"


@dataclass(frozen=True, slots=True)
class PixAIMetadata:
    image_size: int
    tags: tuple[str, ...]
    categories: dict[str, slice]
    thresholds: np.ndarray


def _load_metadata(path: Path) -> PixAIMetadata:
    config = read_json(path)
    try:
        raw_tags = config["tags"]
        if not isinstance(raw_tags, list) or not raw_tags:
            raise ValueError("missing tag list")
        tags = tuple(raw_tags)
        if not all(isinstance(tag, str) and tag for tag in tags):
            raise ValueError("invalid tag names")
        if len(tags) != config["num_classes"] or len(set(tags)) != len(tags):
            raise ValueError("tag names must be unique and match num_classes")
        size = config["img_size"]
        if not isinstance(size, int) or size < 1:
            raise ValueError("invalid image size")
        categories = {}
        thresholds = np.empty(len(tags), dtype=np.float32)
        offset = 0
        for name, count in config["tags_split"]:
            threshold = config["category_best_threshold"][name]
            if name in categories or not isinstance(count, int) or count < 1:
                raise ValueError(f"invalid category split for {name!r}")
            if not 0 <= threshold <= 1:
                raise ValueError(f"invalid threshold for {name!r}")
            indices = slice(offset, offset + count)
            categories[name] = indices
            thresholds[indices] = threshold
            offset += count
        if offset != len(tags):
            raise ValueError("category counts do not match the vocabulary")
    except (KeyError, ValueError, TypeError) as error:
        raise ModelError(f"invalid PixAI model config: {error}") from error
    return PixAIMetadata(size, tags, categories, thresholds)


def preprocess_image(image: Image.Image, size: int) -> np.ndarray:
    """Composite on white, resize in floating point, and center on black padding."""
    if min(image.size) < 1:
        raise ValueError("image has invalid dimensions")
    if image.mode != "RGB" or "transparency" in image.info:
        rgba = image.convert("RGBA")
        image = Image.new("RGB", rgba.size, "white")
        image.paste(rgba, mask=rgba.getchannel("A"))
    scale = size / max(image.size)
    width = max(1, int(image.width * scale))
    height = max(1, int(image.height * scale))
    left, top = (size - width) // 2, (size - height) // 2
    pixels = np.full((3, size, size), -1.0, dtype=np.float32)
    for index, channel in enumerate(image.split()):
        plane = channel.convert("F").resize((width, height), Image.Resampling.BILINEAR)
        pixels[index, top : top + height, left : left + width] = np.asarray(plane) / 127.5 - 1.0
    return pixels


class PixAITagger:
    name = "pixai-v1"
    default_threshold = None  # Use the six thresholds from the model config.
    default_max_tags = 50

    def __init__(self, *, device: str = "auto") -> None:
        self._device_request = device
        self._session: ort.InferenceSession | None = None
        self._metadata: PixAIMetadata | None = None
        self.active_device = "unloaded"

    @property
    def vocabulary(self) -> Sequence[str]:
        return self._metadata.tags if self._metadata else ()

    @property
    def category_names(self) -> Collection[str]:
        return self._metadata.categories.keys() if self._metadata else ()

    def tags_in_categories(self, categories: Collection[str]) -> Collection[str]:
        if self._metadata is None:
            raise ModelError("PixAI metadata is not loaded")
        return {
            tag
            for name, indices in self._metadata.categories.items()
            if name in categories
            for tag in self._metadata.tags[indices]
        }

    def load_cached_vocabulary(self) -> None:
        path = cached_model_file(MODEL_REPO, MODEL_REVISION, "config.json")
        self._metadata = _load_metadata(path)

    def load(self) -> None:
        if self._session is not None:
            return
        metadata = _load_metadata(model_file(MODEL_REPO, MODEL_REVISION, "config.json"))
        model = model_file(MODEL_REPO, MODEL_REVISION, "model.onnx")
        session, device = create_session(model, self._device_request)
        inputs = [(node.name, node.shape) for node in session.get_inputs()]
        outputs = [(node.name, node.shape) for node in session.get_outputs()]
        if inputs != [("pixel_values", [1, 3, metadata.image_size, metadata.image_size])]:
            raise ModelError(f"unexpected PixAI model inputs: {inputs}")
        if outputs != [("probs", [1, len(metadata.tags)])]:
            raise ModelError(f"unexpected PixAI model outputs: {outputs}")
        self._metadata = metadata
        self._session = session
        self.active_device = device

    def predict_batch(
        self,
        images: Sequence[Image.Image],
        *,
        threshold: float | None,
        max_tags: int | None,
    ) -> list[list[TagPrediction]]:
        self.load()
        assert self._session is not None and self._metadata is not None
        cutoffs = self._metadata.thresholds if threshold is None else threshold
        results = []
        # This export has a fixed batch dimension of one and already includes sigmoid.
        for image in images:
            pixels = preprocess_image(image, self._metadata.image_size)
            try:
                probabilities = self._session.run(["probs"], {"pixel_values": pixels[None]})[0]
            except Exception as error:
                raise ModelError(
                    f"PixAI inference failed on {self.active_device}: {error}"
                ) from error
            if probabilities.shape != (1, len(self._metadata.tags)):
                raise ModelError(f"unexpected PixAI output shape: {probabilities.shape}")
            scores = probabilities[0]
            selected = np.flatnonzero(scores > cutoffs)
            ranked = selected[np.argsort(-scores[selected], kind="stable")][:max_tags]
            results.append(
                [
                    TagPrediction(self._metadata.tags[i], float(scores[i]),
                                  float(self._metadata.thresholds[i]) if threshold is None
                                  else threshold)
                    for i in ranked
                ]
            )
        return results
