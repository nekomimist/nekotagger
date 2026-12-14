"""Shared types forming the extension boundary for image taggers."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from PIL import Image


@dataclass(frozen=True, slots=True)
class TagPrediction:
    """A tag name and its confidence score."""

    name: str
    confidence: float
    # Adapters with per-category cutoffs supply the cutoff used for this tag.
    threshold: float | None = None


class Tagger(Protocol):
    """Interface implemented by model-specific tagger adapters."""

    name: str
    default_max_tags: int
    active_device: str

    @property
    def default_threshold(self) -> float | None:
        """Return the scalar default, or None for category-specific defaults."""

    def load(self) -> None:
        """Download assets if needed and initialize the inference backend."""

    def predict_batch(
        self,
        images: Sequence[Image.Image],
        *,
        threshold: float | None,
        max_tags: int | None,
    ) -> list[list[TagPrediction]]:
        """Return confidence-sorted predictions, using the model defaults for None."""


@runtime_checkable
class VocabularyProvider(Protocol):
    """Optional capability required for category-aware filtering."""

    @property
    def vocabulary(self) -> Sequence[str]:
        """Return raw tag names in the model vocabulary after loading."""


@runtime_checkable
class CachedVocabularyProvider(VocabularyProvider, Protocol):
    """Optional support for offline previews without initializing inference."""

    def load_cached_vocabulary(self) -> None: ...


@runtime_checkable
class CategoryProvider(Protocol):
    """Optional model-native tag category capability."""

    @property
    def category_names(self) -> Collection[str]:
        """Return category names understood by the model."""

    def tags_in_categories(self, categories: Collection[str]) -> Collection[str]:
        """Return raw tag names belonging to any requested category."""
