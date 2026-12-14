"""Resolve category and exact-name exclusions against one or more tagger vocabularies."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

from nekotagger.errors import InputError
from nekotagger.ratings import RATING_ALIASES
from nekotagger.tag_filters import (
    NAMED_CATEGORIES,
    PredictionFilter,
    TagCategory,
    normalize_tag_name,
)
from nekotagger.tag_metadata import cached_metadata_path, lookup_category_exclusions
from nekotagger.types import CategoryProvider, Tagger, VocabularyProvider

ALL_NAMED = NAMED_CATEGORIES | {TagCategory.STYLE}
COMMON = frozenset({
    TagCategory.GENERAL, TagCategory.COPYRIGHT, TagCategory.CHARACTER,
    TagCategory.META, TagCategory.RATING,
})
# Available before the GUI loads any model. Native lookups use the loaded metadata.
MODEL_CATEGORIES = {
    "oppai-oracle": COMMON | {TagCategory.ARTIST},
    "camie-v2": COMMON | {TagCategory.ARTIST, TagCategory.YEAR},
    "pixai-v1": COMMON | {TagCategory.STYLE},
}


def build_prediction_filter(
    models: Sequence[Tagger],
    *,
    categories: frozenset[TagCategory],
    tags: frozenset[str],
    max_tags: int | None = None,
    named: bool = False,
    metadata_path: Path | None = None,
    report: Callable[[str], None] | None = None,
    cached_only: bool = False,
) -> PredictionFilter:
    """Union excluded names before voting, keeping the final cap separate."""
    if not (categories or tags or named):
        return PredictionFilter(frozenset(), max_tags)

    exact = set(map(normalize_tag_name, tags))
    ratings = {RATING_ALIASES[t] for t in exact if t in RATING_ALIASES}
    if TagCategory.RATING in categories:
        exact.update(RATING_ALIASES)
    else:
        exact.update(t for t, rating in RATING_ALIASES.items() if rating in ratings)

    excluded: set[str] = set()
    for model in models:
        vocabulary = model.vocabulary if isinstance(model, VocabularyProvider) else None
        requested = set(categories)
        native = model if isinstance(model, CategoryProvider) and metadata_path is None else None
        if named:
            if native is None:
                requested.update(NAMED_CATEGORIES)
            else:
                requested.update(c for c in ALL_NAMED if c.value in native.category_names)
        if native is None and metadata_path is None and model.name in MODEL_CATEGORIES:
            # The Danbooru dictionary omits the model's native rating labels.
            requested.discard(TagCategory.RATING)
            if model.name == "oppai-oracle":
                requested.intersection_update(MODEL_CATEGORIES[model.name])
        if native is not None:
            unsupported = {c.value for c in requested} - set(native.category_names)
            if unsupported and len(models) == 1:
                raise InputError(
                    f"tagger {model.name} does not support category: "
                    f"{', '.join(sorted(unsupported))}"
                )
            requested.difference_update(TagCategory(c) for c in unsupported)
        if requested and vocabulary is None:
            raise InputError(
                f"tagger {model.name} does not expose a vocabulary required for category filtering"
            )

        current = exact.copy()
        if requested and vocabulary is not None:
            names = ", ".join(sorted(c.value for c in requested))
            if native is not None:
                matches = native.tags_in_categories({c.value for c in requested})
                if report:
                    report(f"Using model-native tag categories; excluding {len(matches)} "
                           f"tag(s) in categories: {names}")
            else:
                lookup = lookup_category_exclusions(
                    vocabulary, requested,
                    metadata_path=cached_metadata_path() if cached_only else metadata_path,
                )
                matches = lookup.excluded_tags
                if report:
                    report(f"Tag metadata matched {lookup.matched_count}/{lookup.vocabulary_count} "
                           f"vocabulary tags; {lookup.unknown_count} unknown tag(s) will be kept.")
                    report(f"Excluding {len(matches)} tag(s) in categories: {names}")
            current.update(map(normalize_tag_name, matches))
        if vocabulary is not None:
            current.intersection_update(map(normalize_tag_name, vocabulary))
        excluded.update(current)
    return PredictionFilter(frozenset(excluded), max_tags)
