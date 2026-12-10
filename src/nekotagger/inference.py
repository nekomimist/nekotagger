"""Common inference operations used by the CLI and GUI."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from PIL import Image

from nekotagger.tag_filters import PredictionFilter
from nekotagger.types import Tagger, TagPrediction


def default_batch_size(tagger: Tagger) -> int:
    return 4 if tagger.active_device.startswith("cuda:") else 1


def prediction_names(
    predictions: Iterable[TagPrediction],
    *,
    keep_underscores: bool,
) -> tuple[str, ...]:
    return tuple(p.name if keep_underscores else p.name.replace("_", " ") for p in predictions)


def predict_batch(
    tagger: Tagger,
    images: Sequence[Image.Image],
    *,
    threshold: float | None,
    prediction_filter: PredictionFilter,
) -> list[list[TagPrediction]]:
    raw_predictions = tagger.predict_batch(
        images,
        threshold=tagger.default_threshold if threshold is None else threshold,
        max_tags=None if prediction_filter.has_exclusions else prediction_filter.max_tags,
    )
    return [prediction_filter.apply(predictions) for predictions in raw_predictions]
