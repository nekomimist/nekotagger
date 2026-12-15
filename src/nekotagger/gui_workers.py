"""Background work for the desktop editor. Qt only consumes the result queue."""

from __future__ import annotations

import io
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from queue import Queue, SimpleQueue
from threading import Event, Thread

from PIL import Image

from nekotagger.consensus import (
    ConsensusEngine,
    ConsensusResult,
    ReviewPlan,
    TaggingMode,
    finish,
    resolve,
    review_jpeg,
)
from nekotagger.errors import ConflictError, ModelError
from nekotagger.exclusions import MODEL_CATEGORIES, build_prediction_filter
from nekotagger.gui_state import AnalysisSettings as AnalysisSettings
from nekotagger.gui_state import ImageRow, Tags, read_row, save_tags, source_stamp
from nekotagger.images import discover_images, load_image
from nekotagger.inference import default_batch_size, predict_batch
from nekotagger.output import stable_output_jobs
from nekotagger.rendering import StyleObservation, observe_style
from nekotagger.tag_filters import PredictionFilter, normalize_tag_name
from nekotagger.taggers.registry import create_tagger
from nekotagger.types import Tagger, TagPrediction
from nekotagger.vision_review import VisionReviewer, reviewable_saved_tags, reviewable_tags


@dataclass(frozen=True, slots=True)
class Folder:
    root: Path
    output: Path
    recursive: bool
    stopped: Event


@dataclass(frozen=True, slots=True)
class ImageTask:
    index: int
    request: int
    source: Path


@dataclass(frozen=True, slots=True)
class ScanResult:
    folder: Folder
    rows: list[ImageRow]
    error: str = ""


@dataclass(frozen=True, slots=True)
class TagResult:
    folder: Folder
    task: ImageTask
    predictions: tuple[TagPrediction, ...] | None = None
    settings: AnalysisSettings | None = None
    error: str = ""
    eligible: frozenset[str] | None = None


@dataclass(frozen=True, slots=True)
class ReviewResult:
    folder: Folder
    task: ImageTask
    proposals: dict[str, str] | None = None
    error: str = ""


@dataclass(frozen=True, slots=True)
class StyleUpdate:
    folder: Folder
    task: ImageTask
    observation: StyleObservation | None = None
    error: str = ""


@dataclass(frozen=True, slots=True)
class ConsensusUpdate:
    folder: Folder
    task: ImageTask
    plan: ReviewPlan
    settings: AnalysisSettings
    result: ConsensusResult | None = None
    error: str = ""
    jpeg: bytes | None = None


@dataclass(frozen=True, slots=True)
class PreviewResult:
    folder: Folder
    index: int
    data: bytes | None


@dataclass(frozen=True, slots=True)
class FullImageResult:
    folder: Folder
    request: int
    size: tuple[int, int] = (0, 0)
    pixels: bytes | None = None
    error: str = ""


@dataclass(frozen=True, slots=True)
class SaveTask:
    index: int
    target: Path
    tags: Tags
    previous: bytes | None
    source: Path | None = None
    stamp: tuple[int, int] | None = None


@dataclass(frozen=True, slots=True)
class SaveOutcome:
    task: SaveTask
    data: bytes | None
    error: str = ""
    conflict: bool = False


@dataclass(frozen=True, slots=True)
class SaveResult:
    folder: Folder
    outcomes: list[SaveOutcome]


Result = (
    ScanResult | TagResult | ReviewResult | ConsensusUpdate | PreviewResult
    | FullImageResult | SaveResult | StyleUpdate
)


class _Lane:
    def __init__(self, name: str) -> None:
        self._tasks: Queue[Callable[[], None] | None] = Queue()
        self._thread = Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def submit(self, task: Callable[[], None]) -> None:
        self._tasks.put(task)

    def close(self) -> None:
        self._tasks.put(None)

    def _run(self) -> None:
        while (task := self._tasks.get()) is not None:
            task()


class Background:
    def __init__(self) -> None:
        self.results: SimpleQueue[Result] = SimpleQueue()
        self._files = _Lane("tag files")
        self._tag = _Lane("tagger")
        self._review = _Lane("vision review")
        self._preview = _Lane("image preview")
        self._tagger_key: tuple[str, str | None, str] | None = None
        self._tagger: Tagger | None = None
        self._ensemble: ConsensusEngine | None = None
        self._ensemble_key: tuple[TaggingMode, str] | None = None
        self._eligible: frozenset[str] | None = None
        self._reviewer_key: tuple[str, str] | None = None
        self._reviewer: VisionReviewer | None = None

    def close(self) -> None:
        for lane in (self._tag, self._review, self._preview, self._files):
            lane.close()

    def scan(self, folder: Folder) -> None:
        self._files.submit(partial(self._scan, folder))

    def analyze(self, folder: Folder, tasks: list[ImageTask], settings: AnalysisSettings) -> None:
        self._tag.submit(partial(self._analyze, folder, tasks, settings))

    def review(
        self,
        folder: Folder,
        tasks: list[tuple[ImageTask, Tags]],
        settings: AnalysisSettings,
    ) -> None:
        self._review.submit(partial(self._review_drafts, folder, tasks, settings))

    def preview(self, folder: Folder, index: int, source: Path) -> None:
        self._preview.submit(partial(self._make_preview, folder, index, source))

    def full_image(self, folder: Folder, request: int, source: Path, cancelled: Event) -> None:
        self._preview.submit(partial(self._load_full_image, folder, request, source, cancelled))

    def save(self, folder: Folder, tasks: list[SaveTask]) -> None:
        self._files.submit(partial(self._save, folder, tasks))

    def _scan(self, folder: Folder) -> None:
        if folder.stopped.is_set():
            return
        try:
            if not folder.root.is_dir():
                raise OSError(f"フォルダが見つかりません: {folder.root}")
            paths = discover_images(folder.root, recursive=folder.recursive)
            jobs = stable_output_jobs(paths, root=folder.root, output_root=folder.output)
            rows = []
            for job in jobs:
                if folder.stopped.is_set():
                    return
                rows.append(read_row(job, folder.root))
            self.results.put(ScanResult(folder, rows))
        except Exception as error:
            self.results.put(ScanResult(folder, [], str(error)))

    def _load_tagger(self, settings: AnalysisSettings) -> Tagger:
        key = (settings.tagger, settings.variant, settings.device)
        if self._tagger is None or self._tagger_key != key:
            self._tagger = None
            self._eligible = None
            tagger = create_tagger(
                settings.tagger,
                variant=settings.variant,
                device=settings.device,
            )
            tagger.load()
            self._tagger = tagger
            self._tagger_key = key
        return self._tagger

    def _analyze(self, folder: Folder, tasks: list[ImageTask], settings: AnalysisSettings) -> None:
        if folder.stopped.is_set():
            return
        if settings.mode != TaggingMode.SINGLE:
            self._analyze_consensus(folder, tasks, settings)
            return
        self._ensemble = None
        try:
            tagger = self._load_tagger(settings)
            maximum = tagger.default_max_tags if settings.max_tags is None else settings.max_tags
            prediction_filter = build_prediction_filter(
                [tagger],
                categories=settings.excluded_categories & MODEL_CATEGORIES[settings.tagger],
                tags=settings.excluded_tags,
                max_tags=maximum or None,
            )
        except Exception as error:
            for task in tasks:
                if folder.stopped.is_set():
                    return
                self.results.put(TagResult(folder, task, error=str(error)))
            return
        size = default_batch_size(tagger)
        review_error = ""
        for offset in range(0, len(tasks), size):
            if folder.stopped.is_set():
                return
            batch = tasks[offset : offset + size]
            predictions = self._predict(
                folder, tagger, batch, settings.threshold, prediction_filter
            )
            if settings.review_url and predictions and self._eligible is None and not review_error:
                try:
                    self._eligible = reviewable_tags(tagger, None)
                except Exception as error:
                    review_error = str(error)
            for task, tags in predictions:
                names = tuple(tag.name for tag in tags)
                eligible = (
                    self._eligible.intersection(map(normalize_tag_name, names))
                    if self._eligible is not None else None
                )
                self.results.put(TagResult(folder, task, tags, settings, eligible=eligible))
                if not settings.review_url or folder.stopped.is_set():
                    continue
                if eligible is None:
                    self.results.put(ReviewResult(folder, task, error=review_error))
                else:
                    self.review_tags(folder, task, names, settings, eligible)

    def review_tags(
        self, folder: Folder, task: ImageTask, tags: Tags, settings: AnalysisSettings,
        eligible: frozenset[str],
    ) -> None:
        self._review.submit(partial(self._run_review, folder, task, tags, settings, eligible))

    def check_style(self, folder: Folder, task: ImageTask, settings: AnalysisSettings) -> None:
        self._review.submit(partial(self._check_style, folder, task, settings))

    def _check_style(self, folder: Folder, task: ImageTask, settings: AnalysisSettings) -> None:
        if folder.stopped.is_set():
            return
        self.results.put(StyleUpdate(folder, task))
        try:
            reviewer = self._get_reviewer(settings)
            with load_image(task.source) as image:
                observation = observe_style(
                    reviewer, image, settings.style_mode, profile=settings.style_profile,
                )
            self.results.put(StyleUpdate(folder, task, observation))
        except Exception as error:
            self.results.put(StyleUpdate(folder, task, error=str(error)))

    def _analyze_consensus(
        self, folder: Folder, tasks: list[ImageTask], settings: AnalysisSettings,
    ) -> None:
        self._tagger = None
        key = (settings.mode, settings.device)
        try:
            if self._ensemble is None or key != self._ensemble_key:
                self._ensemble = None
                self._ensemble = ConsensusEngine(
                    settings.device, vision=settings.mode == TaggingMode.CONSENSUS,
                )
                self._ensemble_key = key
            prediction_filter = build_prediction_filter(
                self._ensemble.models,
                categories=settings.excluded_categories,
                tags=settings.excluded_tags,
            )
        except Exception as error:
            for task in tasks:
                self.results.put(TagResult(folder, task, error=str(error)))
            return
        for task in tasks:
            if folder.stopped.is_set():
                return
            try:
                with load_image(task.source) as image:
                    plan, = self._ensemble.prepare([image], prediction_filter.excluded_tags)
                    jpeg = review_jpeg(image) if plan.routed else None
                if jpeg is not None:
                    self.results.put(ConsensusUpdate(folder, task, plan, settings, jpeg=jpeg))
                    self.review_consensus(folder, task, plan, settings, jpeg)
                else:
                    result = resolve(plan, {}, settings.max_tags)
                    self.results.put(ConsensusUpdate(folder, task, plan, settings, result))
            except Exception as error:
                self.results.put(TagResult(folder, task, error=str(error)))

    def review_consensus(
        self, folder: Folder, task: ImageTask, plan: ReviewPlan, settings: AnalysisSettings,
        jpeg: bytes,
    ) -> None:
        self._review.submit(partial(self._finish_consensus, folder, task, plan, settings, jpeg))

    def _finish_consensus(
        self, folder: Folder, task: ImageTask, plan: ReviewPlan, settings: AnalysisSettings,
        jpeg: bytes,
    ) -> None:
        if folder.stopped.is_set():
            return
        try:
            reviewer = self._get_reviewer(settings)
            result = finish(plan, jpeg, reviewer, settings.max_tags)
            self.results.put(ConsensusUpdate(folder, task, plan, settings, result))
        except Exception as error:
            self.results.put(ConsensusUpdate(folder, task, plan, settings, error=str(error),
                                             jpeg=jpeg))

    def _get_reviewer(self, settings: AnalysisSettings) -> VisionReviewer:
        key = (settings.review_url, settings.review_model)
        if self._reviewer is None or self._reviewer_key != key:
            self._reviewer = VisionReviewer(*key, ())
            self._reviewer_key = key
        return self._reviewer

    def _predict(
        self,
        folder: Folder,
        tagger: Tagger,
        batch: list[ImageTask],
        threshold: float | None,
        prediction_filter: PredictionFilter,
    ) -> list[tuple[ImageTask, tuple[TagPrediction, ...]]]:
        loaded: list[ImageTask] = []
        images: list[Image.Image] = []
        with ExitStack() as stack:
            for task in batch:
                try:
                    images.append(stack.enter_context(load_image(task.source)))
                    loaded.append(task)
                except Exception as error:
                    self.results.put(TagResult(folder, task, error=str(error)))
            if not loaded or folder.stopped.is_set():
                return []
            try:
                predictions = predict_batch(
                    tagger,
                    images,
                    threshold=threshold,
                    prediction_filter=prediction_filter,
                )
                if len(predictions) != len(loaded):
                    raise ModelError("Tagger が画像数と一致しない結果を返しました。")
                return [(task, tuple(tags)) for task, tags in zip(loaded, predictions, strict=True)]
            except Exception as error:
                for task in loaded:
                    self.results.put(TagResult(folder, task, error=str(error)))
                return []

    def _review_drafts(
        self,
        folder: Folder,
        tasks: list[tuple[ImageTask, Tags]],
        settings: AnalysisSettings,
    ) -> None:
        if folder.stopped.is_set():
            return
        try:
            eligible = reviewable_saved_tags({tag for _, tags in tasks for tag in tags})
        except Exception as error:
            for task, _ in tasks:
                self.results.put(ReviewResult(folder, task, error=str(error)))
            return
        for task, tags in tasks:
            if folder.stopped.is_set():
                return
            names = tuple(dict.fromkeys(normalize_tag_name(tag) for tag in tags))
            self._run_review(folder, task, names, settings, eligible)

    def _run_review(
        self,
        folder: Folder,
        task: ImageTask,
        tags: Tags,
        settings: AnalysisSettings,
        eligible: frozenset[str],
    ) -> None:
        if folder.stopped.is_set():
            return
        if not any(normalize_tag_name(tag) in eligible for tag in tags):
            self.results.put(ReviewResult(folder, task, {}))
            return
        self.results.put(ReviewResult(folder, task))
        try:
            reviewer = self._get_reviewer(settings)
            reviewer.eligible = eligible
            with load_image(task.source) as image:
                proposals = reviewer.propose_removals(image, tags)
            self.results.put(ReviewResult(folder, task, proposals))
        except Exception as error:
            self.results.put(ReviewResult(folder, task, error=str(error)))

    def _make_preview(self, folder: Folder, index: int, source: Path) -> None:
        if folder.stopped.is_set():
            return
        data = None
        try:
            with load_image(source) as image, io.BytesIO() as buffer:
                image.thumbnail((480, 360), Image.Resampling.LANCZOS)
                with image.convert("RGBA") as rgba:
                    rgba.save(buffer, format="PNG")
                data = buffer.getvalue()
        except (OSError, ValueError, Image.DecompressionBombError):
            pass
        self.results.put(PreviewResult(folder, index, data))

    def _load_full_image(
        self,
        folder: Folder,
        request: int,
        source: Path,
        cancelled: Event,
    ) -> None:
        if cancelled.is_set() or folder.stopped.is_set():
            return
        try:
            with load_image(source) as image:
                if cancelled.is_set():
                    return
                with image.convert("RGBA") as rgba:
                    result = FullImageResult(folder, request, rgba.size, rgba.tobytes())
        except (OSError, ValueError, Image.DecompressionBombError, MemoryError) as error:
            result = FullImageResult(folder, request, error=str(error))
        if not cancelled.is_set() and not folder.stopped.is_set():
            self.results.put(result)

    def _save(self, folder: Folder, tasks: list[SaveTask]) -> None:
        outcomes = []
        for task in tasks:
            try:
                if task.source is not None:
                    try:
                        stamp = source_stamp(task.source)
                    except OSError as error:
                        raise ConflictError(str(error)) from error
                    if stamp != task.stamp:
                        raise ConflictError("元画像が変更されています。")
                data = save_tags(task.target, task.tags, task.previous)
                outcomes.append(SaveOutcome(task, data))
            except ConflictError as error:
                outcomes.append(SaveOutcome(task, None, str(error), conflict=True))
            except Exception as error:
                outcomes.append(SaveOutcome(task, None, str(error)))
        self.results.put(SaveResult(folder, outcomes))
