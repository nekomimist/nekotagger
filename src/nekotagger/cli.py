"""Command-line entry point for nekotagger."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TypeVar

from PIL import Image
from tqdm import tqdm

from nekotagger import __version__
from nekotagger.consensus import MODELS, ConsensusEngine, ReviewPlan, TaggingMode, finish
from nekotagger.errors import InputError, ModelError, NekoTaggerError
from nekotagger.images import discover_images, load_image
from nekotagger.inference import default_batch_size, predict_batch, prediction_names
from nekotagger.output import (
    ConflictMode,
    OutputJob,
    plan_output_jobs,
    write_text_atomic,
)
from nekotagger.ratings import RATING_ALIASES
from nekotagger.tag_filters import (
    NAMED_CATEGORIES,
    PredictionFilter,
    TagCategory,
    load_excluded_tags,
    normalize_tag_name,
)
from nekotagger.tag_metadata import lookup_category_exclusions
from nekotagger.taggers.registry import create_tagger, tagger_names
from nekotagger.types import (
    CategoryProvider,
    Tagger,
    TagPrediction,
    VocabularyProvider,
)
from nekotagger.vision_review import ReviewError, VisionReviewer, reviewable_tags

T = TypeVar("T")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nekotagger",
        description="Tag one image or a directory tree with an extensible image tagger.",
    )
    parser.add_argument("input", type=Path, help="an image file or image directory")
    parser.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="search subdirectories when INPUT is a directory",
    )
    output_group = parser.add_mutually_exclusive_group()
    output_group.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        help="directory output root (default: current working directory)",
    )
    output_group.add_argument(
        "--same-dir",
        action="store_true",
        help="write each .txt next to its source image",
    )
    conflict_group = parser.add_mutually_exclusive_group()
    conflict_group.add_argument(
        "--overwrite",
        action="store_true",
        help="overwrite existing .txt files without prompting",
    )
    conflict_group.add_argument(
        "--numbered",
        action="store_true",
        help="preserve existing files and use _1, _2, ... names",
    )
    conflict_group.add_argument(
        "--skip-existing",
        action="store_true",
        help="only process images whose output .txt file is missing",
    )
    parser.add_argument("--mode", choices=list(TaggingMode), default=TaggingMode.SINGLE,
                        help="single tagger, majority vote, or consensus with vision review")
    parser.add_argument(
        "--tagger",
        choices=tagger_names(),
        help="single mode adapter (default: oppai-oracle)",
    )
    parser.add_argument(
        "--variant",
        choices=("v1.1", "v1"),
        help="OppaiOracle variant (default for OppaiOracle: v1.1)",
    )
    parser.add_argument(
        "--device",
        default="auto",
        metavar="DEVICE",
        help="auto, cpu, cuda, or cuda:N (default: %(default)s)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        help="minimum confidence (model-specific default)",
    )
    parser.add_argument(
        "--max-tags",
        type=int,
        help="maximum final tags; 0 is unlimited (default: single 50, integrated unlimited)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        help="inference batch size (default: 4 on CUDA, 1 on CPU)",
    )
    parser.add_argument(
        "--keep-underscores",
        action="store_true",
        help="keep raw tag underscores instead of converting them to spaces",
    )
    parser.add_argument(
        "--exclude-category",
        action="append",
        choices=tuple(category.value for category in TagCategory),
        default=[],
        metavar="CATEGORY",
        help=(
            "exclude a tag category; repeat for multiple categories "
            f"({', '.join(category.value for category in TagCategory)})"
        ),
    )
    parser.add_argument(
        "--exclude-named",
        action="store_true",
        help="exclude artist (PixAI: style), copyright, and character tags",
    )
    parser.add_argument(
        "--exclude-tag",
        action="append",
        default=[],
        metavar="TAG",
        help="exclude one exact raw tag; repeat for multiple tags",
    )
    parser.add_argument(
        "--exclude-tags-file",
        action="append",
        type=Path,
        default=[],
        metavar="FILE",
        help="exclude raw tags listed one per line in a UTF-8 file",
    )
    parser.add_argument(
        "--tag-metadata",
        type=Path,
        metavar="PARQUET",
        help="use a local tags_dictionary.parquet for category filtering or visual review",
    )
    review = parser.add_argument_group("experimental visual review")
    review.add_argument(
        "--review-url",
        metavar="BASE_URL",
        help="OpenAI-compatible vision API base URL for consensus or single-tagger deletion review",
    )
    review.add_argument("--review-model", metavar="MODEL", help="vision model ID for --review-url")
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def _validate_options(args: argparse.Namespace) -> None:
    if args.mode != TaggingMode.SINGLE and any(
        x is not None for x in (args.tagger, args.variant, args.threshold)
    ):
        raise InputError("--tagger, --variant and --threshold apply only to --mode single")
    if args.mode == TaggingMode.CONSENSUS and not (args.review_url and args.review_model):
        raise InputError("--mode consensus requires --review-url and --review-model")
    if args.mode == TaggingMode.MAJORITY and (args.review_url or args.review_model):
        raise InputError("--mode majority does not use a review endpoint; use --mode consensus")
    if args.threshold is not None and not 0.0 <= args.threshold <= 1.0:
        raise InputError("--threshold must be between 0 and 1")
    if args.max_tags is not None and args.max_tags < 0:
        raise InputError("--max-tags must be 0 or greater")
    if args.batch_size is not None and args.batch_size <= 0:
        raise InputError("--batch-size must be greater than 0")
    if (args.review_url is not None or args.review_model is not None) and not (
        args.review_url and args.review_model and args.review_model.strip()
    ):
        raise InputError("--review-url and --review-model must be supplied together")
    if args.tag_metadata is not None and not (
        args.exclude_category or args.exclude_named or args.review_url
    ):
        raise InputError(
            "--tag-metadata requires --exclude-category or --exclude-named or --review-url"
        )


def _conflict_mode(args: argparse.Namespace) -> ConflictMode:
    if args.overwrite:
        return ConflictMode.OVERWRITE
    if args.numbered:
        return ConflictMode.NUMBERED
    if args.skip_existing:
        return ConflictMode.SKIP
    return ConflictMode.ASK


def _format_predictions(
    predictions: Sequence[TagPrediction],
    *,
    keep_underscores: bool,
) -> str:
    return ", ".join(prediction_names(predictions, keep_underscores=keep_underscores))


def _build_prediction_filter(
    args: argparse.Namespace,
    tagger: Tagger,
    max_tags: int | None,
) -> PredictionFilter:
    excluded_tags = set(
        load_excluded_tags(args.exclude_tag, args.exclude_tags_file)
    )
    vocabulary = (
        tagger.vocabulary
        if isinstance(tagger, VocabularyProvider)
        else None
    )
    categories = {
        TagCategory(category_name)
        for category_name in args.exclude_category
    }
    native = tagger if isinstance(tagger, CategoryProvider) and args.tag_metadata is None else None
    excluded_ratings = {RATING_ALIASES[t] for t in excluded_tags if t in RATING_ALIASES}
    if TagCategory.RATING in categories:
        excluded_tags.update(RATING_ALIASES)
        # OppaiOracle's external dictionary omits its four native rating labels.
        if tagger.name in MODELS and native is None and args.tag_metadata is None:
            categories.remove(TagCategory.RATING)
    else:
        excluded_tags.update(
            t for t, rating in RATING_ALIASES.items() if rating in excluded_ratings
        )
    if args.exclude_named:
        if native is None:
            categories.update(NAMED_CATEGORIES)
        else:
            categories.update(
                category
                for category in NAMED_CATEGORIES | {TagCategory.STYLE}
                if category.value in native.category_names
            )
    if categories:
        if vocabulary is None:
            raise InputError(
                f"tagger {args.tagger} does not expose a vocabulary "
                "required for category filtering"
            )
        category_text = ", ".join(
            category.value for category in sorted(categories, key=lambda item: item.value)
        )
        if native is not None:
            requested = {category.value for category in categories}
            unsupported = requested - set(native.category_names)
            if unsupported:
                unsupported_text = ", ".join(sorted(unsupported))
                if args.mode == TaggingMode.SINGLE:
                    raise InputError(
                        f"tagger {tagger.name} does not support category: {unsupported_text}"
                    )
                requested -= unsupported
            native_tags = {
                normalize_tag_name(tag)
                for tag in native.tags_in_categories(requested)
            }
            excluded_tags.update(native_tags)
            print(
                f"Using model-native tag categories; excluding {len(native_tags)} "
                f"tag(s) in categories: {category_text}",
                file=sys.stderr,
            )
        else:
            lookup = lookup_category_exclusions(
                vocabulary,
                categories,
                metadata_path=args.tag_metadata,
            )
            excluded_tags.update(lookup.excluded_tags)
            print(
                f"Tag metadata matched {lookup.matched_count}/{lookup.vocabulary_count} "
                f"vocabulary tags; {lookup.unknown_count} unknown tag(s) will be kept.",
                file=sys.stderr,
            )
            print(
                f"Excluding {len(lookup.excluded_tags)} tag(s) in categories: "
                f"{category_text}",
                file=sys.stderr,
            )
    if vocabulary is not None:
        normalized_vocabulary = {
            normalize_tag_name(tag_name)
            for tag_name in vocabulary
        }
        excluded_tags.intersection_update(normalized_vocabulary)
    return PredictionFilter(
        excluded_tags=frozenset(excluded_tags),
        max_tags=max_tags,
    )


def _load_tagger(
    args: argparse.Namespace,
) -> tuple[Tagger, PredictionFilter, int]:
    tagger = create_tagger(
        args.tagger or "oppai-oracle",
        variant=args.variant,
        device=args.device,
    )
    tagger.load()
    configured_max = (
        tagger.default_max_tags if args.max_tags is None else int(args.max_tags)
    )
    max_tags = None if configured_max == 0 else configured_max
    batch_size = args.batch_size
    if batch_size is None:
        batch_size = default_batch_size(tagger)
    print(
        f"Using {tagger.name} on {tagger.active_device}",
        file=sys.stderr,
    )
    prediction_filter = _build_prediction_filter(args, tagger, max_tags)
    return tagger, prediction_filter, int(batch_size)


def _build_reviewer(args: argparse.Namespace, tagger: Tagger) -> VisionReviewer | None:
    if args.review_url is None:
        return None
    eligible = reviewable_tags(tagger, args.tag_metadata)
    return VisionReviewer(args.review_url, args.review_model, eligible)


class _Pipeline:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.engine: ConsensusEngine | None = None
        self.tagger: Tagger | None = None
        self.reviewer: VisionReviewer | None = None
        if args.mode == TaggingMode.SINGLE:
            self.tagger, self.filter, self.batch_size = _load_tagger(args)
            self.reviewer = _build_reviewer(args, self.tagger)
        else:
            vision = args.mode == TaggingMode.CONSENSUS
            if vision:
                self.reviewer = VisionReviewer(args.review_url, args.review_model, ())
            self.engine = ConsensusEngine(args.device, vision=vision, metadata=args.tag_metadata)
            excluded = frozenset().union(*(
                _build_prediction_filter(args, model, None).excluded_tags
                for model in self.engine.models
            ))
            self.filter = PredictionFilter(excluded, args.max_tags)
            self.batch_size = args.batch_size or 1

    def prepare(self, images: Sequence[Image.Image]) -> Sequence[ReviewPlan | list[TagPrediction]]:
        if self.engine is not None:
            return self.engine.prepare(images, self.filter.excluded_tags)
        assert self.tagger is not None
        return predict_batch(self.tagger, images, threshold=self.args.threshold,
                             prediction_filter=self.filter)

    def text(self, path: Path, image: Image.Image, row: ReviewPlan | list[TagPrediction]) -> str:
        if isinstance(row, ReviewPlan):
            result = finish(row, image, self.reviewer, self.filter.max_tags)
            return ", ".join(result.names(self.args.keep_underscores))
        if self.reviewer:
            row = self.reviewer.apply(path, image, row)
        return _format_predictions(row, keep_underscores=self.args.keep_underscores)


def _run_single_file(path: Path, args: argparse.Namespace) -> int:
    if (
        args.recursive
        or args.output_dir is not None
        or args.same_dir
        or args.overwrite
        or args.numbered
        or args.skip_existing
    ):
        raise InputError(
            "directory/output/conflict options cannot be used with a single image; "
            "single-image tags are always written to stdout"
        )
    try:
        image = load_image(path)
    except Exception as error:
        raise InputError(f"failed to open image {path}: {error}") from error
    try:
        pipeline = _Pipeline(args)
        predictions = pipeline.prepare([image])
        if len(predictions) != 1:
            raise ModelError(f"tagger returned {len(predictions)} results for one image")
        output = pipeline.text(path, image, predictions[0])
    finally:
        image.close()
    print(output)
    return 1 if pipeline.reviewer and pipeline.reviewer.failures else 0


def _iter_batches(items: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    for offset in range(0, len(items), size):
        yield items[offset : offset + size]


def _run_directory(root: Path, args: argparse.Namespace) -> int:
    sources = discover_images(root, recursive=args.recursive)
    if not sources:
        scope = "recursively" if args.recursive else "in the top level"
        raise InputError(f"no supported images found {scope} of {root}")

    output_root = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else Path.cwd().resolve()
    )
    jobs = plan_output_jobs(
        sources,
        input_root=root,
        output_root=output_root,
        same_dir=args.same_dir,
        mode=_conflict_mode(args),
        stdin=sys.stdin,
        stderr=sys.stderr,
    )
    skipped = len(sources) - len(jobs)
    if not jobs:
        print(f"Skipped all {skipped} image(s); output files already exist.", file=sys.stderr)
        return 0

    pipeline = _Pipeline(args)
    batch_size = pipeline.batch_size
    reviewer = pipeline.reviewer
    failures: list[tuple[Path, str]] = []
    written = 0
    batches = _iter_batches(jobs, batch_size)
    progress = tqdm(
        batches,
        total=(len(jobs) + batch_size - 1) // batch_size,
        unit="batch",
        desc="Tagging",
        file=sys.stderr,
        disable=reviewer is not None or not sys.stderr.isatty(),
    )
    for batch in progress:
        loaded: list[tuple[OutputJob, Image.Image]] = []
        for job in batch:
            if job.skip_existing and job.target.exists():
                skipped += 1
                continue
            try:
                loaded.append((job, load_image(job.source)))
            except Exception as error:
                failures.append((job.source, f"image load failed: {error}"))
        if not loaded:
            continue
        try:
            predictions = pipeline.prepare([image for _, image in loaded])
            if len(predictions) != len(loaded):
                raise ModelError(
                    f"tagger returned {len(predictions)} results for {len(loaded)} images"
                )
            for (job, image), image_predictions in zip(loaded, predictions, strict=True):
                try:
                    text = pipeline.text(job.source, image, image_predictions)
                    if write_text_atomic(job.target, f"{text}\n", skip_existing=job.skip_existing):
                        written += 1
                    else:
                        skipped += 1
                except ReviewError as error:
                    failures.append((job.source, f"LLM review incomplete: {error}"))
                except OSError as error:
                    failures.append((job.source, f"write to {job.target} failed: {error}"))
        finally:
            for _, image in loaded:
                image.close()

    print(f"Wrote {written} tag file(s); {len(failures)} failed.", file=sys.stderr)
    if skipped:
        print(f"Skipped {skipped} image(s) with existing output files.", file=sys.stderr)
    for path, message in failures:
        print(f"  {path}: {message}", file=sys.stderr)
    if reviewer is not None and reviewer.failures:
        print(
            f"Review failed for {reviewer.failures} image(s); kept original tags.",
            file=sys.stderr,
        )
        return 1
    return 1 if failures else 0


def run(args: argparse.Namespace) -> int:
    _validate_options(args)
    input_path = args.input.expanduser().resolve()
    if not input_path.exists():
        raise InputError(f"input does not exist: {input_path}")
    if input_path.is_file():
        return _run_single_file(input_path, args)
    if input_path.is_dir():
        return _run_directory(input_path, args)
    raise InputError(f"input is neither a regular file nor a directory: {input_path}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run(args)
    except NekoTaggerError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2 if isinstance(error, InputError) else 1
    except KeyboardInterrupt:
        print("error: interrupted", file=sys.stderr)
        return 130
