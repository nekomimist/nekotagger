"""Tags, edits, and sidecar files for the desktop editor."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from nekotagger.consensus import ConsensusResult, ReviewPlan, TaggingMode
from nekotagger.errors import ConflictError, InputError
from nekotagger.inference import prediction_names
from nekotagger.output import OutputJob, write_text_atomic
from nekotagger.ratings import canonical_rating
from nekotagger.tag_filters import normalize_tag_name
from nekotagger.types import TagPrediction

EditOperation = Literal["add", "remove", "rename"]
Stage = Literal["idle", "queued", "running", "done", "failed"]
Tags = tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AnalysisSettings:
    tagger: str = "oppai-oracle"
    variant: str | None = None
    device: str = "auto"
    threshold: float | None = None
    max_tags: int | None = None
    keep_underscores: bool = False
    review_url: str = ""
    review_model: str = ""
    mode: TaggingMode = TaggingMode.SINGLE


def source_stamp(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


@dataclass(slots=True)
class ImageRow:
    job: OutputJob
    name: str
    saved_bytes: bytes | None = None
    saved_tags: Tags | None = None
    draft: Tags | None = None
    predictions: tuple[TagPrediction, ...] | None = None
    keep_underscores: bool = False
    proposals: dict[str, str] = field(default_factory=dict)
    dismissed: frozenset[str] = frozenset()
    tagger: Stage = "idle"
    review: Stage = "idle"
    request: int = 0
    consensus: ConsensusResult | None = None
    consensus_plan: ReviewPlan | None = None
    review_jpeg: bytes | None = None
    consensus_max: int | None = None
    tag_error: str = ""
    review_error: str = ""
    file_error: str = ""
    save_error: str = ""
    source_stamp: tuple[int, int] | None = None
    external_conflict: bool = False
    task_settings: AnalysisSettings | None = None
    review_tags: Tags | None = None
    review_eligible: frozenset[str] | None = None

    @property
    def dirty(self) -> bool:
        return not self.file_error and self.draft is not None and self.draft != self.saved_tags

    def pending_proposals(self) -> list[tuple[str, str]]:
        tags = {normalize_tag_name(tag) for tag in self.draft or ()} - self.dismissed
        return [
            (tag, reason)
            for tag, reason in self.proposals.items()
            if normalize_tag_name(tag) in tags
        ]

    def predicted_names(self) -> Tags | None:
        if self.consensus is not None:
            return self.consensus.names(self.keep_underscores)
        if self.predictions is not None:
            return prediction_names(self.predictions, keep_underscores=self.keep_underscores)
        return None


def parse_tags(data: bytes) -> Tags:
    tags = tuple(tag.strip() for tag in data.decode("utf-8-sig").split(",") if tag.strip())
    for tag in tags:
        validate_tag(tag)
    return tags


def read_row(job: OutputJob, root: Path) -> ImageRow:
    row = ImageRow(job, job.source.relative_to(root).as_posix())
    try:
        row.source_stamp = source_stamp(job.source)
    except OSError as error:
        row.file_error = str(error)
    try:
        data = job.target.read_bytes()
        row.draft = row.saved_tags = parse_tags(data)
        row.saved_bytes = data
    except FileNotFoundError:
        pass
    except (OSError, ValueError, InputError) as error:
        row.file_error = str(error)
    return row


def validate_tag(tag: str) -> str:
    tag = tag.strip()
    if not tag or "," in tag or not tag.isprintable():
        raise InputError("空のタグや、カンマ・制御文字を含むタグは使えません。")
    return tag


def replace_rating(tags: Tags, rating: str | None) -> Tags:
    """Replace even legacy aliases in-place; leave unrelated draft tags verbatim."""
    result = []
    pending = rating
    for tag in tags:
        if canonical_rating(tag) is None:
            result.append(tag)
        elif pending is not None:
            result.append(pending)
            pending = None
    if pending is not None:
        result.append(pending)
    return tuple(result)


def edit_tags(
    tags: Tags, operation: EditOperation, tag: str, replacement: str = "", *,
    integrated: bool = False,
) -> Tags:
    key = normalize_tag_name(tag)
    keys = tuple(map(normalize_tag_name, tags))
    if integrated:
        key = canonical_rating(tag) or key
        keys = tuple(canonical_rating(t) or t for t in keys)
        if operation == "add" and (rating := canonical_rating(tag)):
            return replace_rating(tags, rating)
        if operation == "rename" and key in keys and (rating := canonical_rating(replacement)):
            renamed = tuple(
                rating if match == key else old for old, match in zip(tags, keys, strict=True)
            )
            return replace_rating(renamed, rating)
    if operation == "add":
        return tags if key in keys else (*tags, tag)
    if operation == "remove":
        return tuple(value for value, value_key in zip(tags, keys, strict=True) if value_key != key)
    new_key = normalize_tag_name(replacement)
    if key not in keys:
        return tags
    if new_key != key and new_key in keys:
        return edit_tags(tags, "remove", tag, integrated=integrated)
    first = keys.index(key)
    return tuple(
        replacement if index == first else value
        for index, (value, value_key) in enumerate(zip(tags, keys, strict=True))
        if value_key != key or index == first
    )


def save_tags(target: Path, tags: Tags, previous: bytes | None) -> bytes:
    """Write the draft if the tag file still matches what the editor last read."""
    text = ", ".join(tags) + "\n"
    for tag in tags:
        validate_tag(tag)
    if previous is not None:
        try:
            changed = target.read_bytes() != previous
        except FileNotFoundError:
            changed = True
        if changed:
            raise ConflictError("タグファイルに外部から変更がありました。開き直してください。")
    if not write_text_atomic(target, text, skip_existing=previous is None):
        raise ConflictError("タグファイルが外部で作成されました。開き直してください。")
    return text.encode("utf-8")
