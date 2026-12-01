"""Output path planning, conflict handling, and atomic text writes."""

from __future__ import annotations

import os
import sys
import tempfile
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import TextIO

from nekotagger.errors import ConflictError


class ConflictMode(str, Enum):
    ASK = "ask"
    OVERWRITE = "overwrite"
    NUMBERED = "numbered"
    SKIP = "skip"


@dataclass(frozen=True, slots=True)
class OutputJob:
    source: Path
    target: Path
    skip_existing: bool = False


def numbered_path(path: Path, number: int) -> Path:
    return path.with_name(f"{path.stem}_{number}{path.suffix}")


def _next_numbered_path(path: Path, unavailable: set[Path], *, check_disk: bool = True) -> Path:
    number = 1
    while True:
        candidate = numbered_path(path, number)
        if candidate not in unavailable and (not check_disk or not candidate.exists()):
            return candidate
        number += 1


def _output_jobs(
    sources: list[Path],
    *,
    input_root: Path,
    output_root: Path,
    same_dir: bool,
) -> list[OutputJob]:
    jobs: list[OutputJob] = []
    for source in sources:
        if same_dir:
            target = source.with_suffix(".txt")
        else:
            relative = source.relative_to(input_root).with_suffix(".txt")
            target = output_root / relative
        jobs.append(OutputJob(source=source, target=target))
    return jobs


def plan_output_jobs(
    sources: list[Path],
    *,
    input_root: Path,
    output_root: Path,
    same_dir: bool,
    mode: ConflictMode = ConflictMode.OVERWRITE,
    stdin: TextIO = sys.stdin,
    stderr: TextIO = sys.stderr,
) -> list[OutputJob]:
    """Map images to unique .txt targets while retaining relative structure."""
    jobs = _output_jobs(sources, input_root=input_root, output_root=output_root, same_dir=same_dir)
    return resolve_output_conflicts(jobs, mode=mode, stdin=stdin, stderr=stderr)


def stable_output_jobs(sources: list[Path], *, root: Path, output_root: Path) -> list[OutputJob]:
    """Return the CLI resume mapping without consulting existing tag files."""
    jobs = _output_jobs(sources, input_root=root, output_root=output_root, same_dir=False)
    return _unique_targets(jobs, check_disk=False)


def _unique_targets(jobs: list[OutputJob], *, check_disk: bool) -> list[OutputJob]:
    reserved: set[Path] = set()
    unique: list[OutputJob] = []
    for job in jobs:
        if job.target in reserved:
            target = _next_numbered_path(job.target, reserved, check_disk=check_disk)
            job = replace(job, target=target)
        reserved.add(job.target)
        unique.append(job)
    return unique


def _prompt_conflict_mode(
    conflict_count: int,
    *,
    stdin: TextIO,
    stderr: TextIO,
) -> ConflictMode:
    if not stdin.isatty():
        raise ConflictError(
            f"{conflict_count} output file(s) already exist; "
            "use --overwrite, --numbered, or --skip-existing in a non-interactive environment"
        )
    while True:
        print(
            f"{conflict_count} output file(s) already exist. "
            "[o]verwrite all, [n]umber all, [s]kip existing, [a]bort?",
            file=stderr,
        )
        answer = stdin.readline()
        if not answer:
            raise ConflictError("conflict prompt was closed")
        normalized = answer.strip().casefold()
        if normalized in {"o", "overwrite"}:
            return ConflictMode.OVERWRITE
        if normalized in {"n", "number", "numbered"}:
            return ConflictMode.NUMBERED
        if normalized in {"s", "skip"}:
            return ConflictMode.SKIP
        if normalized in {"a", "abort", "q", "quit"}:
            raise ConflictError("aborted because output files already exist")
        print("Please answer o, n, s, or a.", file=stderr)


def resolve_output_conflicts(
    jobs: list[OutputJob],
    *,
    mode: ConflictMode,
    stdin: TextIO = sys.stdin,
    stderr: TextIO = sys.stderr,
) -> list[OutputJob]:
    """Apply one conflict policy to all existing output paths."""

    if mode in {ConflictMode.ASK, ConflictMode.SKIP}:
        # On resume, a.jpg and a.png must still map to a.txt and a_1.txt,
        # even when both tag files have already been written.
        stable = _unique_targets(jobs, check_disk=False)
        existing = {job.target for job in stable if job.target.exists()}
        if mode is ConflictMode.ASK:
            if not existing:
                return stable
            mode = _prompt_conflict_mode(len(existing), stdin=stdin, stderr=stderr)
        if mode is ConflictMode.SKIP:
            return [
                replace(job, skip_existing=True) for job in stable if job.target not in existing
            ]

    jobs = _unique_targets(jobs, check_disk=True)
    if mode is ConflictMode.OVERWRITE:
        return jobs

    planned = {job.target for job in jobs}
    used: set[Path] = set()
    resolved: list[OutputJob] = []
    for job in jobs:
        target = job.target
        if target.exists() or target in used:
            target = _next_numbered_path(target, used | planned)
        used.add(target)
        resolved.append(replace(job, target=target))
    return resolved


def write_text_atomic(path: Path, text: str, *, skip_existing: bool = False) -> bool:
    """Publish a complete UTF-8 file. Return False when skipping an existing target."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(text)
            temporary.flush()
            os.fsync(temporary.fileno())
        if skip_existing:
            # The output can appear while tagging or waiting for review.
            try:
                if os.name == "nt":
                    os.rename(temporary_path, path)  # Windows rename never replaces.
                else:
                    os.link(temporary_path, path)
            except FileExistsError:
                return False
        else:
            os.replace(temporary_path, path)
        return True
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
