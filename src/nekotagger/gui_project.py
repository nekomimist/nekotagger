"""Incremental SQLite checkpoints for the desktop editor."""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, fields, is_dataclass
from enum import Enum
from functools import cache
from pathlib import Path
from types import UnionType
from typing import Any, Literal, get_args, get_origin, get_type_hints

from nekotagger.gui_state import AnalysisSettings, ImageRow, source_stamp
from nekotagger.images import SUPPORTED_EXTENSIONS
from nekotagger.output import OutputJob

# Paths and binary snapshots have dedicated columns; the rest is typed JSON.
ROW_COLUMNS = {"job", "name", "saved_bytes", "review_jpeg"}
ROW_FIELDS = {f.name for f in fields(ImageRow)} - ROW_COLUMNS


def _json_default(value: Any) -> Any:
    if isinstance(value, frozenset):
        return sorted(value)
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    raise TypeError(f"Unsupported project value: {type(value)}")


@cache
def _hints(cls: type[Any]) -> dict[str, Any]:
    return get_type_hints(cls)


def _decode(kind: Any, value: Any) -> Any:
    """Decode only the types declared in the application's dataclasses."""
    origin, args = get_origin(kind), get_args(kind)
    if origin is UnionType and type(None) in args:
        return (
            None if value is None else _decode(next(t for t in args if t is not type(None)), value)
        )
    if origin is Literal and value in args:
        return value
    if origin in (tuple, list, frozenset) and isinstance(value, list):
        if origin is tuple and args[-1] is not Ellipsis:
            return tuple(_decode(t, x) for t, x in zip(args, value, strict=True))
        return origin(_decode(args[0], x) for x in value)
    if origin is dict and isinstance(value, dict):
        return {_decode(args[0], k): _decode(args[1], v) for k, v in value.items()}
    if isinstance(kind, type):
        if issubclass(kind, Enum):
            return kind(value)
        if is_dataclass(kind) and isinstance(value, dict):
            hints = _hints(kind)
            return kind(**{k: _decode(hints[k], v) for k, v in value.items()})
        if type(value) is kind or (kind is float and type(value) is int):
            return value
    raise ValueError(f"Invalid project value for {kind}")


def _relative(path: Path, parent: Path) -> str:
    try:
        return os.path.relpath(path, parent)
    except ValueError:  # Different Windows drives.
        return str(path)


def _child(root: Path, name: str) -> Path:
    rel = Path(name)
    if rel.anchor or ".." in rel.parts:
        raise ValueError(f"Invalid project image/output path: {name}")
    return root / rel


def check_files(row: ImageRow) -> bool:
    """Keep the saved baseline so a conflict cannot silently overwrite the sidecar."""
    before = row.saved_bytes, row.external_conflict, row.file_error
    try:
        if source_stamp(row.job.source) != row.source_stamp:
            raise ValueError("元画像が変更されています。")
        try:
            current = row.job.target.read_bytes()
        except FileNotFoundError:
            current = None
        if current != row.saved_bytes:
            # The .txt write may have finished just before the last checkpoint.
            if row.draft is None or current != (", ".join(row.draft) + "\n").encode("utf-8"):
                raise ValueError("タグファイルが外部で変更されています。")
            row.saved_bytes, row.saved_tags = current, row.draft
    except (OSError, ValueError) as error:
        row.external_conflict = True
        row.file_error = str(error)
    else:
        if row.external_conflict:
            row.file_error = ""
            row.external_conflict = False
    return before != (row.saved_bytes, row.external_conflict, row.file_error)


@dataclass
class ProjectState:
    root: Path
    output: Path
    recursive: bool
    settings: AnalysisSettings
    focus: int | None
    rows: list[ImageRow]
    reconciled: set[int]


class Project:
    def __init__(self, path: Path, db: sqlite3.Connection) -> None:
        self.path = path
        self.db = db

    @classmethod
    def connect(cls, path: Path, *, create: bool = False) -> Project:
        path = path.absolute()
        if create:
            path.touch(exist_ok=False)
        db = None
        try:
            db = sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=0.3)
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA locking_mode=EXCLUSIVE")
            with db:
                db.execute("BEGIN EXCLUSIVE")
                if create:
                    db.execute("CREATE TABLE project (id INTEGER PRIMARY KEY, info TEXT NOT NULL)")
                    db.execute("""CREATE TABLE images (
                        id INTEGER PRIMARY KEY, source TEXT UNIQUE, target TEXT UNIQUE,
                        state TEXT NOT NULL, saved BLOB, jpeg BLOB)""")
                    db.execute("PRAGMA user_version=1")
                elif db.execute("PRAGMA user_version").fetchone() != (1,):
                    raise ValueError("対応していない作業ファイルです。")
            return cls(path, db)
        except Exception:
            if db is not None:
                db.close()
            if create:
                path.unlink()
            raise

    def close(self) -> None:
        self.db.close()

    def write(
        self,
        root: Path,
        output: Path,
        recursive: bool,
        settings: AnalysisSettings,
        focus: int | None,
        rows: Sequence[ImageRow],
        changed: Iterable[int],
    ) -> None:
        info = dict(
            root=_relative(root, self.path.parent),
            output=_relative(output, self.path.parent),
            recursive=recursive,
            settings=asdict(settings),
            focus=focus,
        )
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO project VALUES (1, ?)",
                (json.dumps(info, default=_json_default),),
            )
            for i in changed:
                row = rows[i]
                state = {k: getattr(row, k) for k in ROW_FIELDS}
                self.db.execute(
                    "INSERT OR REPLACE INTO images VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        i,
                        row.job.source.relative_to(root).as_posix(),
                        row.job.target.relative_to(output).as_posix(),
                        json.dumps(state, ensure_ascii=False, default=_json_default),
                        row.saved_bytes,
                        row.review_jpeg,
                    ),
                )

    def read(self) -> ProjectState:
        record = self.db.execute("SELECT info FROM project WHERE id=1").fetchone()
        if record is None:
            raise ValueError("作業データがありません。")
        info = json.loads(record[0])
        root = (self.path.parent / info["root"]).resolve()
        output = (self.path.parent / info["output"]).resolve()
        rows: list[ImageRow] = []
        reconciled: set[int] = set()
        for i, name, dest, state, saved, jpeg in self.db.execute(
            "SELECT id,source,target,state,saved,jpeg FROM images ORDER BY id"
        ):
            job = OutputJob(_child(root, name), _child(output, dest))
            if (
                i != len(rows)
                or job.source.suffix.lower() not in SUPPORTED_EXTENSIONS
                or job.target.suffix.lower() != ".txt"
            ):
                raise ValueError("画像または出力先が正しくありません。")
            raw = json.loads(state)
            # Projects created before rendering-style support have no style state.
            if not isinstance(raw, dict) or raw.keys() not in (ROW_FIELDS, ROW_FIELDS - {"style"}):
                raise ValueError("画像の作業データを読み込めません。")
            decoded = {k: _decode(_hints(ImageRow)[k], v) for k, v in raw.items()}
            row = ImageRow(job, name, saved_bytes=saved, review_jpeg=jpeg, **decoded)
            if check_files(row):
                reconciled.add(i)
            rows.append(row)
        return ProjectState(
            root,
            output,
            _decode(bool, info["recursive"]),
            _decode(AnalysisSettings, info["settings"]),
            _decode(int | None, info["focus"]),
            rows,
            reconciled,
        )
