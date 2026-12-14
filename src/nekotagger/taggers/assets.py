"""Read metadata and fetch pinned model assets from the Hugging Face cache."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError

from nekotagger.errors import ModelError


def cached_model_file(repo: str, revision: str, filename: str) -> Path:
    return Path(hf_hub_download(repo, filename, revision=revision, local_files_only=True))


def model_file(repo: str, revision: str, filename: str) -> Path:
    try:
        try:
            return cached_model_file(repo, revision, filename)
        except LocalEntryNotFoundError:
            return Path(hf_hub_download(repo, filename, revision=revision))
    except Exception as error:
        raise ModelError(f"failed to obtain {repo}/{filename}: {error}") from error


def read_json(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, ValueError) as error:
        raise ModelError(f"failed to read model metadata {path}: {error}") from error
    if not isinstance(value, dict):
        raise ModelError(f"model metadata must contain a JSON object: {path}")
    return value
