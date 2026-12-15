"""Content-free diagnostics for Vision LLM requests."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from uuid import uuid4


def _log_path() -> Path:
    root = os.getenv("LOCALAPPDATA") or os.getenv("XDG_STATE_HOME")
    base = Path(root) if root else Path.home() / ".local" / "state"
    return base / "nekotagger" / "logs" / "llm-errors.jsonl"


def _repeating_tail(text: str) -> tuple[int, int]:
    """Require at least five identical blocks covering at least 100 characters."""
    length = len(text)
    if length < 100:
        return 0, 0
    for size in range(1, min(128, length // 5) + 1):
        block = text[-size:]
        if not block.strip() or not text.endswith(block * 5):
            continue
        start = length - size * 5
        while start >= size and text[start - size:start] == block:
            start -= size
        if length - start >= 100:
            return size, (length - start) // size
    return 0, 0


@dataclass(slots=True)
class ReviewAttempt:
    # Only diagnostic metadata belongs here. All fields are written to disk.
    operation: str
    model: str
    id: str = field(default_factory=lambda: uuid4().hex[:12])
    attempt: int = 1
    stage: str = "request"
    http_status: int | None = None
    finish_reason: str | None = None
    max_tokens: int | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    content_chars: int | None = None
    repeat_chars: int = 0
    repeats: int = 0
    schema_enabled: bool = True
    started: float = field(default_factory=monotonic)

    def inspect(self, reason: object, content: object, usage: object) -> None:
        known = ("stop", "length", "content_filter", "tool_calls", "function_call", "error")
        self.finish_reason = reason if isinstance(reason, str) and reason in known else "unknown"
        if isinstance(usage, dict):
            if type(value := usage.get("prompt_tokens")) is int:
                self.prompt_tokens = value
            if type(value := usage.get("completion_tokens")) is int:
                self.completion_tokens = value
        if isinstance(content, str):
            self.content_chars = len(content)
            if reason == "length":
                self.repeat_chars, self.repeats = _repeating_tail(content)

    def summary(self) -> str:
        parts = [self.operation, self.stage]
        if self.finish_reason:
            parts.append(f"finish_reason={self.finish_reason}")
        if self.completion_tokens is not None:
            limit = f"/{self.max_tokens}" if self.max_tokens else ""
            parts.append(f"completion_tokens={self.completion_tokens}{limit}")
        if self.repeats:
            parts.append(f"loop={self.repeat_chars}x{self.repeats}")
        if self.attempt > 1:
            parts.append("retry=1")
        return ", ".join([*parts, f"id={self.id}"])

    def log(self, event: str, error: BaseException | None = None) -> None:
        record = asdict(self)
        record["elapsed_ms"] = round((monotonic() - record.pop("started")) * 1000)
        record["time"] = datetime.now(UTC).isoformat(timespec="milliseconds")
        record["event"] = event
        if error is not None:
            # Transport exceptions and HTTP error bodies can echo request data.
            record["error_type"] = type(error).__name__
            if isinstance(error, OSError):
                record["errno"] = error.errno
            if isinstance(error, json.JSONDecodeError):
                record["json_position"] = error.pos
        try:
            path = _log_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=True) + "\n")
        except (OSError, RuntimeError):
            # A read-only profile must not affect review decisions or retries.
            pass
