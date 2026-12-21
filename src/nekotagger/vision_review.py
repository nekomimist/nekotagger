"""Optional two-pass visual review of an image tagger's predictions."""

from __future__ import annotations

import base64
import http.client
import io
import json
import os
import sys
from collections.abc import Collection
from pathlib import Path
from typing import TextIO
from urllib.parse import urlsplit

from PIL import Image

from nekotagger.errors import InputError, NekoTaggerError
from nekotagger.review_log import ReviewAttempt
from nekotagger.tag_filters import TagCategory, normalize_tag_name
from nekotagger.tag_metadata import lookup_category_exclusions
from nekotagger.types import CategoryProvider, Tagger, TagPrediction, VocabularyProvider

_OPTION_REJECTION_MARKERS = {
    "response_format": (b"response_format", b"json_schema", b"only text output is supported"),
    "reasoning_effort": (b"reasoning_effort", b"unknown reasoning effort"),
}

# These labels need a reference work, production history or identity beyond this image.
PROTECTED_TAGS = frozenset(
    {
        "aged_down",
        "alternate_breast_size",
        "alternate_costume",
        "virtual_youtuber",
        "indie_virtual_youtuber",
        "original",
        "traditional_media",
        "photo_(medium)",
    }
)
SHORTLIST_PROMPT = (
    "Look at the image. Flag candidate tags that do not seem to appear in it. "
    'Return only JSON {"remove_ids": [...]} with the supplied integer IDs. '
    "An empty array is valid. Candidate tags:\n"
)
VERIFY_PROMPT = (
    "Independently inspect the attached image and each candidate. Report a tag only "
    "when visible evidence rules it out. A related tag, a close color, occlusion, "
    "or a cropped or uncertain detail is insufficient. Copy the exact tag and state "
    "what you actually see in one short Japanese sentence. Return only JSON of the form "
    '{"removals":[{"visible_evidence":"...", "tag":"..."}]}. '
    "Return an empty array if none qualify. Candidate tags: "
)


class ReviewError(NekoTaggerError):
    """A review produced no usable decision for the image."""


class ReviewLoopError(ReviewError):
    """A token-limited response ended with a long repeated sequence."""

    def __init__(self, message: str, attempt: ReviewAttempt) -> None:
        super().__init__(message)
        self.attempt = attempt


def reviewable_tags(tagger: Tagger, metadata_path: Path | None) -> frozenset[str]:
    if metadata_path is None and isinstance(tagger, CategoryProvider):
        general = tagger.tags_in_categories({TagCategory.GENERAL.value})
    elif isinstance(tagger, VocabularyProvider):
        general = lookup_category_exclusions(
            tagger.vocabulary,
            {TagCategory.GENERAL},
            metadata_path=metadata_path,
        ).excluded_tags
    else:
        raise InputError(f"{tagger.name} does not expose the tag categories needed for review")
    return frozenset(normalize_tag_name(name) for name in general) - PROTECTED_TAGS


def reviewable_saved_tags(
    tags: Collection[str], *, metadata_path: Path | None = None,
) -> frozenset[str]:
    """Find visually reviewable tags when the source tagger is unknown."""
    names = {normalize_tag_name(tag) for tag in tags} - PROTECTED_TAGS
    if not names:
        return frozenset()
    return lookup_category_exclusions(
        sorted(names), {TagCategory.GENERAL}, metadata_path=metadata_path,
    ).excluded_tags


def review_jpeg(image: Image.Image, *, long_edge: int = 512) -> bytes:
    with image.convert("RGB") as pixels, io.BytesIO() as buf:
        pixels.thumbnail((long_edge, long_edge), Image.Resampling.LANCZOS)
        pixels.info.clear()
        pixels.save(buf, format="JPEG", quality=94, subsampling=0)
        return buf.getvalue()


def _image_url(image: Image.Image) -> str:
    alpha = "A" in image.getbands() or "transparency" in image.info
    with image.convert("RGBA" if alpha else "RGB") as pixels, io.BytesIO() as buf:
        pixels.info.clear()
        pixels.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getbuffer()).decode("ascii")


def _array_schema(key: str, items: dict[str, object]) -> dict[str, object]:
    return {
        "type": "object",
        "properties": {key: {"type": "array", "items": items}},
        "required": [key],
        "additionalProperties": False,
    }


def _select_removals(
    path: Path, reasons: dict[str, str], stdin: TextIO, stderr: TextIO
) -> set[str]:
    if not reasons:
        print(f"{path}: no removals proposed.", file=stderr)
        return set()
    print(f"{path}: proposed removals", file=stderr)
    tags = list(reasons)
    for i, tag in enumerate(tags, 1):
        # A reason is model output. Keep terminal controls and newlines out of the prompt.
        reason = "".join(c if c.isprintable() else " " for c in reasons[tag])
        print(f"  {i}. {tag} — {reason}", file=stderr)
    if not stdin.isatty():
        print("Preview only (non-interactive stdin); keeping all tags.", file=stderr)
        return set()
    numbers = {str(i): tag for i, tag in enumerate(tags, 1)}
    while True:
        print(
            "Remove which tags? [numbers, all, Enter=keep all, q=quit] ",
            end="",
            file=stderr,
            flush=True,
        )
        line = stdin.readline()
        answer = line.strip().casefold()
        if not line or answer == "q":
            raise NekoTaggerError("review stopped before writing the current image")
        if not answer:
            return set()
        if answer == "all":
            return set(tags)
        selected = answer.replace(",", " ").split()
        if selected and all(number in numbers for number in selected):
            return {numbers[n] for n in selected}
        print("Enter the displayed numbers separated by spaces or commas.", file=stderr)


class VisionReviewer:
    def __init__(self, base_url: str, model: str, eligible: Collection[str]) -> None:
        try:
            url = urlsplit(base_url)
            self.port = url.port
            host = url.hostname
        except ValueError as error:
            raise InputError(f"invalid --review-url: {error}") from error
        if (
            url.scheme not in {"http", "https"}
            or not host
            or url.username is not None
            or url.query
            or url.fragment
            or any(c.isspace() for c in base_url)
        ):
            raise InputError("--review-url must be an HTTP(S) API base URL such as http://host/v1")
        self.host = host
        self.https = url.scheme == "https"
        self.path = url.path.rstrip("/") + "/chat/completions"
        self.model = model
        self.eligible = frozenset(eligible)
        self.api_key = os.getenv("NEKOTAGGER_REVIEW_API_KEY")
        self.unsupported_options: set[str] = set()
        self.failures = 0

    def _request(
        self,
        image_url: str,
        prompt: str,
        key: str,
        items: dict[str, object],
    ) -> list[object]:
        answer = self.request_object(image_url, prompt, key, _array_schema(key, items))
        if set(answer) != {key} or not isinstance(values := answer[key], list):
            raise ReviewError(f"expected a JSON object containing an array of {key}")
        return values

    def request_object(
        self, image_url: str, prompt: str, name: str, schema: dict[str, object],
        *, options: dict[str, object] | None = None, attempt: ReviewAttempt | None = None,
    ) -> dict[str, object]:
        attempt = attempt or ReviewAttempt(name, self.model)
        text_message = {"type": "text", "text": prompt}
        payload: dict[str, object] = {
            "model": self.model,
            "temperature": 0,
            "reasoning_effort": "none",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image_url}},
                        text_message,
                    ],
                }
            ],
        }
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": name, "strict": True, "schema": schema},
        }
        payload.update(options or {})
        if type(limit := payload.get("max_tokens")) is int:
            attempt.max_tokens = limit
        for option in self.unsupported_options:
            del payload[option]
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        connection = http.client.HTTPSConnection if self.https else http.client.HTTPConnection
        try:
            while True:
                attempt.http_status = None
                attempt.schema_enabled = "response_format" in payload
                if "response_format" not in payload:
                    text_message["text"] = prompt + "\nRequired JSON schema: " + json.dumps(schema)
                conn = connection(self.host, self.port, timeout=240)
                try:
                    conn.request("POST", self.path, json.dumps(payload).encode(), headers)
                    response = conn.getresponse()
                    attempt.http_status = response.status
                    if response.status == 200:
                        attempt.stage = "envelope"
                        envelope = json.load(response)
                        break
                    detail = response.read(4096).lower()
                    if response.status in {400, 422}:
                        # Retry without extensions explicitly rejected by this endpoint.
                        rejected = {
                            name
                            for name, markers in _OPTION_REJECTION_MARKERS.items()
                            if name in payload and any(marker in detail for marker in markers)
                        }
                        if rejected:
                            self.unsupported_options.update(rejected)
                            for option in rejected:
                                del payload[option]
                            continue
                    raise ReviewError(f"review endpoint returned HTTP {response.status}")
                finally:
                    conn.close()
            choice = envelope["choices"][0]
            message = choice.get("message") if isinstance(choice, dict) else None
            content = message.get("content") if isinstance(message, dict) else None
            attempt.inspect(choice["finish_reason"], content, envelope.get("usage"))
            attempt.stage = "completion"
            if attempt.finish_reason != "stop":
                raise ReviewError("review endpoint returned an incomplete response")
            attempt.stage = "content"
            if not isinstance(content, str):
                raise ReviewError("expected text in the review response")
            answer = json.loads(content)
            if not isinstance(answer, dict):
                raise ReviewError("expected a JSON object")
            return answer
        except ReviewError as error:
            attempt.log("failed", error)
            failure = f"{error} ({attempt.summary()})"
            if attempt.repeats:
                raise ReviewLoopError(failure, attempt) from error
            raise ReviewError(failure) from error
        except (
            OSError,
            http.client.HTTPException,
            ValueError,
            KeyError,
            IndexError,
            TypeError,
        ) as error:
            attempt.log("failed", error)
            raise ReviewError(
                f"review request or response failed: {type(error).__name__} ({attempt.summary()})"
            ) from error

    def _propose(self, image_url: str, tags: list[str]) -> dict[str, str]:
        numbered = "\n".join(f"{i} {tag}" for i, tag in enumerate(tags, 1))
        ids = self._request(
            image_url, SHORTLIST_PROMPT + numbered, "remove_ids", {"type": "integer"}
        )
        shortlist: list[str] = []
        for index in ids:
            if (
                type(index) is not int
                or not 1 <= index <= len(tags)
                or tags[index - 1] in shortlist
            ):
                raise ReviewError("invalid or duplicate tag ID in the shortlist")
            shortlist.append(tags[index - 1])
        if not shortlist:
            return {}
        records = self._request(
            image_url,
            VERIFY_PROMPT + json.dumps(shortlist),
            "removals",
            {
                "type": "object",
                "properties": {
                    "visible_evidence": {"type": "string"},
                    "tag": {"type": "string", "enum": shortlist},
                },
                "required": ["visible_evidence", "tag"],
                "additionalProperties": False,
            },
        )
        reasons: dict[str, str] = {}
        for record in records:
            if not isinstance(record, dict) or set(record) != {"tag", "visible_evidence"}:
                raise ReviewError("invalid removal record")
            tag, evidence = record["tag"], record["visible_evidence"]
            if not isinstance(tag, str) or tag not in shortlist or tag in reasons:
                raise ReviewError("unknown or duplicate tag in the verification")
            if not isinstance(evidence, str) or not evidence.strip():
                raise ReviewError("missing visual evidence")
            reasons[tag] = evidence.strip()
        return reasons

    def propose_removals(
        self,
        image: Image.Image,
        tags: Collection[str],
    ) -> dict[str, str]:
        """Return verified candidates and evidence, or raise if review fails."""
        eligible = [tag for tag in tags if normalize_tag_name(tag) in self.eligible]
        if not eligible:
            return {}
        image_url = _image_url(image)
        reasons: dict[str, str] = {}
        for offset in range(0, len(eligible), 50):
            reasons.update(self._propose(image_url, eligible[offset : offset + 50]))
        return reasons

    def apply(
        self,
        path: Path,
        image: Image.Image,
        predictions: list[TagPrediction],
    ) -> list[TagPrediction]:
        tags = [prediction.name for prediction in predictions]
        count = sum(normalize_tag_name(tag) in self.eligible for tag in tags)
        if not count:
            return predictions
        print(f"Reviewing {path} ({count} tags, {self.model})...", file=sys.stderr, flush=True)
        try:
            reasons = self.propose_removals(image, tags)
        except (ReviewError, OSError, ValueError) as error:
            self.failures += 1
            print(f"{path}: review failed; keeping original tags: {error}", file=sys.stderr)
            return predictions
        removed = _select_removals(path, reasons, sys.stdin, sys.stderr)
        return [p for p in predictions if p.name not in removed]
