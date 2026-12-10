from __future__ import annotations

import base64
import http.client
import io
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from nekotagger.errors import InputError, NekoTaggerError
from nekotagger.types import TagPrediction
from nekotagger.vision_review import VisionReviewer, _select_removals


class Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


class Reply(io.BytesIO):
    def __init__(self, data: object, status: int = 200) -> None:
        super().__init__(json.dumps(data).encode())
        self.status = status


def completion(answer: object, finish: str = "stop") -> Reply:
    return Reply(
        {"choices": [{"message": {"content": json.dumps(answer)}, "finish_reason": finish}]}
    )


def endpoint(monkeypatch: pytest.MonkeyPatch, *responses: Reply) -> list[dict[str, Any]]:
    requests: list[dict[str, Any]] = []
    replies = iter(responses)

    class Connection:
        def __init__(self, host: str, port: int, timeout: float) -> None:
            assert host == "vision.test" and port == 1234 and timeout > 0

        def request(self, method: str, path: str, data: bytes, headers: dict[str, str]) -> None:
            assert (method, path) == ("POST", "/v1/chat/completions")
            assert headers.get("Authorization") == "Bearer test-only"
            requests.append(json.loads(data))

        def getresponse(self) -> Reply:
            return next(replies)

        def close(self) -> None:
            pass

    monkeypatch.setattr(http.client, "HTTPConnection", Connection)
    monkeypatch.setenv("NEKOTAGGER_REVIEW_API_KEY", "test-only")
    return requests


def test_two_pass_review_uses_same_image_and_only_approved_removals(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    requests = endpoint(
        monkeypatch,
        completion({"remove_ids": [2, 1]}),
        completion(
            {
                "removals": [
                    {"tag": "skirt", "visible_evidence": "Shorts are visible."},
                    {"tag": "tie", "visible_evidence": "The collar is bare."},
                ]
            }
        ),
    )
    reviewer = VisionReviewer("http://vision.test:1234/v1/", "test-vision", {"tie", "skirt"})
    tags = [TagPrediction("tie", 0.9), TagPrediction("artist", 0.8), TagPrediction("skirt", 0.7)]
    monkeypatch.setattr(sys, "stdin", Terminal("9,1\n2\n"))
    with Image.new("RGBA", (4, 3), (10, 20, 30, 40)) as image:
        assert reviewer.apply(Path("input.webp"), image, tags) == tags[1:]
    assert reviewer.failures == 0
    assert len(requests) == 2
    first, second = (r["messages"][0]["content"] for r in requests)
    assert first[0] == second[0]
    url = first[0]["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    with Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))) as sent:
        assert sent.size == (4, 3) and sent.getpixel((0, 0)) == (10, 20, 30, 40)
    assert "1 tie\n2 skirt" in first[1]["text"] and "artist" not in first[1]["text"]
    assert second[1]["text"].endswith('["skirt", "tie"]')
    assert all(len(r["messages"]) == 1 and r["model"] == "test-vision" for r in requests)
    captured = capsys.readouterr()
    assert not captured.out and "Shorts are visible." in captured.err
    assert "Enter the displayed numbers" in captured.err


@pytest.mark.parametrize(
    "answers",
    [
        [completion({"remove_ids": [True]})],
        [completion({"remove_ids": [0]})],
        [completion({"remove_ids": [1, 1]})],
        [completion({"remove_ids": [1]}, finish="length")],
        [completion({"unexpected": []})],
        [
            completion({"remove_ids": [1]}),
            completion({"removals": [{"tag": "unknown", "visible_evidence": "wrong"}]}),
        ],
        [
            completion({"remove_ids": [1]}),
            completion({"removals": [{"tag": "tie", "visible_evidence": " "}]}),
        ],
        [Reply({"error": "unavailable"}, 503)],
    ],
)
def test_invalid_review_keeps_original_tags(
    monkeypatch: pytest.MonkeyPatch,
    answers: list[Reply],
) -> None:
    endpoint(monkeypatch, *answers)
    reviewer = VisionReviewer("http://vision.test:1234/v1", "model", {"tie"})
    original = [TagPrediction("tie", 0.8)]
    with Image.new("RGB", (2, 2)) as image:
        assert reviewer.apply(Path("a.png"), image, original) == original
    assert reviewer.failures == 1


def test_unsupported_options_are_omitted_for_the_remaining_images(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = endpoint(
        monkeypatch,
        Reply({"error": "unsupported reasoning_effort"}, 400),
        Reply({"error": "unsupported response_format"}, 422),
        completion({"remove_ids": []}),
        completion({"remove_ids": []}),
    )
    reviewer = VisionReviewer("http://vision.test:1234/v1", "model", {"tie"})
    original = [TagPrediction("tie", 0.8)]
    with Image.new("RGB", (2, 2)) as image:
        for name in ("a", "b"):
            assert reviewer.apply(Path(name), image, original) == original
    assert reviewer.failures == 0
    assert len(requests) == 4
    assert "response_format" in requests[1] and "reasoning_effort" not in requests[1]
    assert requests[2] == requests[3] and "response_format" not in requests[2]
    assert "Required JSON schema" in requests[2]["messages"][0]["content"][1]["text"]


def test_failure_in_later_chunk_keeps_the_entire_image(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = endpoint(
        monkeypatch, completion({"remove_ids": [1]}),
        completion({"removals": [{"tag": "tag_0", "visible_evidence": "absent"}]}),
        Reply({"error": "unavailable"}, 503),
    )
    tags = [TagPrediction(f"tag_{i}", 0.9) for i in range(51)]
    reviewer = VisionReviewer("http://vision.test:1234/v1", "model", [p.name for p in tags])
    stdin = Terminal("all\n")
    monkeypatch.setattr(sys, "stdin", stdin)
    with Image.new("RGB", (1, 1)) as image:
        assert reviewer.apply(Path("a.png"), image, tags) == tags
    assert len(requests) == 3 and reviewer.failures == 1
    assert requests[2]["messages"][0]["content"][1]["text"].endswith("1 tag_50")
    assert stdin.tell() == 0


def test_selection_requires_a_terminal_and_explicit_approval() -> None:
    reasons = {"a": "detail", "b": "other"}
    for stream in (io.StringIO("all\n"), Terminal("\n")):
        assert not _select_removals(Path("img"), reasons, stream, io.StringIO())
    assert _select_removals(Path("img"), reasons, Terminal("all\n"), io.StringIO()) == {"a", "b"}
    for answer in ("q\n", ""):
        with pytest.raises(NekoTaggerError, match="stopped"):
            _select_removals(Path("img"), reasons, Terminal(answer), io.StringIO())


@pytest.mark.parametrize("url", ["file:///tmp/x", "http://", "http://x:no/v1", "http://x/v1?k=v"])
def test_requires_api_base_url(url: str) -> None:
    with pytest.raises(InputError, match="review-url"):
        VisionReviewer(url, "model", [])
