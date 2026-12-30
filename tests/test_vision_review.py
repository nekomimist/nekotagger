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

from nekotagger import review_log
from nekotagger.consensus import observe
from nekotagger.errors import InputError, NekoTaggerError
from nekotagger.types import TagPrediction
from nekotagger.vision_review import ReviewError, VisionReviewer, _select_removals


@pytest.fixture(autouse=True)
def log_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    return review_log._log_path()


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


def truncated(content: str, reason: str = "length") -> Reply:
    return Reply({
        "choices": [{"finish_reason": reason, "message": {"content": content}}],
        "usage": {"prompt_tokens": 449, "completion_tokens": 2000, "extra": "PRIVATE"},
    })


LOOP = '{"pose":{"seen":[' + '"PRIVATE",' * 200


def test_consensus_requires_nonempty_seen_for_each_field(monkeypatch: pytest.MonkeyPatch) -> None:
    answer = {
        "accessories": {"seen": ["none"], "evidence": "装飾品は見当たらない。"},
        "objects": {"seen": ["window"], "evidence": "窓が見える。"},
    }
    requests = endpoint(monkeypatch, completion(answer))
    reviewer = VisionReviewer("http://vision.test:1234/v1", "qwen4", ())
    result = observe(reviewer, b"jpeg", list(answer))
    assert result["accessories"].seen == ("none",)
    schema = requests[0]["response_format"]["json_schema"]["schema"]
    for field in answer:
        seen = schema["properties"][field]["properties"]["seen"]
        assert seen["minItems"] == 1
        assert "none" in seen["items"]["enum"]


def test_consensus_loop_retries_only_the_instruction_and_logs_no_content(
    monkeypatch: pytest.MonkeyPatch, log_path: Path,
) -> None:
    valid = {"pose": {"seen": ["standing"], "evidence": "PRIVATE"}}
    requests = endpoint(monkeypatch, truncated(LOOP), completion(valid))
    reviewer = VisionReviewer("http://vision.test:1234/v1", "qwen4", ())
    result = observe(reviewer, b"PRIVATE", ["pose"])
    assert result["pose"].seen == ("standing",)
    first, second = requests
    content = second["messages"][0]["content"]
    extra = "List each choice at most once. "
    assert content[1]["text"].count(extra) == 1
    content[1]["text"] = content[1]["text"].replace(extra, "")
    assert first == second and first["max_tokens"] == 2000
    log = log_path.read_text(encoding="utf-8")
    for secret in ("PRIVATE", "UFJJVkFURQ==", "standing", "Inspect", "test-only", "vision.test"):
        assert secret not in log
    failed, recovered = map(json.loads, log.splitlines())
    assert failed["id"] == recovered["id"]
    assert (failed["event"], failed["attempt"]) == ("failed", 1)
    assert failed["operation"] == "observation" and failed["model"] == "qwen4"
    assert failed["finish_reason"] == "length" and failed["http_status"] == 200
    assert failed["completion_tokens"] == failed["max_tokens"] == 2000
    assert failed["prompt_tokens"] == 449
    assert failed["repeat_chars"] == 10 and failed["repeats"] == 200
    assert (recovered["event"], recovered["attempt"]) == ("recovered", 2)
    assert recovered["finish_reason"] == "stop"


@pytest.mark.parametrize("again", [truncated(LOOP), completion({}), Reply({}, 503)])
def test_consensus_retry_must_pass_validation_and_cannot_recurse(
    monkeypatch: pytest.MonkeyPatch, log_path: Path, again: Reply,
) -> None:
    requests = endpoint(monkeypatch, truncated(LOOP), again)
    reviewer = VisionReviewer("http://vision.test:1234/v1", "test", ())
    with pytest.raises(ReviewError, match="retry=1") as exc:
        observe(reviewer, b"jpeg", ["pose"])
    assert len(requests) == 2
    first, second = map(json.loads, log_path.read_text(encoding="utf-8").splitlines())
    assert first["id"] == second["id"] and second["id"] in str(exc.value)
    assert first["event"] == second["event"] == "failed"


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (truncated("ordinary long completion " + str(list(range(500)))), "finish_reason=length"),
        (truncated("abc" * 20), "finish_reason=length"),
        (truncated(LOOP, "content_filter"), "finish_reason=content_filter"),
        (truncated(LOOP, "PRIVATE"), "finish_reason=unknown"),
        (truncated(LOOP, "stop"), "JSONDecodeError"),
        (Reply({"error": "PRIVATE"}, 503), "HTTP 503"),
        (Reply({"choices": []}), "IndexError"),
    ],
)
def test_unrelated_failures_do_not_trigger_a_loop_retry(
    monkeypatch: pytest.MonkeyPatch, log_path: Path, reply: Reply, expected: str,
) -> None:
    requests = endpoint(monkeypatch, reply)
    reviewer = VisionReviewer("http://vision.test:1234/v1", "test", ())
    with pytest.raises(ReviewError) as exc:
        observe(reviewer, b"jpeg", ["pose"])
    assert len(requests) == 1 and expected in str(exc.value)
    log = log_path.read_text(encoding="utf-8")
    assert "PRIVATE" not in log + str(exc.value)
    assert json.loads(log)["id"] in str(exc.value)


@pytest.mark.parametrize("name", ["rendering", "remove_ids", "removals"])
def test_other_review_requests_report_the_loop_without_retrying(
    monkeypatch: pytest.MonkeyPatch, name: str,
) -> None:
    requests = endpoint(monkeypatch, truncated(LOOP))
    reviewer = VisionReviewer("http://vision.test:1234/v1", "test", ())
    with pytest.raises(ReviewError, match=r"finish_reason=length.*loop=10x200"):
        reviewer.request_object("url", "prompt", name, {})
    assert len(requests) == 1


def test_timeout_reports_the_stage_without_echoing_exception_text(
    monkeypatch: pytest.MonkeyPatch, log_path: Path,
) -> None:
    def timeout(*args: object, **kwargs: object) -> None:
        raise TimeoutError("PRIVATE")

    monkeypatch.setattr(http.client.HTTPConnection, "request", timeout)
    reviewer = VisionReviewer("http://vision.test:1234/v1", "test", ())
    with pytest.raises(ReviewError, match="TimeoutError") as exc:
        observe(reviewer, b"jpeg", ["pose"])
    log = log_path.read_text(encoding="utf-8")
    assert "PRIVATE" not in log + str(exc.value)
    failure = json.loads(log)
    assert failure["error_type"] == "TimeoutError" and failure["stage"] == "request"
    assert failure["http_status"] is None


def test_retry_survives_unwritable_log_and_rejected_schema(
    monkeypatch: pytest.MonkeyPatch, log_path: Path,
) -> None:
    log_path.mkdir(parents=True)
    requests = endpoint(
        monkeypatch, Reply({"error": "unsupported response_format"}, 400),
        truncated(LOOP), completion({"pose": {"seen": ["standing"], "evidence": "ok"}}),
    )
    reviewer = VisionReviewer("http://vision.test:1234/v1", "test", ())
    assert observe(reviewer, b"jpeg", ["pose"])["pose"].seen == ("standing",)
    assert len(requests) == 3
    for request in requests[1:]:
        assert "response_format" not in request
        assert request["messages"][0]["content"][1]["text"].count("Required JSON schema") == 1


def test_two_pass_review_uses_same_image_and_only_approved_removals(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    log_path: Path,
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
    assert not log_path.exists()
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


def test_option_rejections_without_parameter_names(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = endpoint(
        monkeypatch,
        Reply({"error": {"message": "only text output is supported"}}, 400),
        Reply({"error": {"message": "unknown reasoning effort"}}, 400),
        completion({"ok": True}),
        completion({"ok": True}),
    )
    reviewer = VisionReviewer("http://vision.test:1234/v1", "Qwen4-35B-A3B", ())
    for _ in range(2):
        assert reviewer.request_object("url", "prompt", "check", {}) == {"ok": True}
    first, second, third, cached = requests
    assert "response_format" in first and "reasoning_effort" in first
    assert "response_format" not in second and "reasoning_effort" in second
    assert "response_format" not in third and "reasoning_effort" not in third
    assert third == cached
    assert third["messages"][0]["content"][1]["text"] == "prompt\nRequired JSON schema: {}"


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
