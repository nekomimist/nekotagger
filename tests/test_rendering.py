from __future__ import annotations

import base64
import io

import pytest
from PIL import Image

from nekotagger.rendering import (
    STYLE_TAGS,
    StyleMode,
    StyleObservation,
    StyleProfile,
    observe_style,
)
from nekotagger.vision_review import ReviewError, VisionReviewer


@pytest.mark.parametrize(
    ("model", "profile", "edge"),
    [
        ("thedrummer_artemis-31b-v1.2", StyleProfile.AUTO, 768),
        ("qwen3.8-flash-next-iq3_s", StyleProfile.AUTO, 768),
        ("qwen4-35b-a3b", StyleProfile.AUTO, 512),
        ("Qwen/Qwen4-35B-A3B-Q4_K_M.gguf", StyleProfile.AUTO, 512),
        ("Qwen 4", StyleProfile.AUTO, 512),
        ("Qwen-4B", StyleProfile.AUTO, 768),
        ("qwen40", StyleProfile.AUTO, 768),
        ("my-vision-model", StyleProfile.QWEN4, 512),
        ("qwen4-35b-a3b", StyleProfile.STANDARD, 768),
    ],
)
def test_style_input_and_modes(
    monkeypatch: pytest.MonkeyPatch, model: str, profile: StyleProfile, edge: int,
) -> None:
    prompts = []

    def request(self, url, prompt, name, schema, *, options):
        prompts.append(prompt)
        assert name == "rendering"
        assert schema["required"] == ["style", "evidence"]
        assert schema["properties"]["style"]["enum"] == [*STYLE_TAGS, "other"]
        assert options == {"seed": 42, "max_tokens": 512}
        assert url.startswith("data:image/jpeg;base64,")
        with Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))) as jpeg:
            assert jpeg.size == (edge, edge // 2)
            assert "comment" not in jpeg.info and "exif" not in jpeg.info
        return {"style": "watercolor_effect", "evidence": "  色がにじんでいる。 "}

    monkeypatch.setattr(VisionReviewer, "request_object", request)
    reviewer = VisionReviewer("http://localhost/v1", model, ())
    with Image.new("RGB", (1536, 768)) as im:
        im.info["comment"] = b"metadata"
        for mode in StyleMode:
            assert observe_style(reviewer, im, mode, profile=profile) == StyleObservation(
                "watercolor_effect", "色がにじんでいる。"
            )
    assert "thumbnail size" in prompts[0] and "thumbnail size" not in prompts[1]
    assert all(p.index("watercolor_effect") < p.index("anime_coloring") for p in prompts)
    for prompt in prompts:
        assert ("Faint or colored outlines count" in prompt) == (edge == 512)
        assert ("rules out lineart" in prompt) == (edge == 512)
        assert ("A blank background does not count" in prompt) == (edge == 768)


@pytest.mark.parametrize(
    "response",
    [
        {"style": "unknown", "evidence": "ok"},
        {"style": ["draft"], "evidence": "ok"},
        {"style": "draft", "evidence": "  "},
        {"style": "anime_coloring", "evidence": "ok", "tag": "extra"},
        {"style": "other"},
    ],
)
def test_invalid_style_response(monkeypatch: pytest.MonkeyPatch, response: dict) -> None:
    monkeypatch.setattr(VisionReviewer, "request_object", lambda *a, **kw: response)
    reviewer = VisionReviewer("http://localhost/v1", "test", ())
    with Image.new("RGB", (10, 10)) as im, pytest.raises(ReviewError):
        observe_style(reviewer, im, StyleMode.SELECTIVE)
