from __future__ import annotations

import base64
import io

import pytest
from PIL import Image

from nekotagger.rendering import STYLE_TAGS, StyleMode, StyleObservation, observe_style
from nekotagger.vision_review import ReviewError, VisionReviewer


def test_style_input_and_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    prompts = []

    def request(self, url, prompt, name, schema, *, options):
        prompts.append(prompt)
        assert name == "rendering"
        assert schema["required"] == ["style", "evidence"]
        assert schema["properties"]["style"]["enum"] == [*STYLE_TAGS, "other"]
        assert options == {"seed": 42, "max_tokens": 512}
        assert url.startswith("data:image/jpeg;base64,")
        with Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))) as jpeg:
            assert jpeg.size == (768, 384)
            assert "comment" not in jpeg.info and "exif" not in jpeg.info
        return {"style": "watercolor_effect", "evidence": "  色がにじんでいる。 "}

    monkeypatch.setattr(VisionReviewer, "request_object", request)
    reviewer = VisionReviewer("http://localhost/v1", "test", ())
    with Image.new("RGB", (1536, 768)) as im:
        im.info["comment"] = b"metadata"
        for mode in StyleMode:
            assert observe_style(reviewer, im, mode) == StyleObservation(
                "watercolor_effect", "色がにじんでいる。"
            )
    assert "thumbnail size" in prompts[0] and "thumbnail size" not in prompts[1]
    assert all(p.index("watercolor_effect") < p.index("anime_coloring") for p in prompts)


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
