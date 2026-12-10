from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from nekotagger import cli
from nekotagger.errors import ModelError
from nekotagger.taggers import pixai_v1
from nekotagger.vision_review import reviewable_tags


@pytest.fixture
def config(tmp_path: Path) -> Path:
    data = {
        "img_size": 8,
        "num_classes": 6,
        "tags": ["solo", "alice", "original", "some_artist", "highres", "rating:g"],
        "tags_split": [
            [c, 1] for c in ("general", "character", "copyright", "style", "meta", "rating")
        ],
        "category_best_threshold": {
            "general": 0.17,
            "style": 0.15,
            "character": 0.27,
            "copyright": 0.24,
            "meta": 0.17,
            "rating": 0.41,
        },
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_preprocess_composites_on_white_and_centers_with_black_padding() -> None:
    source = Image.new("RGBA", (3, 2), (255, 0, 0, 128))
    pixels = pixai_v1.preprocess_image(source, 7)
    assert pixels.shape == (3, 7, 7) and pixels.dtype == np.float32
    np.testing.assert_equal(pixels[:, :1], -1)
    np.testing.assert_equal(pixels[:, 5:], -1)
    np.testing.assert_equal(pixels[0, 1:5], 1)
    np.testing.assert_allclose(pixels[1:, 1:5], 127 / 127.5 - 1, atol=1e-7)


def test_preprocess_preserves_fractional_bilinear_samples() -> None:
    source = Image.new("RGB", (2, 1), "black")
    source.putpixel((1, 0), (255, 0, 0))
    pixels = pixai_v1.preprocess_image(source, 4)
    np.testing.assert_allclose(pixels[0, 1], [-1.0, -0.5, 0.5, 1.0])
    np.testing.assert_equal(pixels[1:], -1.0)


def test_metadata_rejects_misaligned_category_counts(config: Path) -> None:
    data = json.loads(config.read_text(encoding="utf-8"))
    data["tags_split"][0][1] = 2
    config.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ModelError, match="category counts"):
        pixai_v1._load_metadata(config)


@pytest.fixture
def session(config: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Session:
        def get_inputs(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name="pixel_values", shape=[1, 3, 8, 8])]

        def get_outputs(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name="probs", shape=[1, 6])]

        def run(self, outputs: list[str], feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            assert outputs == ["probs"]
            pixels = feed["pixel_values"]
            assert pixels.shape == (1, 3, 8, 8)
            general = 0.25 if pixels[0, 0, 4, 4] > 0 else 0.75
            return [np.array([[general, 0.26, 0.23, 0.25, 0.17, 0.40]], dtype=np.float32)]

    monkeypatch.setattr(pixai_v1, "model_file", lambda repo, rev, name: config)
    monkeypatch.setattr(pixai_v1, "create_session", lambda model, device: (Session(), device))


def test_fixed_batch_keeps_image_order_and_uses_category_thresholds(session: None) -> None:
    tagger = pixai_v1.PixAITagger(device="cpu")
    images = [Image.new("RGB", (8, 8), color) for color in ("white", "black")]
    rows = tagger.predict_batch(images, threshold=None, max_tags=None)
    assert [[p.name for p in row] for row in rows] == [["solo", "some_artist"]] * 2
    assert [row[0].confidence for row in rows] == [0.25, 0.75]
    assert reviewable_tags(tagger, None) == {"solo"}
    assert tagger.tags_in_categories({"style", "rating"}) == {"some_artist", "rating:g"}


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ([], "solo, some artist"),
        (["--exclude-category", "style"], "solo"),
        (["--threshold", "0.2", "--exclude-named"], "rating:g, solo"),
        (["--threshold", "0.2", "--exclude-category", "rating", "--max-tags", "1"], "alice"),
        (["--threshold", "0.2", "--exclude-tag", "rating_general", "--max-tags", "1"], "alice"),
        (["--threshold", "0"], "rating:g, alice, solo, some artist, original, highres"),
    ],
)
def test_cli_threshold_and_filtering(
    session: None,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    options: list[str],
    expected: str,
) -> None:
    image = tmp_path / "image.png"
    Image.new("RGB", (3, 3), "white").save(image)
    assert cli.main([str(image), "--tagger", "pixai-v1", *options]) == 0
    assert capsys.readouterr().out.strip() == expected
