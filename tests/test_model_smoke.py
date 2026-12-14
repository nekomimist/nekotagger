from __future__ import annotations

import os

import pytest
from PIL import Image

from nekotagger.taggers.camie_v2 import CamieV2Tagger
from nekotagger.taggers.oppai_oracle import OppaiOracleTagger
from nekotagger.taggers.pixai_v1 import PixAITagger


@pytest.mark.model
@pytest.mark.parametrize("variant", ["v1.1", "v1"])
def test_real_model_smoke(variant: str) -> None:
    device = os.environ.get("NEKOTAGGER_TEST_DEVICE", "cpu")
    tagger = OppaiOracleTagger(variant=variant, device=device)
    tagger.load()
    preview = OppaiOracleTagger(variant=variant)
    preview.load_cached_vocabulary()
    assert preview.vocabulary == tagger.vocabulary
    image = Image.new("RGB", (512, 384), (160, 120, 180))
    predictions = tagger.predict_batch([image], threshold=0.0, max_tags=3)
    assert len(predictions) == 1
    assert len(predictions[0]) == 3
    assert tagger.active_device.startswith(device.split(":", 1)[0])
    if device.startswith("cuda"):
        # ONNX Runtime can replace the session's providers during the first inference.
        assert tagger._session is not None
        assert "CUDAExecutionProvider" in tagger._session.get_providers()


@pytest.mark.model
def test_real_camie_v2_model_smoke() -> None:
    device = os.environ.get("NEKOTAGGER_TEST_DEVICE", "cpu")
    tagger = CamieV2Tagger(device=device)
    tagger.load()
    preview = CamieV2Tagger()
    preview.load_cached_vocabulary()
    assert preview.vocabulary == tagger.vocabulary
    image = Image.new("RGB", (512, 384), (160, 120, 180))
    predictions = tagger.predict_batch([image], threshold=0.0, max_tags=3)
    assert len(predictions) == 1
    assert len(predictions[0]) == 3
    assert tagger.active_device.startswith(device.split(":", 1)[0])


@pytest.mark.model
def test_real_pixai_v1_model_smoke() -> None:
    device = os.environ.get("NEKOTAGGER_TEST_DEVICE", "cpu")
    tagger = PixAITagger(device=device)
    images = [Image.new("RGB", (64, 21), "red"), Image.new("RGBA", (12, 32))]
    predictions = tagger.predict_batch(images, threshold=None, max_tags=3)
    preview = PixAITagger()
    preview.load_cached_vocabulary()
    assert preview.vocabulary == tagger.vocabulary
    assert len(tagger.vocabulary) == 30_877
    assert "rating:g" in tagger.tags_in_categories({"rating"})
    assert len(predictions) == len(images)
    for row in predictions:
        assert 0 < len(row) <= 3
        assert all(0 < tag.confidence <= 1 for tag in row)
        assert row == sorted(row, key=lambda tag: tag.confidence, reverse=True)
    assert tagger.active_device.startswith(device.split(":", 1)[0])
    if device.startswith("cuda"):
        assert tagger._session is not None
        assert "CUDAExecutionProvider" in tagger._session.get_providers()
