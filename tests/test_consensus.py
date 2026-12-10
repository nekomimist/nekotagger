from __future__ import annotations

import io
from base64 import b64decode
from collections.abc import Sequence
from pathlib import Path
from time import monotonic

import pytest
from PIL import Image

from nekotagger import cli, consensus
from nekotagger.consensus import MODELS, Observation, TaggingMode, Vote, make_plan, resolve
from nekotagger.types import TagPrediction
from nekotagger.vision_review import ReviewError, VisionReviewer


@pytest.fixture
def adapters(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    runs: list[str] = []

    class Adapter:
        active_device = "cpu"
        default_max_tags = 1
        default_threshold = 0.5

        def __init__(self, name: str) -> None:
            self.name = name

        def load(self) -> None:
            pass

        def predict_batch(
            self,
            images: Sequence[Image.Image],
            *,
            threshold: float | None,
            max_tags: int | None,
        ) -> list[list[TagPrediction]]:
            assert threshold is None and max_tags is None
            runs.append(self.name)
            tags = ["standing"]
            if self.name in MODELS[:2]:
                tags.append("sitting")
            if self.name == MODELS[0]:
                tags.append("window")
            ratings = {
                MODELS[0]: [("rating:general", 0.99)],
                MODELS[1]: [("rating_sensitive", 0.91), ("rating_general", 0.55)],
                MODELS[2]: [("rating:s", 0.75), ("rating:g", 0.65)],
            }
            predictions = [TagPrediction(t, 0.9) for t in tags]
            predictions.extend(TagPrediction(tag, score) for tag, score in ratings[self.name])
            return [predictions for _ in images]

    monkeypatch.setattr(consensus, "create_tagger", lambda name, **kw: Adapter(name))
    monkeypatch.setattr(
        consensus, "reviewable_tags", lambda *args: {"sitting", "standing", "window"}
    )
    return runs


def response(
    self: object,
    image_url: str,
    prompt: str,
    name: str,
    schema: dict,
    **kwargs: object,
) -> dict:
    with Image.open(io.BytesIO(b64decode(image_url.split(",")[1]))) as im:
        assert im.format == "JPEG" and max(im.size) <= 512
    assert set(schema["required"]) == {"objects", "pose"}
    assert "oppai-oracle" not in prompt
    return {
        "objects": {"seen": ["window"], "evidence": "窓が見える"},
        "pose": {"seen": ["standing"], "evidence": "立っている"},
    }


def test_modes_and_final_cap(
    adapters: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    src = tmp_path / "source.png"
    Image.new("RGB", (690, 512)).save(src)
    monkeypatch.setattr(VisionReviewer, "request_object", response)
    d = [str(src), "--mode", "consensus", "--review-url", "http://test/v1", "--review-model", "vl"]
    assert cli.main(d) == 0
    assert capsys.readouterr().out.strip() == "standing, window, rating:sensitive"
    assert cli.main([*d, "--max-tags", "1"]) == 0
    assert capsys.readouterr().out.strip() == "rating:sensitive"
    majority = [str(src), "--mode", "majority"]
    assert cli.main([*majority, "--exclude-tag", "standing"]) == 0
    assert capsys.readouterr().out.strip() == "sitting, rating:sensitive"
    assert cli.main([*majority, "--exclude-category", "rating", "--max-tags", "1"]) == 0
    assert capsys.readouterr().out.strip() == "standing"
    excluded = tmp_path / "excluded.txt"
    excluded.write_text("rating:s\n", encoding="utf8")
    assert cli.main([*majority, "--exclude-tags-file", str(excluded)]) == 0
    # Two excluded first choices must not turn into two new General votes.
    assert capsys.readouterr().out.strip() == "standing, sitting"
    assert adapters == list(MODELS) * 5


def test_rating_ties_abstentions_and_four_classes() -> None:
    def score(index: int, value: float = 0.9) -> Vote:
        return Vote(MODELS[index], value, 0.5, False)

    for label in ("general", "sensitive", "questionable", "explicit"):
        votes = {f"rating_{label}": [score(1)], f"rating:{label[0]}": [score(2)]}
        plan = make_plan(votes, vision=True)
        result = resolve(plan, {}, 0)
        assert not plan.fields and not result.decisions
        assert result.names(True) == result.names(False) == (f"rating:{label}",)
        assert result.rating.ballots[0].vote is None

    raw = {
        "rating:general": [score(0)],
        "rating_explicit": [score(1)],
        "rating:q": [score(2)],
        "rating:e": [score(2)],
    }
    result = resolve(make_plan(raw, vision=False), {}, 1)
    assert result.names(True) == ()
    assert result.rating.counts == {"rating:general": 1, "rating:explicit": 1}
    assert "同点" in result.rating.ballots[2].abstention
    del raw["rating:e"]
    assert resolve(make_plan(raw, vision=True), {}, 1).rating.winner is None


def test_integrated_edits_on_existing_aliases() -> None:
    from nekotagger.gui_state import edit_tags, replace_rating

    original = ("solo", "rating general", "hat", "rating:s")
    assert replace_rating(original, "rating:explicit") == ("solo", "rating:explicit", "hat")
    assert replace_rating(original, None) == ("solo", "hat")
    assert edit_tags(original, "add", "rating:q", integrated=True) == (
        "solo", "rating:questionable", "hat",
    )
    assert edit_tags(original, "rename", "hat", "rating:g", integrated=True) == (
        "solo", "rating:general",
    )
    assert edit_tags(original, "remove", "rating:g", integrated=True) == ("solo", "hat", "rating:s")


def test_failed_observation_leaves_existing_file(
    adapters: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*args: object, **kwargs: object) -> dict:
        return {"pose": {"seen": [], "evidence": ""}}

    monkeypatch.setattr(VisionReviewer, "request_object", broken)
    Image.new("RGB", (20, 20)).save(tmp_path / "sample.png")
    sidecar = tmp_path / "sample.txt"
    sidecar.write_bytes(b"existing")
    assert (
        cli.main(
            [
                str(tmp_path),
                "--mode",
                "consensus",
                "--review-url",
                "http://test/v1",
                "--review-model",
                "vl",
                "--same-dir",
                "--overwrite",
            ]
        )
        == 1
    )
    assert sidecar.read_bytes() == b"existing"
    assert adapters == list(MODELS)


def test_routing_budget_and_evidence() -> None:
    def votes(models: tuple[str, ...], score: float = 0.9) -> list[Vote]:
        return [Vote(m, score, 0.5, True) for m in models]

    # One basic conflict field funds one D field. A pair-backed print conflict takes priority.
    candidates = {
        "blue_shirt": votes(MODELS[1:]),
        "green_shirt": votes(MODELS),
        "polka_dot": votes(MODELS[:2]),
        "animal_print": votes(MODELS),
        "window": votes(MODELS[:1]),
        "curly_hair": votes(MODELS[:1], 0.85),
        "earrings": votes(MODELS[:1], 0.84),
        "tree": votes(MODELS[-1:], 0.98),
    }
    plan = make_plan(candidates, vision=True)
    assert set(plan.routed) == {"polka_dot", "window", "curly_hair", "earrings"}
    checked = {k: Observation(("unclear",), "不明") for k in plan.fields}
    checked["objects"] = Observation(("window",), "窓が見える")
    result = resolve(plan, checked, None)
    assert set(result.names(True)) == {"green_shirt", "blue_shirt", "animal_print", "window"}
    assert "LLM未照会" in result.decisions["blue_shirt"].explanation()
    assert "不明" in result.decisions["polka_dot"].explanation()
    assert result.decisions["window"].observation == checked["objects"]
    assert not resolve(plan, checked, 1).decisions["window"].accepted


def test_gui_retry_evidence_edit_and_preserve_existing(
    adapters: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QSettings, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QMessageBox

    from nekotagger.gui_settings import load_inference_settings, save_inference_settings
    from nekotagger.gui_window import MainWindow
    from nekotagger.gui_workers import AnalysisSettings

    urls: list[str] = []

    def flaky(self: object, url: str, *args: object, **kwargs: object) -> dict:
        urls.append(url)
        if len(urls) == 1:
            raise ReviewError("offline")
        return response(self, url, *args, **kwargs)

    monkeypatch.setattr(VisionReviewer, "request_object", flaky)
    Image.new("RGB", (64, 32)).save(tmp_path / "sample.png")
    app = QApplication.instance() or QApplication([])
    settings = AnalysisSettings(
        mode=TaggingMode.CONSENSUS,
        review_url="http://test/v1",
        review_model="vl",
    )
    store = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    assert save_inference_settings(store, settings)
    assert load_inference_settings(store) == settings
    window = MainWindow(settings=load_inference_settings(store))
    monkeypatch.setattr(window, "_confirm_discard", lambda: True)

    def until(check) -> None:
        limit = monotonic() + 8
        while not check():
            assert monotonic() < limit
            QTest.qWait(15)

    try:
        window.show()
        window.open_folder(tmp_path)
        until(lambda: window.model.rows and window.model.rows[0].review == "failed")
        row = window.model.rows[0]
        assert row.draft is None and window.retry_review.isVisible()
        window.retry_review.click()
        until(lambda: row.consensus is not None)
        assert urls[0] == urls[1] and adapters == list(MODELS)
        assert row.draft == ("standing", "window", "rating:sensitive")
        rating = window.rating_editor
        assert rating.choice.currentData() == "rating:sensitive"
        assert "Sensitive 2票" in rating.summary.text()
        rating.summary.click()
        assert rating.details.isVisible() and "rating:g 0.650" in rating.details.text()
        index = rating.choice.findData("rating:general")
        rating.choice.setCurrentIndex(index)
        rating.choice.activated.emit(index)
        assert row.draft == ("standing", "window", "rating:general")
        window.undo_button.click()
        assert rating.choice.currentData() == "rating:sensitive"
        editor = window.consensus_editor
        editor.toggle.click()
        editor.held.setCurrentRow(0)
        assert editor.held.currentItem().text() == "sitting"
        assert (
            "oppai-oracle" in editor.held_evidence.text()
            and "立っている" in editor.held_evidence.text()
        )
        editor.add.click()
        assert "sitting" in row.draft
        item = window.saved_list.findItems("window", Qt.MatchFlag.MatchExactly)[0]
        window.saved_list.setCurrentItem(item)
        assert "窓が見える" in editor.evidence.text()
        editor.drop.click()
        assert "window" not in row.draft
        window.undo_button.click()
        assert "window" in row.draft
        window.save_button.click()
        until(lambda: not window.saving)
        original = row.draft
        window.model.selected = {0}
        window._analyze_selected()
        until(lambda: row.consensus is not None)
        assert row.draft == original and window.use_predictions.isVisible()
        assert "外れる 1" in window.use_predictions.text()

        def confirm(dialog: QMessageBox) -> QMessageBox.StandardButton:
            assert "外れるタグ\nsitting" in dialog.detailedText()
            return QMessageBox.StandardButton.Yes

        monkeypatch.setattr(QMessageBox, "exec", confirm)
        window.use_predictions.click()
        assert row.draft == ("standing", "window", "rating:sensitive")
        assert "sitting" in (tmp_path / "sample.txt").read_text(encoding="utf8")
        window.undo_button.click()
        assert row.draft == original

        legacy = tmp_path / "legacy"
        legacy.mkdir()
        Image.new("RGB", (32, 32)).save(legacy / "old.png")
        sidecar = legacy / "old.txt"
        sidecar.write_text("hat, rating general, solo, rating:s\n", encoding="utf8")
        window.open_folder(legacy)
        until(lambda: bool(window.model.rows))
        row = window.model.rows[0]
        assert row.consensus is None and not row.dirty
        assert rating.isVisible() and rating.choice.currentIndex() == -1
        index = rating.choice.findData("rating:sensitive")
        rating.choice.setCurrentIndex(index)
        rating.choice.activated.emit(index)
        assert row.draft == ("hat", "rating:sensitive", "solo")
        window.save_button.click()
        until(lambda: not window.saving)
        assert sidecar.read_text(encoding="utf8") == "hat, rating:sensitive, solo\n"
        rating.choice.setCurrentIndex(0)
        rating.choice.activated.emit(0)
        assert row.draft == ("hat", "solo")
        window.undo_button.click()
        assert rating.choice.currentData() == "rating:sensitive" and not row.dirty
    finally:
        window.close()
        app.processEvents()
