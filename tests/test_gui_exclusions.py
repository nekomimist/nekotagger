"""Exercise GUI exclusion choices through prediction, voting, and settings persistence."""

from __future__ import annotations

from dataclasses import replace
from threading import Event

import pytest
from PIL import Image

from nekotagger import consensus, gui_workers
from nekotagger.consensus import TaggingMode
from nekotagger.exclusions import ALL_NAMED
from nekotagger.gui_state import AnalysisSettings
from nekotagger.gui_workers import Background, ConsensusUpdate, Folder, ImageTask, TagResult
from nekotagger.tag_filters import TagCategory
from nekotagger.types import TagPrediction


def test_dialog_exclusions_follow_model_and_round_trip(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QSettings, Qt
    from PySide6.QtWidgets import QApplication, QWidget

    from nekotagger.gui_settings import (
        SettingsDialog,
        load_inference_settings,
        save_inference_settings,
    )

    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    dialog = SettingsDialog(AnalysisSettings(), parent)
    box = dialog.exclusions
    assert not box.categories and not box.tags
    assert not box.checks[TagCategory.STYLE].isEnabled()
    box.named.click()
    assert box.categories == ALL_NAMED
    assert box.cli.text() == "--exclude-named"
    dialog.model.setCurrentText("PixAI Tagger v1.0")
    assert box.checks[TagCategory.STYLE].isEnabled()
    assert not box.checks[TagCategory.ARTIST].isEnabled()
    box.checks[TagCategory.COPYRIGHT].click()
    assert box.named.checkState() == Qt.CheckState.PartiallyChecked
    assert "artist" not in box.cli.text() and "style" in box.cli.text()
    box.named.click()
    assert box.categories == ALL_NAMED
    box.named.click()
    assert not box.categories
    dialog.mode.setCurrentIndex(dialog.mode.findData("majority"))
    assert all(check.isEnabled() for check in box.checks.values())
    box.checks[TagCategory.YEAR].click()
    dialog.mode.setCurrentIndex(dialog.mode.findData("single"))
    assert not box.checks[TagCategory.YEAR].isEnabled() and not box.cli.text()
    box.named.click()
    box.expand.click()
    assert not box.editor.isHidden()
    box.editor.setPlainText(" blue eyes, AI-generated\nblue_eyes\n\n")
    dialog._apply()
    settings = dialog.settings
    assert settings.excluded_categories == ALL_NAMED | {TagCategory.YEAR}
    assert settings.excluded_tags == {"blue_eyes", "ai-generated"}
    path = str(tmp_path / "gui.ini")
    store = QSettings(path, QSettings.Format.IniFormat)
    assert save_inference_settings(store, settings)
    assert load_inference_settings(QSettings(path, QSettings.Format.IniFormat)) == settings
    parent.close()
    app.processEvents()


class Adapter:
    default_threshold = 0.5
    default_max_tags = 1
    active_device = "cpu"

    def __init__(self, name):
        self.name = name
        label = {"oppai-oracle": "rating:general", "camie-v2": "rating_general",
                 "pixai-v1": "rating:g"}[name]
        self.vocabulary = ("kantoku", "blue_eyes", "lineart", label)
        self.artist = "style" if name == "pixai-v1" else "artist"
        self.category_names = {self.artist, "general", "rating", "character", "copyright"}

    def load(self):
        pass

    def tags_in_categories(self, categories):
        assert categories <= self.category_names
        return {"kantoku"} if self.artist in categories else set()

    def predict_batch(self, images, *, threshold, max_tags):
        return [[TagPrediction(t, 0.9) for t in self.vocabulary[:max_tags]] for _ in images]


@pytest.fixture
def run_analysis(tmp_path, monkeypatch):
    def create(name, **kwargs):
        return Adapter(name)

    monkeypatch.setattr(gui_workers, "create_tagger", create)
    monkeypatch.setattr(consensus, "create_tagger", create)
    monkeypatch.setattr(consensus, "reviewable_tags", lambda *args: frozenset())
    src = tmp_path / "sample.png"
    Image.new("RGB", (10, 10)).save(src)
    folder = Folder(tmp_path, tmp_path, False, Event())
    background = Background()

    def run(settings):
        background._analyze(folder, [ImageTask(0, 0, src)], settings)
        return background.results.get(timeout=2)

    try:
        yield run
    finally:
        background.close()


@pytest.mark.parametrize("tagger", ["pixai-v1", "camie-v2"])
def test_single_excludes_before_limit_and_refreshes_on_settings_change(run_analysis, tagger):
    settings = AnalysisSettings(
        tagger=tagger, excluded_categories=ALL_NAMED, excluded_tags=frozenset({"blue_eyes"}),
    )
    result = run_analysis(settings)
    assert isinstance(result, TagResult) and not result.error
    assert result.predictions == (TagPrediction("lineart", 0.9),)
    unfiltered = run_analysis(replace(settings, excluded_categories=frozenset()))
    assert unfiltered.predictions == (TagPrediction("kantoku", 0.9),)


@pytest.mark.parametrize("mode", [TaggingMode.MAJORITY, TaggingMode.CONSENSUS])
def test_style_removes_matching_artist_votes_and_rating_aliases(run_analysis, mode):
    settings = AnalysisSettings(
        mode=mode, excluded_categories=frozenset({TagCategory.STYLE}),
        excluded_tags=frozenset({"blue_eyes", "rating:g"}),
    )
    result = run_analysis(settings)
    assert isinstance(result, ConsensusUpdate) and result.result is not None
    assert set(result.plan.votes) == {"lineart"}
    assert all(ballot.vote is None for ballot in result.plan.rating.ballots)
    assert result.result.names(True) == ("lineart",)
    unfiltered = run_analysis(AnalysisSettings(mode=mode))
    assert len(unfiltered.plan.votes["kantoku"]) == 3
    assert unfiltered.plan.rating.winner == "rating:general"


def test_preview_never_fetches_missing_model_files(monkeypatch):
    pytest.importorskip("PySide6")
    from huggingface_hub.errors import LocalEntryNotFoundError

    from nekotagger.gui_exclusions import _preview
    from nekotagger.taggers import assets

    def missing(*args, **kwargs):
        assert kwargs["local_files_only"] is True
        raise LocalEntryNotFoundError("not cached")

    monkeypatch.setattr(assets, "hf_hub_download", missing)
    with pytest.raises(LocalEntryNotFoundError):
        _preview("pixai-v1", None, ALL_NAMED, frozenset())
