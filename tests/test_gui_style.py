"""Rendering checks use an independent request and never replace a saved caption."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from threading import Event
from time import monotonic

import pytest
from PIL import Image

from nekotagger.consensus import MODELS, TaggingMode, Vote, make_plan
from nekotagger.gui_project import Project
from nekotagger.gui_state import AnalysisSettings, StyleReview, read_row
from nekotagger.gui_workers import Background
from nekotagger.output import OutputJob
from nekotagger.rendering import STYLE_TAGS, StyleMode, StyleObservation, StyleProfile
from nekotagger.types import TagPrediction
from nekotagger.vision_review import ReviewError, VisionReviewer

SETTINGS = AnalysisSettings(review_url="http://localhost/v1", review_model="test")


@pytest.fixture
def window(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from nekotagger.gui_window import MainWindow

    app = QApplication.instance() or QApplication([])
    ui = MainWindow(settings=SETTINGS)
    monkeypatch.setattr(ui, "_confirm_discard", lambda: True)
    ui.show()
    try:
        yield ui
    finally:
        ui.close()
        app.processEvents()


def wait(condition):
    from PySide6.QtTest import QTest

    deadline = monotonic() + 6
    while not condition():
        assert monotonic() < deadline
        QTest.qWait(15)


def image(root: Path, name: str, caption: str | None = None):
    source, target = root / f"{name}.png", root / f"{name}.txt"
    Image.new("RGB", (40, 25)).save(source)
    if caption is not None:
        target.write_text(caption, encoding="utf-8")
    return read_row(OutputJob(source, target), root)


def test_style_settings(window, tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QMessageBox

    from nekotagger.gui_settings import (
        SettingsDialog,
        load_inference_settings,
        save_inference_settings,
    )

    path = str(tmp_path / "config.ini")
    store = QSettings(path, QSettings.Format.IniFormat)
    assert load_inference_settings(store) == AnalysisSettings()
    messages = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: messages.append(args[-1]))
    dialog = SettingsDialog(AnalysisSettings(), window)
    assert not dialog.auto_style.isChecked()
    assert not dialog.auto_accept_style.isChecked() and not dialog.auto_accept_style.isEnabled()
    dialog.auto_style.setChecked(True)
    assert dialog.auto_accept_style.isEnabled() and not dialog.auto_accept_style.isChecked()
    dialog._apply()
    assert len(messages) == 1 and not dialog.result()
    dialog.url.setText(SETTINGS.review_url)
    assert "768px" in dialog.style_profile.currentText()
    dialog.review_model.setText("qwen4-35b-a3b")
    assert "512px" in dialog.style_profile.currentText()
    assert dialog.style_profile.currentData() == StyleProfile.AUTO.value
    dialog.review_model.setText(SETTINGS.review_model)
    assert "768px" in dialog.style_profile.currentText()
    dialog.style_profile.setCurrentIndex(dialog.style_profile.findData(StyleProfile.QWEN4.value))
    dialog.style_mode.setCurrentIndex(1)
    for check in dialog.style_tags.values():
        check.setChecked(False)
    dialog._apply()
    assert len(messages) == 2 and not dialog.result()
    dialog.style_tags["draft"].setChecked(True)
    dialog._apply()
    expected = replace(
        SETTINGS, variant="v1.1", auto_style=True,
        style_profile=StyleProfile.QWEN4,
        style_mode=StyleMode.PRIORITY, style_tags=frozenset({"draft"}),
    )
    assert dialog.settings == expected
    assert save_inference_settings(store, expected)
    assert load_inference_settings(QSettings(path, QSettings.Format.IniFormat)) == expected
    dialog = SettingsDialog(expected, window)
    dialog.auto_accept_style.setChecked(True)
    dialog.auto_style.setChecked(False)
    assert not dialog.auto_accept_style.isEnabled()
    dialog.auto_style.setChecked(True)
    assert dialog.auto_accept_style.isChecked()
    dialog._apply()
    assert dialog.settings == replace(expected, auto_accept_style=True)
    assert save_inference_settings(store, dialog.settings)
    assert load_inference_settings(QSettings(path, QSettings.Format.IniFormat)) == dialog.settings
    store.remove("inference/auto_accept_style")
    assert load_inference_settings(store) == expected
    store.setValue("inference/style_profile", "unknown")
    assert load_inference_settings(store) == replace(expected, style_profile=StyleProfile.AUTO)


def test_style_profile_override_and_auto_share_the_manual_action(window, tmp_path, monkeypatch):
    image(tmp_path, "a", "original")
    calls = []

    def request(self, url, prompt, name, *args, **kwargs):
        calls.append((self.model, "rules out lineart" in prompt))
        return {"style": "draft", "evidence": "背景は白地に細い線のみ。"}

    monkeypatch.setattr(VisionReviewer, "request_object", request)
    window.open_folder(tmp_path)
    wait(lambda: not window.scanning)
    row = window.model.rows[0]
    for model, profile in (
        ("alias", StyleProfile.QWEN4),
        ("qwen4-35b-a3b", StyleProfile.STANDARD),
        ("qwen4-35b-a3b", StyleProfile.AUTO),
    ):
        window.settings = replace(SETTINGS, review_model=model, style_profile=profile)
        window.style_action.trigger()
        wait(lambda: not row.busy)
        assert row.pending_style() == "draft" and row.draft == ("original",)
    assert calls == [("alias", True), ("qwen4-35b-a3b", False), ("qwen4-35b-a3b", True)]


def test_manual_supplement_keeps_drafts_and_review(window, tmp_path, monkeypatch):
    from nekotagger.gui_table import CHIPS_ROLE, REVIEW

    image(tmp_path, "a", "Blue Eyes, watercolor (medium)")
    image(tmp_path, "b", "Anime Coloring, tag")
    image(tmp_path, "c", "")
    replies = iter(["anime_coloring", "anime_coloring", "other"])
    calls = []

    def request(self, url, prompt, name, *args, **kwargs):
        calls.append(name)
        return {"style": next(replies), "evidence": "明瞭な影"}

    monkeypatch.setattr(VisionReviewer, "request_object", request)
    monkeypatch.setattr(Background, "analyze", lambda *args: pytest.fail("unexpected retag"))
    window.open_folder(tmp_path)
    wait(lambda: not window.scanning)
    a, b, c = window.model.rows
    a.proposals = {"blue_eyes": "確認"}
    a.review = "done"
    window._commit_edits({0: (*a.draft, "manual")})
    before = a.draft
    window.view.selectAll()
    window.style_action.trigger()
    wait(lambda: all(row.style and row.style.stage == "done" for row in (a, b, c)))
    assert calls == ["rendering"] * 3
    assert not b.pending_style() and not c.pending_style()
    assert a.draft == before and b.draft == b.saved_tags and c.draft == ()
    assert a.pending_style() == "anime coloring"
    assert a.pending_proposals() == [("blue_eyes", "確認")]
    assert window.model.index(0, REVIEW).data(CHIPS_ROLE) == ["+ anime coloring", "- blue_eyes"]
    window.filter_box.setCurrentIndex(4)
    assert window.filtered.rowCount() == 1
    window.view.setCurrentIndex(window.filtered.index(0, 2))
    editor = window.style_editor
    assert "watercolor (medium)" in editor.summary.text()
    assert editor.evidence.text() == "明瞭な影"
    editor.skip.click()
    assert not a.pending_style() and a.draft == before
    window.undo_button.click()
    assert a.pending_style() and window.filtered.rowCount() == 1
    window.filter_box.setCurrentIndex(0)
    window.view.setCurrentIndex(window.filtered.index(0, 2))
    editor.add.click()
    assert a.draft == (*before, "anime coloring")
    assert not a.pending_style()
    window.undo_button.click()
    assert a.draft == before and a.pending_style()
    editor.add.click()
    assert a.job.target.read_text() == "Blue Eyes, watercolor (medium)"
    window.save_button.click()
    wait(lambda: not window.saving)
    assert a.job.target.read_text() == "Blue Eyes, watercolor (medium), manual, anime coloring\n"


def test_undo_keeps_independent_review_decisions(window, tmp_path, monkeypatch):
    image(tmp_path, "a", "sky")
    monkeypatch.setattr(
        VisionReviewer, "request_object",
        lambda *args, **kwargs: {"style": "draft", "evidence": "線"},
    )
    monkeypatch.setattr(Background, "review", lambda *args: None)
    window.open_folder(tmp_path)
    wait(lambda: not window.scanning)
    row = window.model.rows[0]
    row.proposals = {"sky": "確認"}
    window._rows_changed({0})
    window.keep.click()
    assert not row.pending_proposals()
    window.style_action.trigger()
    wait(lambda: not row.busy)
    window.undo_button.click()
    assert row.pending_proposals() == [("sky", "確認")]
    assert row.pending_style() == "draft"

    window.style_editor.skip.click()
    assert not row.pending_style()
    window.review_action.trigger()
    assert row.review == "queued"
    window.undo_button.click()
    assert row.pending_style() == "draft"
    assert not row.pending_proposals()


@pytest.mark.parametrize("mode", list(TaggingMode))
@pytest.mark.parametrize(
    ("auto_style", "auto_accept"), [(False, True), (True, False), (True, True)],
)
def test_automatic_style_is_independent_of_votes(
    window, tmp_path, monkeypatch, mode, auto_style, auto_accept,
):
    from nekotagger import gui_workers

    image(tmp_path, "a")
    image(tmp_path, "b", "original")
    calls = []

    class FakeTagger:
        active_device = "cpu"
        default_max_tags = 50
        default_threshold = 0.5

        def predict_batch(self, *args, **kwargs):
            return [[TagPrediction("sky", 0.95)]]

    class FakeEngine:
        models = ()

        def __init__(self, device, vision):
            assert vision == (mode == TaggingMode.CONSENSUS)

        def prepare(self, images, excluded):
            assert not excluded
            votes = {"sky": [Vote(model, 0.95, 0.5, True) for model in MODELS]}
            if mode == TaggingMode.CONSENSUS:
                votes["window"] = [Vote(MODELS[0], 0.99, 0.5, True)]
            return [make_plan(votes, vision=mode == TaggingMode.CONSENSUS)]

    def request(self, url, prompt, name, *args, **kwargs):
        calls.append((name, "rules out lineart" in prompt))
        if name == "observation":
            return {"objects": {"seen": ["none"], "evidence": "窓は見えない。"}}
        return {"style": "graphite_(medium)", "evidence": "鉛筆の線"}

    monkeypatch.setattr(Background, "_load_tagger", lambda *args: FakeTagger())
    monkeypatch.setattr(gui_workers, "reviewable_tags", lambda *args: frozenset())
    monkeypatch.setattr(gui_workers, "ConsensusEngine", FakeEngine)
    monkeypatch.setattr(VisionReviewer, "request_object", request)
    window.settings = replace(
        SETTINGS, mode=mode, keep_underscores=True, review_model="qwen4-35b-a3b",
        auto_style=auto_style, auto_accept_style=auto_accept,
    )
    window.open_folder(tmp_path)
    wait(lambda: window.model.rows and not window.model.rows[0].busy)
    a, b = window.model.rows
    expected = [("observation", False)] if mode == TaggingMode.CONSENSUS else []
    if not auto_style:
        assert calls == expected and a.style is None and a.draft == ("sky",)
        window.style_action.trigger()
        wait(lambda: not a.busy)
        assert calls == [*expected, ("rendering", True)]
        assert a.draft == ("sky",) and a.pending_style() == "graphite_(medium)"
        return
    assert calls == [*expected, ("rendering", True)]
    assert not window.use_predictions.isVisible()
    if auto_accept:
        assert a.draft == a.predicted_names() == ("sky", "graphite_(medium)")
        assert not a.pending_style()
    else:
        assert a.draft == a.predicted_names() == ("sky",)
        assert a.pending_style() == "graphite_(medium)"
        window.save_button.click()
        wait(lambda: not window.saving)
        assert a.job.target.read_text(encoding="utf-8") == "sky\n"
        window.filter_box.setCurrentIndex(4)
        assert window.filtered.rowCount() == 1
        window.view.setCurrentIndex(window.filtered.index(0, 2))
        assert window.style_editor.evidence.text() == "鉛筆の線"
        window.style_editor.add.click()
        assert a.draft == ("sky", "graphite_(medium)") and not a.pending_style()
        assert window.filtered.rowCount() == 0
        window.filter_box.setCurrentIndex(0)
    assert b.draft == ("original",) and b.style is None
    window._request_analysis([1])
    wait(lambda: not b.busy)
    assert b.draft == ("original",) and b.pending_style() == "graphite_(medium)"


def test_retry_style_and_preserve_concurrent_edit(window, tmp_path, monkeypatch):
    image(tmp_path, "a", "original")
    release = Event()
    calls = []

    def request(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise ReviewError("offline")
        assert release.wait(5)
        return {"style": "draft", "evidence": "遠近の線"}

    monkeypatch.setattr(VisionReviewer, "request_object", request)
    window.open_folder(tmp_path)
    wait(lambda: not window.scanning)
    row = window.model.rows[0]
    window.style_action.trigger()
    wait(lambda: row.style and row.style.stage == "failed")
    assert row.draft == ("original",) and "offline" in window.style_editor.evidence.text()
    window.style_editor.again.click()
    wait(lambda: row.style.stage == "running")
    window._commit_edits({0: ("manual",)})
    release.set()
    wait(lambda: not row.busy)
    assert row.draft == ("manual",) and row.pending_style() == "draft"
    assert len(calls) == 2 and row.review == "idle"


def test_style_project_and_legacy_rows(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    settings = replace(
        SETTINGS, style_tags=frozenset({"draft"}), style_profile=StyleProfile.QWEN4,
        auto_style=True, auto_accept_style=True,
    )
    rows = [image(tmp_path, str(i), "tag") for i in range(4)]
    rows[0].style = StyleReview(settings, stage="running")
    rows[1].style = StyleReview(settings)
    rows[1].finish_style(StyleObservation("draft", "線"), saving=False)
    rows[3].style = StyleReview(replace(settings, review_url="http://different/v1"))
    path = tmp_path / "test.nekotagger"
    project = Project.connect(path, create=True)
    try:
        project.write(tmp_path, tmp_path, False, settings, 0, rows, range(len(rows)))
        assert project.read().rows == rows
        assert project.read().settings == settings
        info = json.loads(project.db.execute("SELECT info FROM project").fetchone()[0])
        del info["settings"]["style_profile"]
        del info["settings"]["auto_accept_style"]
        old = json.loads(project.db.execute("SELECT state FROM images WHERE id=1").fetchone()[0])
        del old["style"]["settings"]["style_profile"]
        del old["style"]["settings"]["auto_accept_style"]
        raw = json.loads(project.db.execute("SELECT state FROM images WHERE id=2").fetchone()[0])
        del raw["style"]
        with project.db:
            project.db.execute("UPDATE project SET info=?", (json.dumps(info),))
            project.db.execute("UPDATE images SET state=? WHERE id=1", (json.dumps(old),))
            project.db.execute("UPDATE images SET state=? WHERE id=2", (json.dumps(raw),))
    finally:
        project.close()
    calls = []
    monkeypatch.setattr(Background, "check_style", lambda self, *args: calls.append(args))
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.No)
    window.open_project(path)
    assert window.settings.style_profile == StyleProfile.AUTO
    assert window.settings.auto_style and not window.settings.auto_accept_style
    assert not window.model.rows[1].style.settings.auto_accept_style
    assert window.model.rows[1].style.settings.style_profile == StyleProfile.AUTO
    assert len(calls) == 1 and calls[0][1].index == 0 and calls[0][2] == settings
    assert window.model.rows[1].pending_style() == "draft"
    assert window.model.rows[2].style is None
    assert window.model.rows[3].style.stage == "failed"
    assert "接続先" in window.model.rows[3].style.error


def test_style_after_consensus_only_once(window, tmp_path, monkeypatch):
    from nekotagger.consensus import Observation, resolve
    from nekotagger.gui_workers import ConsensusUpdate, ImageTask

    image(tmp_path, "a", "edited")
    window.open_folder(tmp_path)
    wait(lambda: not window.scanning)
    settings = replace(SETTINGS, auto_style=True, mode=TaggingMode.CONSENSUS)
    plan = make_plan({"window": [Vote(MODELS[0], 0.99, 0.5, True)]}, vision=True)
    task = ImageTask(0, 0, tmp_path / "a.png")
    calls = []
    monkeypatch.setattr(Background, "check_style", lambda self, *args: calls.append(args))
    window.background.results.put(ConsensusUpdate(window.folder, task, plan, settings, jpeg=b"img"))
    window._poll()
    assert not calls and window.model.rows[0].review == "running"
    decision = resolve(plan, {"objects": Observation(("window",), "窓")}, None)
    window.background.results.put(ConsensusUpdate(window.folder, task, plan, settings, decision))
    window._poll()
    assert calls == [(window.folder, task, settings)]
    assert window.model.rows[0].draft == ("edited",)


@pytest.mark.parametrize(
    ("base", "draft", "disabled", "pending"),
    [
        ("lineart", "lineart", False, "anime coloring"),
        ("sky", "manual", False, "anime coloring"),
        ("sky", "sky", True, None),
    ],
)
def test_automatic_exceptions(tmp_path, base, draft, disabled, pending):
    row = image(tmp_path, "example")
    row.predictions = (TagPrediction(base, 0.9),)
    row.draft = (draft,)
    enabled = frozenset(STYLE_TAGS) - ({"anime_coloring"} if disabled else set())
    row.style = StyleReview(replace(SETTINGS, style_tags=enabled), auto_add=True)
    row.finish_style(StyleObservation("anime_coloring", "セル影"), saving=False)
    assert row.pending_style() == pending
    assert row.draft == (draft,)
