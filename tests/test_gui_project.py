"""Resume at the last committed image, including the exact inputs to outstanding reviews."""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from pathlib import Path
from threading import Event
from time import monotonic

import pytest
from PIL import Image

from nekotagger.consensus import MODELS, Observation, TaggingMode, Vote, make_plan, resolve
from nekotagger.gui_project import Project
from nekotagger.gui_state import AnalysisSettings, read_row
from nekotagger.gui_workers import (
    Background,
    ConsensusUpdate,
    Folder,
    ImageTask,
    ReviewResult,
    TagResult,
)
from nekotagger.output import OutputJob
from nekotagger.tag_filters import TagCategory
from nekotagger.types import TagPrediction


def add_images(folder: Path, number: int) -> None:
    for i in range(number):
        Image.new("RGB", (8, 8)).save(folder / f"{i}.png")
        (folder / f"{i}.txt").write_bytes(b"original\n")


def test_project_transactions_and_exclusive_access(tmp_path: Path) -> None:
    add_images(tmp_path, 1)
    job = OutputJob(tmp_path / "0.png", tmp_path / "0.txt")
    row = read_row(job, tmp_path)
    path = tmp_path / "test.nekotagger"
    project = Project.connect(path, create=True)
    try:
        project.write(tmp_path, tmp_path, False, AnalysisSettings(), 0, [row], [0])
        assert project.read().rows == [row]
        with pytest.raises(sqlite3.OperationalError):
            Project.connect(path)
        row.draft = ("new",)
        with pytest.raises(IndexError):
            project.write(tmp_path, tmp_path, False, AnalysisSettings(), None, [row], [0, 1])
        assert project.read().rows[0].draft == ("original",)
        assert project.read().focus == 0
    finally:
        project.close()


def test_project_restores_three_completed_and_resumes_only_seven(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from nekotagger.gui_window import MainWindow

    app = QApplication.instance() or QApplication([])
    settings = AnalysisSettings(
        mode=TaggingMode.CONSENSUS,
        review_url="http://localhost/v1",
        review_model="test",
        keep_underscores=True,
        excluded_categories=frozenset({TagCategory.ARTIST, TagCategory.STYLE}),
        excluded_tags=frozenset({"watermark"}),
    )
    submitted = []
    resumed = []
    monkeypatch.setattr(Background, "analyze", lambda self, *args: submitted.append(args))
    monkeypatch.setattr(Background, "review_consensus", lambda self, *args: resumed.append(args))
    add_images(tmp_path, 10)
    path = tmp_path / "work.nekotagger"
    window = MainWindow(settings=settings)
    plan = make_plan(
        {
            "window": [Vote(MODELS[0], 0.9, 0.5, True)],
            "rating:s": [Vote(MODELS[2], 0.8, 0.41, False)],
            "rating_sensitive": [Vote(MODELS[1], 0.8, 0.492, False)],
        },
        vision=True,
    )
    decision = resolve(plan, {"objects": Observation(("window",), "窓が見える")}, None)
    try:
        window.open_folder(tmp_path)
        deadline = monotonic() + 5
        while window.scanning:
            assert monotonic() < deadline
            QTest.qWait(10)
        window._request_analysis(list(range(10)))
        folder, tasks, original_settings = submitted.pop()
        window.create_project(path)
        for task in tasks:
            window.background.results.put(
                ConsensusUpdate(
                    folder, task, plan, original_settings, jpeg=b"snapshot" + bytes([task.index])
                )
            )
            if task.index < 3:
                window.background.results.put(
                    ConsensusUpdate(folder, task, plan, settings, decision)
                )
        window._poll()
        window._commit_edits({0: ("manual",), 4: ("edited_while_waiting",)})
        window.view.setCurrentIndex(window.filtered.index(4, 2))
    finally:
        window.close()
    assert (tmp_path / "4.txt").read_bytes() == b"original\n"
    window = MainWindow(settings=replace(settings, review_model="other-model"))
    try:
        window.open_project(path)
        assert window.settings == settings
        assert window.model.rows[5].task_settings == settings
        assert window._focused() == 4
        assert not submitted
        assert [task.index for _, task, *_ in resumed] == list(range(3, 10))
        assert window.model.rows[0].consensus == decision
        assert window.model.rows[0].draft == ("manual",)
        for folder, task, restored_plan, saved_settings, jpeg in resumed:
            assert restored_plan == plan and saved_settings == settings
            assert jpeg == b"snapshot" + bytes([task.index])
            window.background.results.put(ConsensusUpdate(folder, task, plan, settings, decision))
        window._poll()
        assert window.model.rows[4].draft == ("edited_while_waiting",)
        assert all(row.consensus == decision for row in window.model.rows)
    finally:
        window.close()
        app.processEvents()


def test_review_inputs_failures_and_external_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QMessageBox

    from nekotagger.gui_window import MainWindow

    app = QApplication.instance() or QApplication([])
    settings = AnalysisSettings(review_url="http://localhost/v1", review_model="vision")
    add_images(tmp_path, 7)
    rows = [
        read_row(OutputJob(tmp_path / f"{i}.png", tmp_path / f"{i}.txt"), tmp_path)
        for i in range(7)
    ]
    for row in rows:
        row.task_settings = settings
        row.review = "queued"
        row.review_tags = ("original",)
        row.draft = ("hand_edit",)
    rows[0].review = "done"
    rows[0].proposals = {"hat": "見えない", "tree": "木がない"}
    rows[0].dismissed = frozenset({"tree"})
    rows[1].review = "failed"
    rows[1].review_error = "offline"
    MainWindow._tag_done(
        rows[2],
        TagResult(
            # The tagger already completed before its automatic deletion review.
            Folder(tmp_path, tmp_path, False, Event()),
            ImageTask(2, 0, rows[2].job.source),
            (TagPrediction("cap", 0.81),),
            settings,
            eligible=frozenset({"cap"}),
        ),
    )
    rows[5].tagger, rows[5].review = "queued", "idle"
    path = tmp_path / "session.nekotagger"
    project = Project.connect(path, create=True)
    project.write(tmp_path, tmp_path, False, settings, 3, rows, range(7))
    project.close()
    rows[3].job.target.write_bytes(b"external\n")
    Image.new("RGB", (99, 99)).save(rows[6].job.source)
    calls, tagging = [], []

    def review_drafts(self, folder, tasks, config):
        calls.extend((folder, task, tags, config, None) for task, tags in tasks)

    monkeypatch.setattr(Background, "review", review_drafts)
    monkeypatch.setattr(Background, "review_tags", lambda self, *args: calls.append(args))
    monkeypatch.setattr(Background, "analyze", lambda self, *args: tagging.append(args))
    window = MainWindow(settings=settings)
    try:
        window.open_project(path)
        assert window.model.rows[0].proposals == rows[0].proposals
        assert window.model.rows[0].dismissed == {"tree"}
        assert window.model.rows[1].review == "failed"
        assert [call[1].index for call in calls] == [2, 4]
        assert calls[0][2:] == (("cap",), settings, frozenset({"cap"}))
        assert calls[1][2:] == (("original",), settings, None)
        assert [task.index for task in tagging[0][1]] == [5]
        assert window.model.rows[3].external_conflict
        monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
        window._resolve_external()
        assert calls[-1][1].index == 3 and calls[-1][2] == ("original",)
        assert window.model.rows[3].draft == ("hand_edit",)
        assert window.model.rows[3].saved_bytes == b"external\n"
        assert window.model.rows[6].external_conflict
        window.view.setCurrentIndex(window.filtered.index(6, 2))
        window._resolve_external()
        assert [task.index for task in tagging[-1][1]] == [6]
        assert window.model.rows[6].draft == ("hand_edit",)
        assert window.model.rows[6].review_tags is None
        window.view.setCurrentIndex(window.filtered.index(1, 2))
        window.retry_review.click()
        folder, task, *_ = calls[-1]
        assert task.index == 1
        window.background.results.put(ReviewResult(folder, task, {}))
        window._poll()
        assert window.model.rows[1].review == "done"
        assert window.model.rows[1].draft == ("hand_edit",)
        Image.new("RGB", (42, 42)).save(rows[1].job.source)
        window.save_button.click()
        deadline = monotonic() + 5
        while window.saving:
            assert monotonic() < deadline
            QTest.qWait(10)
        assert window.model.rows[1].external_conflict
        assert rows[1].job.target.read_bytes() == b"original\n"
        assert rows[0].job.target.read_bytes() == b"hand_edit\n"
    finally:
        window.close()
        app.processEvents()
