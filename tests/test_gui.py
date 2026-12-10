from __future__ import annotations

from pathlib import Path
from threading import Event
from time import monotonic
from typing import TYPE_CHECKING

import pytest
from PIL import Image

from nekotagger.errors import ConflictError
from nekotagger.gui_state import edit_tags, parse_tags, save_tags
from nekotagger.types import TagPrediction

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


def test_edit_matches_normalized_names_and_preserves_other_tags(tmp_path: Path) -> None:
    tags = parse_tags(b"\xef\xbb\xbfcloud, Blue Eyes, mist\n")
    assert edit_tags(tags, "add", "blue_eyes") == tags
    assert edit_tags(tags, "rename", "blue_eyes", "blue eyes") == ("cloud", "blue eyes", "mist")
    assert edit_tags(tags, "rename", "cloud", "mist") == ("Blue Eyes", "mist")
    assert edit_tags(tags, "remove", "BLUE_EYES") == ("cloud", "mist")
    assert edit_tags(("blue eyes", "blue_eyes"), "rename", "blue_eyes", "green eyes") == (
        "green eyes",
    )

    path = tmp_path / "draft.txt"
    saved = save_tags(path, tags, None)
    path.write_text("external\n", encoding="utf-8")
    with pytest.raises(ConflictError):
        save_tags(path, (), saved)
    assert path.read_text(encoding="utf-8") == "external\n"


def test_desktop_edit_while_review_runs_and_partial_save(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QItemSelectionModel, QModelIndex, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from nekotagger import gui_workers
    from nekotagger.gui_table import CHECK, FILE
    from nekotagger.gui_window import MainWindow

    allow_tagging = Event()
    allow_review = Event()

    class FakeTagger:
        active_device = "cpu"
        default_threshold = 0.5
        default_max_tags = 50

        def load(self) -> None:
            assert allow_tagging.wait(8)

        def predict_batch(
            self,
            images: Sequence[Image.Image],
            **_: object,
        ) -> list[list[TagPrediction]]:
            return [[TagPrediction("cloud", 0.9), TagPrediction("sky", 0.8)] for _ in images]

    class FakeReviewer:
        def __init__(self, *_: object) -> None:
            pass

        def propose_removals(self, *_: object) -> dict[str, str]:
            assert allow_review.wait(8)
            return {"cloud": "雲に見えた部分は山です。"}

    monkeypatch.setattr(gui_workers, "create_tagger", lambda *args, **kwargs: FakeTagger())
    monkeypatch.setattr(gui_workers, "reviewable_tags", lambda *args: frozenset({"cloud"}))
    monkeypatch.setattr(gui_workers, "VisionReviewer", FakeReviewer)
    for name in ("a.jpg", "a.png", "b.png", "c.png"):
        with Image.new("RGB", (150, 90), "skyblue") as image:
            image.save(tmp_path / name)
    (tmp_path / "a.txt").write_text("existing A\n", encoding="utf-8")
    (tmp_path / "a_1.txt").write_text("existing B\n", encoding="utf-8")

    app = QApplication.instance() or QApplication([])
    window = MainWindow(
        settings=gui_workers.AnalysisSettings(
            review_url="http://localhost/v1",
            review_model="fake",
        )
    )
    monkeypatch.setattr(window, "_confirm_discard", lambda: True)

    def wait_for(condition: Callable[[], bool]) -> None:
        deadline = monotonic() + 5
        while not condition():
            assert monotonic() < deadline
            QTest.qWait(20)

    def click_checkbox(row: int) -> None:
        index = window.filtered.index(row, CHECK)
        QTest.mouseClick(
            window.view.viewport(),
            Qt.MouseButton.LeftButton,
            pos=window.view.visualRect(index).center(),
        )

    try:
        window.show()
        window.open_folder(tmp_path)
        wait_for(lambda: window.model.rowCount() == 4)
        rows = window.model.rows
        assert [row.name for row in rows] == ["a.jpg", "a.png", "b.png", "c.png"]
        assert [row.draft for row in rows] == [("existing A",), ("existing B",), None, None]
        wait_for(lambda: 0 in window.model.previews)
        window.view.selectAll()
        window.view.selectionModel().setCurrentIndex(
            QModelIndex(),
            QItemSelectionModel.SelectionFlag.NoUpdate,
        )
        allow_tagging.set()
        wait_for(lambda: rows[2].review == "running" and rows[3].tagger == "done")
        assert window.model.selected == {0, 1, 2, 3}

        # The native row selection and the checkbox column use the same batch scope.
        window.view.setCurrentIndex(window.filtered.index(2, FILE))
        click_checkbox(3)
        assert window.model.selected == {2, 3}
        window.batch_button.click()
        window.operation.setCurrentIndex(2)
        window.tag_input.setText("cloud")
        window.replacement.setText("mist")
        assert window.impact.text() == "変更 2 件"
        window.apply_edit.click()
        allow_review.set()
        wait_for(lambda: all(row.review == "done" for row in rows[2:]))
        assert all(row.draft == ("mist", "sky") for row in rows[2:])
        assert all(not row.pending_proposals() for row in rows[2:])

        window.undo_button.click()
        assert all(row.draft == ("cloud", "sky") for row in rows[2:])
        window.batch_button.click()
        window.view.setCurrentIndex(window.filtered.index(2, FILE))
        assert window.proposals.count() == 1
        window.remove.click()
        assert rows[2].draft == ("sky",)
        window.operation.setCurrentIndex(0)
        window.tag_input.setText("landscape")
        window.apply_edit.click()

        # A tag file created by another writer must not be overwritten by this save.
        (tmp_path / "c.txt").write_text("external\n", encoding="utf-8")
        window.save_button.click()
        wait_for(lambda: not window.saving)
        assert (tmp_path / "b.txt").read_text(encoding="utf-8") == "sky, landscape\n"
        assert (tmp_path / "c.txt").read_text(encoding="utf-8") == "external\n"
        assert not rows[2].dirty and rows[3].dirty and rows[3].save_error
        window.filter_box.setCurrentIndex(2)
        assert window.filtered.rowCount() == 1
    finally:
        allow_tagging.set()
        allow_review.set()
        window.close()
        app.processEvents()


@pytest.mark.parametrize(
    ("model_label", "tagger", "variant"),
    [("OppaiOracle V1", "oppai-oracle", "v1"), ("PixAI Tagger v1.0", "pixai-v1", None)],
)
def test_inference_settings_are_saved_when_dialog_is_confirmed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model_label: str,
    tagger: str,
    variant: str | None,
) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("NEKOTAGGER_REVIEW_API_KEY", "test-only-key")
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from nekotagger import gui_window
    from nekotagger.gui_settings import SettingsDialog, load_inference_settings
    from nekotagger.gui_workers import AnalysisSettings

    path = tmp_path / "nekotagger.ini"
    store = QSettings(str(path), QSettings.Format.IniFormat)
    confirm = True

    class EditedDialog(SettingsDialog):
        def exec(self) -> int:
            if confirm:
                self.model.setCurrentText(model_label)
                self.device.setCurrentText("cuda:2")
                self.threshold.setText("0.61")
                self.maximum.setValue(0)
                self.underscores.setChecked(True)
                self.url.setText("http://localhost:1234/v1")
                self.review_model.setText("vision-model")
                self._apply()
            else:
                self.threshold.setText("0.3")
                self.reject()
            return self.result()

    monkeypatch.setattr(gui_window, "SettingsDialog", EditedDialog)
    app = QApplication.instance() or QApplication([])
    window = gui_window.MainWindow(settings=load_inference_settings(store), settings_store=store)
    try:
        assert window.settings == AnalysisSettings()
        window._configure()
        expected = AnalysisSettings(
            tagger=tagger,
            variant=variant,
            device="cuda:2",
            threshold=0.61,
            max_tags=0,
            keep_underscores=True,
            review_url="http://localhost:1234/v1",
            review_model="vision-model",
        )
        assert window.settings == expected
        assert "保存しました" in window.notice
        saved = path.read_bytes()
        assert b"test-only-key" not in saved
        assert load_inference_settings(QSettings(str(path), QSettings.Format.IniFormat)) == expected

        confirm = False
        window._configure()
        assert window.settings == expected
        assert path.read_bytes() == saved
    finally:
        window.close()
        app.processEvents()


def test_analyze_reviews_current_tags_without_loading_tagger(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from nekotagger import gui_workers, vision_review
    from nekotagger.gui_window import MainWindow

    metadata = tmp_path / "categories.parquet"
    pq.write_table(
        pa.table(
            {
                "tag": ["water", "blue_eyes", "artist_name", "aged_down", "cloud"],
                "category": ["general", "general", "artist", "general", "general"],
            }
        ),
        metadata,
    )
    monkeypatch.setattr(
        gui_workers,
        "reviewable_saved_tags",
        lambda tags: vision_review.reviewable_saved_tags(tags, metadata_path=metadata),
    )
    tagger_calls = []

    def tagger_factory(*args: object, **kwargs: object) -> None:
        tagger_calls.append(args)
        raise RuntimeError("tagger loading is blocked in this test")

    prompts = []

    def request(
        reviewer: vision_review.VisionReviewer,
        image_url: str,
        prompt: str,
        key: str,
        items: dict[str, object],
    ) -> list[object]:
        if key == "remove_ids":
            prompts.append(prompt)
            if len(prompts) == 1:
                raise vision_review.ReviewError("temporary review failure")
            return [2]
        return [{"tag": "blue_eyes", "visible_evidence": "目は画像に写っていません。"}]

    monkeypatch.setattr(gui_workers, "create_tagger", tagger_factory)
    monkeypatch.setattr(vision_review.VisionReviewer, "_request", request)
    with Image.new("RGB", (60, 40), "skyblue") as image:
        image.save(tmp_path / "lake.png")
    sidecar = tmp_path / "lake.txt"
    original = "water, Blue Eyes, blue_eyes, Artist Name, aged down\n"
    sidecar.write_text(original, encoding="utf-8")

    app = QApplication.instance() or QApplication([])
    window = MainWindow(
        settings=gui_workers.AnalysisSettings(
            review_url="http://localhost/v1",
            review_model="fake",
        )
    )
    monkeypatch.setattr(window, "_confirm_discard", lambda: True)

    def wait_for(condition: Callable[[], bool]) -> None:
        deadline = monotonic() + 5
        while not condition():
            assert monotonic() < deadline
            QTest.qWait(20)

    try:
        window.show()
        window.open_folder(tmp_path)
        wait_for(lambda: window.model.rowCount() == 1)
        row = window.model.rows[0]
        assert row.tagger == row.review == "idle"
        window.tag_input.setText("cloud")
        window.apply_edit.click()
        draft = row.draft
        window.review_action.trigger()
        wait_for(lambda: row.review == "failed")
        window.review_action.trigger()
        wait_for(lambda: row.review == "done")

        assert not tagger_calls
        assert row.predictions is None and row.tagger == "idle"
        assert row.draft == draft and sidecar.read_text(encoding="utf-8") == original
        assert row.pending_proposals() == [("blue_eyes", "目は画像に写っていません。")]
        assert len(prompts) == 2 and prompts[0] == prompts[1]
        assert prompts[0].endswith("1 water\n2 blue_eyes\n3 cloud")

        window.analyze_button.click()
        wait_for(lambda: row.tagger == "failed")
        assert len(tagger_calls) == 1
    finally:
        window.close()
        app.processEvents()


def test_desktop_lists_expand_and_preview_zooms_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from nekotagger.gui_window import MainWindow

    with Image.new("RGB", (2100, 1500), "skyblue") as image:
        exif = image.getexif()
        exif[274] = 6
        image.save(tmp_path / "lake.jpg", exif=exif)
    tags = tuple(f"tag_{index}" for index in range(40))
    (tmp_path / "lake.txt").write_text(", ".join(tags) + "\n", encoding="utf-8")
    Image.new("RGB", (640, 480), "orange").save(tmp_path / "sun.png")
    (tmp_path / "sun.txt").write_text("sun\n", encoding="utf-8")

    app = QApplication.instance() or QApplication([])
    window = MainWindow()

    def wait_for(condition: Callable[[], bool]) -> None:
        deadline = monotonic() + 5
        while not condition():
            assert monotonic() < deadline
            QTest.qWait(20)

    try:
        window.resize(1150, 610)
        window.show()
        window.open_folder(tmp_path)
        wait_for(lambda: window.saved_list.count() == len(tags))
        row = window.model.rows[0]
        row.proposals = dict.fromkeys(tags[:20], "候補の理由")
        row.review = "done"
        window._rows_changed({0})
        QTest.qWait(30)
        short_tags = window.saved_list.height()
        short_proposals = window.proposals.height()
        window.resize(1150, 970)
        QTest.qWait(30)
        assert window.saved_list.height() > short_tags
        assert window.proposals.height() > short_proposals

        window.zoom.click()
        dialog = window.zoom_dialog
        assert dialog is not None
        wait_for(dialog.actual_button.isEnabled)
        view = dialog.view
        assert (view.sceneRect().width(), view.sceneRect().height()) == (1500, 2100)
        fit_scale = view.transform().m11()
        dialog.actual_button.click()
        assert view.transform().m11() * view.viewport().devicePixelRatioF() == pytest.approx(1)
        assert dialog.zoom_label.text() == "100%"

        point = QPoint(view.viewport().width() // 3, view.viewport().height() // 3)

        def wheel(delta: int) -> None:
            event = QWheelEvent(
                QPointF(point),
                QPointF(view.viewport().mapToGlobal(point)),
                QPoint(),
                QPoint(0, delta),
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
                Qt.ScrollPhase.NoScrollPhase,
                False,
            )
            app.sendEvent(view.viewport(), event)

        anchor = view.mapToScene(point)
        wheel(120)
        assert view.transform().m11() * view.viewport().devicePixelRatioF() == pytest.approx(1.25)
        assert view.mapToScene(point).x() == pytest.approx(anchor.x(), abs=2)
        assert view.mapToScene(point).y() == pytest.approx(anchor.y(), abs=2)
        wheel(-120)
        assert dialog.zoom_label.text() == "100%"

        before = view.verticalScrollBar().value()
        QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=point)
        QTest.mouseMove(view.viewport(), point - QPoint(0, 54))
        QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=point - QPoint(0, 54))
        assert view.verticalScrollBar().value() > before
        dialog.fit_button.click()
        assert view.transform().m11() == pytest.approx(fit_scale)
        assert not dialog.isModal()
        dialog.actual_button.click()
        old_request = window.zoom_request
        window.view.setCurrentIndex(window.filtered.index(1, 2))
        assert dialog.windowTitle() == "sun.png" and not view.scene().items()
        from nekotagger.gui_workers import FullImageResult

        window._full_image_done(FullImageResult(window.folder, old_request, error="stale"))
        assert "stale" not in dialog.info.text()
        wait_for(dialog.actual_button.isEnabled)
        assert window.saved_list.item(0).text() == "sun"
        assert dialog.zoom_label.text() == "100%" and view.sceneRect().width() == 640
        dialog.fit_button.click()
        window.view.setCurrentIndex(window.filtered.index(0, 2))
        wait_for(dialog.actual_button.isEnabled)
        assert view.transform().m11() == pytest.approx(fit_scale)
        dialog.close()
        assert window.zoom_dialog is None
    finally:
        window.close()
        app.processEvents()
