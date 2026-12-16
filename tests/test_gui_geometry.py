from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING

import pytest
from PIL import Image

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from contextlib import AbstractContextManager

    from PySide6.QtCore import QRect

    from nekotagger.gui_window import MainWindow

    Launch = Callable[[QRect], AbstractContextManager[MainWindow]]


@pytest.fixture
def launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Launch:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QSettings
    from PySide6.QtGui import QScreen
    from PySide6.QtWidgets import QApplication

    from nekotagger.gui_window import MainWindow

    app = QApplication.instance() or QApplication([])

    @contextmanager
    def open_window(work_area: QRect) -> Iterator[MainWindow]:
        monkeypatch.setattr(QScreen, "availableGeometry", lambda self: work_area)
        store = QSettings(str(tmp_path / "window.ini"), QSettings.Format.IniFormat)
        window = MainWindow(settings_store=store)
        window.show()
        app.processEvents()
        try:
            yield window
        finally:
            monkeypatch.setattr(window, "_confirm_discard", lambda: True)
            window.close()
            app.processEvents()

    return open_window


def test_restore_after_using_smaller_screen(
    launch: Launch, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from PySide6.QtCore import QRect, QSettings, QSize

    large = QRect(0, 0, 2200, 1400)
    short = QRect(12, 24, 1800, 600)
    small = QRect(24, 40, 620, 450)
    preferred = QSize(1540, 950)
    store = QSettings(str(tmp_path / "window.ini"), QSettings.Format.IniFormat)
    store.setValue("window/size", "broken")
    store.setValue("window/maximized", "broken")
    with launch(large) as window:
        assert window.size() == QSize(1250, 760)
        assert not window.isMaximized()
        window.resize(preferred)
        monkeypatch.setattr(window, "_confirm_discard", lambda: False)
        assert not window.close()
        assert store.value("window/size") == "broken"
    with launch(short) as window:
        assert short.contains(window.frameGeometry())
        assert window.width() == preferred.width()
        assert window.height() < preferred.height()
    with launch(small) as window:
        assert small.contains(window.frameGeometry())
        assert window.size() == small.marginsRemoved(window.windowHandle().frameMargins()).size()
        window.showMaximized()
        window.showNormal()
    with launch(large) as window:
        assert window.size() == preferred
    with launch(small) as window:
        fitted = window.size()
        window.resize(fitted - QSize(50, 30))
        window.resize(fitted)
    with launch(large) as window:
        assert window.size() == fitted


@pytest.mark.parametrize("maximized", [False, True])
def test_resize_on_small_screen_then_close_minimized(launch: Launch, maximized: bool) -> None:
    from PySide6.QtCore import QRect, QSize
    from PySide6.QtWidgets import QApplication

    small = QRect(0, 0, 700, 500)
    large = QRect(0, 0, 2200, 1400)
    chosen = QSize(624, 430)
    with launch(small) as window:
        window.resize(chosen)
        if maximized:
            window.showMaximized()
        window.showMinimized()
        QApplication.processEvents()
        assert window.isMinimized()
    with launch(large) as window:
        assert not window.isMinimized()
        assert window.isMaximized() == maximized
        window.showNormal()
        QApplication.processEvents()
        assert window.size() == chosen


def test_font_size_switch_and_restore(launch: Launch) -> None:
    from PySide6.QtCore import QRect
    from PySide6.QtWidgets import QApplication, QToolTip

    from nekotagger.gui_settings import SettingsDialog
    from nekotagger.gui_zoom import ImagePreviewDialog

    screen = QRect(0, 0, 1600, 1000)
    with launch(screen) as window:
        assert window.font_size.currentText() == "小"
        normal = QApplication.font().pointSizeF()
        title = window.editor_title.font().pointSizeF()
        assert window.view.font().pointSizeF() == normal
        preview = ImagePreviewDialog("test", window)
        window.font_size.setCurrentText("大")
        assert window.view.font().pointSizeF() == normal * 1.5
        assert QToolTip.font().pointSizeF() == normal * 1.5
        assert window.editor_title.font().pointSizeF() == title * 1.5
        assert window.view.verticalHeader().defaultSectionSize() > 75
        assert preview.fit_button.font().pointSizeF() == normal * 1.5
        preview.close()
        dialog = SettingsDialog(window.settings, window)
        assert dialog.mode.font().pointSizeF() == normal * 1.5
        dialog.reject()
    with launch(screen) as window:
        assert window.font_size.currentText() == "大"
        assert window.view.font().pointSizeF() == normal * 1.5
        window.font_size.setCurrentText("小")
        assert window.view.font().pointSizeF() == normal
        assert QToolTip.font().pointSizeF() == normal
        assert window.editor_title.font().pointSizeF() == title
        assert window.view.verticalHeader().defaultSectionSize() == 75
    with launch(screen) as window:
        assert window.font_size.currentText() == "小"


def test_tag_tooltip_wraps_without_changing_tag_text(launch: Launch) -> None:
    from PySide6.QtCore import QEvent, QRect, Qt
    from PySide6.QtGui import QHelpEvent, QTextDocument
    from PySide6.QtWidgets import QApplication, QToolTip

    from nekotagger.consensus import ConsensusResult, Decision
    from nekotagger.gui_state import ImageRow
    from nekotagger.gui_table import TAGS
    from nekotagger.output import OutputJob
    from nekotagger.ratings import RatingResult

    tags = ["<b>sky</b>", "clouds_&_sun", "a" * 160, *(f"tree_{i}" for i in range(30))]
    decisions = {tag: Decision(tag, (), True, "", None) for tag in tags}
    result = ConsensusResult(decisions, RatingResult((), {}, None))
    job = OutputJob(Path("test.png"), Path("test.txt"))
    with launch(QRect(0, 0, 1600, 1000)) as window:
        window.font_size.setCurrentText("大")
        window.model.reset_rows([ImageRow(job, "test.png", consensus=result)])
        index = window.filtered.index(0, TAGS)
        assert index.data(Qt.ItemDataRole.AccessibleTextRole) == ", ".join(tags)
        viewport = window.view.viewport()
        pos = window.view.visualRect(index).center()
        event = QHelpEvent(QEvent.Type.ToolTip, pos, viewport.mapToGlobal(pos))
        QApplication.sendEvent(viewport, event)
        try:
            tip = next(
                widget for widget in QApplication.topLevelWidgets()
                if widget.isVisible() and widget.windowType() == Qt.WindowType.ToolTip
            )
            assert tip.font().pointSizeF() == window.view.font().pointSizeF()
            assert tip.width() < tip.screen().availableSize().width()
            assert tip.height() > 2 * tip.fontMetrics().height()
            document = QTextDocument()
            document.setHtml(QToolTip.text())
            assert document.toPlainText().replace("\u200b", "") == ", ".join(tags)
        finally:
            QToolTip.hideText()


@pytest.mark.parametrize("font_size", ["小", "大"])
def test_edit_and_save_with_mouse_on_small_screen(
    launch: Launch, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, font_size: str,
) -> None:
    from PySide6.QtCore import QRect, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QFileDialog, QScrollArea, QWidget

    Image.new("RGB", (24, 24)).save(tmp_path / "a.png")
    tags = tmp_path / "a.txt"
    tags.write_text("cloud\n", encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(tmp_path))

    def click(widget: QWidget) -> None:
        QApplication.processEvents()
        assert widget.isVisible() and widget.isEnabled()
        center = widget.rect().center()
        parent = widget.parentWidget()
        while parent is not None:
            if isinstance(parent, QScrollArea):
                target = widget.mapTo(parent.widget(), center)
                parent.ensureVisible(target.x(), target.y(), 8, 8)
            parent = parent.parentWidget()
        QApplication.processEvents()
        assert QApplication.widgetAt(widget.mapToGlobal(center)) == widget
        QTest.mouseClick(widget, Qt.MouseButton.LeftButton, pos=center)

    def wait_for(condition: Callable[[], bool]) -> None:
        deadline = monotonic() + 5
        while not condition():
            assert monotonic() < deadline
            QTest.qWait(20)

    small = QRect(16, 20, 600, 380).intersected(QApplication.primaryScreen().availableGeometry())
    with launch(small) as window:
        outer = window.centralWidget()
        assert isinstance(outer, QScrollArea)
        assert outer.horizontalScrollBar().maximum() > 0
        click(window.open_button)
        wait_for(lambda: window.saved_list.count() == 1)
        window.saved_list.setCurrentRow(0)
        window.font_size.setCurrentText(font_size)
        assert window.saved_list.currentRow() == 0
        assert window.saved_list.minimumHeight() >= window.saved_list.sizeHintForRow(0)
        click(window.tag_input)
        QTest.keyClicks(window.tag_input, "sky")
        click(window.apply_edit)
        click(window.save_button)
        wait_for(lambda: not window.saving)
        assert tags.read_text(encoding="utf-8") == "cloud, sky\n"
