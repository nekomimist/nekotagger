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


def test_edit_and_save_with_mouse_on_small_screen(
    launch: Launch, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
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
        click(window.tag_input)
        QTest.keyClicks(window.tag_input, "sky")
        click(window.apply_edit)
        click(window.save_button)
        wait_for(lambda: not window.saving)
        assert tags.read_text(encoding="utf-8") == "cloud, sky\n"
