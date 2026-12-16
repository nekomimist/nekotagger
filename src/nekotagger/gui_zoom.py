"""Full-resolution image preview with wheel zoom and drag panning."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap, QResizeEvent, QWheelEvent
from PySide6.QtWidgets import (
    QDialog,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class ImageView(QGraphicsView):
    zoom_changed = Signal(float)

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._fit = True
        self._fit_scale = 1.0
        self._image_scene = QGraphicsScene(self)
        self.setScene(self._image_scene)
        self.setAccessibleName("画像プレビュー")
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)

    def set_image(self, pixmap: QPixmap) -> None:
        manual = None if self._fit else self.transform()
        self._image_scene.clear()
        item = self._image_scene.addPixmap(pixmap)
        item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self.setSceneRect(item.boundingRect())
        self.fit_image()
        if manual is not None:
            self._fit = False
            self.setTransform(manual)
            self.centerOn(item.boundingRect().center())
            self._emit_zoom()

    def clear_image(self) -> None:
        self._image_scene.clear()

    def fit_image(self) -> None:
        bounds = self.sceneRect()
        if not self._image_scene.items() or bounds.isEmpty():
            return
        self._fit = True
        self.resetTransform()
        self.fitInView(bounds, Qt.AspectRatioMode.KeepAspectRatio)
        # Keep small images at their real pixel size until the user zooms in.
        if self.transform().m11() > self._actual_scale():
            self.resetTransform()
            self.scale(self._actual_scale(), self._actual_scale())
            self.centerOn(bounds.center())
        self._fit_scale = self.transform().m11()
        self._emit_zoom()

    def actual_size(self) -> None:
        if self.sceneRect().isEmpty():
            return
        self._fit = False
        factor = self._actual_scale() / self.transform().m11()
        self.scale(factor, factor)
        self._emit_zoom()

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y() or event.pixelDelta().y()
        if not self._image_scene.items() or not delta:
            event.ignore()
            return
        current = self.transform().m11()
        minimum = min(self._fit_scale / 2, self._actual_scale() * 0.05)
        maximum = self._actual_scale() * 8
        steps = max(-12.0, min(12.0, delta / 120))
        target = max(minimum, min(maximum, current * 1.25**steps))
        cursor = event.position().toPoint()
        image_point = self.mapToScene(cursor)
        self._fit = False
        self.scale(target / current, target / current)
        shift = self.mapFromScene(image_point) - cursor
        self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() + shift.x())
        self.verticalScrollBar().setValue(self.verticalScrollBar().value() + shift.y())
        self._emit_zoom()
        event.accept()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if self._fit:
            self.fit_image()

    def _actual_scale(self) -> float:
        return 1 / self.viewport().devicePixelRatioF()

    def _emit_zoom(self) -> None:
        self.zoom_changed.emit(self.transform().m11() / self._actual_scale())


class ImagePreviewDialog(QDialog):
    def __init__(self, title: str, parent: QWidget) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_WindowPropagation)
        self.setWindowTitle(title)
        self.setWindowFlag(Qt.WindowType.WindowMinMaxButtonsHint)
        self.resize(1000, 720)
        self.setMinimumSize(340, 260)
        layout = QVBoxLayout(self)
        self.view = ImageView(self)
        tools = QHBoxLayout()
        layout.addLayout(tools)
        self.info = QLabel("元画像を読み込み中…", self)
        self.info.setTextFormat(Qt.TextFormat.PlainText)
        self.info.setWordWrap(True)
        tools.addWidget(self.info, 1)
        self.zoom_label = QLabel(self)
        self.view.zoom_changed.connect(lambda zoom: self.zoom_label.setText(f"{zoom:.0%}"))
        tools.addWidget(self.zoom_label)
        self.fit_button = QPushButton("画面に合わせる", self)
        self.fit_button.clicked.connect(self.view.fit_image)
        self.fit_button.setEnabled(False)
        tools.addWidget(self.fit_button)
        self.actual_button = QPushButton("100%", self)
        self.actual_button.clicked.connect(self.view.actual_size)
        self.actual_button.setEnabled(False)
        tools.addWidget(self.actual_button)
        layout.addWidget(self.view, 1)

    def loading(self, title: str | None) -> None:
        self.setWindowTitle(title or "画像プレビュー")
        self.info.setText("元画像を読み込み中…" if title else "画像を選択してください")
        self.view.clear_image()
        self.zoom_label.clear()
        self.fit_button.setEnabled(False)
        self.actual_button.setEnabled(False)

    def show_image(self, size: tuple[int, int], pixels: bytes) -> None:
        width, height = size
        image = QImage(pixels, width, height, width * 4, QImage.Format.Format_RGBA8888)
        # Own the converted buffer independently of the worker result.
        pixmap = QPixmap.fromImage(image.convertToFormat(QImage.Format.Format_ARGB32_Premultiplied))
        if pixmap.isNull():
            self.show_error()
            return
        self.info.setText(f"{width} x {height} px")
        self.fit_button.setEnabled(True)
        self.actual_button.setEnabled(True)
        self.view.set_image(pixmap)

    def show_error(self, detail: str = "") -> None:
        message = "元画像を表示できません。"
        self.info.setText(f"{message}\n{detail}" if detail else message)
