"""The image list and its tag cells."""

from __future__ import annotations

from collections import OrderedDict

from PySide6.QtCore import (
    QAbstractTableModel,
    QItemSelectionModel,
    QModelIndex,
    QPersistentModelIndex,
    QRect,
    QSortFilterProxyModel,
    Qt,
)
from PySide6.QtGui import QColor, QIcon, QKeyEvent, QMouseEvent, QPainter, QPalette, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableView,
    QWidget,
)

from nekotagger.gui_state import ImageRow
from nekotagger.gui_tooltip import wrapped_tooltip

CHECK, THUMBNAIL, FILE, TAGS, REVIEW = range(5)
CHIPS_ROLE = int(Qt.ItemDataRole.UserRole) + 1
HEADERS = ("", "画像", "ファイル名", "Tagger のタグ", "LLM の候補 (+追加 / -削除)")
ROOT_INDEX = QModelIndex()


def row_status(row: ImageRow) -> str:
    if row.external_conflict:
        return "外部変更の確認待ち"
    if row.file_error:
        return "タグファイルを読めません"
    if row.save_error:
        return "保存エラー"
    if row.tagger == "failed":
        return "Tagger エラー"
    if row.review == "failed":
        return "LLM確認未完了" if row.consensus_plan is not None else "LLM エラー"
    if row.style and row.style.stage == "failed":
        return "描法判定エラー"
    if row.tagger in {"queued", "running"}:
        return "Tagger 待ち / 処理中"
    if row.review in {"queued", "running"}:
        return "LLM 待ち" if row.review == "queued" else "LLM レビュー中"
    if row.checking_style:
        return "描法判定中" if row.style and row.style.stage == "running" else "描法判定待ち"
    if row.pending_style() or row.pending_proposals():
        return "候補の確認待ち"
    if row.dirty:
        return "未保存"
    return "タグ保存済み" if row.saved_bytes is not None else "待機中"


class ImageTableModel(QAbstractTableModel):
    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.rows: list[ImageRow] = []
        self.selected: set[int] = set()
        self.previews: OrderedDict[int, QPixmap] = OrderedDict()

    def reset_rows(self, rows: list[ImageRow]) -> None:
        self.beginResetModel()
        self.rows = rows
        self.previews.clear()
        self.selected.clear()
        self.endResetModel()

    def changed(self, indexes: set[int]) -> None:
        if indexes:
            self.dataChanged.emit(self.index(min(indexes), 0), self.index(max(indexes), REVIEW))

    def rowCount(self, parent: QModelIndex | QPersistentModelIndex = ROOT_INDEX) -> int:
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent: QModelIndex | QPersistentModelIndex = ROOT_INDEX) -> int:
        return 0 if parent.isValid() else len(HEADERS)

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = 0) -> object:
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            return HEADERS[section]
        return None

    def data(self, index: QModelIndex | QPersistentModelIndex, role: int = 0) -> object:
        if not index.isValid():
            return None
        number, column = index.row(), index.column()
        row = self.rows[number]
        if role == Qt.ItemDataRole.CheckStateRole and column == CHECK:
            return Qt.CheckState.Checked if number in self.selected else Qt.CheckState.Unchecked
        if role == Qt.ItemDataRole.DecorationRole and column == THUMBNAIL:
            preview = self.previews.get(number)
            if preview is not None:
                self.previews.move_to_end(number)
                return QIcon(preview)
        if column == FILE:
            if role == Qt.ItemDataRole.DisplayRole:
                return f"{row.name}\n{row_status(row)}"
            if role == Qt.ItemDataRole.ToolTipRole:
                details = "\n".join(
                    filter(
                        None,
                        (row.name, row.tag_error, row.review_error, row.file_error, row.save_error,
                         row.style.error if row.style else ""),
                    )
                )
                return wrapped_tooltip(details)
        if column == TAGS:
            if row.consensus is not None:
                accepted = row.consensus.names(keep_underscores=True)
                if role == CHIPS_ROLE:
                    return accepted
                if role == Qt.ItemDataRole.ToolTipRole:
                    return wrapped_tooltip(", ".join(accepted))
                if role == Qt.ItemDataRole.AccessibleTextRole:
                    return ", ".join(accepted)
                if role == Qt.ItemDataRole.DisplayRole:
                    return "" if accepted else "採用タグなし"
            tags = [prediction.name for prediction in row.predictions or ()]
            if role == CHIPS_ROLE:
                return tags
            if role == Qt.ItemDataRole.ToolTipRole and row.predictions:
                scores = "\n".join(f"{tag.name}  {tag.confidence:.0%}" for tag in row.predictions)
                return wrapped_tooltip(scores)
            if role == Qt.ItemDataRole.AccessibleTextRole and tags:
                return ", ".join(tags)
            if role == Qt.ItemDataRole.DisplayRole:
                if row.predictions is not None:
                    return "" if tags else "タグなし"
                return "既存のタグファイル" if row.saved_tags is not None else "—"
        if column == REVIEW:
            proposals = [(f"- {tag}", reason) for tag, reason in row.pending_proposals()]
            if (tag := row.pending_style()) and row.style and row.style.observation:
                proposals.insert(0, (f"+ {tag}", row.style.observation.evidence))
            if role == CHIPS_ROLE:
                return [tag for tag, _ in proposals]
            if role == Qt.ItemDataRole.ToolTipRole and proposals:
                return wrapped_tooltip("\n".join(f"{tag}  {reason}" for tag, reason in proposals))
            if role == Qt.ItemDataRole.AccessibleTextRole and proposals:
                return ", ".join(tag for tag, _ in proposals)
            if role == Qt.ItemDataRole.DisplayRole:
                if proposals:
                    return ""
                if row.style and row.style.stage == "failed":
                    return "描法判定失敗"
                if row.consensus is not None and row.review == "done":
                    return "—"
                if row.review == "done":
                    return "未確認の候補なし"
                if row.review == "running":
                    return "レビュー中"
                if row.review == "queued":
                    return "待ち"
                if row.review == "failed":
                    return "レビュー失敗"
                return "—"
        return None


class ImageFilter(QSortFilterProxyModel):
    def __init__(self, model: ImageTableModel) -> None:
        super().__init__(model)
        self.model = model
        self.mode = 0
        self.setSourceModel(model)

    def set_mode(self, mode: int) -> None:
        self.mode = mode
        self.invalidate()

    def filterAcceptsRow(
        self,
        source_row: int,
        source_parent: QModelIndex | QPersistentModelIndex,
    ) -> bool:
        row = self.model.rows[source_row]
        if self.mode == 1:
            return bool(row.pending_proposals())
        if self.mode == 2:
            return row.dirty
        if self.mode == 3:
            return bool(row.file_error or row.tag_error or row.review_error or row.save_error
                        or (row.style and row.style.error))
        if self.mode == 4:
            return bool(row.pending_style())
        return True


class ImageTable(QTableView):
    def _toggle(self, index: QModelIndex) -> None:
        selection = self.selectionModel()
        selection.setCurrentIndex(index, QItemSelectionModel.SelectionFlag.NoUpdate)
        selection.select(
            index, QItemSelectionModel.SelectionFlag.Toggle | QItemSelectionModel.SelectionFlag.Rows
        )

    def mousePressEvent(self, event: QMouseEvent) -> None:
        index = self.indexAt(event.position().toPoint())
        if (
            event.button() == Qt.MouseButton.LeftButton
            and index.isValid()
            and (index.column() == CHECK and not event.modifiers())
        ):
            self._toggle(index)
            return
        super().mousePressEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        index = self.currentIndex()
        if event.key() == Qt.Key.Key_Space and index.isValid():
            self._toggle(index)
            return
        super().keyPressEvent(event)


class TagChips(QStyledItemDelegate):
    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> None:
        tags = index.data(CHIPS_ROLE)
        if not tags:
            super().paint(painter, option, index)
            return
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        opt.text = ""
        style = opt.widget.style() if opt.widget else QApplication.style()
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, opt, painter, opt.widget)
        painter.save()
        area = opt.rect.adjusted(6, 6, -6, -5)
        painter.setClipRect(area)
        painter.setFont(opt.font)
        metrics = opt.fontMetrics
        height = metrics.height() + 6
        dark = opt.palette.color(QPalette.ColorRole.Base).lightness() < 128
        fill, ink = (
            (QColor("#383e3b"), QColor("#f0f4f2"))
            if dark
            else (
                QColor("#e9efec"),
                QColor("#21382c"),
            )
        )
        if index.column() == REVIEW:
            if dark:
                fill, ink = QColor("#4d3b27"), QColor("#ffda9c")
            else:
                fill, ink = QColor("#f7eddb"), QColor("#694719")
        x, y = area.x(), area.y()
        gap = 4
        available = area.width() - 2
        for position, tag in enumerate(tags):
            label = metrics.elidedText(tag, Qt.TextElideMode.ElideRight, max(0, available - 12))
            width = metrics.horizontalAdvance(label) + 12
            more = f"ほか {len(tags) - position} 件"
            more_width = metrics.horizontalAdvance(more) + 12
            last_line = y + 2 * height + gap > area.bottom() + 1
            reserved = gap + more_width if position < len(tags) - 1 else 0
            if not last_line and x + width > area.right() + 1:
                x, y = area.x(), y + height + gap
                last_line = y + 2 * height + gap > area.bottom() + 1
            if last_line and x + width + reserved > area.right() + 1:
                self._chip(painter, QRect(x, y, more_width, height), more, fill, ink)
                break
            self._chip(painter, QRect(x, y, width, height), label, fill, ink)
            x += width + gap
        painter.restore()

    @staticmethod
    def _chip(
        painter: QPainter,
        rect: QRect,
        label: str,
        fill: QColor,
        ink: QColor,
    ) -> None:
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(fill)
        painter.drawRoundedRect(rect, 4, 4)
        painter.setPen(ink)
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, label)
