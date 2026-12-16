"""Evidence and reversible tag edits in the integrated tagging modes."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from nekotagger.gui_state import ImageRow
from nekotagger.gui_tooltip import wrapped_tooltip
from nekotagger.ratings import RATING_NAMES, canonical_rating
from nekotagger.tag_filters import normalize_tag_name


class RatingEditor(QWidget):
    changed = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        layout = QFormLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.choice = QComboBox()
        self.choice.setAccessibleName("保存するrating")
        self.choice.setPlaceholderText("複数のratingあり")
        self.choice.addItem("保存しない", "")
        for name in RATING_NAMES:
            self.choice.addItem(name.capitalize(), f"rating:{name}")
        self.choice.activated.connect(lambda i: self.changed.emit(self.choice.itemData(i)))
        layout.addRow("保存するrating", self.choice)
        self.summary = QPushButton()
        self.summary.setCheckable(True)
        layout.addRow(self.summary)
        self.details = QLabel()
        self.details.setTextFormat(Qt.TextFormat.PlainText)
        self.details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.details.setWordWrap(True)
        self.summary.toggled.connect(self.details.setVisible)
        layout.addRow(self.details)

    def show_row(self, row: ImageRow | None, saving: bool) -> None:
        self.setVisible(row is not None and row.draft is not None)
        if row is None or row.draft is None:
            return
        saved = {rating for t in row.draft if (rating := canonical_rating(t))}
        index = self.choice.findData(next(iter(saved), "")) if len(saved) <= 1 else -1
        self.choice.setCurrentIndex(index)
        self.choice.setEnabled(not saving and not row.file_error)
        self.summary.setVisible(row.consensus is not None)
        self.details.setVisible(row.consensus is not None and self.summary.isChecked())
        if row.consensus is None:
            return
        result = row.consensus.rating
        counts = " / ".join(
            f"{name.capitalize()} {result.counts[tag]}票"
            for name in RATING_NAMES if (tag := f"rating:{name}") in result.counts
        )
        status = "採用" if result.winner else "保留"
        self.summary.setText(f"投票内訳 ({status})　{counts or '全モデル棄権'}")
        lines = []
        for ballot in result.ballots:
            vote = ballot.vote.removeprefix("rating:").capitalize() if ballot.vote else (
                f"棄権 ({ballot.abstention})"
            )
            raw = ", ".join(f"{tag} {score:.3f}" for tag, score in ballot.scores)
            lines.append(f"{ballot.model} → {vote}" + (f"　{raw}" if raw else ""))
        self.details.setText("\n".join(lines))


class ConsensusEditor(QWidget):
    edit = Signal(str, bool)

    def __init__(self) -> None:
        super().__init__()
        self.row: ImageRow | None = None
        self.saving = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.evidence = QLabel()
        self.evidence.setWordWrap(True)
        self.evidence.setTextFormat(Qt.TextFormat.PlainText)
        self.evidence.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.evidence)
        self.drop = QPushButton("選んだタグを外す")
        self.drop.setEnabled(False)
        self.drop.clicked.connect(self._drop)
        layout.addWidget(self.drop)
        self.toggle = QPushButton("保留タグ")
        self.toggle.setCheckable(True)
        layout.addWidget(self.toggle)
        self.held = QListWidget()
        self.held.setAccessibleName("保留・未追加のタグ (LLM確認済みを優先)")
        layout.addWidget(self.held)
        self.held_evidence = QLabel()
        self.held_evidence.setTextFormat(Qt.TextFormat.PlainText)
        self.held_evidence.setWordWrap(True)
        layout.addWidget(self.held_evidence)
        self.add = QPushButton("保存するタグに追加")
        self.add.setEnabled(False)
        layout.addWidget(self.add)
        self.add.clicked.connect(self._add)
        self.held.currentItemChanged.connect(self._held_selected)
        self.toggle.toggled.connect(self._expand)
        self.selected_saved = ""
        self._expand(False)

    def _expand(self, expanded: bool) -> None:
        self.held.setVisible(expanded)
        self.held_evidence.setVisible(expanded)
        self.add.setVisible(expanded)

    def show_row(self, row: ImageRow | None, saving: bool) -> None:
        previous = self.row
        self.row = row
        self.saving = saving
        self.setVisible(row is not None and row.consensus is not None)
        if row is None or row.consensus is None:
            return
        saved = {normalize_tag_name(t) for t in row.draft or ()}
        selection = self.held.currentItem()
        selected = selection.text() if selection and previous is row else ""
        self.held.clear()
        held = [d for d in row.consensus.decisions.values() if d.tag not in saved]
        held.sort(key=lambda d: d.observation is None)
        for d in held:
            tag = d.tag if row.keep_underscores else d.tag.replace("_", " ")
            item = QListWidgetItem(tag, self.held)
            explanation = d.explanation()
            item.setData(Qt.ItemDataRole.UserRole, explanation)
            item.setToolTip(wrapped_tooltip(explanation))
            if tag == selected:
                self.held.setCurrentItem(item)
        self.toggle.setText(f"保留・未追加のタグ　{len(held)} 件")
        self._held_selected(self.held.currentItem())

    def select_saved(self, item: QListWidgetItem | None) -> None:
        self.selected_saved = item.text() if item else ""
        self.drop.setEnabled(bool(item) and not self.saving)
        if not self.row or not self.row.consensus or not item:
            self.evidence.clear()
            return
        if canonical_rating(item.text()):
            self.evidence.setText("ratingの根拠は「投票内訳」で確認できます。")
        elif (
            self.row.style and self.row.style.observation and self.row.style.tag
            and normalize_tag_name(item.text()) == self.row.style.observation.style
        ):
            self.evidence.setText(f"描法の判定　{self.row.style.observation.evidence}")
        else:
            decision = self.row.consensus.decisions.get(normalize_tag_name(item.text()))
            self.evidence.setText(decision.explanation() if decision else "既存・手入力のタグ")

    def _held_selected(self, item: QListWidgetItem | None) -> None:
        self.add.setEnabled(item is not None and not self.saving)
        if item:
            self.held_evidence.setText(item.data(Qt.ItemDataRole.UserRole))
        else:
            self.held_evidence.clear()

    def _drop(self) -> None:
        if self.selected_saved:
            self.edit.emit(self.selected_saved, False)

    def _add(self) -> None:
        if item := self.held.currentItem():
            self.edit.emit(item.text(), True)
