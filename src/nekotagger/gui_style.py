"""Per-image rendering suggestion and its visual evidence."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QGroupBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from nekotagger.gui_state import ImageRow


class StyleEditor(QGroupBox):
    decide = Signal(bool)
    retry = Signal()

    def __init__(self) -> None:
        super().__init__("描法タグ")
        layout = QVBoxLayout(self)
        self.summary = QLabel()
        self.evidence = QLabel()
        for label in (self.summary, self.evidence):
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setWordWrap(True)
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            layout.addWidget(label)
        actions = QHBoxLayout()
        self.skip = QPushButton("見送る")
        self.add = QPushButton("追加")
        self.again = QPushButton("描法だけ再試行")
        self.skip.clicked.connect(lambda: self.decide.emit(False))
        self.add.clicked.connect(lambda: self.decide.emit(True))
        self.again.clicked.connect(self.retry.emit)
        actions.addStretch()
        for button in (self.skip, self.add, self.again):
            actions.addWidget(button)
        layout.addLayout(actions)

    def show_row(self, row: ImageRow | None, saving: bool, can_retry: bool) -> None:
        if row is None or row.style is None:
            self.hide()
            return
        self.show()
        style = row.style
        pending = row.pending_style()
        details = ""
        if style.stage == "failed":
            summary = "描法の判定に失敗しました"
            details = style.error
        elif style.observation is None:
            summary = "判定中…" if style.stage == "running" else "判定待ち"
        else:
            details = style.observation.evidence
            if style.observation.style == "other":
                summary = "該当する描法なし"
            elif style.tag is None:
                summary = f"補完対象外　{style.observation.style}"
            elif style.dismissed:
                summary = f"見送り　{style.tag}"
            elif pending:
                summary = f"追加候補　{pending}"
                if existing := row.existing_styles():
                    summary += f"\n既存の描法も残ります　{', '.join(existing)}"
            else:
                summary = f"保存するタグに含まれています　{style.tag}"
        self.summary.setText(summary)
        self.evidence.setText(details)
        self.evidence.setVisible(bool(details))
        self.skip.setVisible(bool(pending))
        self.add.setVisible(bool(pending))
        self.add.setText("両方残す" if pending and row.existing_styles() else "追加")
        self.again.setVisible(style.stage == "failed")
        self.again.setEnabled(can_retry and not row.busy)
        self.setEnabled(not saving and not row.file_error)
