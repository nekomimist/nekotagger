"""Desktop image table, tag editing, and save workflow."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass, replace
from itertools import count
from pathlib import Path
from queue import Empty
from threading import Event

from PySide6.QtCore import QEvent, QModelIndex, QSettings, QSignalBlocker, QSize, Qt, QTimer
from PySide6.QtGui import QCloseEvent, QKeySequence, QPixmap, QResizeEvent, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from nekotagger.consensus import TaggingMode
from nekotagger.errors import InputError
from nekotagger.gui_consensus import ConsensusEditor, RatingEditor
from nekotagger.gui_project import Project
from nekotagger.gui_settings import SettingsDialog, save_inference_settings
from nekotagger.gui_state import (
    PENDING,
    EditOperation,
    ImageRow,
    StyleReview,
    Tags,
    edit_tags,
    read_row,
    replace_rating,
    validate_tag,
)
from nekotagger.gui_style import StyleEditor
from nekotagger.gui_table import (
    CHECK,
    FILE,
    REVIEW,
    TAGS,
    THUMBNAIL,
    ImageFilter,
    ImageTable,
    ImageTableModel,
    TagChips,
    row_status,
)
from nekotagger.gui_tooltip import wrapped_tooltip
from nekotagger.gui_workers import (
    AnalysisSettings,
    Background,
    ConsensusUpdate,
    Folder,
    FullImageResult,
    ImageTask,
    PreviewResult,
    ReviewResult,
    SaveResult,
    SaveTask,
    ScanResult,
    StyleUpdate,
    TagResult,
)
from nekotagger.gui_zoom import ImagePreviewDialog
from nekotagger.inference import prediction_names
from nekotagger.tag_filters import normalize_tag_name

EDIT_ACTIONS: tuple[EditOperation, ...] = ("add", "remove", "rename")


@dataclass(frozen=True, slots=True)
class Edit:
    index: int
    draft: Tags | None
    dismissed: frozenset[str]
    proposals: dict[str, str] | None
    skipped_style: StyleReview | None


def _plain_label(text: str = "") -> QLabel:
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    return label


def _size_tag_list(widget: QListWidget, minimum_rows: int) -> None:
    rows = max(1, widget.count())
    row_height = widget.sizeHintForRow(0) if widget.count() else widget.fontMetrics().height()
    border = 2 * widget.frameWidth() + 5
    widget.setMaximumHeight(rows * row_height + border)
    widget.setMinimumHeight(min(rows, minimum_rows) * row_height + border)


class MainWindow(QMainWindow):
    def __init__(
        self,
        *,
        settings: AnalysisSettings | None = None,
        settings_store: QSettings | None = None,
        output_root: Path | None = None,
        recursive: bool = False,
    ) -> None:
        super().__init__()
        self.setWindowTitle("nekotagger")
        self.settings = settings or AnalysisSettings()
        self.review_urls = {self.settings.review_url.rstrip("/")}
        self.settings_store = settings_store
        self.output_root = output_root
        self.folder: Folder | None = None
        self.project: Project | None = None
        self.project_changes: set[int] = set()
        self.project_info_changed = False
        self.project_error = ""
        self.background = Background()
        self.history: list[list[Edit]] = []
        self.preview_pending: set[int] = set()
        self.preview_invalidated: set[int] = set()
        self.preview_unavailable: set[int] = set()
        self.zoom_request = 0
        self.zoom_source: Path | None = None
        self.zoom_cancel = Event()
        self.zoom_dialog: ImagePreviewDialog | None = None
        self.scanning = False
        self.saving = False
        self.batch = False
        self.notice = ""

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.setCentralWidget(scroll)
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(12, 10, 12, 8)
        layout.setSpacing(9)
        toolbar = QHBoxLayout()
        layout.addLayout(toolbar)
        self.open_button = QPushButton("フォルダーを開く…")
        self.open_button.clicked.connect(self._choose_folder)
        toolbar.addWidget(self.open_button)
        project_button = QPushButton("作業ファイル")
        project_menu = QMenu(project_button)
        project_menu.setAttribute(Qt.WidgetAttribute.WA_WindowPropagation)
        self.create_project_action = project_menu.addAction(
            "作業ファイルを作成…", self._choose_new_project,
        )
        self.open_project_action = project_menu.addAction(
            "作業ファイルを開く…", self._choose_project,
        )
        self.retry_checkpoint = project_menu.addAction("自動保存を再試行", self._checkpoint)
        project_button.setMenu(project_menu)
        toolbar.addWidget(project_button)
        self.output_button = QPushButton("出力先…")
        output_menu = QMenu(self.output_button)
        output_menu.setAttribute(Qt.WidgetAttribute.WA_WindowPropagation)
        output_menu.addAction("画像と同じフォルダー", self._use_image_folder)
        output_menu.addAction("別のフォルダー…", self._choose_output)
        self.output_button.setMenu(output_menu)
        toolbar.addWidget(self.output_button)
        self.recursive = QCheckBox("サブフォルダーも含める")
        self.recursive.setChecked(recursive)
        toolbar.addWidget(self.recursive)
        toolbar.addStretch()
        self.progress = _plain_label()
        toolbar.addWidget(self.progress)
        self.font_size = QComboBox()
        self.font_size.setAccessibleName("文字サイズ")
        self.font_size.addItem("小", "small")
        self.font_size.addItem("大", "large")
        if settings_store is not None and settings_store.value("window/font_size") == "large":
            self.font_size.setCurrentIndex(1)
        toolbar.addWidget(_plain_label("文字サイズ"))
        toolbar.addWidget(self.font_size)
        configure = QPushButton("推論設定…")
        configure.clicked.connect(self._configure)
        toolbar.addWidget(configure)
        self.path_label = _plain_label("画像フォルダーを開いてください")
        self.path_label.setMinimumWidth(0)
        self.path_label.setWordWrap(True)
        self.path_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.path_label)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        layout.addWidget(splitter, 1)
        image_list = QWidget()
        list_layout = QVBoxLayout(image_list)
        list_layout.setContentsMargins(0, 0, 0, 0)
        splitter.addWidget(image_list)
        action_bar = QHBoxLayout()
        list_layout.addLayout(action_bar)
        self.selection_count = _plain_label()
        action_bar.addWidget(self.selection_count)
        action_bar.addStretch()
        self.filter_box = QComboBox()
        self.filter_box.setAccessibleName("ファイルの絞り込み")
        self.filter_box.addItems((
            "すべての画像", "削除候補あり", "未保存", "処理エラー", "描法の追加候補あり",
        ))
        action_bar.addWidget(self.filter_box)
        self.batch_button = QPushButton("一括編集")
        self.batch_button.clicked.connect(self._toggle_batch)
        action_bar.addWidget(self.batch_button)
        self.analyze_button = QToolButton()
        self.analyze_button.setText("選択画像をタグ付け")
        self.analyze_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.analyze_button.setToolTip("選択した方式でタグを予測します。")
        self.analyze_button.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        analysis_menu = QMenu(self.analyze_button)
        analysis_menu.setAttribute(Qt.WidgetAttribute.WA_WindowPropagation)
        self.review_action = analysis_menu.addAction(
            "現在のタグをLLMでレビュー", self._review_selected,
        )
        self.style_action = analysis_menu.addAction(
            "描法タグをLLMで補完", self._style_selected,
        )
        self.analyze_button.setMenu(analysis_menu)
        self.analyze_button.clicked.connect(self._analyze_selected)
        action_bar.addWidget(self.analyze_button)

        self.model = ImageTableModel(self)
        self.filtered = ImageFilter(self.model)
        self.view = ImageTable()
        self.view.setAccessibleName("画像とタグの一覧")
        self.view.setModel(self.filtered)
        self.view.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.view.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.view.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.view.setAlternatingRowColors(True)
        self.view.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.view.setIconSize(QSize(94, 63))
        self.view.setShowGrid(False)
        self.view.verticalHeader().hide()
        self.view.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        header = self.view.horizontalHeader()
        header.setMinimumSectionSize(28)
        for column, width in ((CHECK, 30), (THUMBNAIL, 102), (FILE, 177)):
            header.resizeSection(column, width)
        header.setSectionResizeMode(CHECK, QHeaderView.ResizeMode.Fixed)
        for column in (TAGS, REVIEW):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Stretch)
            self.view.setItemDelegateForColumn(column, TagChips(self.view))
        list_layout.addWidget(self.view)

        editor_scroll = QScrollArea()
        editor_scroll.setWidgetResizable(True)
        editor_scroll.setMinimumWidth(280)
        splitter.addWidget(editor_scroll)
        editor = QWidget()
        editor_layout = QVBoxLayout(editor)
        self.editor_title = _plain_label("タグ編集")
        self.editor_title.setWordWrap(True)
        editor_layout.addWidget(self.editor_title)
        self.editor_info = _plain_label()
        self.editor_info.setWordWrap(True)
        self.editor_info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        editor_layout.addWidget(self.editor_info)
        self.resolve_conflict = QPushButton("変更されたファイルを確認…")
        self.resolve_conflict.clicked.connect(self._resolve_external)
        editor_layout.addWidget(self.resolve_conflict)
        self.preview = _plain_label()
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setFixedHeight(140)
        editor_layout.addWidget(self.preview)
        self.zoom = QPushButton("プレビューを拡大")
        self.zoom.clicked.connect(self._zoom)
        editor_layout.addWidget(self.zoom)
        self.style_editor = StyleEditor()
        self.style_editor.decide.connect(self._style_decision)
        self.style_editor.retry.connect(self._retry_style)
        editor_layout.addWidget(self.style_editor)
        self.saved_label = _plain_label("保存するタグ")
        editor_layout.addWidget(self.saved_label)
        self.saved_list = QListWidget()
        self.saved_list.setAccessibleName("保存するタグ")
        self.saved_list.setUniformItemSizes(True)
        self.saved_list.itemClicked.connect(self._pick_tag)
        self.saved_list.itemDoubleClicked.connect(self._rename_tag)
        editor_layout.addWidget(self.saved_list, 2)
        self.rating_editor = RatingEditor()
        self.rating_editor.changed.connect(self._set_rating)
        editor_layout.addWidget(self.rating_editor)
        self.consensus_editor = ConsensusEditor()
        self.consensus_editor.edit.connect(self._edit_consensus_tag)
        self.saved_list.currentItemChanged.connect(self.consensus_editor.select_saved)
        self.saved_list.itemClicked.connect(self.consensus_editor.select_saved)
        editor_layout.addWidget(self.consensus_editor)
        self.retry_review = QPushButton("LLM確認だけ再試行")
        self.retry_review.clicked.connect(self._retry_consensus)
        editor_layout.addWidget(self.retry_review)
        self.use_predictions = QPushButton("予測を反映…")
        self.use_predictions.clicked.connect(self._replace_with_predictions)
        editor_layout.addWidget(self.use_predictions)

        review_label = _plain_label("LLM の削除候補")
        editor_layout.addWidget(review_label)
        self.proposals = QListWidget()
        self.proposals.setAccessibleName("LLM の削除候補")
        self.proposals.setUniformItemSizes(True)
        self.proposals.currentItemChanged.connect(self._review_item_changed)
        editor_layout.addWidget(self.proposals, 1)
        self.reason = _plain_label()
        self.reason.setWordWrap(True)
        self.reason.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        editor_layout.addWidget(self.reason)
        review_actions = QHBoxLayout()
        self.keep = QPushButton("保持")
        self.remove = QPushButton("削除")
        self.keep.clicked.connect(lambda: self._review_decision(keep=True))
        self.remove.clicked.connect(lambda: self._review_decision(keep=False))
        review_actions.addStretch()
        review_actions.addWidget(self.keep)
        review_actions.addWidget(self.remove)
        editor_layout.addLayout(review_actions)
        self.review_widgets = (review_label, self.proposals, self.reason, self.keep, self.remove)
        for tags in (self.saved_list, self.proposals):
            # Let the viewport and the explicit row bounds determine the list heights.
            tags.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)

        self.edit_form = QWidget()
        form = QFormLayout(self.edit_form)
        form.setContentsMargins(0, 5, 0, 0)
        self.operation = QComboBox()
        self.operation.addItems(("追加", "削除", "リネーム"))
        self.operation.currentIndexChanged.connect(self._refresh_edit_plan)
        form.addRow("操作", self.operation)
        self.tag_input = QLineEdit()
        self.tag_input.setPlaceholderText("タグ名")
        self.tag_input.textChanged.connect(self._refresh_edit_plan)
        self.tag_input.returnPressed.connect(self._apply_edit)
        form.addRow("タグ", self.tag_input)
        self.replacement = QLineEdit()
        self.replacement.textChanged.connect(self._refresh_edit_plan)
        self.replacement.returnPressed.connect(self._apply_edit)
        self.replacement_label = _plain_label("変更後")
        self.replacement_label.setBuddy(self.replacement)
        form.addRow(self.replacement_label, self.replacement)
        edit_actions = QHBoxLayout()
        self.impact = _plain_label()
        edit_actions.addWidget(self.impact, 1)
        self.apply_edit = QPushButton("反映")
        self.apply_edit.clicked.connect(self._apply_edit)
        edit_actions.addWidget(self.apply_edit)
        form.addRow(edit_actions)
        editor_layout.addWidget(self.edit_form)
        editor_layout.addStretch()
        editor_scroll.setWidget(editor)
        splitter.setStretchFactor(0, 1)
        splitter.setSizes([895, 330])

        footer = QHBoxLayout()
        layout.addLayout(footer)
        self.status = _plain_label()
        self.status.setWordWrap(True)
        footer.addWidget(self.status, 1)
        self.undo_button = QPushButton("元に戻す")
        self.undo_button.clicked.connect(self._undo)
        footer.addWidget(self.undo_button)
        self.save_button = QPushButton("保存")
        self.save_button.clicked.connect(self._save)
        footer.addWidget(self.save_button)
        scroll.setWidget(central)
        QShortcut(QKeySequence.StandardKey.Undo, self).activated.connect(self._undo)
        QShortcut(QKeySequence.StandardKey.Save, self).activated.connect(self._save)
        QShortcut(QKeySequence.StandardKey.Open, self).activated.connect(self._choose_folder)

        self.view.selectionModel().selectionChanged.connect(self._selection_changed)
        self.view.selectionModel().currentRowChanged.connect(self._refresh_editor)
        self.view.selectionModel().currentRowChanged.connect(self._project_focus_changed)
        self.filter_box.currentIndexChanged.connect(self._set_filter)
        self.recursive.toggled.connect(self._change_recursion)
        self.timer = QTimer(self)
        self.timer.setInterval(45)
        self.timer.timeout.connect(self._poll)
        self.timer.start()
        self.font_size.currentIndexChanged.connect(self._apply_font_size)
        self._apply_font_size()
        self._refresh_editor()
        self._refresh_status()
        self._restore_window_size()

    def _apply_font_size(self) -> None:
        scale = 1.5 if self.font_size.currentData() == "large" else 1.0
        font = QApplication.font()
        title_font = QApplication.font()
        title_font.setBold(True)
        if font.pointSizeF() > 0:
            title_font.setPointSizeF((font.pointSize() + 2) * scale)
            font.setPointSizeF(font.pointSizeF() * scale)
        else:
            title_font.setPixelSize(round((font.pixelSize() + 2) * scale))
            font.setPixelSize(round(font.pixelSize() * scale))
        self.setFont(font)
        QToolTip.setFont(font)
        self.editor_title.setFont(title_font)
        self.view.verticalHeader().setDefaultSectionSize(round(75 * scale))
        _size_tag_list(self.saved_list, 4)
        _size_tag_list(self.proposals, 3)

    def _restore_window_size(self) -> None:
        store = self.settings_store
        saved = store.value("window/size") if store is not None else None
        self._preferred_size = (
            saved if isinstance(saved, QSize) and not saved.isEmpty() else QSize(1250, 760)
        )
        # Create the native window while hidden so Qt knows its monitor and frame margins.
        self.winId()
        handle = self.windowHandle()
        work_area = handle.screen().availableGeometry()
        available = work_area.marginsRemoved(handle.frameMargins()).size().expandedTo(QSize(1, 1))
        self.setMinimumSize(self.minimumSizeHint().boundedTo(available))
        self.resize(self._preferred_size.boundedTo(available))
        self._auto_fitted_size = self.size() if self.size() != self._preferred_size else None

        pos = handle.framePosition()
        x = max(work_area.x(), min(pos.x(), work_area.x() + available.width() - self.width()))
        y = max(work_area.y(), min(pos.y(), work_area.y() + available.height() - self.height()))
        if x != pos.x() or y != pos.y():
            self.move(x, y)
        self._last_maximized = False
        if store is not None and store.value("window/maximized", "false", type=str) == "true":
            # A hidden QWidget defers its geometry changes. Give the native window
            # the fitted normal bounds before the window manager records them.
            handle.resize(self.size())
            handle.setFramePosition(x, y)
            self.setWindowState(Qt.WindowState.WindowMaximized)

    def resizeEvent(self, event: QResizeEvent) -> None:
        if (
            self.isVisible() and not self.isMaximized() and not self.isMinimized()
            and event.oldSize() == self._auto_fitted_size
        ):
            self._auto_fitted_size = None
        super().resizeEvent(event)

    def changeEvent(self, event: QEvent) -> None:
        if event.type() == QEvent.Type.WindowStateChange and not self.isMinimized():
            self._last_maximized = self.isMaximized()
        super().changeEvent(event)

    def _save_window_size(self) -> None:
        store = self.settings_store
        if store is None:
            return
        size = self.normalGeometry().size()
        if size.isEmpty() or size == self._auto_fitted_size:
            size = self._preferred_size
        store.setValue("window/size", size)
        store.setValue("window/maximized", self._last_maximized)
        store.setValue("window/font_size", self.font_size.currentData())
        store.sync()

    def _configure(self) -> None:
        dialog = SettingsDialog(self.settings, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.settings = dialog.settings
            self.review_urls.add(self.settings.review_url.rstrip("/"))
            self.project_info_changed = True
            self.notice = "推論設定を更新しました。次に開始する解析から適用します。"
            if self.settings_store is not None:
                if save_inference_settings(self.settings_store, self.settings):
                    self.notice = "推論設定を保存しました。次に開始する解析から適用します。"
                else:
                    self.notice = "設定の保存に失敗しました。今回の起動中は変更を適用します。"
            self._refresh_editor()
            self._refresh_status()

    def _choose_folder(self) -> None:
        if self.saving:
            return
        start = str(self.folder.root) if self.folder else str(Path.cwd())
        folder = QFileDialog.getExistingDirectory(self, "画像フォルダーを開く", start)
        if folder:
            self.open_folder(Path(folder))

    def _choose_output(self) -> None:
        if self.saving:
            return
        start = str(self.folder.output) if self.folder else str(Path.cwd())
        output = QFileDialog.getExistingDirectory(self, "タグの出力先を選ぶ", start)
        if output:
            self._set_output(Path(output))

    def _use_image_folder(self) -> None:
        self._set_output(None)

    def _choose_new_project(self) -> None:
        if not self.folder:
            return
        name, _ = QFileDialog.getSaveFileName(
            self, "新しい作業ファイル", str(self.folder.root / "作業.nekotagger"),
            "nekotagger 作業ファイル (*.nekotagger)",
            options=QFileDialog.Option.DontConfirmOverwrite,
        )
        if name:
            path = Path(name)
            if path.suffix.lower() != ".nekotagger":
                path = path.with_name(path.name + ".nekotagger")
            self.create_project(path)

    def _choose_project(self) -> None:
        name, _ = QFileDialog.getOpenFileName(
            self, "作業ファイルを開く", "", "nekotagger 作業ファイル (*.nekotagger)",
        )
        if name:
            self.open_project(Path(name))

    def _project_focus_changed(self) -> None:
        if self.project:
            self.project_info_changed = True

    def _write_project(self, project: Project, indexes: Iterable[int]) -> None:
        assert self.folder is not None
        project.write(
            self.folder.root, self.folder.output, self.folder.recursive, self.settings,
            self._focused(), self.model.rows, indexes,
        )

    def _checkpoint(self) -> bool:
        if not self.project or not (self.project_changes or self.project_info_changed):
            return True
        try:
            self._write_project(self.project, self.project_changes)
        except (OSError, sqlite3.Error, ValueError) as error:
            self.project_error = str(error)
            self._refresh_status()
            return False
        self.project_changes.clear()
        self.project_info_changed = False
        if self.project_error:
            self.project_error = ""
            self._refresh_status()
        return True

    def create_project(self, path: Path) -> None:
        if self.folder is None or self.scanning or self.saving:
            return
        project = None
        try:
            project = Project.connect(path, create=True)
            self._write_project(project, range(len(self.model.rows)))
        except (OSError, sqlite3.Error, ValueError) as error:
            if project is not None:
                project.close()
                project.path.unlink(missing_ok=True)
            QMessageBox.warning(self, "作業ファイルを作成できません", str(error))
            return
        if self.project:
            self._checkpoint()
            self.project.close()
        self.project = project
        self.project_changes.clear()
        self.project_info_changed = False
        self.project_error = ""
        self.setWindowTitle(f"{path.name} — nekotagger")
        self.notice = "作業ファイルに自動保存します。"
        self._refresh_status()

    def open_project(self, path: Path) -> None:
        if self.saving or (self.project and path.absolute() == self.project.path):
            return
        project = None
        try:
            project = Project.connect(path)
            state = project.read()
        except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, RecursionError) as error:
            if project:
                project.close()
            QMessageBox.warning(self, "作業ファイルを開けません", str(error))
            return
        if not self._confirm_discard():
            project.close()
            return
        self._switch_folder(state.root, state.output, state.recursive)
        self.output_root = state.output if state.output != state.root else None
        self.scanning = False
        with QSignalBlocker(self.recursive):
            self.recursive.setChecked(state.recursive)
        # A project can refer to several endpoints if settings changed mid-batch.
        destinations = {state.settings.review_url.rstrip("/")}
        destinations.update(
            row.task_settings.review_url.rstrip("/") for row in state.rows
            if row.task_settings and not PENDING.isdisjoint((row.tagger, row.review))
        )
        destinations.update(
            row.style.settings.review_url.rstrip("/") for row in state.rows
            if row.style and row.checking_style
        )
        unknown = destinations - self.review_urls - {""}
        if unknown:
            answer = QMessageBox.question(
                self, "作業ファイルのLLM接続先",
                "以下の接続先で画像・タグの送信を再開しますか?\n" + "\n".join(sorted(unknown)),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer == QMessageBox.StandardButton.Yes:
                self.review_urls.update(unknown)
        saved_url = state.settings.review_url.rstrip("/")
        if not saved_url or saved_url in self.review_urls:
            self.settings = state.settings
        else:
            self.settings = replace(state.settings, review_url=self.settings.review_url,
                                    review_model=self.settings.review_model)
        self.filter_box.setCurrentIndex(0)
        self.model.reset_rows(state.rows)
        self.project = project
        self.project_changes.update(state.reconciled)
        self.setWindowTitle(f"{path.name} — nekotagger")
        if state.rows:
            focus = state.focus or 0
            if not 0 <= focus < len(state.rows):
                focus = 0
            self.view.setCurrentIndex(self.filtered.index(focus, FILE))
        self.notice = "作業ファイルを開きました。"
        self._resume_rows(range(len(state.rows)))
        self._refresh_editor()
        self._refresh_status()
        self._request_previews()

    def _resume_rows(self, indexes: Iterable[int]) -> None:
        if self.folder is None:
            return
        tagging: dict[AnalysisSettings, list[ImageTask]] = {}
        drafts: dict[AnalysisSettings, list[tuple[ImageTask, Tags]]] = {}
        for i in indexes:
            row = self.model.rows[i]
            if row.file_error or not row.busy:
                continue
            if row.checking_style:
                self._submit_style(i)
            if PENDING.isdisjoint((row.tagger, row.review)):
                continue
            settings = row.task_settings or self.settings
            task = ImageTask(i, row.request, row.job.source)
            if (settings.review_url or settings.mode == TaggingMode.CONSENSUS) and (
                not settings.review_url or settings.review_url.rstrip("/") not in self.review_urls
            ):
                error = "LLM接続先を確認してから再試行してください。"
                if row.tagger in PENDING:
                    row.tagger, row.tag_error = "failed", error
                else:
                    row.review, row.review_error = "failed", error
            elif row.tagger in PENDING:
                tagging.setdefault(settings, []).append(task)
            elif row.consensus_plan is not None and row.review_jpeg is not None:
                self.background.review_consensus(
                    self.folder, task, row.consensus_plan, settings, row.review_jpeg,
                )
            elif row.review_tags is not None:
                if row.review_eligible is None:
                    drafts.setdefault(settings, []).append((task, row.review_tags))
                else:
                    self.background.review_tags(
                        self.folder, task, row.review_tags, settings, row.review_eligible,
                    )
            else:
                row.review, row.review_error = "failed", "再開に必要な照会内容がありません。"
            if self.project:
                self.project_changes.add(i)
        for settings, tasks in tagging.items():
            self.background.analyze(self.folder, tasks, settings)
        for settings, review_tasks in drafts.items():
            self.background.review(self.folder, review_tasks, settings)

    def _resolve_external(self) -> None:
        index = self._focused()
        if index is None or self.folder is None or self.saving:
            return
        row = self.model.rows[index]
        if not row.external_conflict:
            return
        fresh = read_row(row.job, self.folder.root)
        if fresh.file_error:
            QMessageBox.warning(self, "ファイルを確認できません", fresh.file_error)
            return
        source_changed = row.source_stamp != fresh.source_stamp
        detail = ("変更された画像でタグ付けをやり直します。" if source_changed
                  else "現在のタグファイルを保存時の基準にします。")
        answer = QMessageBox.question(
            self, "外部変更の確認",
            f"{row.name}\n{detail}\n手直し途中の下書きを残して再開しますか?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        if row.draft != row.saved_tags:
            fresh.draft = row.draft
        if source_changed:
            self.model.previews.pop(index, None)
            self.preview_unavailable.discard(index)
            if index in self.preview_pending:
                self.preview_invalidated.add(index)
            self.zoom_source = None
            fresh.request = row.request
            self.model.rows[index] = fresh
            self._request_analysis([index])
        else:
            row.draft = fresh.draft
            row.saved_tags = fresh.saved_tags
            row.saved_bytes = fresh.saved_bytes
            row.external_conflict, row.file_error = False, ""
            row.save_error = ""
            self._resume_rows([index])
        self._rows_changed({index})

    def _set_output(self, output: Path | None) -> None:
        if output != self.output_root and not self.saving and self._confirm_discard():
            self.output_root = output
            if self.folder:
                self._start_scan(self.folder.root)
            else:
                self.path_label.setText(
                    f"出力先  {output}" if output else "画像フォルダーを開いてください"
                )

    def _change_recursion(self, enabled: bool) -> None:
        if self.folder is None or self.folder.recursive == enabled:
            return
        if not self.saving and self._confirm_discard():
            self._start_scan(self.folder.root)
        else:
            with QSignalBlocker(self.recursive):
                self.recursive.setChecked(self.folder.recursive)

    def open_folder(self, path: Path) -> None:
        if not self.saving and self._confirm_discard():
            self._start_scan(path)

    def _switch_folder(self, root: Path, output: Path, recursive: bool) -> None:
        if self.project is not None:
            self.project.close()
            self.project = None
        self.project_changes.clear()
        self.project_error = ""
        self.project_info_changed = False
        self.setWindowTitle("nekotagger")
        if self.folder is not None:
            self.folder.stopped.set()
        self.folder = Folder(root, output, recursive, Event())
        self.history.clear()
        self.preview_pending.clear()
        self.preview_invalidated.clear()
        self.preview_unavailable.clear()
        self.batch = False
        self.notice = ""
        self.path_label.setText(f"{root}    →    {output}" if root != output else str(root))
        self.model.reset_rows([])
        self._sync_zoom()

    def _start_scan(self, path: Path) -> None:
        root = path.expanduser().absolute()
        output = self.output_root.expanduser().absolute() if self.output_root else root
        self._switch_folder(root, output, self.recursive.isChecked())
        assert self.folder is not None
        self.scanning = True
        self.background.scan(self.folder)
        self._refresh_editor()
        self._refresh_status()

    def _confirm_discard(self) -> bool:
        if self.project is not None:
            self._poll(drain=True)
            if self._checkpoint():
                return True
            answer = QMessageBox.question(
                self, "作業ファイルに保存できません",
                self.project_error + "\n保存できなかった変更を破棄しますか?",
                QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            return answer == QMessageBox.StandardButton.Discard
        if not any(row.dirty for row in self.model.rows):
            return True
        answer = QMessageBox.question(
            self,
            "未保存のタグ",
            "未保存のタグを破棄しますか?",
            QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        return answer == QMessageBox.StandardButton.Discard

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.saving or not self._confirm_discard():
            event.ignore()
            return
        self._save_window_size()
        if self.zoom_dialog is not None:
            self.zoom_dialog.reject()
        self.timer.stop()
        if self.folder:
            self.folder.stopped.set()
        if self.project:
            self.project.close()
            self.project = None
        self.background.close()
        super().closeEvent(event)

    def _request_analysis(self, indexes: list[int], *, review_existing: bool = False) -> None:
        if not self.folder or self.saving:
            return
        tag_tasks = []
        review_tasks = []
        changed = set()
        for index in indexes:
            row = self.model.rows[index]
            if (row.busy or row.file_error
                    or (review_existing and (not self.settings.review_url or not row.draft))):
                continue
            row.request += 1
            row.review_error = ""
            row.proposals = {}
            row.dismissed = frozenset()
            row.consensus_plan = None
            row.review_jpeg = None
            row.task_settings = self.settings
            row.review_tags = None
            row.review_eligible = None
            task = ImageTask(index, row.request, row.job.source)
            if review_existing and row.draft:
                row.review = "queued"
                row.review_tags = row.draft
                review_tasks.append((task, row.draft))
            else:
                row.tagger = "queued"
                row.review = "idle"
                row.tag_error = ""
                row.predictions = None
                row.consensus = None
                tag_tasks.append(task)
            changed.add(index)
        if tag_tasks:
            self.background.analyze(self.folder, tag_tasks, self.settings)
        if review_tasks:
            self.background.review(self.folder, review_tasks, self.settings)
        if changed:
            self.notice = ""
            self._rows_changed(changed)

    def _analyze_selected(self) -> None:
        self._request_analysis(sorted(self.model.selected))

    def _review_selected(self) -> None:
        self._request_analysis(sorted(self.model.selected), review_existing=True)

    def _submit_style(self, index: int) -> None:
        row = self.model.rows[index]
        assert self.folder and row.style
        settings = row.style.settings
        if not settings.can_check_style or settings.review_url.rstrip("/") not in self.review_urls:
            row.style.stage = "failed"
            row.style.error = "LLM接続先を確認してから再試行してください。"
        else:
            task = ImageTask(index, row.request, row.job.source)
            self.background.check_style(self.folder, task, settings)
        if self.project:
            self.project_changes.add(index)

    def _style_selected(self) -> None:
        self._request_styles(sorted(self.model.selected))

    def _retry_style(self) -> None:
        index = self._focused()
        if index is not None:
            self._request_styles([index])

    def _request_styles(self, indexes: list[int]) -> None:
        if not self.folder or self.saving or not self.settings.can_check_style:
            return
        changed = set()
        for index in indexes:
            row = self.model.rows[index]
            if row.busy or row.file_error or row.draft is None:
                continue
            row.request += 1
            row.style = StyleReview(self.settings)
            self._submit_style(index)
            changed.add(index)
        if changed:
            self.notice = ""
            self._rows_changed(changed)

    def _style_decision(self, add: bool) -> None:
        index = self._focused()
        if index is None or self.saving:
            return
        row = self.model.rows[index]
        if row.file_error or row.draft is None or not (tag := row.pending_style()):
            return
        tags = edit_tags(row.draft, "add", tag) if add else row.draft
        self._commit_edits({index: tags}, dismiss_style=not add)

    def _retry_consensus(self) -> None:
        index = self._focused()
        if index is None or not self.folder or self.saving:
            return
        row = self.model.rows[index]
        if row.review != "failed" or not self.settings.review_url or row.file_error or row.busy:
            return
        row.request += 1
        row.review = "queued"
        row.review_error = ""
        row.task_settings = replace(
            row.task_settings or self.settings, review_url=self.settings.review_url,
            review_model=self.settings.review_model,
        )
        self._resume_rows([index])
        self._rows_changed({index})

    def _poll(self, *, drain: bool = False) -> None:
        changed: set[int] = set()
        preview_only: set[int] = set()
        for _ in count() if drain else range(64):
            try:
                result = self.background.results.get_nowait()
            except Empty:
                break
            if result.folder is not self.folder:
                continue
            if isinstance(result, ScanResult):
                self._scan_done(result)
            elif isinstance(result, PreviewResult):
                self._preview_done(result)
                preview_only.add(result.index)
            elif isinstance(result, FullImageResult):
                self._full_image_done(result)
            elif isinstance(result, SaveResult):
                changed.update(self._save_done(result))
            elif isinstance(result, TagResult | ReviewResult | ConsensusUpdate | StyleUpdate):
                index = result.task.index
                row = self.model.rows[index]
                if result.task.request != row.request:
                    continue
                if isinstance(result, StyleUpdate):
                    if row.style is None or not row.checking_style:
                        continue
                    if result.error:
                        row.style.stage, row.style.error = "failed", result.error
                    elif result.observation is None:
                        row.style.stage = "running"
                    else:
                        row.finish_style(result.observation, saving=self.saving)
                elif isinstance(result, ReviewResult):
                    self._review_done(row, result)
                else:
                    fresh = row.draft is None
                    if isinstance(result, TagResult):
                        self._tag_done(row, result)
                        ready = result.predictions is not None
                    else:
                        self._consensus_done(row, result)
                        ready = result.result is not None
                    if ready and result.settings and result.settings.auto_style:
                        row.style = StyleReview(
                            result.settings, auto_add=fresh and result.settings.auto_accept_style,
                        )
                        self._submit_style(index)
                changed.add(index)
        if changed:
            self._rows_changed(changed)
        for index in preview_only:
            thumb = self.model.index(index, THUMBNAIL)
            self.model.dataChanged.emit(thumb, thumb, [Qt.ItemDataRole.DecorationRole])
        if self._focused() in preview_only:
            self._show_preview()
        self._request_previews()
        if not self.project_error:
            self._checkpoint()

    def _scan_done(self, result: ScanResult) -> None:
        self.scanning = False
        self.notice = result.error or ("対象の画像がありません。" if not result.rows else "")
        self.filter_box.setCurrentIndex(0)
        self.model.reset_rows(result.rows)
        if result.rows:
            self.view.setCurrentIndex(self.filtered.index(0, FILE))
        self._refresh_editor()
        self._refresh_status()
        self._request_analysis(
            [
                index
                for index, row in enumerate(result.rows)
                if row.draft is None and not row.file_error
            ]
        )

    @staticmethod
    def _consensus_done(row: ImageRow, update: ConsensusUpdate) -> None:
        row.tagger = "done"
        row.keep_underscores = update.settings.keep_underscores
        row.consensus_max = update.settings.max_tags
        row.review_error = update.error
        row.review_jpeg = update.jpeg
        if update.result is None:
            row.consensus_plan = update.plan
            row.review = "failed" if update.error else "running"
            return
        row.consensus_plan = None
        row.consensus = update.result
        row.review = "done" if update.plan.routed else "idle"
        if row.draft is None:
            row.draft = update.result.names(row.keep_underscores)

    @staticmethod
    def _tag_done(row: ImageRow, result: TagResult) -> None:
        if result.predictions is None or result.settings is None:
            row.tagger, row.tag_error = "failed", result.error
            return
        row.tagger = "done"
        row.predictions = result.predictions
        row.keep_underscores = result.settings.keep_underscores
        if row.draft is None:
            row.draft = prediction_names(
                result.predictions, keep_underscores=result.settings.keep_underscores
            )
        row.review = "queued" if result.settings.review_url else "idle"
        if result.settings.review_url:
            row.review_tags = tuple(tag.name for tag in result.predictions)
            row.review_eligible = result.eligible

    @staticmethod
    def _review_done(row: ImageRow, result: ReviewResult) -> None:
        if result.error:
            row.review, row.review_error = "failed", result.error
        elif result.proposals is None:
            row.review = "running"
        else:
            row.review, row.proposals = "done", result.proposals
            row.review_error = ""

    def _request_previews(self) -> None:
        if not self.folder or not self.filtered.rowCount() or len(self.preview_pending) >= 16:
            return
        focused = self._focused()
        first = max(0, self.view.rowAt(0))
        end = self.view.rowAt(self.view.viewport().height() - 1)
        if end < 0:
            end = first + self.view.viewport().height() // 75
        indexes = [
            self.filtered.mapToSource(self.filtered.index(i, FILE)).row()
            for i in range(first, min(end + 3, self.filtered.rowCount()))
        ]
        if focused is not None:
            indexes.insert(0, focused)
        for index in indexes:
            if (
                index in self.model.previews
                or index in self.preview_pending
                or (index in self.preview_unavailable)
            ):
                continue
            self.preview_pending.add(index)
            self.background.preview(self.folder, index, self.model.rows[index].job.source)
            if len(self.preview_pending) >= 16:
                break

    def _preview_done(self, result: PreviewResult) -> None:
        self.preview_pending.discard(result.index)
        if result.index in self.preview_invalidated:
            self.preview_invalidated.remove(result.index)
            return
        pixmap = QPixmap()
        if result.data is not None and pixmap.loadFromData(result.data):
            self.model.previews[result.index] = pixmap
            if len(self.model.previews) > 112:
                self.model.previews.popitem(last=False)
        else:
            self.preview_unavailable.add(result.index)

    def _show_preview(self) -> None:
        index = self._focused()
        pixmap = self.model.previews.get(index) if index is not None else None
        self.zoom.setEnabled(index is not None and index not in self.preview_unavailable)
        if index is not None and pixmap is not None and not self.batch:
            self.model.previews.move_to_end(index)
            self.preview.setPixmap(
                pixmap.scaled(
                    280,
                    136,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        else:
            message = "画像を読み込めません" if index in self.preview_unavailable else ""
            self.preview.setText(message)

    def _zoom(self) -> None:
        index = self._focused()
        if index is None or self.folder is None:
            return
        if self.zoom_dialog is not None:
            if self.zoom_dialog.isMinimized():
                self.zoom_dialog.showNormal()
            self.zoom_dialog.raise_()
            self.zoom_dialog.activateWindow()
            return
        row = self.model.rows[index]
        dialog = ImagePreviewDialog(row.name, self)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.zoom_dialog = dialog

        def closed() -> None:
            self.zoom_cancel.set()
            self.zoom_source = None
            self.zoom_dialog = None

        dialog.finished.connect(closed)
        dialog.show()
        self._sync_zoom()

    def _sync_zoom(self) -> None:
        if self.zoom_dialog is None:
            return
        index = self._focused()
        row = self.model.rows[index] if index is not None else None
        source = row.job.source if row is not None else None
        if source == self.zoom_source:
            return
        self.zoom_cancel.set()
        self.zoom_cancel = Event()
        self.zoom_source = source
        self.zoom_request += 1
        self.zoom_dialog.loading(row.name if row else None)
        if self.folder is not None and source is not None:
            self.background.full_image(self.folder, self.zoom_request, source, self.zoom_cancel)

    def _full_image_done(self, result: FullImageResult) -> None:
        dialog = self.zoom_dialog
        if dialog is None or result.request != self.zoom_request:
            return
        if result.pixels is None:
            dialog.show_error(result.error)
        else:
            dialog.show_image(result.size, result.pixels)

    def _focused(self) -> int | None:
        index = self.filtered.mapToSource(self.view.currentIndex())
        return index.row() if index.isValid() else None

    def _set_filter(self, mode: int) -> None:
        self.filtered.set_mode(mode)
        self._ensure_focus()
        self._refresh_editor()
        self._refresh_status()

    def _ensure_focus(self) -> None:
        if (
            not self.view.currentIndex().isValid()
            and not self.model.selected
            and self.filtered.rowCount()
        ):
            self.view.setCurrentIndex(self.filtered.index(0, FILE))

    def _selection_changed(self) -> None:
        selected = {
            self.filtered.mapToSource(index).row()
            for index in self.view.selectionModel().selectedRows()
        }
        self.model.selected = selected
        # Selection can change while the proxy is removing a filtered row. Emitting a
        # source dataChanged here would re-enter the filter and remove that row twice.
        self.view.viewport().update()
        self._refresh_status()
        if self.batch:
            self._refresh_editor()

    def _toggle_batch(self) -> None:
        self.batch = not self.batch
        self._refresh_editor()
        self._refresh_status()

    def _refresh_editor(self, *_: QModelIndex) -> None:
        self._sync_zoom()
        index = self._focused()
        row = self.model.rows[index] if index is not None else None
        individual = row is not None and not self.batch
        self.resolve_conflict.setVisible(bool(individual and row and row.external_conflict))
        self.resolve_conflict.setEnabled(not self.saving)
        for widget in (self.preview, self.zoom, self.saved_label, self.saved_list):
            widget.setVisible(individual)
        self.edit_form.setVisible(self.batch or individual)
        self.use_predictions.hide()
        self.retry_review.hide()
        self.style_editor.show_row(
            row if individual else None, self.saving, self.settings.can_check_style,
        )
        self.rating_editor.show_row(
            row if individual and row and self._uses_integrated_ratings(row) else None, self.saving,
        )
        self.consensus_editor.show_row(row if individual else None, self.saving)
        if not individual:
            for widget in self.review_widgets:
                widget.hide()
        self.editor_title.setText("タグ編集")
        self.editor_info.setText("")
        if self.batch:
            self.editor_title.setText(f"{len(self.model.selected)} 件を一括編集")
            self.editor_info.setText("選択した画像に同じ操作を適用します。")
        elif row is not None:
            self._show_row(row)
        self._refresh_edit_plan()

    def _show_row(self, row: ImageRow) -> None:
        self.editor_title.setText(row.name)
        errors = "\n".join(
            filter(None, (row.tag_error, row.review_error, row.file_error, row.save_error))
        )
        self.editor_info.setText("\n".join(filter(None, (row_status(row), errors))))
        self.editor_info.setToolTip(wrapped_tooltip(str(row.job.target)))
        self._show_preview()
        previous = self.saved_list.currentItem()
        selected_tag = previous.text() if previous else ""
        self.saved_list.clear()
        self.saved_list.addItems(row.draft or ())
        matches = self.saved_list.findItems(selected_tag, Qt.MatchFlag.MatchExactly)
        if matches:
            self.saved_list.setCurrentItem(matches[0])
        _size_tag_list(self.saved_list, 4)
        self.saved_label.setText(f"保存するタグ  {len(row.draft or ())} 件")
        predictions = row.predicted_names()
        differs = predictions is not None and predictions != row.draft
        if differs and predictions is not None:
            before = {normalize_tag_name(t) for t in row.draft or ()}
            after = {normalize_tag_name(t) for t in predictions}
            changes = (
                f"追加 {len(after - before)}・外れる {len(before - after)}"
                if before != after else "並び順・表記のみ"
            )
            self.use_predictions.setText(f"予測を反映…　{changes}")
        self.use_predictions.setVisible(differs and not row.file_error)
        self.use_predictions.setEnabled(not self.saving)
        self.retry_review.setVisible(row.review == "failed" and not row.file_error and (
            row.consensus_plan is not None or row.review_tags is not None
        ))
        self.retry_review.setEnabled(
            not self.saving and not row.busy and bool(self.settings.review_url)
        )
        self.proposals.clear()
        for tag, reason in row.pending_proposals():
            item = QListWidgetItem(tag)
            item.setData(Qt.ItemDataRole.UserRole, reason)
            self.proposals.addItem(item)
        for widget in self.review_widgets:
            widget.setVisible(bool(self.proposals.count()))
        if self.proposals.count():
            _size_tag_list(self.proposals, 3)
            self.proposals.setCurrentRow(0)

    def _review_item_changed(self, current: QListWidgetItem | None, *_: object) -> None:
        self.reason.setText(str(current.data(Qt.ItemDataRole.UserRole)) if current else "")
        self.keep.setEnabled(current is not None and not self.saving)
        self.remove.setEnabled(current is not None and not self.saving)

    def _pick_tag(self, item: QListWidgetItem) -> None:
        self.tag_input.setText(item.text())
        if self.operation.currentIndex() == 0:
            self.operation.setCurrentIndex(1)

    def _rename_tag(self, item: QListWidgetItem) -> None:
        self.operation.setCurrentIndex(2)
        self.tag_input.setText(item.text())
        self.replacement.setText(item.text())
        self.replacement.setFocus()
        self.replacement.selectAll()

    def _targets(self) -> list[int]:
        if self.batch:
            return sorted(self.model.selected)
        index = self._focused()
        return [index] if index is not None else []

    def _edit_plan(self, indexes: list[int]) -> dict[int, Tags]:
        operation = EDIT_ACTIONS[self.operation.currentIndex()]
        tag = validate_tag(self.tag_input.text())
        replacement = validate_tag(self.replacement.text()) if operation == "rename" else ""
        plan = {}
        for index in indexes:
            row = self.model.rows[index]
            if row.draft is None or row.file_error:
                continue
            tags = edit_tags(row.draft, operation, tag, replacement,
                             integrated=self._uses_integrated_ratings(row))
            if tags != row.draft:
                plan[index] = tags
        return plan

    def _refresh_edit_plan(self) -> None:
        rename = self.operation.currentIndex() == 2
        self.replacement.setVisible(rename)
        self.replacement_label.setVisible(rename)
        indexes = self._targets()
        unavailable = sum(
            self.model.rows[i].draft is None or bool(self.model.rows[i].file_error) for i in indexes
        )
        try:
            count = len(self._edit_plan(indexes))
        except InputError:
            count = 0
        self.edit_form.setEnabled(not self.saving and unavailable < len(indexes))
        self.apply_edit.setEnabled(count > 0 and not self.saving)
        extra = f" · 編集待ち {unavailable} 件" if unavailable else ""
        self.impact.setText(f"変更 {count} 件{extra}")

    def _apply_edit(self) -> None:
        if self.saving or not self.apply_edit.isEnabled():
            return
        self._commit_edits(self._edit_plan(self._targets()))

    def _review_decision(self, *, keep: bool) -> None:
        index, item = self._focused(), self.proposals.currentItem()
        if self.saving or index is None or item is None:
            return
        row = self.model.rows[index]
        if row.draft is None:
            return
        tag = item.text()
        draft = row.draft if keep else edit_tags(row.draft, "remove", tag)
        self._commit_edits({index: draft}, dismiss=normalize_tag_name(tag))

    def _replace_with_predictions(self) -> None:
        index = self._focused()
        if self.saving or index is None:
            return
        row = self.model.rows[index]
        tags = row.predicted_names()
        if tags is None or row.file_error:
            return
        before = {normalize_tag_name(t) for t in row.draft or ()}
        after = {normalize_tag_name(t) for t in tags}
        dialog = QMessageBox(self)
        dialog.setWindowTitle("予測を反映")
        if before == after:
            dialog.setText("タグの並び順・表記を予測に合わせますか?")
        else:
            dialog.setText(
                f"追加 {len(after - before)} 件・外れる {len(before - after)} 件を反映しますか?"
            )
            dialog.setDetailedText(
                "追加\n" + ", ".join(sorted(after - before))
                + "\n\n外れるタグ\n" + ", ".join(sorted(before - after))
            )
        dialog.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        dialog.setDefaultButton(QMessageBox.StandardButton.No)
        if dialog.exec() == QMessageBox.StandardButton.Yes:
            self._commit_edits({index: tags})

    def _uses_integrated_ratings(self, row: ImageRow) -> bool:
        return row.consensus is not None or self.settings.mode != TaggingMode.SINGLE

    def _set_rating(self, rating: str) -> None:
        index = self._focused()
        if index is None or self.saving:
            return
        row = self.model.rows[index]
        if row.draft is not None and not row.file_error and self._uses_integrated_ratings(row):
            tags = replace_rating(row.draft, rating or None)
            if tags != row.draft:
                self._commit_edits({index: tags})

    def _edit_consensus_tag(self, tag: str, add: bool) -> None:
        index = self._focused()
        if index is None or self.saving:
            return
        row = self.model.rows[index]
        if row.draft is not None and row.consensus and not row.file_error:
            updated = edit_tags(row.draft, "add" if add else "remove", tag, integrated=True)
            if updated != row.draft:
                self._commit_edits({index: updated})

    def _commit_edits(
        self, plan: dict[int, Tags], *, dismiss: str = "", dismiss_style: bool = False,
    ) -> None:
        if not plan:
            return
        previous = []
        for index, tags in plan.items():
            row = self.model.rows[index]
            # Each review can be rerun independently. Undo a dismissal only
            # against the set of suggestions that was actually on screen.
            previous.append(Edit(
                index, row.draft, row.dismissed, row.proposals if dismiss else None,
                row.style if dismiss_style else None,
            ))
            row.draft = tags
            if dismiss_style and row.style:
                row.style.dismissed = True
            if dismiss:
                row.dismissed = row.dismissed | {dismiss}
        self.history.append(previous)
        self.notice = ""
        self._rows_changed(set(plan))

    def _undo(self) -> None:
        if self.saving or not self.history:
            return
        previous = self.history.pop()
        for edit in previous:
            row = self.model.rows[edit.index]
            row.draft = edit.draft
            if row.proposals is edit.proposals:
                row.dismissed = edit.dismissed
            if row.style is not None and row.style is edit.skipped_style:
                row.style.dismissed = False
        self.notice = "編集を元に戻しました。"
        self._rows_changed({edit.index for edit in previous})

    def _save(self) -> None:
        if self.saving or self.folder is None:
            return
        tasks = [
            SaveTask(index, row.job.target, row.draft, row.saved_bytes,
                     row.job.source if self.project else None, row.source_stamp)
            for index, row in enumerate(self.model.rows)
            if row.dirty and row.draft is not None
        ]
        if tasks:
            self.notice = ""
            self.saving = True
            self.background.save(self.folder, tasks)
            self._refresh_editor()
            self._refresh_status()

    def _save_done(self, result: SaveResult) -> set[int]:
        failed = 0
        for outcome in result.outcomes:
            row = self.model.rows[outcome.task.index]
            row.save_error = outcome.error
            if outcome.data is not None:
                row.saved_bytes = outcome.data
                row.saved_tags = outcome.task.tags
            else:
                failed += 1
                if self.project and outcome.conflict:
                    row.request += 1
                    row.external_conflict = True
                    row.file_error = outcome.error
        self.saving = False
        self.notice = f"{len(result.outcomes) - failed} 件保存"
        if failed:
            self.notice += f" · {failed} 件失敗 (未保存)"
        self._refresh_editor()
        return {outcome.task.index for outcome in result.outcomes}

    def _rows_changed(self, indexes: set[int]) -> None:
        if self.project is not None:
            self.project_changes.update(indexes)
        self.model.changed(indexes)
        self._ensure_focus()
        if self.batch or self._focused() in indexes:
            self._refresh_editor()
        self._refresh_status()

    def _refresh_status(self) -> None:
        rows = self.model.rows
        selected = self.model.selected
        visible = self.filtered.rowCount()
        self.selection_count.setText(f"{visible} / {len(rows)} 件  ·  {len(selected)} 件選択")
        tag_waiting = sum(row.tagger in PENDING and not row.file_error for row in rows)
        llm_waiting = sum(row.review in PENDING and not row.file_error for row in rows)
        llm_waiting += sum(row.checking_style and not row.file_error for row in rows)
        if self.scanning:
            self.progress.setText("画像を探しています…")
        else:
            self.progress.setText(
                f"Tagger 残り {tag_waiting}  ·  LLM 残り {llm_waiting}"
                if tag_waiting or llm_waiting
                else ""
            )
        dirty = sum(row.dirty for row in rows)
        text = "保存中…" if self.saving else f"未保存 {dirty} 件"
        style_count = sum(bool(row.pending_style()) for row in rows)
        if style_count:
            text += f"　描法の追加候補 {style_count} 件"
        self.status.setText(f"{text}    {self.notice}" if self.notice else text)
        if self.project_error:
            self.status.setText(f"作業ファイルの自動保存に失敗: {self.project_error}")
        self.create_project_action.setEnabled(bool(rows) and not self.scanning and not self.saving)
        self.open_project_action.setEnabled(not self.saving)
        self.retry_checkpoint.setVisible(bool(self.project_error))
        self.batch_button.setText("個別編集" if self.batch else "一括編集")
        self.batch_button.setEnabled((self.batch or bool(selected)) and not self.saving)
        self.analyze_button.setEnabled(
            not self.saving
            and any(not rows[i].busy for i in selected)
        )
        self.save_button.setEnabled(bool(dirty) and not self.saving)
        self.review_action.setEnabled(bool(self.settings.review_url) and any(
            rows[i].draft and not rows[i].busy for i in selected
        ))
        self.style_action.setEnabled(self.settings.can_check_style and any(
            rows[i].draft is not None and not rows[i].busy and not rows[i].file_error
            for i in selected
        ))
        self.undo_button.setEnabled(bool(self.history) and not self.saving)
        self.open_button.setEnabled(not self.saving)
        self.output_button.setEnabled(not self.saving)
        self.recursive.setEnabled(not self.saving)
