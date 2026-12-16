"""Category and exact-tag selection, with an offline vocabulary preview."""

from __future__ import annotations

import shlex
from concurrent.futures import Future, ThreadPoolExecutor

from huggingface_hub.errors import LocalEntryNotFoundError
from PySide6.QtCore import QSignalBlocker, Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLineEdit,
    QPlainTextEdit,
    QToolButton,
    QWidget,
)

from nekotagger.consensus import MODELS
from nekotagger.exclusions import ALL_NAMED, MODEL_CATEGORIES, build_prediction_filter
from nekotagger.gui_state import AnalysisSettings
from nekotagger.tag_filters import TagCategory, load_excluded_tags, normalize_tag_name
from nekotagger.taggers.registry import create_tagger
from nekotagger.types import CachedVocabularyProvider

LABELS = {
    TagCategory.ARTIST: "作者名 (artist)",
    TagCategory.STYLE: "作者・作風 (style / PixAI)",
    TagCategory.COPYRIGHT: "作品・シリーズ (copyright)",
    TagCategory.CHARACTER: "キャラクター (character)",
    TagCategory.META: "メタ情報 (meta)",
    TagCategory.RATING: "閲覧区分 (rating)",
    TagCategory.YEAR: "年 (year / Camie)",
    TagCategory.GENERAL: "一般タグ (general)",
}
_PREVIEWS = ThreadPoolExecutor(max_workers=1, thread_name_prefix="category preview")


def parse_excluded_tags(text: str) -> frozenset[str]:
    return load_excluded_tags(text.replace(",", "\n").splitlines(), ())


def _preview(
    tagger: str | None, variant: str | None,
    categories: frozenset[TagCategory], tags: frozenset[str],
) -> str:
    """Use the same exclusions as inference without downloading or loading ONNX weights."""
    models = []
    vocabulary: set[str] = set()
    for name in (tagger,) if tagger else MODELS:
        model = create_tagger(name, variant=variant if tagger else None, device="cpu")
        if not isinstance(model, CachedVocabularyProvider):
            raise ValueError(f"{name} does not support vocabulary preview")
        model.load_cached_vocabulary()
        vocabulary.update(map(normalize_tag_name, model.vocabulary))
        models.append(model)
    excluded = build_prediction_filter(
        models, categories=categories, tags=tags, cached_only=True,
    ).excluded_tags
    examples = [
        "lineart", "hatsune_miku", "vocaloid", "kantoku", "chowbie", "029", "highres",
        "ai-generated", "year_2024", "rating:general", "rating_general", "rating:g",
    ]
    samples = [t for t in examples if t in vocabulary]
    removed = sorted(tags & excluded)
    removed.extend(t for t in samples if t in excluded and t not in tags)
    kept = [t for t in samples if t not in excluded]
    return (
        f"除外対象の語彙 {len(excluded):,} 件\n"
        f"残る例　{', '.join(kept[:4]) or '—'}\n"
        f"除外例　{', '.join(removed[:4]) or '—'}"
    )


class ExclusionBox(QGroupBox):
    def __init__(self, settings: AnalysisSettings, parent: QWidget) -> None:
        super().__init__("予測から除外するタグ", parent)
        grid = QGridLayout(self)
        grid.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        self.named = QCheckBox("固有名をまとめて除外 (全Tagger共通)")
        self.named.clicked.connect(self._toggle_named)
        grid.addWidget(self.named, 0, 0, 1, 2)
        named_grid = QGridLayout()
        named_grid.setContentsMargins(self.named.sizeHint().height(), 0, 0, 5)
        grid.addLayout(named_grid, 1, 0, 1, 2)
        self.checks = {}
        for i, (category, label) in enumerate(LABELS.items()):
            check = QCheckBox(label)
            check.setChecked(category in settings.excluded_categories)
            check.toggled.connect(self._update)
            self.checks[category] = check
            if category in ALL_NAMED:
                named_grid.addWidget(check, i // 2, i % 2)
            else:
                grid.addWidget(check, i // 2, i % 2)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        grid.addWidget(self.hint, 4, 0, 1, 2)
        self.expand = QToolButton()
        self.expand.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.expand.setAutoRaise(True)
        self.expand.setCheckable(True)
        grid.addWidget(self.expand, 5, 0, 1, 2)
        self.editor = QPlainTextEdit(self)
        self.editor.setAccessibleName("個別に除外するタグ")
        self.editor.setPlaceholderText("カンマまたは改行で区切る (例: ai-generated, blue eyes)")
        self.editor.setFixedHeight(self.editor.fontMetrics().lineSpacing() * 3 + 14)
        self.editor.setPlainText("\n".join(sorted(settings.excluded_tags)))
        self.editor.textChanged.connect(self._update)
        grid.addWidget(self.editor, 6, 0, 1, 2)
        self.expand.toggled.connect(self._expand)
        self._expand(False)
        self.preview = QLabel()
        self.preview.setTextFormat(Qt.TextFormat.PlainText)
        self.preview.setWordWrap(True)
        grid.addWidget(self.preview, 7, 0, 1, 2)
        self.cli = QLineEdit()
        self.cli.setReadOnly(True)
        self.cli.setAccessibleName("CLIの除外オプション")
        self.cli.setPlaceholderText("除外指定なし")
        cli_row = QHBoxLayout()
        cli_row.addWidget(QLabel("CLI 相当"))
        cli_row.addWidget(self.cli)
        grid.addLayout(cli_row, 8, 0, 1, 2)
        self._future: Future[str] | None = None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._refresh_preview)

    def _expand(self, expanded: bool) -> None:
        self.expand.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        self.editor.setVisible(expanded)

    def set_model(self, tagger: str | None, variant: str | None) -> None:
        self._tagger, self._variant = tagger, variant
        for category, check in self.checks.items():
            check.setEnabled(tagger is None or category in MODEL_CATEGORIES[tagger])
        self._update()

    @property
    def categories(self) -> frozenset[TagCategory]:
        return frozenset(c for c, check in self.checks.items() if check.isChecked())

    @property
    def tags(self) -> frozenset[str]:
        return parse_excluded_tags(self.editor.toPlainText())

    def _toggle_named(self, checked: bool) -> None:
        for category in ALL_NAMED:
            check = self.checks[category]
            with QSignalBlocker(check):
                check.setChecked(checked)
        self._update()

    def _update(self) -> None:
        categories = self.categories
        named = categories & ALL_NAMED
        partial = bool(named and named != ALL_NAMED)
        self.named.setTristate(partial)
        self.named.setCheckState(
            Qt.CheckState.PartiallyChecked if partial else
            Qt.CheckState.Checked if named else Qt.CheckState.Unchecked
        )
        if self._tagger:
            categories &= MODEL_CATEGORIES[self._tagger]
            hint = "グレーの項目は選択を保持し、このTaggerでは適用しません。"
        else:
            hint = "どれかのモデルで該当したタグ名を、全モデルの投票から外します。"
        if TagCategory.GENERAL in categories:
            hint += " 一般タグには人物・服装・構図なども含まれます。"
        self.hint.setText(hint)
        tags = self.tags
        self.expand.setText(f"個別タグを除外 ({len(tags)} 件)")
        options = []
        if named == ALL_NAMED:
            options.append("--exclude-named")
        for c in sorted(categories):
            if named != ALL_NAMED or c not in ALL_NAMED:
                options.extend(("--exclude-category", c.value))
        for tag in sorted(tags):
            options.extend(("--exclude-tag", tag))
        self.cli.setText(shlex.join(options))
        self.cli.setCursorPosition(0)
        self.cancel_preview()
        if categories or tags:
            self.preview.setText("除外対象の語彙を確認中…")
            self._timer.start(220)
        else:
            self.preview.setText("除外対象の語彙 0 件")

    def cancel_preview(self) -> None:
        self._timer.stop()
        if self._future:
            self._future.cancel()
            self._future = None

    def _refresh_preview(self) -> None:
        if self._future is None:
            active = frozenset(c for c in self.categories if self.checks[c].isEnabled())
            self._future = _PREVIEWS.submit(
                _preview, self._tagger, self._variant, active, self.tags
            )
        if not self._future.done():
            self._timer.start(60)
            return
        try:
            self.preview.setText(self._future.result())
        except LocalEntryNotFoundError:
            self.preview.setText("語彙・辞書の取得後に除外件数を表示できます。")
        except Exception as error:
            self.preview.setText(f"除外件数を確認できませんでした。{error}")
        self._future = None
