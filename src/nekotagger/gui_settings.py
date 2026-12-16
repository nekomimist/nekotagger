"""The tagger and vision review settings dialog."""

from __future__ import annotations

import re

from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QLabel,
    QLayout,
    QLineEdit,
    QMessageBox,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from nekotagger.consensus import TaggingMode
from nekotagger.errors import InputError
from nekotagger.gui_exclusions import ExclusionBox, parse_excluded_tags
from nekotagger.gui_workers import AnalysisSettings
from nekotagger.rendering import STYLE_TAGS, StyleMode, StyleProfile
from nekotagger.tag_filters import TagCategory
from nekotagger.vision_review import VisionReviewer

MODELS = {
    ("oppai-oracle", "v1.1"): "OppaiOracle V1.1",
    ("oppai-oracle", "v1"): "OppaiOracle V1",
    ("camie-v2", None): "Camie Tagger v2",
    ("pixai-v1", None): "PixAI Tagger v1.0",
}
DEVICE = re.compile(r"auto|cpu|cuda(?::[0-9]+)?")
MAX_TAGS = 100_000


def inference_store() -> QSettings:
    return QSettings(
        QSettings.Format.IniFormat, QSettings.Scope.UserScope, "nekotagger", "nekotagger"
    )


def _model_choice(tagger: str, variant: str | None) -> tuple[str, str | None]:
    return tagger, variant or ("v1.1" if tagger == "oppai-oracle" else None)


def _parse_threshold(text: str) -> float | None:
    threshold = float(text) if text else None
    if threshold is not None and not 0 <= threshold <= 1:
        raise ValueError
    return threshold


def _check_review_settings(url: str, model: str) -> None:
    if bool(url) != bool(model):
        raise InputError("LLM の API URL とモデル名を両方指定してください。")
    if url:
        VisionReviewer(url, model, ())


def load_inference_settings(store: QSettings) -> AnalysisSettings:
    defaults = AnalysisSettings()

    def read(key: str) -> str:
        return str(store.value(f"inference/{key}", "", type=str) or "").strip()

    tagger, variant = read("tagger") or defaults.tagger, read("variant") or None
    if _model_choice(tagger, variant) not in MODELS:
        tagger, variant = defaults.tagger, defaults.variant
    device = read("device")
    try:
        threshold = _parse_threshold(read("threshold"))
    except ValueError:
        threshold = None
    try:
        maximum = int(read("max_tags"))
    except ValueError:
        maximum = -1
    url, model = read("review_url"), read("review_model")
    try:
        _check_review_settings(url, model)
    except InputError:
        url = model = ""
    try:
        mode = TaggingMode(read("mode") or defaults.mode)
    except ValueError:
        mode = defaults.mode
    if mode == TaggingMode.CONSENSUS and not url:
        mode = defaults.mode
    try:
        style_mode = StyleMode(read("style_mode"))
    except ValueError:
        style_mode = defaults.style_mode
    try:
        style_profile = StyleProfile(read("style_profile"))
    except ValueError:
        style_profile = defaults.style_profile
    style_tags = defaults.style_tags
    if store.contains("inference/style_tags"):
        style_tags = style_tags.intersection(read("style_tags").split(","))
    categories = read("excluded_categories").split(",")
    return AnalysisSettings(
        tagger=tagger,
        variant=variant,
        device=device if DEVICE.fullmatch(device) else defaults.device,
        threshold=threshold,
        max_tags=maximum if 0 <= maximum <= MAX_TAGS else None,
        keep_underscores=bool(store.value("inference/keep_underscores", False, type=bool)),
        review_url=url,
        review_model=model,
        mode=mode,
        auto_style=bool(
            url and style_tags and store.value("inference/auto_style", False, type=bool)
        ),
        auto_accept_style=bool(store.value("inference/auto_accept_style", False, type=bool)),
        style_mode=style_mode,
        style_profile=style_profile,
        style_tags=style_tags,
        excluded_categories=frozenset(c for c in TagCategory if c.value in categories),
        excluded_tags=parse_excluded_tags(read("excluded_tags")),
    )


def save_inference_settings(store: QSettings, settings: AnalysisSettings) -> bool:
    values = {
        "mode": settings.mode.value,
        "tagger": settings.tagger,
        "variant": settings.variant,
        "device": settings.device,
        "threshold": settings.threshold,
        "max_tags": settings.max_tags,
        "keep_underscores": settings.keep_underscores,
        "review_url": settings.review_url,
        "review_model": settings.review_model,
        "auto_style": settings.auto_style,
        "auto_accept_style": settings.auto_accept_style,
        "style_mode": settings.style_mode.value,
        "style_profile": settings.style_profile.value,
        "style_tags": ",".join(sorted(settings.style_tags)),
        "excluded_categories": ",".join(sorted(c.value for c in settings.excluded_categories)),
        "excluded_tags": ",".join(sorted(settings.excluded_tags)),
    }
    for name, value in values.items():
        key = f"inference/{name}"
        if value is None:
            store.remove(key)
        else:
            store.setValue(key, value)
    store.sync()
    return store.status() == QSettings.Status.NoError


class SettingsDialog(QDialog):
    def __init__(self, settings: AnalysisSettings, parent: QWidget) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_WindowPropagation)
        self.settings = settings
        self.setWindowTitle("推論設定")
        self.setMinimumWidth(440)
        layout = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        body = QWidget(self)
        form = QFormLayout(body)
        form.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        form.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(scroll)
        self.mode = QComboBox(self)
        for mode_label, mode in (
            ("3モデル統合 + Vision LLM (推奨)", TaggingMode.CONSENSUS),
            ("3モデル多数決", TaggingMode.MAJORITY),
            ("単一Tagger", TaggingMode.SINGLE),
        ):
            self.mode.addItem(mode_label, mode.value)
        self.mode.setCurrentIndex(self.mode.findData(settings.mode.value))
        self.model = QComboBox(self)
        for choice, model_name in MODELS.items():
            self.model.addItem(model_name, choice)
        self.model.setCurrentText(MODELS[_model_choice(settings.tagger, settings.variant)])
        self.device = QComboBox(self)
        self.device.setEditable(True)
        self.device.addItems(("auto", "cpu", "cuda:0"))
        self.device.setCurrentText(settings.device)
        self.threshold = QLineEdit(self)
        self.threshold.setPlaceholderText("モデル既定")
        if settings.threshold is not None:
            self.threshold.setText(str(settings.threshold))
        self.maximum = QSpinBox(self)
        self.maximum.setRange(-1, MAX_TAGS)
        self.maximum.setSpecialValueText("モデル既定")
        self.maximum.setValue(-1 if settings.max_tags is None else settings.max_tags)
        self.underscores = QCheckBox("予測・補完したタグの _ を残す", self)
        self.underscores.setChecked(settings.keep_underscores)
        self.url = QLineEdit(settings.review_url, self)
        self.url.setPlaceholderText("http://localhost:1234/v1")
        self.review_model = QLineEdit(settings.review_model, self)
        label = QLabel("レビューでは画像と対象タグを、描法の補完では画像を送信します。", self)
        label.setWordWrap(True)
        form.addRow("タグ付け方式", self.mode)
        form.addRow("Tagger", self.model)
        form.addRow("デバイス", self.device)
        form.addRow("しきい値 (0〜1)", self.threshold)
        form.addRow("最大タグ数 (0 = 無制限)", self.maximum)
        form.addRow(self.underscores)
        self.exclusions = ExclusionBox(settings, body)
        self.finished.connect(self.exclusions.cancel_preview)
        form.addRow(self.exclusions)
        form.addRow("LLM の API URL", self.url)
        form.addRow("LLM モデル名", self.review_model)
        form.addRow(label)
        style_group = QGroupBox("描法タグの補完", self)
        grid = QGridLayout(style_group)
        self.auto_style = QCheckBox("タグ付け時に Vision LLM で描法を自動判定する")
        self.auto_style.setChecked(settings.auto_style)
        grid.addWidget(self.auto_style, 0, 0, 1, 2)
        self.auto_accept_style = QCheckBox("新規の下書きでは描法タグを自動採用する")
        self.auto_accept_style.setChecked(settings.auto_accept_style)
        self.auto_accept_style.setEnabled(self.auto_style.isChecked())
        self.auto_style.toggled.connect(self.auto_accept_style.setEnabled)
        grid.addWidget(self.auto_accept_style, 1, 0, 1, 2)
        self.style_profile = QComboBox()
        self.style_profile.setAccessibleName("描法のモデル別設定")
        self.style_profile.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.style_profile.addItem("自動", StyleProfile.AUTO.value)
        self.style_profile.addItem("標準 (長辺768px)", StyleProfile.STANDARD.value)
        self.style_profile.addItem("Qwen4 向け (長辺512px)", StyleProfile.QWEN4.value)
        self.style_profile.setCurrentIndex(self.style_profile.findData(settings.style_profile.value))
        self.review_model.textChanged.connect(self._update_style_profile)
        self._update_style_profile()
        grid.addWidget(QLabel("モデル別設定"), 2, 0)
        grid.addWidget(self.style_profile, 2, 1)
        self.style_mode = QComboBox()
        self.style_mode.addItem("明確な特徴のみ", StyleMode.SELECTIVE.value)
        self.style_mode.addItem("広めに拾う", StyleMode.PRIORITY.value)
        self.style_mode.setCurrentIndex(self.style_mode.findData(settings.style_mode.value))
        self.style_mode.setAccessibleName("描法の判定基準")
        grid.addWidget(QLabel("判定基準"), 3, 0)
        grid.addWidget(self.style_mode, 3, 1)
        self.style_tags = {}
        for i, tag in enumerate(STYLE_TAGS):
            check = QCheckBox(tag)
            check.setChecked(tag in settings.style_tags)
            self.style_tags[tag] = check
            grid.addWidget(check, 4 + i // 2, i % 2)
        help_text = QLabel(
            "自動採用がオフのときや手動補完では、候補を確認して「追加」「見送る」を選べます。"
        )
        help_text.setWordWrap(True)
        grid.addWidget(help_text, grid.rowCount(), 0, 1, 2)
        form.addRow(style_group)
        self.mode.currentIndexChanged.connect(self._update_mode)
        self.model.currentIndexChanged.connect(self._update_mode)
        self._update_mode()
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        buttons.accepted.connect(self._apply)
        buttons.rejected.connect(self.reject)
        scroll.setWidget(body)
        layout.addWidget(buttons)
        # Keep OK/Cancel accessible even if the form needs vertical scrolling.
        available = self.screen().availableSize()
        width = min(body.minimumSizeHint().width() + 44, available.width() - 40)
        height = min(body.sizeHint().height() + 60, available.height() - 60)
        self.resize(width, height)

    def _update_style_profile(self) -> None:
        profile = StyleProfile.AUTO.resolve(self.review_model.text())
        label = self.style_profile.itemText(self.style_profile.findData(profile.value))
        self.style_profile.setItemText(0, f"自動 · {label}")

    def _update_mode(self) -> None:
        single = self.mode.currentData() == TaggingMode.SINGLE
        self.model.setEnabled(single)
        self.threshold.setEnabled(single)
        self.maximum.setSpecialValueText("モデル既定" if single else "無制限")
        tagger, variant = self.model.currentData()
        self.exclusions.set_model(tagger if single else None, variant if single else None)

    def _apply(self) -> None:
        device = self.device.currentText().strip()
        url, model = self.url.text().strip(), self.review_model.text().strip()
        try:
            if not DEVICE.fullmatch(device):
                raise InputError("デバイスは auto、cpu、cuda、cuda:N から指定してください。")
            mode = TaggingMode(self.mode.currentData())
            threshold = (_parse_threshold(self.threshold.text().strip())
                         if mode == TaggingMode.SINGLE else None)
            _check_review_settings(url, model)
            if mode == TaggingMode.CONSENSUS and not url:
                raise InputError("3モデル統合にはLLMのAPI URLとモデル名を指定してください。")
            if self.auto_style.isChecked() and not url:
                raise InputError("描法の自動判定にはLLMのAPI URLとモデル名を指定してください。")
            enabled = frozenset(t for t, check in self.style_tags.items() if check.isChecked())
            if self.auto_style.isChecked() and not enabled:
                raise InputError("補完する描法タグを1つ以上選んでください。")
        except (InputError, ValueError) as error:
            QMessageBox.warning(self, "推論設定", str(error) or "しきい値は 0〜1 の数値です。")
            return
        tagger, variant = self.model.currentData()
        value = self.maximum.value()
        self.settings = AnalysisSettings(
            tagger,
            variant,
            device,
            threshold,
            None if value == -1 else value,
            self.underscores.isChecked(),
            url,
            model,
            mode,
            auto_style=self.auto_style.isChecked(),
            auto_accept_style=self.auto_accept_style.isChecked(),
            style_mode=StyleMode(self.style_mode.currentData()),
            style_profile=StyleProfile(self.style_profile.currentData()),
            style_tags=enabled,
            excluded_categories=self.exclusions.categories,
            excluded_tags=self.exclusions.tags,
        )
        self.accept()
