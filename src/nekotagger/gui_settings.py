"""The tagger and vision review settings dialog."""

from __future__ import annotations

import re

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QSpinBox,
    QWidget,
)

from nekotagger.consensus import TaggingMode
from nekotagger.errors import InputError
from nekotagger.gui_workers import AnalysisSettings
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
        self.settings = settings
        self.setWindowTitle("推論設定")
        self.setMinimumWidth(440)
        form = QFormLayout(self)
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
        self.underscores = QCheckBox("Tagger のタグを保存する際に _ を残す", self)
        self.underscores.setChecked(settings.keep_underscores)
        self.url = QLineEdit(settings.review_url, self)
        self.url.setPlaceholderText("http://localhost:1234/v1")
        self.review_model = QLineEdit(settings.review_model, self)
        label = QLabel("URL とモデル名を指定すると、レビュー先に画像とタグを送信します。", self)
        label.setWordWrap(True)
        form.addRow("タグ付け方式", self.mode)
        form.addRow("Tagger", self.model)
        form.addRow("デバイス", self.device)
        form.addRow("しきい値 (0〜1)", self.threshold)
        form.addRow("最大タグ数 (0 = 無制限)", self.maximum)
        form.addRow(self.underscores)
        form.addRow("LLM の API URL", self.url)
        form.addRow("LLM モデル名", self.review_model)
        form.addRow(label)
        self.mode.currentIndexChanged.connect(self._update_mode)
        self._update_mode()
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        buttons.accepted.connect(self._apply)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def _update_mode(self) -> None:
        single = self.mode.currentData() == TaggingMode.SINGLE
        self.model.setEnabled(single)
        self.threshold.setEnabled(single)
        self.maximum.setSpecialValueText("モデル既定" if single else "無制限")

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
        )
        self.accept()
