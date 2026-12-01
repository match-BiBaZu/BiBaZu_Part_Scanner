"""Desktop capture and calibration for the BiBaZu part scanner."""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PySide6.QtCore import QLineF, QRectF, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .board import BoardDetector, Detection, draw_overlay
from .calibration import MIN_CALIBRATION_VIEWS, Calibration, CalibrationObservation, calibrate, load_calibration
from .camera import IdsSource, ReplaySource, discover_ids_devices
from .session import Session


LIVE_MAX_AGE_S = 1.2
STREAM_TIMEOUT_S = 6.0
POSE_LABELS = {
    "no_board": "Board nicht erkannt",
    "insufficient_corners": "Zu wenige verteilte Board-Ecken",
    "uncalibrated": "Kamerapose fehlt · Kalibrierung erforderlich",
    "no_calibration": "Ohne Kalibrierung gespeichert",
    "calibration_mismatch": "Kalibrierung passt nicht zur Bildquelle",
    "invalid_pose": "Kamerapose nicht eindeutig bestimmbar",
    "poor_reprojection": "Kamerapose mit großem Reprojektionsfehler",
    "ok": "Kamerapose gültig",
}


@dataclass(frozen=True)
class PreviewFrame:
    bgr: np.ndarray
    overlay: np.ndarray
    metadata: dict
    detection: Detection
    quality: dict
    read_at: float
    calibration_compatible: bool | None

    @property
    def key(self) -> tuple:
        return tuple(
            self.metadata.get(name)
            for name in ("source", "device_id", "source_file", "frame_id", "camera_timestamp_ns")
        )


def _frame_quality(bgr: np.ndarray, focus: tuple[float, float]) -> dict:
    height, width = bgr.shape[:2]
    radius = max(1, round(min(height, width) * 0.08))
    x, y = round((width - 1) * focus[0]), round((height - 1) * focus[1])
    crop = bgr[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    pixels = crop[::2, ::2]
    highlights = float(np.mean(np.any(pixels >= 254, axis=-1)) * 100)
    shadows = float(np.mean(np.all(pixels <= 3, axis=-1)) * 100)
    warnings = []
    if highlights >= 5:
        warnings.append("clipped_highlights")
    if shadows >= 5:
        warnings.append("clipped_shadows")
    return {
        "focus_sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "focus_center_xy_normalized": list(focus),
        "clipped_highlights_pct": highlights,
        "clipped_shadows_pct": shadows,
        "warnings": warnings,
    }


class CaptureThread(QThread):
    """Own the source and publish a single, replaceable native frame."""

    opened = Signal(object)
    error = Signal(str)
    setting_error = Signal(str)
    settings_applied = Signal()

    def __init__(self, source, calibration: Calibration | None, replay: bool, parent=None):
        super().__init__(parent)
        self.source = source
        self.replay = replay
        self._lock = threading.Lock()
        self._latest: PreviewFrame | None = None
        self._calibration = calibration
        self._focus = (0.5, 0.5)
        self._requested_settings: dict = {}
        self._pending_seek = 0
        self._revision = 0

    def latest(self) -> PreviewFrame | None:
        with self._lock:
            return self._latest

    def set_calibration(self, calibration: Calibration | None) -> None:
        with self._lock:
            self._calibration = calibration
            self._latest = None
            self._revision += 1

    def set_focus(self, focus: tuple[float, float]) -> None:
        with self._lock:
            self._focus = focus
            self._revision += 1

    def request_settings(self, **settings) -> None:
        with self._lock:
            self._requested_settings.update(settings)
            self._revision += 1
            self._latest = None

    def seek(self, offset: int) -> None:
        with self._lock:
            self._pending_seek += offset
            self._revision += 1
            self._latest = None

    def _apply_settings(self, settings: dict) -> None:
        try:
            if "exposure" in settings:
                if settings["exposure"] is None:
                    self.source.auto_exposure()
                else:
                    self.source.set_exposure(settings["exposure"])
            if "gain" in settings:
                self.source.set_gain(settings["gain"])
            if settings.get("white_balance"):
                self.source.auto_white_balance()
        except (RuntimeError, ValueError, TimeoutError) as error:
            self.setting_error.emit(str(error))
        else:
            self.settings_applied.emit()

    def run(self) -> None:
        try:
            info = self.source.open()
            self.opened.emit(info)
            detector = BoardDetector()
            previous_revision = -1
            last_read_at = time.monotonic()
            while not self.isInterruptionRequested():
                with self._lock:
                    revision = self._revision
                    calibration = self._calibration
                    focus = self._focus
                    settings = self._requested_settings
                    self._requested_settings = {}
                    offset = self._pending_seek
                    self._pending_seek = 0
                if self.replay and previous_revision == revision:
                    self.msleep(35)
                    continue
                if self.replay and offset:
                    self.source.seek(offset)
                if settings:
                    self._apply_settings(settings)
                    last_read_at = time.monotonic()
                try:
                    frame = self.source.read(timeout_ms=300)
                except TimeoutError:
                    if time.monotonic() - last_read_at >= STREAM_TIMEOUT_S:
                        raise RuntimeError("Keine Kamerabilder empfangen. USB-Verbindung prüfen und erneut verbinden.") from None
                    self.msleep(25)
                    continue
                read_at = time.monotonic()
                last_read_at = read_at
                image_size = (frame.bgr.shape[1], frame.bgr.shape[0])
                compatible = None
                if calibration is not None:
                    compatible = calibration.compatible(image_size, frame.metadata.get("device_serial"))
                detection = detector.detect(
                    frame.bgr,
                    calibration.camera_matrix if compatible else None,
                    calibration.dist_coeffs if compatible else None,
                )
                preview = PreviewFrame(
                    frame.bgr, draw_overlay(frame.bgr, detection), frame.metadata,
                    detection, _frame_quality(frame.bgr, focus), read_at, compatible,
                )
                with self._lock:
                    if revision == self._revision:
                        self._latest = preview
                previous_revision = revision
                if not self.replay:
                    remaining = max(0, 120 - round((time.monotonic() - read_at) * 1000))
                    self.msleep(remaining)
        except Exception as error:
            if not self.isInterruptionRequested():
                self.error.emit(str(error))
        finally:
            try:
                self.source.close()
            except Exception as error:
                self.error.emit(str(error))


class JobThread(QThread):
    def __init__(self, fn: Callable, parent=None):
        super().__init__(parent)
        self.fn = fn
        self.result = None
        self.failure: Exception | None = None

    def run(self) -> None:
        try:
            self.result = self.fn()
        except Exception as error:
            self.failure = error


class ImageView(QWidget):
    focus_changed = Signal(object)

    def __init__(self, placeholder: str):
        super().__init__()
        self.placeholder = placeholder
        self.focus = (0.5, 0.5)
        self.native_zoom = False
        self._show_focus = False
        self._image = QImage()
        self._image_rect = QRectF()
        self._source_rect = QRectF()
        self.setMinimumSize(340, 240)

    def sizeHint(self) -> QSize:
        return QSize(760, 540)

    def show_bgr(self, bgr: np.ndarray | None) -> None:
        if bgr is None:
            self._image = QImage()
        else:
            bgr = np.ascontiguousarray(bgr)
            height, width = bgr.shape[:2]
            self._image = QImage(bgr.data, width, height, bgr.strides[0], QImage.Format.Format_BGR888).copy()
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#181D25"))
        if self._image.isNull():
            self._image_rect = QRectF()
            painter.setPen(QColor("#CDD5E1"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.placeholder)
            return
        width, height = self._image.width(), self._image.height()
        scale = min(self.width() / width, self.height() / height)
        if self.native_zoom:
            scale = 1 / self.devicePixelRatioF()
        shown_width = min(width, self.width() / scale)
        shown_height = min(height, self.height() / scale)
        left = max(0, min(width - shown_width, width * self.focus[0] - shown_width / 2))
        top = max(0, min(height - shown_height, height * self.focus[1] - shown_height / 2))
        drawn_width, drawn_height = shown_width * scale, shown_height * scale
        self._source_rect = QRectF(left, top, shown_width, shown_height)
        self._image_rect = QRectF(
            (self.width() - drawn_width) / 2, (self.height() - drawn_height) / 2,
            drawn_width, drawn_height,
        )
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, not self.native_zoom)
        painter.drawImage(self._image_rect, self._image, self._source_rect)
        if self._show_focus or self.native_zoom:
            x = self._image_rect.left() + (width * self.focus[0] - left) * scale
            y = self._image_rect.top() + (height * self.focus[1] - top) * scale
            painter.setPen(QColor("#60F2D7"))
            for line in ((x - 10, y, x - 4, y), (x + 4, y, x + 10, y),
                         (x, y - 10, x, y - 4), (x, y + 4, x, y + 10)):
                painter.drawLine(QLineF(*line))

    def mousePressEvent(self, event) -> None:
        point = event.position()
        rect = self._image_rect
        if not rect.contains(point) or event.button() != Qt.MouseButton.LeftButton:
            return
        source = self._source_rect
        x = source.left() + (point.x() - rect.left()) * source.width() / rect.width()
        y = source.top() + (point.y() - rect.top()) * source.height() / rect.height()
        self.focus = (x / self._image.width(), y / self._image.height())
        self._show_focus = True
        self.focus_changed.emit(self.focus)
        self.update()


def _button(text: str, slot: Callable) -> QPushButton:
    button = QPushButton(text)
    button.clicked.connect(slot)
    return button


def _row(*widgets: QWidget) -> QHBoxLayout:
    row = QHBoxLayout()
    for widget in widgets:
        row.addWidget(widget)
    return row


class ScannerWindow(QMainWindow):
    def __init__(self, replay: str | Path | None = None):
        super().__init__()
        self.setWindowTitle("BiBaZu Part Scanner")
        self.resize(1240, 800)
        self.session: Session | None = None
        self.calibration: Calibration | None = None
        self.reader: CaptureThread | None = None
        self.job: JobThread | None = None
        self.current_frame: PreviewFrame | None = None
        self.replay_directory = Path(replay) if replay else None
        self.observations: list[CalibrationObservation] = []
        self.observation_keys: set[tuple] = set()
        self.calibration_serial: str | None = None
        self.closing = False
        self._reader_ready = False
        self._reader_reported_error = False
        self._replay_count: int | None = None
        self._capture_keys: dict[str, tuple] = {}
        self._build_ui()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll_frame)
        self.timer.start(100)
        self._update_controls()
        if self.replay_directory is not None:
            self.source_kind.setCurrentIndex(1)
            QTimer.singleShot(0, self._connect_source)
        else:
            QTimer.singleShot(0, self._refresh_cameras)

    def _build_ui(self) -> None:
        main = QWidget()
        layout = QVBoxLayout(main)
        layout.setContentsMargins(16, 14, 16, 10)
        self.setCentralWidget(main)

        self.source_kind = QComboBox()
        self.source_kind.addItems(["IDS-Kamera", "Bildordner"])
        self.source_kind.currentIndexChanged.connect(self._update_controls)
        self.camera_list = QComboBox()
        self.refresh_button = _button("Kameras suchen", self._refresh_cameras)
        self.folder_button = _button("Ordner wählen", self._choose_replay)
        self.connect_button = _button("Verbinden", self._toggle_source)
        self.prev_button = _button("‹ Vorheriges", lambda: self._seek(-1))
        self.next_button = _button("Nächstes ›", lambda: self._seek(1))
        source_row = _row(QLabel("Bildquelle"), self.source_kind, self.camera_list, self.refresh_button,
                          self.folder_button, self.connect_button, self.prev_button, self.next_button)
        source_row.setStretch(2, 1)
        source_row.addStretch()
        layout.addLayout(source_row)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter, 1)
        live_panel = QWidget()
        live_layout = QVBoxLayout(live_panel)
        live_layout.setContentsMargins(0, 0, 10, 0)
        self.view = ImageView("Bildquelle verbinden")
        self.view.focus_changed.connect(self._focus_changed)
        live_layout.addWidget(self.view, 1)
        self.overlay = QCheckBox("Board-Overlay")
        self.overlay.setChecked(True)
        self.overlay.toggled.connect(self._show_current_image)
        self.zoom = QCheckBox("Fokus 1:1")
        self.zoom.setToolTip("Ins Bild klicken, um den Fokusbereich zu wählen.")
        self.zoom.toggled.connect(self._toggle_zoom)
        self.pause_review = _button("Zum Livebild", self._back_to_live)
        self.pause_review.hide()
        view_controls = _row(self.overlay, self.zoom, self.pause_review)
        view_controls.addStretch()
        live_layout.addLayout(view_controls)
        self.quality = QLabel("Noch kein Bild")
        self.quality.setWordWrap(True)
        self.quality.setTextFormat(Qt.TextFormat.PlainText)
        self.quality.setMinimumHeight(self.quality.fontMetrics().lineSpacing() * 3 + 10)
        self.quality.setObjectName("quality")
        live_layout.addWidget(self.quality)
        self.settings_box = QGroupBox("Kameraeinstellungen")
        settings = QHBoxLayout(self.settings_box)
        self.exposure = QDoubleSpinBox()
        self.exposure.setRange(1, 1_000_000)
        self.exposure.setDecimals(0)
        self.exposure.setSuffix(" µs")
        self.exposure.setToolTip("Belichtungszeit in Mikrosekunden")
        self.gain = QDoubleSpinBox()
        self.gain.setRange(0, 100)
        self.gain.setDecimals(2)
        settings.addLayout(_row(QLabel("Belichtung"), self.exposure, QLabel("Gain"), self.gain))
        settings.addWidget(_button("Übernehmen", self._apply_camera_controls))
        self.auto_exposure_button = _button("Auto-Belichtung", lambda: self._camera_settings(exposure=None))
        self.white_balance_button = _button("Weißabgleich", lambda: self._camera_settings(white_balance=True))
        settings.addWidget(self.auto_exposure_button)
        settings.addWidget(self.white_balance_button)
        live_layout.addWidget(self.settings_box)
        splitter.addWidget(live_panel)

        sidebar = QWidget()
        sidebar.setMinimumWidth(350)
        side_layout = QVBoxLayout(sidebar)
        side_layout.setContentsMargins(8, 0, 0, 0)
        self.new_session_button = _button("Neue Sitzung", self._new_session)
        self.open_session_button = _button("Sitzung öffnen", self._open_session)
        side_layout.addLayout(_row(self.new_session_button, self.open_session_button))
        self.session_label = QLabel("Keine Sitzung geöffnet")
        self.session_label.setWordWrap(True)
        self.session_label.setTextFormat(Qt.TextFormat.PlainText)
        self.session_label.setObjectName("session")
        side_layout.addWidget(self.session_label)
        self.tabs = QTabWidget()
        self.tabs.currentChanged.connect(self._tab_changed)
        self.tabs.addTab(self._capture_tab(), "Aufnahme")
        self.tabs.addTab(self._calibration_tab(), "Kalibrierung")
        side_layout.addWidget(self.tabs, 1)
        splitter.addWidget(sidebar)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([825, 385])
        self._reviewing = False
        self.capture_shortcut = QShortcut(QKeySequence("Ctrl+Return"), self)
        self.capture_shortcut.activated.connect(self._capture_shortcut)
        self.statusBar().showMessage("Bereit")

    def _capture_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.group_list = QComboBox()
        self.group_list.currentIndexChanged.connect(self._group_changed)
        self.new_group_button = _button("Neue Lage", self._new_group)
        layout.addLayout(_row(QLabel("Bauteillage"), self.group_list, self.new_group_button))
        guide = QLabel("Bauteil pro Lage auf dem Board belassen. Perspektive und Höhe ändern. "
                       "Nach dem Wenden eine neue Lage beginnen.")
        guide.setWordWrap(True)
        layout.addWidget(guide)
        self.capture_button = _button("Einzelbild aufnehmen", self._save_frame)
        self.capture_button.setToolTip("Strg+Eingabe · Das angezeigte Bild in voller Auflösung speichern")
        self.capture_button.setObjectName("primary")
        layout.addWidget(self.capture_button)
        self.frame_count = QLabel("0 Aufnahmen")
        layout.addWidget(self.frame_count)
        self.frame_list = QListWidget()
        self.frame_list.itemSelectionChanged.connect(self._update_controls)
        self.frame_list.itemDoubleClicked.connect(self._review_frame)
        layout.addWidget(self.frame_list, 1)
        self.review_button = _button("Bild ansehen", self._review_frame)
        self.reject_button = _button("Verwerfen", self._toggle_rejected)
        layout.addLayout(_row(self.review_button, self.reject_button))
        return tab

    def _calibration_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.calibration_label = QLabel("Keine Kalibrierung aktiv")
        self.calibration_label.setWordWrap(True)
        layout.addWidget(self.calibration_label)
        self.import_calibration = _button("Importieren", self._import_calibration)
        self.export_calibration = _button("JSON speichern", self._export_calibration)
        layout.addLayout(_row(self.import_calibration, self.export_calibration))
        guide = QLabel("Fokus und Blende für den Scan einstellen. Das freie Board aus verschiedenen "
                       "Abständen und Neigungen aufnehmen, auch an den Bildrändern.")
        guide.setWordWrap(True)
        layout.addWidget(guide)
        self.calibration_progress = QProgressBar()
        self.calibration_progress.setRange(0, MIN_CALIBRATION_VIEWS)
        self.calibration_progress.setFormat("%v / %m Aufnahmen")
        layout.addWidget(self.calibration_progress)
        self.calibration_capture = _button("Kalibrierbild erfassen", self._capture_calibration)
        self.calibration_capture.setToolTip("Strg+Eingabe")
        self.calibration_capture.setObjectName("primary")
        layout.addWidget(self.calibration_capture)
        self.calibration_compute = _button("Kalibrierung berechnen", self._compute_calibration)
        self.calibration_reset = _button("Aufnahmen leeren", self._clear_observations)
        layout.addLayout(_row(self.calibration_compute, self.calibration_reset))
        layout.addStretch()
        return tab

    def _run_job(self, fn: Callable, on_success: Callable, label: str) -> None:
        if self.job or self.closing:
            return
        job = JobThread(fn, self)
        self.job = job

        def finished() -> None:
            self.job = None
            if job.failure is not None:
                self._notify(f"{label} · {job.failure}", error=True)
            elif not self.closing:
                on_success(job.result)
            job.deleteLater()
            self._update_controls()
            if self.closing:
                self.close()

        job.finished.connect(finished)
        self._update_controls()
        job.start()

    def _notify(self, message: str, *, error: bool = False) -> None:
        self.statusBar().showMessage(message, 12000 if error else 7000)

    def _refresh_cameras(self) -> None:
        if self.reader or self.job:
            return

        def populate(devices) -> None:
            self.camera_list.clear()
            for device in devices:
                label = " ".join(str(device[key]) for key in ("model", "serial") if device.get(key))
                self.camera_list.addItem(label or str(device["id"]), device["id"])
            if not devices:
                self._notify("Keine IDS-Kamera gefunden. Ein Bildordner kann als Quelle dienen.")

        self._run_job(discover_ids_devices, populate, "Kamerasuche fehlgeschlagen")

    def _choose_replay(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, "Bildordner öffnen", str(self.replay_directory or Path.home()))
        if directory:
            self.replay_directory = Path(directory)
            self._connect_source()

    def _toggle_source(self) -> None:
        if self.reader:
            self.reader.requestInterruption()
            self._reader_ready = False
            self.current_frame = None
            self._back_to_live()
            self._notify("Bildquelle wird getrennt …")
            self._update_controls()
        elif self.source_kind.currentIndex() == 1 and self.replay_directory is None:
            self._choose_replay()
        else:
            self._connect_source()

    def _connect_source(self) -> None:
        if self.reader or self.job or self.closing:
            return
        replay = self.source_kind.currentIndex() == 1
        if replay and self.replay_directory is None:
            return
        if not replay and self.camera_list.currentData() is None:
            self._refresh_cameras()
            return
        source = ReplaySource(self.replay_directory) if replay else IdsSource(self.camera_list.currentData())
        reader = CaptureThread(source, self._preview_calibration, replay, self)
        self.reader = reader
        reader.set_focus(self.view.focus)
        self._reader_ready = False
        self._reader_reported_error = False
        self._clear_observations()
        reader.opened.connect(self._source_opened)
        reader.error.connect(self._source_error)
        reader.setting_error.connect(lambda message: self._notify(f"Kameraeinstellung · {message}", error=True))
        reader.settings_applied.connect(lambda: self._notify("Kameraeinstellungen aktualisiert"))
        reader.finished.connect(self._source_closed)
        reader.start()
        self._update_controls()
        self._notify("Bildquelle wird geöffnet …")

    def _source_opened(self, info: dict) -> None:
        if self.reader is None or self.reader.isInterruptionRequested():
            return
        self._reader_ready = True
        self._replay_count = info.get("image_count")
        self.auto_exposure_button.setEnabled(info.get("auto_exposure_available", False))
        self.white_balance_button.setEnabled(info.get("auto_white_balance_available", False))
        for spin, bounds_key, value_key in (
            (self.exposure, "exposure_bounds_us", "exposure_us"),
            (self.gain, "gain_bounds", "gain"),
        ):
            bounds = info.get(bounds_key)
            if bounds:
                spin.setRange(*bounds)
            if info.get(value_key) is not None:
                spin.setValue(info[value_key])
        self._notify("Bildordner geöffnet" if self.reader.replay else "IDS-Kamera verbunden")
        self._update_controls()

    def _source_error(self, message: str) -> None:
        self._reader_reported_error = True
        self._notify(f"Bildquelle · {message}", error=True)

    def _source_closed(self) -> None:
        if self.reader is not None:
            self.reader.deleteLater()
        self.reader = None
        self._reader_ready = False
        self.current_frame = None
        self._show_current_image()
        self._update_controls()
        if self.closing:
            self.close()
        elif not self._reader_reported_error:
            self._notify("Bildquelle getrennt")

    def _seek(self, offset: int) -> None:
        if self.reader and self.reader.replay:
            self._back_to_live()
            self.current_frame = None
            self.reader.seek(offset)
            self._show_current_image()
            self._update_controls()

    def _camera_settings(self, **values) -> None:
        if self.reader and not self.reader.replay and self._reader_ready:
            self.current_frame = None
            self.reader.request_settings(**values)
            self._show_current_image()
            self._update_controls()

    def _apply_camera_controls(self) -> None:
        self._camera_settings(exposure=self.exposure.value(), gain=self.gain.value())

    def _poll_frame(self) -> None:
        frame = self.reader.latest() if self.reader and self._reader_ready else None
        if frame is not self.current_frame:
            old = self.current_frame
            self.current_frame = frame
            if frame is not None:
                for spin, key in ((self.exposure, "exposure_us"), (self.gain, "gain")):
                    value = frame.metadata.get(key)
                    if value is not None and (old is None or old.metadata.get(key) != value):
                        spin.setValue(value)
            self._show_current_image()
        elif frame is not None and not self._fresh_frame() and not self._reviewing:
            self.quality.setText("Warte auf ein aktuelles Kamerabild …")
        self._update_controls()

    def _fresh_frame(self) -> bool:
        return bool(
            self._reader_ready and self.reader and self.current_frame
            and (self.reader.replay or time.monotonic() - self.current_frame.read_at <= LIVE_MAX_AGE_S)
        )

    def _show_current_image(self) -> None:
        if self._reviewing:
            return
        self.pause_review.hide()
        frame = self.current_frame
        self.view.show_bgr((frame.overlay if self.overlay.isChecked() else frame.bgr) if frame else None)
        if frame is None:
            self.quality.setText("Warte auf ein Bild …" if self.reader else "Noch kein Bild")
            return
        detection = frame.detection
        pose = POSE_LABELS.get(detection.status, detection.status)
        if detection.status == "uncalibrated" and self.tabs.currentIndex() == 1:
            pose = "Board erkannt · Kalibriermodus"
        elif frame.calibration_compatible is False:
            pose = "Kalibrierung passt nicht zu Kamera oder Bildgröße"
        rms = detection.reprojection_error_px
        if rms is not None:
            pose = f"{pose} ({rms:.2f} px)"
        height, width = frame.bgr.shape[:2]
        quality = frame.quality
        replay_position = ""
        if self._replay_count is not None:
            replay_position = f"{frame.metadata['source_file']} ({frame.metadata['frame_id']}/{self._replay_count}) · "
        self.quality.setText(
            f"{replay_position}{width} × {height} px · {detection.marker_count} Marker · {detection.num_corners} Ecken · {pose}\n"
            f"Fokusbereich · Schärfe {quality['focus_sharpness']:.0f} · "
            f"Lichter am Limit {quality['clipped_highlights_pct']:.1f} % · "
            f"Schatten am Limit {quality['clipped_shadows_pct']:.1f} %"
        )

    def _toggle_zoom(self, zoom: bool) -> None:
        self.view.native_zoom = zoom
        self.view.update()

    def _focus_changed(self, focus: tuple[float, float]) -> None:
        if self.reader and not self._reviewing:
            self.reader.set_focus(focus)

    def _new_session(self) -> None:
        part, accepted = QInputDialog.getText(self, "Neue Sitzung", "Bauteilname")
        if not accepted or not part.strip():
            return
        directory = QFileDialog.getSaveFileName(self, "Neuer Sitzungsordner", str(Path.cwd() / "scans"))[0]
        if not directory:
            return
        active_calibration = self.calibration

        def create() -> Session:
            session = Session.create(Path(directory), part.strip())
            if active_calibration is not None:
                session.set_calibration(active_calibration)
            return session

        self._run_job(create, self._select_session, "Sitzung konnte nicht erstellt werden")

    def _open_session(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, "Sitzungsordner öffnen", str(Path.cwd()))
        if directory:
            self._run_job(lambda: Session.open(Path(directory)), self._select_session, "Sitzung konnte nicht geöffnet werden")

    def _select_session(self, session: Session) -> None:
        self.session = session
        self.session_label.setText(session.part_name)
        self.session_label.setToolTip(str(session.path))
        self._capture_keys.clear()
        self._set_active_calibration(session.calibration)
        self._refresh_groups()
        self._back_to_live()
        self._notify(f"Sitzung geöffnet · {session.path}")

    def _refresh_groups(self, selected: str | None = None) -> None:
        self.group_list.blockSignals(True)
        self.group_list.clear()
        if self.session is not None:
            for group in self.session.groups:
                self.group_list.addItem(group["name"], group["id"])
        index = self.group_list.findData(selected) if selected else self.group_list.count() - 1
        self.group_list.setCurrentIndex(index)
        self.group_list.blockSignals(False)
        self._refresh_frames()

    def _new_group(self) -> None:
        session = self.session
        if session is None:
            return
        name, accepted = QInputDialog.getText(self, "Neue Bauteillage", "Name der Lage", text=f"Lage {len(session.groups) + 1}")
        if accepted and name.strip():
            self._run_job(lambda: session.add_group(name.strip()), self._refresh_groups, "Lage konnte nicht angelegt werden")

    def _group_changed(self) -> None:
        self._refresh_frames()
        self._back_to_live()

    def _refresh_frames(self, selected: str | None = None) -> None:
        self.frame_list.clear()
        group_id = self.group_list.currentData()
        frames = [frame for frame in self.session.frames if frame["group_id"] == group_id] if self.session else []
        for number, frame in enumerate(frames, start=1):
            status = frame["quality"].get("status")
            description = "Verworfen" if frame["rejected"] else POSE_LABELS.get(status, status or "Gespeichert")
            item = QListWidgetItem(f"{number:03d} · {description}")
            item.setData(Qt.ItemDataRole.UserRole, frame)
            self.frame_list.addItem(item)
            if frame["id"] == selected:
                self.frame_list.setCurrentItem(item)
        used = sum(not frame["rejected"] for frame in frames)
        self.frame_count.setText(f"{used} aktiv · {len(frames) - used} verworfen" if frames else "0 Aufnahmen")
        self._update_controls()

    def _save_frame(self) -> None:
        session, frame, group_id = self.session, self.current_frame, self.group_list.currentData()
        if session is None or frame is None or group_id is None or not self._fresh_frame() or self._reviewing:
            return
        if self._capture_keys.get(group_id) == frame.key:
            self._notify("Das angezeigte Bild wurde gerade gespeichert.")
            return

        def saved(record: dict) -> None:
            self._capture_keys[group_id] = frame.key
            self._refresh_frames(record["id"])
            self._notify(f"Aufnahme gespeichert · {Path(record['image']).name}")

        self._run_job(
            lambda: session.save_frame(group_id, frame.bgr, frame.metadata, frame.detection, frame.quality),
            saved,
            "Aufnahme konnte nicht gespeichert werden",
        )

    def _selected_frame(self) -> dict | None:
        item = self.frame_list.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def _review_frame(self) -> None:
        frame, session = self._selected_frame(), self.session
        if frame is None or session is None:
            return

        def read_image() -> np.ndarray:
            image = cv2.imread(str(session.path / frame["image"]), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("Datei fehlt oder ist nicht lesbar.")
            return image

        def show(image: np.ndarray) -> None:
            self._reviewing = True
            self.view.show_bgr(image)
            self.pause_review.show()
            self.quality.setText("Gespeichertes Originalbild")

        self._run_job(read_image, show, "Aufnahme konnte nicht geöffnet werden")

    def _back_to_live(self) -> None:
        if self.reader and self._reviewing:
            self.reader.set_focus(self.view.focus)
        self._reviewing = False
        self._show_current_image()
        self._update_controls()

    def _toggle_rejected(self) -> None:
        frame, session = self._selected_frame(), self.session
        if frame is not None and session is not None:
            self._run_job(
                lambda: session.set_rejected(frame["id"], not frame["rejected"]),
                lambda _: self._refresh_frames(frame["id"]),
                "Aufnahmestatus konnte nicht geändert werden",
            )

    def _set_active_calibration(self, calibration: Calibration | None) -> None:
        self.calibration = calibration
        self._refresh_preview_calibration()
        if calibration is None:
            self.calibration_label.setText("Keine Kalibrierung aktiv")
        else:
            width, height = calibration.image_size
            self.calibration_label.setText(f"Aktiv · {width} × {height} px · RMS {calibration.rms_px:.2f} px")

    def _install_calibration(self, calibration: Calibration) -> None:
        session = self.session
        if session is None:
            self._set_active_calibration(calibration)
            self._notify("Kalibrierung aktiv. JSON kann für spätere Sitzungen gespeichert werden.")
            self._update_controls()
            return
        try:
            session.set_calibration(calibration)
        except ValueError as error:
            answer = QMessageBox.question(
                self, "Kalibrierung separat speichern", f"{error}\n\nKalibrierung als JSON für eine neue Sitzung speichern?",
            )
            if answer == QMessageBox.StandardButton.Yes:
                self._save_calibration_file(calibration)
            return
        except OSError as error:
            self._notify(f"Kalibrierung konnte nicht aktiviert werden · {error}", error=True)
            return
        self._set_active_calibration(calibration)
        self._notify("Kalibrierung für die Sitzung aktiviert")
        self._update_controls()

    def _import_calibration(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(self, "Kalibrierung importieren", "", "Kalibrierung (*.json *.yaml *.yml)")
        if not filename:
            return
        answer = QMessageBox.question(
            self, "Optik abgleichen", "Passen Objektiv, Fokus, Blende und Aufnahmeformat zur gewählten Kalibrierung?",
        )
        if answer == QMessageBox.StandardButton.Yes:
            self._run_job(lambda: load_calibration(Path(filename)), self._install_calibration, "Kalibrierung konnte nicht geladen werden")

    def _save_calibration_file(self, calibration: Calibration) -> None:
        filename, _ = QFileDialog.getSaveFileName(self, "Kalibrierung speichern", "intrinsics.json", "JSON (*.json)")
        if filename:
            path = Path(filename)
            if path.suffix.lower() != ".json":
                path = path.with_suffix(".json")
            self._run_job(lambda: calibration.save(path), lambda _: self._notify(f"Kalibrierung gespeichert · {path}"),
                          "Kalibrierung konnte nicht gespeichert werden")

    def _export_calibration(self) -> None:
        if self.calibration is not None:
            self._save_calibration_file(self.calibration)

    def _capture_calibration(self) -> None:
        frame = self.current_frame
        if not frame or not self._fresh_frame() or self._reviewing:
            return
        if frame.key in self.observation_keys:
            self._notify("Dieses Kalibrierbild wurde bereits erfasst.")
            return
        image_size = (frame.bgr.shape[1], frame.bgr.shape[0])
        try:
            observation = CalibrationObservation.from_detection(frame.detection, image_size)
        except ValueError as error:
            self._notify(f"Kalibrierbild übersprungen · {error}", error=True)
            return
        if not self.observations:
            self.calibration_serial = frame.metadata.get("device_serial")
        self.observations.append(observation)
        self.observation_keys.add(frame.key)
        self._update_calibration_progress()
        self._notify(f"Kalibrierbild {len(self.observations)} erfasst")
        self._update_controls()

    def _compute_calibration(self) -> None:
        observations, serial = tuple(self.observations), self.calibration_serial
        self._run_job(lambda: calibrate(observations, device_serial=serial), self._install_calibration,
                      "Kalibrierung konnte nicht berechnet werden")

    def _clear_observations(self) -> None:
        self.observations.clear()
        self.observation_keys.clear()
        self.calibration_serial = None
        self._update_calibration_progress()
        self._update_controls()

    def _update_calibration_progress(self) -> None:
        count = len(self.observations)
        self.calibration_progress.setValue(min(count, MIN_CALIBRATION_VIEWS))
        self.calibration_progress.setFormat(f"{count} / {MIN_CALIBRATION_VIEWS} Aufnahmen" if count < MIN_CALIBRATION_VIEWS
                                            else f"{count} Aufnahmen · Mindestzahl erreicht")

    def _tab_changed(self) -> None:
        if hasattr(self, "_reviewing"):
            self._refresh_preview_calibration()
            self._back_to_live()

    @property
    def _preview_calibration(self) -> Calibration | None:
        return self.calibration if self.tabs.currentIndex() == 0 else None

    def _refresh_preview_calibration(self) -> None:
        if self.reader:
            self.reader.set_calibration(self._preview_calibration)
        self.current_frame = None
        self._show_current_image()

    def _capture_shortcut(self) -> None:
        button = self.capture_button if self.tabs.currentIndex() == 0 else self.calibration_capture
        if button.isEnabled():
            button.click()

    def _update_controls(self) -> None:
        if not hasattr(self, "_reviewing"):
            return
        available = not self.job and not self.closing
        connected = self.reader is not None
        replay = self.source_kind.currentIndex() == 1
        self.source_kind.setEnabled(available and not connected)
        self.camera_list.setVisible(not replay)
        self.camera_list.setEnabled(available and not connected)
        self.refresh_button.setVisible(not replay)
        self.refresh_button.setEnabled(available and not connected)
        self.folder_button.setVisible(replay and not connected)
        self.folder_button.setEnabled(available)
        self.connect_button.setText("Trennen" if connected else "Verbinden")
        self.connect_button.setEnabled(available and (not connected or not self.reader.isInterruptionRequested()))
        for button in (self.prev_button, self.next_button):
            button.setVisible(replay and connected)
            button.setEnabled(available and self._reader_ready)
        self.settings_box.setVisible(not replay and connected and self._reader_ready)
        self.settings_box.setEnabled(available)
        self.new_session_button.setEnabled(available)
        self.open_session_button.setEnabled(available)
        self.group_list.setEnabled(available and self.session is not None)
        self.new_group_button.setEnabled(available and self.session is not None)
        can_capture = available and self._fresh_frame() and not self._reviewing
        self.capture_button.setEnabled(can_capture and self.group_list.currentData() is not None)
        self.calibration_capture.setEnabled(can_capture)
        self.import_calibration.setEnabled(available)
        self.export_calibration.setEnabled(available and self.calibration is not None)
        self.calibration_compute.setEnabled(available and len(self.observations) >= MIN_CALIBRATION_VIEWS)
        self.calibration_reset.setEnabled(available and bool(self.observations))
        frame = self._selected_frame()
        self.frame_list.setEnabled(available)
        self.review_button.setEnabled(available and frame is not None)
        self.reject_button.setEnabled(available and frame is not None)
        self.reject_button.setText("Wiederherstellen" if frame and frame["rejected"] else "Verwerfen")

    def closeEvent(self, event) -> None:
        self.closing = True
        if self.reader is not None:
            self.reader.requestInterruption()
        if self.reader is not None or self.job is not None:
            self._reader_ready = False
            self._update_controls()
            self._notify("Warte auf laufende Vorgänge …")
            event.ignore()
            return
        self.timer.stop()
        event.accept()


def main(replay: str | Path | None = None) -> int:
    app = QApplication.instance() or QApplication([sys.argv[0]])
    app.setApplicationName("BiBaZu Part Scanner")
    app.setStyle("Fusion")
    app.setStyleSheet("""
        QMainWindow { background: palette(window); }
        QPushButton { padding: 5px 11px; }
        QPushButton#primary { background: #17675C; color: white; padding: 9px 12px; }
        QPushButton#primary:disabled { background: palette(mid); color: palette(window-text); }
        QLabel#quality { padding: 5px 0; }
        QLabel#session { font-size: 16px; font-weight: 600; padding: 2px 0 7px; }
    """)
    window = ScannerWindow(replay=replay)
    window.show()
    return app.exec()
