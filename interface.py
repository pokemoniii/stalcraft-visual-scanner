"""PySide6 dark tactical GUI and background scanner worker for STALCRAFT X VISUAL SCANNER.

Strictly pure computer-vision screen analyzer — operates exclusively on visible
screen pixels captured via MSS and processed by YOLOv8n + OpenCV.
"""

from __future__ import annotations

import copy
import ctypes
import logging
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_CURRENT_DIR = Path(__file__).resolve().parent
if str(_CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(_CURRENT_DIR))

from PySide6.QtCore import QRect, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (
    QCloseEvent,
    QColor,
    QFont,
    QFontMetrics,
    QGuiApplication,
    QImage,
    QPainter,
    QPen,
    QPixmap,
    QShowEvent,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QProgressDialog,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from config import (
    APP_VERSION,
    MODELS_DIR,
    AppConfig,
    ArtifactRegistry,
    Detection,
    GPUStats,
    ScanResult,
    ensure_directories,
    get_system_stats,
    setup_logging,
)
from detector import VisualScannerEngine
from radar import RadarWidget
from screen_capture import ScreenCapture
from training import AddArtifactDialog, TrainingStudioDialog
from updater import (
    ReleaseInfo,
    apply_update_and_restart,
    check_for_update,
    download_update,
)

logger = setup_logging("stalcraft_scanner.interface")

# ---------------------------------------------------------------------------
# Dark Tactical QSS Theme
# ---------------------------------------------------------------------------

DARK_TACTICAL_QSS = """
QMainWindow, QWidget {
    background-color: #0d1117;
    color: #e6edf3;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 13px;
}

QGroupBox {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    margin-top: 12px;
    padding: 12px 10px 10px 10px;
    font-weight: 600;
    color: #38bdf8;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 6px;
    background-color: #161b22;
    color: #38bdf8;
}

QFrame#panelCard {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
}

QFrame#headerBar {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
}

QLabel#appTitle {
    font-size: 16px;
    font-weight: 700;
    color: #38bdf8;
    letter-spacing: 0.6px;
    background: transparent;
}

QLabel#appSubtitle {
    font-size: 11px;
    color: #8b949e;
    background: transparent;
}

QLabel#metricValue {
    font-family: "Consolas", "Cascadia Mono", monospace;
    font-size: 15px;
    font-weight: 700;
    color: #38bdf8;
    background: transparent;
}

QLabel#mutedLabel {
    color: #8b949e;
    font-size: 12px;
    background: transparent;
}

QLabel#cudaActiveBadge {
    color: #22c55e;
    font-weight: 700;
    background-color: rgba(34, 197, 94, 0.12);
    border: 1px solid #22c55e;
    border-radius: 4px;
    padding: 2px 8px;
}

QLabel#cudaCpuBadge {
    color: #f59e0b;
    font-weight: 700;
    background-color: rgba(245, 158, 11, 0.12);
    border: 1px solid #f59e0b;
    border-radius: 4px;
    padding: 2px 8px;
}

QPushButton {
    background-color: #21262d;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 7px 12px;
    font-weight: 600;
}

QPushButton:hover {
    background-color: #2d333b;
    border-color: #38bdf8;
}

QPushButton:pressed {
    background-color: #1c2128;
}

QPushButton:disabled {
    background-color: #161b22;
    color: #484f58;
    border-color: #21262d;
}

QPushButton#startBtn {
    background-color: #166534;
    border: 1px solid #22c55e;
    color: #f0fdf4;
    font-size: 14px;
    padding: 10px 16px;
}

QPushButton#startBtn:hover {
    background-color: #15803d;
    border-color: #4ade80;
}

QPushButton#stopBtn {
    background-color: #7f1d1d;
    border: 1px solid #ef4444;
    color: #fef2f2;
    font-size: 14px;
    padding: 10px 16px;
}

QPushButton#stopBtn:hover {
    background-color: #991b1b;
    border-color: #f87171;
}

QPushButton#accentBtn {
    background-color: #0c4a6e;
    border: 1px solid #38bdf8;
    color: #f0f9ff;
}

QPushButton#accentBtn:hover {
    background-color: #075985;
    border-color: #7dd3fc;
}

QPushButton#amberBtn {
    background-color: #78350f;
    border: 1px solid #f59e0b;
    color: #fffbeb;
}

QPushButton#amberBtn:hover {
    background-color: #92400e;
    border-color: #fbbf24;
}

QPushButton#updateReadyBtn {
    background-color: #064e3b;
    border: 1px solid #22c55e;
    color: #ecfdf5;
    padding: 6px 12px;
}

QPushButton#updateReadyBtn:hover {
    background-color: #047857;
    border-color: #38bdf8;
}

QCheckBox {
    spacing: 8px;
    background: transparent;
    color: #e6edf3;
    padding: 2px 0;
}

QCheckBox::indicator {
    width: 17px;
    height: 17px;
    border-radius: 4px;
    border: 1px solid #30363d;
    background-color: #0d1117;
}

QCheckBox::indicator:hover {
    border-color: #38bdf8;
}

QCheckBox::indicator:checked {
    background-color: #22c55e;
    border-color: #22c55e;
}

QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #0d1117;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 5px;
    padding: 4px 8px;
    min-height: 22px;
}

QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {
    border-color: #38bdf8;
}

QComboBox::drop-down {
    border: none;
    width: 22px;
}

QComboBox QAbstractItemView {
    background-color: #161b22;
    color: #e6edf3;
    border: 1px solid #30363d;
    selection-background-color: #0c4a6e;
    selection-color: #f0f9ff;
}

QSlider::groove:horizontal {
    height: 6px;
    background: #0d1117;
    border: 1px solid #30363d;
    border-radius: 3px;
}

QSlider::sub-page:horizontal {
    background: #38bdf8;
    border-radius: 3px;
}

QSlider::handle:horizontal {
    background: #e6edf3;
    border: 2px solid #38bdf8;
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 8px;
}

QSlider::handle:horizontal:hover {
    background: #38bdf8;
}

QProgressBar {
    background-color: #0d1117;
    border: 1px solid #30363d;
    border-radius: 5px;
    text-align: center;
    color: #e6edf3;
    font-size: 11px;
    font-weight: 600;
    min-height: 18px;
}

QProgressBar::chunk {
    background-color: #38bdf8;
    border-radius: 4px;
}

QProgressBar#vramBar::chunk {
    background-color: #22c55e;
}

QProgressBar#ramBar::chunk {
    background-color: #f59e0b;
}

QTableWidget {
    background-color: #0d1117;
    alternate-background-color: #131922;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 6px;
    gridline-color: #21262d;
    selection-background-color: #0c4a6e;
    selection-color: #f0f9ff;
}

QHeaderView::section {
    background-color: #161b22;
    color: #8b949e;
    padding: 6px 8px;
    border: none;
    border-right: 1px solid #30363d;
    border-bottom: 1px solid #30363d;
    font-weight: 600;
    font-size: 12px;
}

QScrollArea {
    border: none;
    background-color: transparent;
}

QSplitter::handle {
    background-color: #30363d;
    width: 3px;
    height: 3px;
}

QStatusBar {
    background-color: #161b22;
    color: #8b949e;
    border-top: 1px solid #30363d;
}
"""


# ---------------------------------------------------------------------------
# Aspect-Preserving Live Preview Widget
# ---------------------------------------------------------------------------


class LivePreviewWidget(QWidget):
    """High-efficiency live preview surface that scales frames without distortion."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._pixmap: QPixmap | None = None
        self._scaled_pixmap: QPixmap | None = None
        self._scaled_size: tuple[int, int] = (0, 0)
        self._placeholder: str = (
            "STALCRAFT X VISUAL SCANNER\n\n"
            "Нажмите «Запустить сканирование», чтобы начать анализ экрана в реальном времени.\n"
            "Рекомендуется режим игры «Оконный без рамки» (Borderless)."
        )
        self.setMinimumSize(480, 270)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_frame_bgr(self, frame_bgr: np.ndarray) -> None:
        if frame_bgr is None or frame_bgr.size == 0:
            return
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(
            rgb.data,
            w,
            h,
            ch * w,
            QImage.Format.Format_RGB888,
        )
        # QPixmap.fromImage copies pixel data into the pixmap surface immediately.
        self._pixmap = QPixmap.fromImage(qimg)
        self._scaled_pixmap = None
        self.update()

    def clear_preview(self, message: str | None = None) -> None:
        self._pixmap = None
        self._scaled_pixmap = None
        if message is not None:
            self._placeholder = message
        self.update()

    def paintEvent(self, event: object) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        rect = self.rect()
        painter.fillRect(rect, QColor("#090d12"))

        # Subtle tactical frame border
        painter.setPen(QColor("#30363d"))
        painter.drawRect(rect.adjusted(0, 0, -1, -1))

        if self._pixmap is not None and not self._pixmap.isNull():
            target_size = (rect.width(), rect.height())
            if self._scaled_pixmap is None or self._scaled_size != target_size:
                self._scaled_pixmap = self._pixmap.scaled(
                    rect.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                self._scaled_size = target_size
            scaled = self._scaled_pixmap
            x = (rect.width() - scaled.width()) // 2
            y = (rect.height() - scaled.height()) // 2
            painter.drawPixmap(x, y, scaled)
        else:
            painter.setPen(QColor("#8b949e"))
            painter.drawText(
                rect.adjusted(24, 24, -24, -24),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                self._placeholder,
            )

        painter.end()


# ---------------------------------------------------------------------------
# Background Scanner Worker Thread
# ---------------------------------------------------------------------------


class ScannerWorker(QThread):
    """Real-time capture -> inference loop running strictly off the GUI thread."""

    frame_ready = Signal(object)  # ScanResult
    status_changed = Signal(str)
    error_occurred = Signal(str)
    model_loaded = Signal(bool, str)

    def __init__(
        self,
        config: AppConfig,
        artifact_registry: ArtifactRegistry,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._config_lock = threading.RLock()
        self._config: AppConfig = copy.deepcopy(config)
        self._registry = artifact_registry

        self._stop_event = threading.Event()
        self._preview_enabled = threading.Event()
        self._preview_enabled.set()
        self._pending_model_path: str | None = None
        self._reload_model_requested: bool = False
        self._config_dirty: bool = False
        self._monitor_dirty: bool = False

        self._engine: VisualScannerEngine | None = None
        self._capture: ScreenCapture | None = None

    def set_preview_enabled(self, enabled: bool) -> None:
        """Toggle expensive HUD annotation rendering when live preview is hidden."""
        if enabled:
            self._preview_enabled.set()
        else:
            self._preview_enabled.clear()

    def update_config(self, config: AppConfig) -> None:
        """Thread-safely push live configuration updates to the running worker."""
        with self._config_lock:
            old_monitor = self._config.monitor_index
            self._config = copy.deepcopy(config)
            self._config.validate()
            self._config_dirty = True
            if self._config.monitor_index != old_monitor:
                self._monitor_dirty = True

    def request_model_reload(self, model_path: str) -> None:
        """Schedule a thread-safe hot-reload of YOLO weights on the worker thread."""
        with self._config_lock:
            self._config.model_path = str(model_path or "").strip()
            self._pending_model_path = self._config.model_path
            self._reload_model_requested = True

    def stop(self, timeout_ms: int = 5000) -> None:
        """Signal the loop to terminate cleanly and wait until resources are released."""
        self._stop_event.set()
        if self.isRunning():
            if not self.wait(timeout_ms):
                logger.warning("ScannerWorker did not exit within %d ms; terminating.", timeout_ms)
                self.terminate()
                self.wait(1000)

    def _snapshot_config(self) -> tuple[AppConfig, bool, bool, bool, str | None]:
        with self._config_lock:
            cfg = copy.deepcopy(self._config)
            cfg_dirty = self._config_dirty
            mon_dirty = self._monitor_dirty
            reload_req = self._reload_model_requested
            pending_path = self._pending_model_path
            self._config_dirty = False
            self._monitor_dirty = False
            self._reload_model_requested = False
            self._pending_model_path = None
        return cfg, cfg_dirty, mon_dirty, reload_req, pending_path

    def run(self) -> None:
        self._stop_event.clear()
        engine: VisualScannerEngine | None = None
        capture: ScreenCapture | None = None

        try:
            cfg, _, _, _, _ = self._snapshot_config()
            self.status_changed.emit("Инициализация нейросети и захвата экрана...")

            capture = ScreenCapture(
                monitor_index=cfg.monitor_index,
                max_width=cfg.max_capture_width,
                max_height=cfg.max_capture_height,
            )
            self._capture = capture

            engine = VisualScannerEngine(cfg, artifact_registry=self._registry)
            self._engine = engine

            ok, msg = engine.load_model(cfg.model_path or None)
            self.model_loaded.emit(ok, msg)
            if not ok:
                self.error_occurred.emit(msg)
                self.status_changed.emit(f"Ошибка модели: {msg}")
                return

            self.status_changed.emit(f"Сканирование активно — {msg}")

            while not self._stop_event.is_set():
                loop_start = time.perf_counter()

                cfg, cfg_dirty, mon_dirty, reload_req, pending_path = self._snapshot_config()

                if cfg_dirty:
                    engine.update_config(cfg)
                    capture.set_max_resolution(cfg.max_capture_width, cfg.max_capture_height)
                if mon_dirty:
                    capture.set_monitor(cfg.monitor_index)

                if reload_req:
                    self.status_changed.emit("Перезагрузка весов модели...")
                    ok_r, msg_r = engine.load_model(pending_path or None)
                    self.model_loaded.emit(ok_r, msg_r)
                    if ok_r:
                        self.status_changed.emit(f"Сканирование активно — {msg_r}")
                    else:
                        self.error_occurred.emit(msg_r)
                        self.status_changed.emit(f"Ошибка модели: {msg_r}")

                if self._stop_event.is_set():
                    break

                try:
                    frame_bgr, capture_ms = capture.grab_frame()
                except Exception as exc:
                    logger.warning("Ошибка захвата кадра: %s", exc)
                    self.error_occurred.emit(f"Ошибка захвата экрана: {exc}")
                    self._sleep_interruptible(0.25)
                    continue

                result: ScanResult = engine.process_frame(
                    frame_bgr,
                    capture_ms=capture_ms,
                    draw_preview=self._preview_enabled.is_set(),
                )
                self.frame_ready.emit(result)

                # Precise frame pacing for target FPS
                target_fps = max(1, int(cfg.target_fps))
                frame_budget = 1.0 / float(target_fps)
                elapsed = time.perf_counter() - loop_start
                remaining = frame_budget - elapsed
                if remaining > 0.001:
                    self._sleep_interruptible(remaining)

        except Exception as exc:
            logger.exception("Критическая ошибка в ScannerWorker: %s", exc)
            self.error_occurred.emit(f"Сбой потока сканирования: {exc}")
        finally:
            if engine is not None:
                try:
                    engine.release()
                except Exception as exc:
                    logger.debug("Ошибка освобождения engine: %s", exc)
            if capture is not None:
                try:
                    capture.close()
                except Exception as exc:
                    logger.debug("Ошибка закрытия capture: %s", exc)
            self._engine = None
            self._capture = None
            self.status_changed.emit("Сканирование остановлено")

    def _sleep_interruptible(self, seconds: float) -> None:
        """Sleep up to ``seconds`` while remaining immediately responsive to stop()."""
        deadline = time.perf_counter() + seconds
        while not self._stop_event.is_set():
            left = deadline - time.perf_counter()
            if left <= 0.0:
                break
            self._stop_event.wait(min(left, 0.02))


# ---------------------------------------------------------------------------
# Background Auto-Updater Workers
# ---------------------------------------------------------------------------


class StatsWorker(QThread):
    """Collects GPU/RAM telemetry off the GUI thread so NVML/nvidia-smi never freezes UI."""

    stats_ready = Signal(object)  # GPUStats

    def run(self) -> None:
        try:
            self.stats_ready.emit(get_system_stats())
        except Exception as exc:
            logger.debug("Background telemetry poll failed: %s", exc)


class UpdateCheckWorker(QThread):
    """Checks GitHub Releases in the background without blocking the GUI."""

    update_found = Signal(object)  # ReleaseInfo
    no_update = Signal()
    check_failed = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

    def run(self) -> None:
        try:
            release = check_for_update()
            if release is not None:
                self.update_found.emit(release)
            else:
                self.no_update.emit()
        except Exception as exc:
            logger.warning("Ошибка проверки обновлений: %s", exc)
            self.check_failed.emit(str(exc))


class UpdateDownloadWorker(QThread):
    """Downloads a ReleaseInfo `.exe` in chunks with progress and cancellation."""

    progress = Signal(int, int)  # downloaded_bytes, total_bytes
    download_finished = Signal(str)  # path to downloaded .new file
    download_failed = Signal(str)
    download_cancelled = Signal()

    def __init__(
        self,
        release: ReleaseInfo,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._release = release
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            def _on_progress(downloaded: int, total: int) -> None:
                self.progress.emit(int(downloaded), int(total))

            new_path = download_update(
                self._release,
                progress_callback=_on_progress,
                cancel_event=self._cancel_event,
            )
            if self._cancel_event.is_set():
                self.download_cancelled.emit()
                return
            self.download_finished.emit(str(new_path))
        except InterruptedError:
            self.download_cancelled.emit()
        except Exception as exc:
            if self._cancel_event.is_set():
                self.download_cancelled.emit()
            else:
                logger.error("Ошибка загрузки обновления: %s", exc)
                self.download_failed.emit(str(exc))


# ---------------------------------------------------------------------------
# Transparent Click-Through Game Overlay Window
# ---------------------------------------------------------------------------

_WDA_EXCLUDEFROMCAPTURE = 0x00000011


class OverlayWindow(QWidget):
    """Frameless, click-through, always-on-top transparent HUD overlay.

    Draws confirmed detections directly over the captured monitor (for single-monitor
    borderless windowed gameplay) while excluding itself from Windows screen capture
    via ``SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)`` to prevent capture feedback.
    """

    def __init__(
        self,
        artifact_registry: ArtifactRegistry | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._registry = artifact_registry
        self._detections: list[Detection] = []
        self._target_boxes: dict[tuple[str, int], tuple[Detection, tuple[float, float, float, float]]] = {}
        self._display_boxes: dict[tuple[str, int], tuple[Detection, tuple[float, float, float, float]]] = {}
        self._lerp_factor: float = 0.42
        self._frame_width: int = 1280
        self._frame_height: int = 720

        self.setWindowTitle("STALCRAFT X VISUAL SCANNER — Overlay")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

        self._label_font = QFont("Segoe UI", 10, QFont.Weight.Bold)
        self._badge_font = QFont("Consolas", 9, QFont.Weight.Bold)
        self._label_fm = QFontMetrics(self._label_font)
        self._badge_fm = QFontMetrics(self._badge_font)

        # Smooth ~60 FPS interpolation timer (pauses automatically when idle)
        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(16)
        self._anim_timer.timeout.connect(self._on_anim_tick)

    def _apply_exclude_from_capture(self) -> None:
        """Exclude this overlay window from MSS/BitBlt capture on Windows 10/11."""
        if sys.platform != "win32":
            return
        try:
            hwnd = int(self.winId())
            if hwnd:
                ctypes.windll.user32.SetWindowDisplayAffinity(
                    hwnd, _WDA_EXCLUDEFROMCAPTURE
                )
        except Exception as exc:
            logger.debug("SetWindowDisplayAffinity unavailable: %s", exc)

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        super().showEvent(event)
        self._apply_exclude_from_capture()

    def hideEvent(self, event: object) -> None:  # noqa: N802
        self._anim_timer.stop()
        super().hideEvent(event)  # type: ignore[arg-type]

    def set_geometry_from_rect(
        self, left: int, top: int, width: int, height: int
    ) -> None:
        """Position and size the overlay using explicit screen coordinates."""
        self.setGeometry(
            int(left),
            int(top),
            max(1, int(width)),
            max(1, int(height)),
        )

    def set_target_monitor(self, monitor_index: int) -> None:
        """Position the overlay to cover the selected monitor cleanly across DPI scales."""
        target_idx = max(0, int(monitor_index))

        # Prefer matching Qt screen geometry directly so Windows DPI scaling stays exact
        screens = QGuiApplication.screens()
        if screens:
            if target_idx == 0:
                union_rect = screens[0].geometry()
                for scr in screens[1:]:
                    union_rect = union_rect.united(scr.geometry())
                self.setGeometry(union_rect)
                return

            # Match MSS physical monitor coordinates against Qt screens when possible
            try:
                with ScreenCapture(monitor_index=target_idx) as cap:
                    monitors = cap.list_monitors()
                matched_mon = next((m for m in monitors if m.index == target_idx), None)
                if matched_mon is None and monitors:
                    matched_mon = monitors[0]

                if matched_mon is not None:
                    for scr in screens:
                        g = scr.geometry()
                        dpr = max(0.5, float(scr.devicePixelRatio() or 1.0))
                        phys_w = int(round(g.width() * dpr))
                        phys_h = int(round(g.height() * dpr))
                        phys_x = int(round(g.left() * dpr))
                        phys_y = int(round(g.top() * dpr))
                        if (
                            abs(phys_x - matched_mon.left) <= 8
                            and abs(phys_y - matched_mon.top) <= 8
                            and abs(phys_w - matched_mon.width) <= 8
                            and abs(phys_h - matched_mon.height) <= 8
                        ):
                            self.setGeometry(g)
                            return

                    # Fallback: index-based Qt screen or DPI-adjusted MSS rect
                    if 1 <= target_idx <= len(screens):
                        self.setGeometry(screens[target_idx - 1].geometry())
                        return

                    dpr = max(0.5, float(self.devicePixelRatioF() or 1.0))
                    self.set_geometry_from_rect(
                        int(round(matched_mon.left / dpr)),
                        int(round(matched_mon.top / dpr)),
                        int(round(matched_mon.width / dpr)),
                        int(round(matched_mon.height / dpr)),
                    )
                    return
            except Exception as exc:
                logger.debug("Overlay monitor lookup via MSS failed: %s", exc)

            if 1 <= target_idx <= len(screens):
                self.setGeometry(screens[target_idx - 1].geometry())
                return
            self.setGeometry(screens[0].geometry())
            return

        # Headless/fallback geometry
        self.set_geometry_from_rect(0, 0, 1280, 720)

    @staticmethod
    def _detection_key(det: Detection, idx: int) -> tuple[str, int]:
        if det.track_id >= 0:
            return (det.category, int(det.track_id))
        return (f"{det.category}_idx", idx)

    def update_detections(
        self,
        detections: list[Detection],
        frame_width: int,
        frame_height: int,
    ) -> None:
        """Update target detections and start smooth 60 FPS interpolation if needed."""
        self._detections = list(detections)
        self._frame_width = max(1, int(frame_width))
        self._frame_height = max(1, int(frame_height))

        new_targets: dict[
            tuple[str, int], tuple[Detection, tuple[float, float, float, float]]
        ] = {}
        for idx, det in enumerate(self._detections):
            key = self._detection_key(det, idx)
            x1, y1, x2, y2 = det.bbox
            new_targets[key] = (det, (float(x1), float(y1), float(x2), float(y2)))

        self._target_boxes = new_targets

        # Drop vanished tracks immediately
        had_boxes = bool(self._display_boxes)
        for stale_key in [k for k in self._display_boxes if k not in new_targets]:
            del self._display_boxes[stale_key]

        needs_anim = False
        for key, (det, tgt_coords) in new_targets.items():
            if key not in self._display_boxes:
                # Initialize brand-new tracks directly at target position (no jump from 0,0)
                self._display_boxes[key] = (det, tgt_coords)
            else:
                _, cur_coords = self._display_boxes[key]
                self._display_boxes[key] = (det, cur_coords)
                if max(abs(t - c) for t, c in zip(tgt_coords, cur_coords)) > 0.5:
                    needs_anim = True

        if not new_targets:
            self._anim_timer.stop()
            if not had_boxes:
                return
        elif needs_anim and self.isVisible():
            if not self._anim_timer.isActive():
                self._anim_timer.start()

        self.update()

    def _on_anim_tick(self) -> None:
        """Interpolate displayed boxes smoothly toward target boxes at ~60 FPS."""
        if not self.isVisible() or not self._target_boxes:
            self._anim_timer.stop()
            return

        alpha = self._lerp_factor
        max_delta = 0.0

        for key, (det, tgt) in self._target_boxes.items():
            if key not in self._display_boxes:
                self._display_boxes[key] = (det, tgt)
                continue
            _, cur = self._display_boxes[key]
            nxt = (
                cur[0] + (tgt[0] - cur[0]) * alpha,
                cur[1] + (tgt[1] - cur[1]) * alpha,
                cur[2] + (tgt[2] - cur[2]) * alpha,
                cur[3] + (tgt[3] - cur[3]) * alpha,
            )
            delta = max(abs(t - n) for t, n in zip(tgt, nxt))
            if delta > max_delta:
                max_delta = delta
            if delta <= 0.5:
                self._display_boxes[key] = (det, tgt)
            else:
                self._display_boxes[key] = (det, nxt)

        if max_delta <= 0.5:
            self._anim_timer.stop()

        self.update()

    def clear(self) -> None:
        """Clear all drawn detections and pause the animation timer."""
        self._anim_timer.stop()
        self._detections.clear()
        self._target_boxes.clear()
        self._display_boxes.clear()
        self.update()

    def _color_for_detection(self, det: Detection) -> QColor:
        if det.category == "enemy":
            return QColor(239, 68, 68)  # crimson #ef4444
        if self._registry is not None:
            r, g, b = self._registry.get_color(det.class_name)
            return QColor(int(r), int(g), int(b))
        return QColor(34, 197, 94)  # emerald #22c55e

    def paintEvent(self, event: object) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        w = max(1, self.width())
        h = max(1, self.height())
        scale_x = float(w) / float(self._frame_width)
        scale_y = float(h) / float(self._frame_height)

        # Subtle top-left active indicator pill
        painter.setFont(self._badge_font)
        badge_text = "STALCRAFT SCANNER: ON"
        bw = self._badge_fm.horizontalAdvance(badge_text) + 18
        bh = self._badge_fm.height() + 8
        badge_rect = QRect(12, 12, bw, bh)
        painter.setPen(QPen(QColor(56, 189, 248, 210), 1))
        painter.setBrush(QColor(13, 17, 23, 175))
        painter.drawRoundedRect(badge_rect, 5, 5)
        painter.setPen(QColor(34, 197, 94))
        painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, badge_text)

        if not self._display_boxes:
            painter.end()
            return

        painter.setFont(self._label_font)
        fm = self._label_fm

        for det, (rx1, ry1, rx2, ry2) in self._display_boxes.values():
            x1 = max(0, min(w - 1, int(round(rx1 * scale_x))))
            y1 = max(0, min(h - 1, int(round(ry1 * scale_y))))
            x2 = max(x1 + 2, min(w, int(round(rx2 * scale_x))))
            y2 = max(y1 + 2, min(h, int(round(ry2 * scale_y))))

            box_w = x2 - x1
            box_h = y2 - y1
            color = self._color_for_detection(det)

            # Thin translucent outer outline
            outline_color = QColor(color.red(), color.green(), color.blue(), 160)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(outline_color, 1))
            painter.drawRect(x1, y1, box_w, box_h)

            # Crisp tactical corner brackets
            corner = max(8, min(22, int(min(box_w, box_h) * 0.25)))
            painter.setPen(QPen(color, 2.5))
            # Top-left
            painter.drawLine(x1, y1, x1 + corner, y1)
            painter.drawLine(x1, y1, x1, y1 + corner)
            # Top-right
            painter.drawLine(x2, y1, x2 - corner, y1)
            painter.drawLine(x2, y1, x2, y1 + corner)
            # Bottom-left
            painter.drawLine(x1, y2, x1 + corner, y2)
            painter.drawLine(x1, y2, x1, y2 - corner)
            # Bottom-right
            painter.drawLine(x2, y2, x2 - corner, y2)
            painter.drawLine(x2, y2, x2, y2 - corner)

            # Label pill with display_name + confidence %
            pct = int(round(det.confidence * 100.0))
            zoom_tag = " [Z]" if det.source == "zoom" else ""
            label = f"{det.display_name} {pct}%{zoom_tag}"
            tw = fm.horizontalAdvance(label) + 12
            th = fm.height() + 6

            pill_x = max(2, min(w - tw - 2, x1))
            pill_y = y1 - th - 4
            if pill_y < 2:
                pill_y = min(h - th - 2, y2 + 4)

            pill_rect = QRect(pill_x, pill_y, tw, th)
            painter.setPen(QPen(color, 1))
            painter.setBrush(QColor(13, 17, 23, 210))
            painter.drawRoundedRect(pill_rect, 4, 4)

            painter.setPen(QColor(240, 246, 252))
            painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, label)

        painter.end()


# ---------------------------------------------------------------------------
# Main Application Window
# ---------------------------------------------------------------------------


class MainWindow(QMainWindow):
    """Main dark tactical window for STALCRAFT X VISUAL SCANNER."""

    def __init__(
        self,
        config: AppConfig | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        ensure_directories()

        self.config: AppConfig = config if config is not None else AppConfig.load()
        self.config.validate()
        self.registry = ArtifactRegistry()
        self._worker: ScannerWorker | None = None
        self._training_dialog: TrainingStudioDialog | None = None
        self._update_check_worker: UpdateCheckWorker | None = None
        self._update_download_worker: UpdateDownloadWorker | None = None
        self._update_progress_dialog: QProgressDialog | None = None
        self._available_release: ReleaseInfo | None = None
        self._manual_update_check: bool = False
        self.overlay_window = OverlayWindow(artifact_registry=self.registry)
        self._last_frame_shape: tuple[int, int] = (1280, 720)
        self._is_running: bool = False
        self._stats_worker: StatsWorker | None = None
        self._last_cuda_badge_state: bool | None = None
        self._last_table_sig: tuple[Any, ...] = ()

        self.setWindowTitle("STALCRAFT X VISUAL SCANNER — Анализ экрана (CV)")
        self.resize(1420, 860)
        self.setMinimumSize(1120, 680)
        self.setStyleSheet(DARK_TACTICAL_QSS)

        self._build_ui()
        self._populate_monitors()
        self._refresh_model_list(select_path=self.config.model_path)
        self._sync_controls_from_config()

        # System GPU / RAM telemetry timer (polled off the GUI thread every 1.5 seconds)
        self._stats_timer = QTimer(self)
        self._stats_timer.setInterval(1500)
        self._stats_timer.timeout.connect(self._update_system_stats)
        self._stats_timer.start()
        QTimer.singleShot(50, self._update_system_stats)

        # Silent background update check 1.5s after launch
        self._update_check_timer = QTimer(self)
        self._update_check_timer.setSingleShot(True)
        self._update_check_timer.setInterval(1500)
        self._update_check_timer.timeout.connect(self._start_silent_update_check)
        self._update_check_timer.start()

        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._cleanup_background_workers)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)

        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(10, 10, 10, 8)
        root_layout.setSpacing(8)

        # Top header bar with title + live metrics
        root_layout.addWidget(self._build_header_bar())

        # Main horizontal splitter: Left controls | Center live preview | Right radar + table + GPU
        main_splitter = QSplitter(Qt.Orientation.Horizontal)
        main_splitter.setChildrenCollapsible(False)

        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        left_scroll.setFixedWidth(320)
        left_scroll.setWidget(self._build_left_controls())

        center_panel = self._build_center_preview()
        right_panel = self._build_right_telemetry()

        main_splitter.addWidget(left_scroll)
        main_splitter.addWidget(center_panel)
        main_splitter.addWidget(right_panel)
        main_splitter.setStretchFactor(0, 0)
        main_splitter.setStretchFactor(1, 3)
        main_splitter.setStretchFactor(2, 2)
        main_splitter.setSizes([320, 700, 390])

        root_layout.addWidget(main_splitter, stretch=1)

        # Status bar
        self.status_bar = QStatusBar(self)
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Готов к работе • Режим: чистое компьютерное зрение (только пиксели экрана)")

    def _build_header_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("headerBar")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(14, 8, 14, 8)
        layout.setSpacing(16)

        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        title_lbl = QLabel(f"STALCRAFT X VISUAL SCANNER  v{APP_VERSION}")
        title_lbl.setObjectName("appTitle")
        sub_lbl = QLabel("Анализатор видимого экрана в реальном времени • YOLOv8n + OpenCV + CUDA")
        sub_lbl.setObjectName("appSubtitle")
        title_col.addWidget(title_lbl)
        title_col.addWidget(sub_lbl)
        layout.addLayout(title_col)

        layout.addStretch()

        # Live FPS / Inference / Detections counters
        self.fps_label = QLabel("FPS: 0.0")
        self.fps_label.setObjectName("metricValue")
        self.latency_label = QLabel("Инференс: 0.0 мс")
        self.latency_label.setObjectName("metricValue")
        self.counts_label = QLabel("Враги: 0  |  Артефакты: 0")
        self.counts_label.setObjectName("metricValue")

        for widget in (self.fps_label, self.latency_label, self.counts_label):
            layout.addWidget(widget)

        self.update_btn = QPushButton("Проверить обновления")
        self.update_btn.setToolTip(
            f"Текущая версия: v{APP_VERSION}. Проверить наличие новой версии на GitHub Releases."
        )
        self.update_btn.clicked.connect(self._on_update_button_clicked)
        layout.addWidget(self.update_btn)

        return bar

    def _build_left_controls(self) -> QWidget:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(2, 2, 6, 2)
        layout.setSpacing(10)

        # 1. Start / Stop control
        ctrl_group = QGroupBox("Управление сканером")
        ctrl_layout = QVBoxLayout(ctrl_group)
        ctrl_layout.setSpacing(8)

        self.toggle_scan_btn = QPushButton("Запустить сканирование")
        self.toggle_scan_btn.setObjectName("startBtn")
        self.toggle_scan_btn.clicked.connect(self._on_toggle_scan)
        ctrl_layout.addWidget(self.toggle_scan_btn)

        mon_row = QHBoxLayout()
        mon_row.addWidget(QLabel("Монитор:"))
        self.monitor_combo = QComboBox()
        self.monitor_combo.currentIndexChanged.connect(self._on_monitor_changed)
        mon_row.addWidget(self.monitor_combo, stretch=1)
        ctrl_layout.addLayout(mon_row)

        layout.addWidget(ctrl_group)

        # 2. Detection Toggles
        detect_group = QGroupBox("Режимы распознавания")
        detect_layout = QVBoxLayout(detect_group)
        detect_layout.setSpacing(6)

        self.enemy_checkbox = QCheckBox("Распознавание противников")
        self.enemy_checkbox.stateChanged.connect(self._on_settings_changed)

        self.artifact_checkbox = QCheckBox("Распознавание артефактов")
        self.artifact_checkbox.stateChanged.connect(self._on_settings_changed)

        self.zoom_checkbox = QCheckBox("Увеличение центра (Zoom ROI)")
        self.zoom_checkbox.setToolTip(
            "Дополнительное сканирование увеличенного центра экрана для далёких целей"
        )
        self.zoom_checkbox.stateChanged.connect(self._on_settings_changed)

        self.lowlight_checkbox = QCheckBox("Усиление в тумане / темноте (CLAHE)")
        self.lowlight_checkbox.setToolTip(
            "Адаптивное контрастирование LAB-CLAHE и гамма-коррекция в тёмных сценах"
        )
        self.lowlight_checkbox.stateChanged.connect(self._on_settings_changed)

        self.overlay_checkbox = QCheckBox("Оверлей поверх игры (режим 'Окно без рамок')")
        self.overlay_checkbox.setToolTip(
            "Прозрачный клик-сквозной HUD поверх монитора с игрой (исключён из захвата экрана)"
        )
        self.overlay_checkbox.stateChanged.connect(self._on_overlay_toggled)

        self.overlay_hint_label = QLabel(
            "Для отображения поверх игры используйте режим «Окно без рамок»"
        )
        self.overlay_hint_label.setObjectName("mutedLabel")
        self.overlay_hint_label.setWordWrap(True)

        detect_layout.addWidget(self.enemy_checkbox)
        detect_layout.addWidget(self.artifact_checkbox)
        detect_layout.addWidget(self.zoom_checkbox)
        detect_layout.addWidget(self.lowlight_checkbox)
        detect_layout.addWidget(self.overlay_checkbox)
        detect_layout.addWidget(self.overlay_hint_label)
        layout.addWidget(detect_group)

        # 3. Sensitivity & FPS Sliders
        params_group = QGroupBox("Чувствительность и частота")
        params_layout = QVBoxLayout(params_group)
        params_layout.setSpacing(8)

        # Confidence threshold (0.10 - 0.95)
        conf_header = QHBoxLayout()
        conf_header.addWidget(QLabel("Чувствительность (порог):"))
        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.10, 0.95)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setDecimals(2)
        self.conf_spin.valueChanged.connect(self._on_conf_spin_changed)
        conf_header.addWidget(self.conf_spin)
        params_layout.addLayout(conf_header)

        self.conf_slider = QSlider(Qt.Orientation.Horizontal)
        self.conf_slider.setRange(10, 95)
        self.conf_slider.valueChanged.connect(self._on_conf_slider_changed)
        params_layout.addWidget(self.conf_slider)

        # Target FPS (5 - 60)
        fps_header = QHBoxLayout()
        fps_header.addWidget(QLabel("Частота кадров (FPS):"))
        self.fps_spin = QSpinBox()
        self.fps_spin.setRange(5, 60)
        self.fps_spin.setSuffix(" FPS")
        self.fps_spin.valueChanged.connect(self._on_fps_spin_changed)
        fps_header.addWidget(self.fps_spin)
        params_layout.addLayout(fps_header)

        self.fps_slider = QSlider(Qt.Orientation.Horizontal)
        self.fps_slider.setRange(5, 60)
        self.fps_slider.valueChanged.connect(self._on_fps_slider_changed)
        params_layout.addWidget(self.fps_slider)

        layout.addWidget(params_group)

        # 4. Model Selection
        model_group = QGroupBox("Модель нейросети (.pt)")
        model_layout = QVBoxLayout(model_group)
        model_layout.setSpacing(8)

        self.model_combo = QComboBox()
        self.model_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        model_layout.addWidget(self.model_combo)

        model_btn_row = QHBoxLayout()
        self.browse_model_btn = QPushButton("Выбрать .pt...")
        self.browse_model_btn.clicked.connect(self._on_browse_model)
        self.load_model_btn = QPushButton("Загрузить")
        self.load_model_btn.setObjectName("accentBtn")
        self.load_model_btn.clicked.connect(self._on_load_selected_model)
        model_btn_row.addWidget(self.browse_model_btn)
        model_btn_row.addWidget(self.load_model_btn)
        model_layout.addLayout(model_btn_row)

        self.model_status_label = QLabel("Модель: автовыбор при запуске")
        self.model_status_label.setObjectName("mutedLabel")
        self.model_status_label.setWordWrap(True)
        model_layout.addWidget(self.model_status_label)

        layout.addWidget(model_group)

        # 5. Training & Artifact Registry Actions
        tools_group = QGroupBox("Обучение и артефакты")
        tools_layout = QVBoxLayout(tools_group)
        tools_layout.setSpacing(8)

        self.training_btn = QPushButton("Обучение нейросети / Датасет")
        self.training_btn.setObjectName("accentBtn")
        self.training_btn.clicked.connect(self._on_open_training_studio)
        tools_layout.addWidget(self.training_btn)

        self.add_artifact_btn = QPushButton("Добавить артефакт")
        self.add_artifact_btn.setObjectName("amberBtn")
        self.add_artifact_btn.clicked.connect(self._on_add_artifact)
        tools_layout.addWidget(self.add_artifact_btn)

        self.registry_count_label = QLabel(
            f"Классов артефактов в реестре: {len(self.registry.list_classes())}"
        )
        self.registry_count_label.setObjectName("mutedLabel")
        tools_layout.addWidget(self.registry_count_label)

        layout.addWidget(tools_group)
        layout.addStretch()
        return container

    def _build_center_preview(self) -> QGroupBox:
        group = QGroupBox("Живое окно предпросмотра")
        layout = QVBoxLayout(group)
        layout.setContentsMargins(8, 12, 8, 8)
        layout.setSpacing(6)

        self.preview_widget = LivePreviewWidget(self)
        layout.addWidget(self.preview_widget, stretch=1)

        footer = QHBoxLayout()
        self.preview_info_label = QLabel("Ожидание запуска сканера...")
        self.preview_info_label.setObjectName("mutedLabel")
        footer.addWidget(self.preview_info_label)
        footer.addStretch()
        self.unconfirmed_label = QLabel("Отфильтровано неподтверждённых: 0")
        self.unconfirmed_label.setObjectName("mutedLabel")
        footer.addWidget(self.unconfirmed_label)
        layout.addLayout(footer)

        return group

    def _build_right_telemetry(self) -> QWidget:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        # 1. 2D Visual Radar
        radar_group = QGroupBox("2D Визуальный радар (FOV 90°)")
        radar_layout = QVBoxLayout(radar_group)
        radar_layout.setContentsMargins(8, 12, 8, 8)
        self.radar_widget = RadarWidget(
            size=240,
            fov_degrees=90.0,
            artifact_registry=self.registry,
            parent=self,
        )
        self.radar_widget.setMinimumHeight(210)
        self.radar_widget.setMaximumHeight(260)
        radar_layout.addWidget(self.radar_widget)
        layout.addWidget(radar_group)

        # 2. Detected Objects Table
        table_group = QGroupBox("Обнаруженные объекты (подтверждённые)")
        table_layout = QVBoxLayout(table_group)
        table_layout.setContentsMargins(8, 12, 8, 8)

        self.detections_table = QTableWidget(0, 5)
        self.detections_table.setHorizontalHeaderLabels(
            ["Категория", "Объект", "Уверенность", "Кадров", "Источник"]
        )
        self.detections_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.detections_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.detections_table.setAlternatingRowColors(True)
        self.detections_table.verticalHeader().setVisible(False)

        header = self.detections_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)

        table_layout.addWidget(self.detections_table)
        layout.addWidget(table_group, stretch=1)

        # 3. GPU & Memory Telemetry Panel
        hw_group = QGroupBox("Состояние видеокарты и памяти")
        hw_layout = QGridLayout(hw_group)
        hw_layout.setContentsMargins(10, 12, 10, 10)
        hw_layout.setVerticalSpacing(6)
        hw_layout.setHorizontalSpacing(8)

        self.gpu_name_label = QLabel("Устройство: определение...")
        self.gpu_name_label.setWordWrap(True)
        self.cuda_badge = QLabel("CUDA: проверка")
        self.cuda_badge.setObjectName("cudaCpuBadge")
        self.cuda_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)

        hw_layout.addWidget(self.gpu_name_label, 0, 0)
        hw_layout.addWidget(self.cuda_badge, 0, 1)

        hw_layout.addWidget(QLabel("VRAM:"), 1, 0)
        self.vram_text_label = QLabel("0 / 0 МБ")
        self.vram_text_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        hw_layout.addWidget(self.vram_text_label, 1, 1)

        self.vram_bar = QProgressBar()
        self.vram_bar.setObjectName("vramBar")
        self.vram_bar.setRange(0, 100)
        self.vram_bar.setValue(0)
        hw_layout.addWidget(self.vram_bar, 2, 0, 1, 2)

        hw_layout.addWidget(QLabel("ОЗУ (RAM):"), 3, 0)
        self.ram_text_label = QLabel("0 / 0 МБ")
        self.ram_text_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        hw_layout.addWidget(self.ram_text_label, 3, 1)

        self.ram_bar = QProgressBar()
        self.ram_bar.setObjectName("ramBar")
        self.ram_bar.setRange(0, 100)
        self.ram_bar.setValue(0)
        hw_layout.addWidget(self.ram_bar, 4, 0, 1, 2)

        self.gpu_extra_label = QLabel("Температура: —  |  Загрузка GPU: —")
        self.gpu_extra_label.setObjectName("mutedLabel")
        hw_layout.addWidget(self.gpu_extra_label, 5, 0, 1, 2)

        layout.addWidget(hw_group)
        return container

    # ------------------------------------------------------------------
    # Initial Data & Config Sync
    # ------------------------------------------------------------------

    def _populate_monitors(self) -> None:
        self.monitor_combo.blockSignals(True)
        self.monitor_combo.clear()
        try:
            with ScreenCapture(monitor_index=self.config.monitor_index) as cap:
                monitors = cap.list_monitors()
            for mon in monitors:
                label = f"Монитор {mon.index} ({mon.width}×{mon.height})"
                self.monitor_combo.addItem(label, mon.index)
        except Exception as exc:
            logger.warning("Не удалось получить список мониторов: %s", exc)

        if self.monitor_combo.count() == 0:
            self.monitor_combo.addItem("Монитор 1 (основной)", 1)

        idx = self.monitor_combo.findData(self.config.monitor_index)
        self.monitor_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.monitor_combo.blockSignals(False)

    def _refresh_model_list(self, select_path: str | None = None) -> None:
        ensure_directories()
        self.model_combo.blockSignals(True)
        self.model_combo.clear()

        self.model_combo.addItem("Автовыбор (stalcraft_best.pt / yolov8n.pt)", "")

        found_paths: list[Path] = sorted(
            MODELS_DIR.glob("*.pt"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        added_str: set[str] = {""}
        for pt_file in found_paths:
            full_str = str(pt_file.resolve())
            self.model_combo.addItem(pt_file.name, full_str)
            added_str.add(full_str)

        target = str(select_path or "").strip()
        if target:
            target_p = Path(target)
            resolved_target = str(target_p.resolve()) if target_p.exists() else target
            if resolved_target not in added_str:
                self.model_combo.addItem(f"{target_p.name} (внешний)", resolved_target)
            idx = self.model_combo.findData(resolved_target)
            if idx >= 0:
                self.model_combo.setCurrentIndex(idx)
        else:
            self.model_combo.setCurrentIndex(0)

        self.model_combo.blockSignals(False)

    def _sync_controls_from_config(self) -> None:
        widgets = (
            self.enemy_checkbox,
            self.artifact_checkbox,
            self.zoom_checkbox,
            self.lowlight_checkbox,
            self.overlay_checkbox,
            self.conf_spin,
            self.conf_slider,
            self.fps_spin,
            self.fps_slider,
        )
        for w in widgets:
            w.blockSignals(True)

        self.enemy_checkbox.setChecked(self.config.detect_enemies)
        self.artifact_checkbox.setChecked(self.config.detect_artifacts)
        self.zoom_checkbox.setChecked(self.config.enable_zoom_scan)
        self.lowlight_checkbox.setChecked(self.config.enable_low_light_enhance)
        self.overlay_checkbox.setChecked(bool(getattr(self.config, "enable_overlay", True)))

        conf_clamped = max(0.10, min(0.95, float(self.config.confidence_threshold)))
        self.conf_spin.setValue(conf_clamped)
        self.conf_slider.setValue(int(round(conf_clamped * 100)))

        fps_clamped = max(5, min(60, int(self.config.target_fps)))
        self.fps_spin.setValue(fps_clamped)
        self.fps_slider.setValue(fps_clamped)

        for w in widgets:
            w.blockSignals(False)

    # ------------------------------------------------------------------
    # Live Config Handlers
    # ------------------------------------------------------------------

    def _push_config_to_worker(self) -> None:
        self.config.validate()
        if self._worker is not None and self._worker.isRunning():
            self._worker.update_config(self.config)

    def _on_settings_changed(self) -> None:
        self.config.detect_enemies = self.enemy_checkbox.isChecked()
        self.config.detect_artifacts = self.artifact_checkbox.isChecked()
        self.config.enable_zoom_scan = self.zoom_checkbox.isChecked()
        self.config.enable_low_light_enhance = self.lowlight_checkbox.isChecked()
        self._push_config_to_worker()

    def _on_overlay_toggled(self) -> None:
        self.config.enable_overlay = self.overlay_checkbox.isChecked()
        if self._is_running:
            if self.config.enable_overlay:
                self._show_overlay()
            else:
                self._hide_overlay()

    def _show_overlay(self) -> None:
        self.overlay_window.set_target_monitor(self.config.monitor_index)
        self.overlay_window.show()

    def _hide_overlay(self) -> None:
        self.overlay_window.clear()
        self.overlay_window.hide()

    def _on_monitor_changed(self) -> None:
        mon_idx = self.monitor_combo.currentData()
        if mon_idx is not None:
            self.config.monitor_index = int(mon_idx)
            self._push_config_to_worker()
            if self.overlay_window.isVisible():
                self.overlay_window.set_target_monitor(self.config.monitor_index)

    def _on_conf_slider_changed(self, value: int) -> None:
        conf = round(value / 100.0, 2)
        self.conf_spin.blockSignals(True)
        self.conf_spin.setValue(conf)
        self.conf_spin.blockSignals(False)
        self.config.confidence_threshold = conf
        self._push_config_to_worker()

    def _on_conf_spin_changed(self, value: float) -> None:
        slider_val = int(round(value * 100))
        self.conf_slider.blockSignals(True)
        self.conf_slider.setValue(slider_val)
        self.conf_slider.blockSignals(False)
        self.config.confidence_threshold = round(float(value), 2)
        self._push_config_to_worker()

    def _on_fps_slider_changed(self, value: int) -> None:
        self.fps_spin.blockSignals(True)
        self.fps_spin.setValue(value)
        self.fps_spin.blockSignals(False)
        self.config.target_fps = int(value)
        self._push_config_to_worker()

    def _on_fps_spin_changed(self, value: int) -> None:
        self.fps_slider.blockSignals(True)
        self.fps_slider.setValue(value)
        self.fps_slider.blockSignals(False)
        self.config.target_fps = int(value)
        self._push_config_to_worker()

    # ------------------------------------------------------------------
    # Start / Stop Scanning
    # ------------------------------------------------------------------

    def _on_toggle_scan(self) -> None:
        if self._is_running:
            self.stop_scanning()
        else:
            self.start_scanning()

    def start_scanning(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return

        selected_model = str(self.model_combo.currentData() or "").strip()
        self.config.model_path = selected_model
        self.config.validate()

        self._worker = ScannerWorker(self.config, self.registry, parent=self)
        self._worker.frame_ready.connect(self._on_frame_ready)
        self._worker.status_changed.connect(self._on_worker_status)
        self._worker.error_occurred.connect(self._on_worker_error)
        self._worker.model_loaded.connect(self._on_model_loaded)
        self._worker.finished.connect(self._on_worker_finished)

        self._is_running = True
        self.toggle_scan_btn.setText("Остановить")
        self.toggle_scan_btn.setObjectName("stopBtn")
        self._repolish(self.toggle_scan_btn)

        self.preview_info_label.setText("Запуск захвата и загрузка модели...")
        if self.config.enable_overlay:
            self._show_overlay()
        self._worker.start()

    def stop_scanning(self) -> None:
        self._hide_overlay()
        if self._worker is not None:
            self.toggle_scan_btn.setEnabled(False)
            self._worker.stop()
            self._worker = None

        self._is_running = False
        self.toggle_scan_btn.setEnabled(True)
        self.toggle_scan_btn.setText("Запустить сканирование")
        self.toggle_scan_btn.setObjectName("startBtn")
        self._repolish(self.toggle_scan_btn)

        self.fps_label.setText("FPS: 0.0")
        self.latency_label.setText("Инференс: 0.0 мс")
        self.counts_label.setText("Враги: 0  |  Артефакты: 0")
        self.unconfirmed_label.setText("Отфильтровано неподтверждённых: 0")
        self.preview_info_label.setText("Сканирование остановлено")
        self.radar_widget.clear()
        self._last_table_sig = ()
        self.detections_table.setRowCount(0)

    def _on_worker_finished(self) -> None:
        if self._is_running:
            self._is_running = False
            self._hide_overlay()
            self.toggle_scan_btn.setEnabled(True)
            self.toggle_scan_btn.setText("Запустить сканирование")
            self.toggle_scan_btn.setObjectName("startBtn")
            self._repolish(self.toggle_scan_btn)

    # ------------------------------------------------------------------
    # Worker Signals Handling
    # ------------------------------------------------------------------

    def _on_frame_ready(self, result: Any) -> None:
        if not isinstance(result, ScanResult):
            return

        skip_preview = self.isMinimized() or (
            self.config.enable_overlay and not self.isActiveWindow()
        )
        if self._worker is not None:
            self._worker.set_preview_enabled(not skip_preview)

        if result.frame is not None and result.frame.size > 0:
            h, w = result.frame.shape[:2]
            self._last_frame_shape = (w, h)
            if not skip_preview:
                self.preview_widget.set_frame_bgr(result.frame)
            self.preview_info_label.setText(
                f"Кадр: {w}×{h}  •  Захват: {result.capture_ms:.1f} мс"
            )

        self.fps_label.setText(f"FPS: {result.fps:.1f}")
        self.latency_label.setText(f"Инференс: {result.inference_ms:.1f} мс")
        self.unconfirmed_label.setText(
            f"Отфильтровано неподтверждённых: {result.unconfirmed_count}"
        )

        enemy_cnt = sum(1 for d in result.detections if d.category == "enemy")
        art_cnt = len(result.detections) - enemy_cnt
        self.counts_label.setText(f"Враги: {enemy_cnt}  |  Артефакты: {art_cnt}")

        fw, fh = self._last_frame_shape
        self.radar_widget.update_detections(result.detections, fw, fh)
        self._update_detections_table(result.detections)
        if self.config.enable_overlay and self.overlay_window.isVisible():
            self.overlay_window.update_detections(result.detections, fw, fh)

    def _update_detections_table(self, detections: list[Detection]) -> None:
        if not detections:
            if self.detections_table.rowCount() > 0:
                self.detections_table.setRowCount(0)
                self._last_table_sig = ()
            return

        sorted_dets = sorted(
            detections,
            key=lambda d: (0 if d.category == "enemy" else 1, -d.confidence),
        )
        sig = tuple(
            (
                d.category,
                d.display_name,
                int(round(d.confidence * 100)),
                d.hits,
                d.source,
            )
            for d in sorted_dets
        )
        if sig == self._last_table_sig:
            return
        self._last_table_sig = sig

        self.detections_table.setUpdatesEnabled(False)
        try:
            self.detections_table.setRowCount(len(sorted_dets))

            for row, (det, (_, _, pct, hits, src)) in enumerate(zip(sorted_dets, sig)):
                is_enemy = det.category == "enemy"
                cat_text = "Противник" if is_enemy else "Артефакт"
                cat_color = QColor("#ef4444") if is_enemy else QColor("#22c55e")

                cat_item = QTableWidgetItem(cat_text)
                cat_item.setForeground(cat_color)

                name_item = QTableWidgetItem(det.display_name)
                conf_item = QTableWidgetItem(f"{pct}%")
                conf_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

                hits_item = QTableWidgetItem(str(hits))
                hits_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

                src_text = "zoom" if src == "zoom" else "full"
                src_item = QTableWidgetItem(src_text)
                src_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if src == "zoom":
                    src_item.setForeground(QColor("#38bdf8"))

                self.detections_table.setItem(row, 0, cat_item)
                self.detections_table.setItem(row, 1, name_item)
                self.detections_table.setItem(row, 2, conf_item)
                self.detections_table.setItem(row, 3, hits_item)
                self.detections_table.setItem(row, 4, src_item)
        finally:
            self.detections_table.setUpdatesEnabled(True)

    def _on_worker_status(self, message: str) -> None:
        self.status_bar.showMessage(message)

    def _on_worker_error(self, message: str) -> None:
        logger.error("ScannerWorker error: %s", message)
        self.status_bar.showMessage(f"Ошибка: {message}")

    def _on_model_loaded(self, ok: bool, message: str) -> None:
        self.model_status_label.setText(message)
        if ok:
            self.model_status_label.setStyleSheet("color: #22c55e; font-size: 12px;")
        else:
            self.model_status_label.setStyleSheet("color: #ef4444; font-size: 12px;")

    # ------------------------------------------------------------------
    # Model Selection & Hot-Reload
    # ------------------------------------------------------------------

    def _on_browse_model(self) -> None:
        start_dir = str(MODELS_DIR)
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Выбрать веса модели YOLOv8 (.pt)",
            start_dir,
            "PyTorch Weights (*.pt);;Все файлы (*.*)",
        )
        if not file_path:
            return

        chosen = Path(file_path)
        if not chosen.is_file():
            return

        # Optionally copy into models/ if external so it stays listed
        target_path = chosen
        if chosen.parent.resolve() != MODELS_DIR.resolve():
            answer = QMessageBox.question(
                self,
                "Копировать модель в models/?",
                f"Скопировать «{chosen.name}» в папку models/ для быстрого доступа в будущем?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if answer == QMessageBox.StandardButton.Yes:
                dest = MODELS_DIR / chosen.name
                try:
                    shutil.copy2(chosen, dest)
                    target_path = dest
                except OSError as exc:
                    QMessageBox.warning(
                        self,
                        "Не удалось скопировать",
                        f"Будет использован исходный путь.\nПричина: {exc}",
                    )

        self._refresh_model_list(select_path=str(target_path))
        self._apply_model_path(str(target_path))

    def _on_load_selected_model(self) -> None:
        selected = str(self.model_combo.currentData() or "").strip()
        self._apply_model_path(selected)

    def _apply_model_path(self, model_path: str) -> None:
        cleaned = str(model_path or "").strip()
        if cleaned and not Path(cleaned).is_file():
            QMessageBox.warning(
                self,
                "Файл модели не найден",
                f"Указанный файл весов не существует:\n{cleaned}",
            )
            return

        self.config.model_path = cleaned
        try:
            self.config.save()
        except Exception as exc:
            logger.warning("Не удалось сохранить конфигурацию: %s", exc)

        if self._worker is not None and self._worker.isRunning():
            self._worker.request_model_reload(cleaned)
            self.status_bar.showMessage("Запрошена горячая перезагрузка модели...")
        else:
            label = Path(cleaned).name if cleaned else "Автовыбор (stalcraft_best.pt / yolov8n.pt)"
            self.model_status_label.setText(f"Выбрана модель: {label}")
            self.model_status_label.setStyleSheet("color: #38bdf8; font-size: 12px;")
            self.status_bar.showMessage(f"Модель выбрана: {label} (будет загружена при запуске)")

    # ------------------------------------------------------------------
    # Training Studio & Quick Add Artifact
    # ------------------------------------------------------------------

    def _on_open_training_studio(self) -> None:
        if self._training_dialog is not None and self._training_dialog.isVisible():
            self._training_dialog.raise_()
            self._training_dialog.activateWindow()
            return

        dialog = TrainingStudioDialog(
            config=self.config,
            registry=self.registry,
            parent=self,
        )
        dialog.model_trained.connect(self._on_studio_model_trained)
        dialog.artifacts_updated.connect(self._on_artifacts_updated)
        self._training_dialog = dialog
        dialog.show()

    def _on_studio_model_trained(self, weights_path: str) -> None:
        self._refresh_model_list(select_path=weights_path)
        self._apply_model_path(weights_path)
        self.status_bar.showMessage(f"Обученная модель добавлена и выбрана: {Path(weights_path).name}")

    def _on_artifacts_updated(self) -> None:
        self.registry.reload()
        count = len(self.registry.list_classes())
        self.registry_count_label.setText(f"Классов артефактов в реестре: {count}")
        self.status_bar.showMessage(f"Реестр артефактов обновлён (всего классов: {count})")

    def _on_add_artifact(self) -> None:
        dialog = AddArtifactDialog(self.registry, parent=self)
        if dialog.exec() == AddArtifactDialog.DialogCode.Accepted and dialog.created_artifact:
            self._on_artifacts_updated()
            art = dialog.created_artifact
            self.status_bar.showMessage(
                f"Добавлен артефакт: {art['name']} ({art['id']})"
            )

    # ------------------------------------------------------------------
    # GPU / RAM Telemetry Panel
    # ------------------------------------------------------------------

    def _update_system_stats(self) -> None:
        if self._stats_worker is not None and self._stats_worker.isRunning():
            return
        worker = StatsWorker(parent=self)
        worker.stats_ready.connect(self._apply_system_stats)
        self._stats_worker = worker
        worker.start()

    def _apply_system_stats(self, stats: Any) -> None:
        if not isinstance(stats, GPUStats):
            return

        self.gpu_name_label.setText(f"GPU: {stats.device_name}")

        if self._last_cuda_badge_state != stats.cuda_available:
            self._last_cuda_badge_state = stats.cuda_available
            if stats.cuda_available:
                self.cuda_badge.setText("CUDA: Активна")
                self.cuda_badge.setObjectName("cudaActiveBadge")
            else:
                self.cuda_badge.setText("CUDA: CPU режим")
                self.cuda_badge.setObjectName("cudaCpuBadge")
            self._repolish(self.cuda_badge)

        if stats.vram_total_mb > 0:
            vram_pct = int(round(min(100.0, (stats.vram_used_mb / stats.vram_total_mb) * 100.0)))
            self.vram_bar.setValue(vram_pct)
            self.vram_text_label.setText(
                f"{stats.vram_used_mb:.0f} / {stats.vram_total_mb:.0f} МБ"
            )
        else:
            self.vram_bar.setValue(0)
            self.vram_text_label.setText("Нет данных")

        if stats.ram_total_mb > 0:
            ram_pct = int(round(min(100.0, (stats.ram_used_mb / stats.ram_total_mb) * 100.0)))
            self.ram_bar.setValue(ram_pct)
            self.ram_text_label.setText(
                f"{stats.ram_used_mb / 1024.0:.1f} / {stats.ram_total_mb / 1024.0:.1f} ГБ"
            )
        else:
            self.ram_bar.setValue(0)
            self.ram_text_label.setText("Нет данных")

        temp_str = f"{stats.temperature_c:.0f} °C" if stats.temperature_c is not None else "—"
        util_str = f"{stats.gpu_util_percent:.0f}%" if stats.gpu_util_percent is not None else "—"
        self.gpu_extra_label.setText(
            f"Температура: {temp_str}  |  Загрузка GPU: {util_str}"
        )

    # ------------------------------------------------------------------
    # Auto-Updater Flow
    # ------------------------------------------------------------------

    def _start_silent_update_check(self) -> None:
        self._start_update_check(manual=False)

    def _start_update_check(self, manual: bool) -> None:
        if self._update_check_worker is not None and self._update_check_worker.isRunning():
            return
        self._manual_update_check = manual
        if manual:
            self.update_btn.setEnabled(False)
            self.update_btn.setText("Проверка...")
            self.status_bar.showMessage("Проверка обновлений на GitHub...")

        worker = UpdateCheckWorker(parent=self)
        worker.update_found.connect(self._on_update_found)
        worker.no_update.connect(self._on_no_update)
        worker.check_failed.connect(self._on_update_check_failed)
        self._update_check_worker = worker
        worker.start()

    def _on_update_found(self, release: Any) -> None:
        if not isinstance(release, ReleaseInfo):
            return
        self._available_release = release
        self.update_btn.setEnabled(True)
        self.update_btn.setText(f"Обновить до v{release.version}")
        self.update_btn.setObjectName("updateReadyBtn")
        self._repolish(self.update_btn)
        self.status_bar.showMessage(
            f"Доступно обновление v{release.version} — нажмите «Обновить до v{release.version}»"
        )
        if self._manual_update_check:
            self._manual_update_check = False
            self._prompt_and_install_update(release)

    def _on_no_update(self) -> None:
        self.update_btn.setEnabled(True)
        if self._available_release is None:
            self.update_btn.setText("Проверить обновления")
        if self._manual_update_check:
            self._manual_update_check = False
            self.status_bar.showMessage(f"Установлена актуальная версия v{APP_VERSION}")
            QMessageBox.information(
                self,
                "Обновления",
                f"У вас установлена последняя версия: v{APP_VERSION}.",
            )

    def _on_update_check_failed(self, error_msg: str) -> None:
        self.update_btn.setEnabled(True)
        if self._available_release is None:
            self.update_btn.setText("Проверить обновления")
        if self._manual_update_check:
            self._manual_update_check = False
            self.status_bar.showMessage("Не удалось проверить обновления")
            QMessageBox.warning(
                self,
                "Ошибка проверки обновлений",
                f"Не удалось получить данные о релизах GitHub:\n{error_msg}",
            )

    def _on_update_button_clicked(self) -> None:
        if self._update_download_worker is not None and self._update_download_worker.isRunning():
            return
        if self._available_release is not None:
            self._prompt_and_install_update(self._available_release)
        else:
            self._start_update_check(manual=True)

    def _prompt_and_install_update(self, release: ReleaseInfo) -> None:
        size_mb = (
            f"{release.size_bytes / (1024.0 * 1024.0):.1f} МБ"
            if release.size_bytes > 0
            else "размер неизвестен"
        )
        notes_preview = release.release_notes[:400].strip()
        notes_block = f"\n\nИзменения:\n{notes_preview}" if notes_preview else ""

        if not getattr(sys, "frozen", False):
            QMessageBox.information(
                self,
                f"Доступна версия v{release.version}",
                f"Найдена новая версия STALCRAFT X VISUAL SCANNER: v{release.version} ({size_mb})."
                f"{notes_block}\n\n"
                "Автоматическая замена файла работает в собранной .exe версии программы.\n"
                "Для запуска из исходников обновите код через git pull.",
            )
            return

        answer = QMessageBox.question(
            self,
            f"Обновление до v{release.version}",
            f"Доступна новая версия v{release.version} ({size_mb})."
            f"{notes_block}\n\n"
            "Скачать обновление, автоматически заменить текущий .exe (без лишних копий) и перезапустить программу?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        # Stop scanning and overlay before downloading/restarting
        self.stop_scanning()

        progress = QProgressDialog(
            f"Загрузка обновления v{release.version}...",
            "Отмена",
            0,
            100,
            self,
        )
        progress.setWindowTitle("Загрузка обновления")
        progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.setMinimumDuration(0)
        progress.setValue(0)
        self._update_progress_dialog = progress

        dl_worker = UpdateDownloadWorker(release, parent=self)
        dl_worker.progress.connect(self._on_update_download_progress)
        dl_worker.download_finished.connect(self._on_update_download_finished)
        dl_worker.download_failed.connect(self._on_update_download_failed)
        dl_worker.download_cancelled.connect(self._on_update_download_cancelled)
        progress.canceled.connect(dl_worker.cancel)

        self._update_download_worker = dl_worker
        self.update_btn.setEnabled(False)
        self.status_bar.showMessage(f"Загрузка обновления v{release.version}...")
        progress.show()
        dl_worker.start()

    def _on_update_download_progress(self, downloaded: int, total: int) -> None:
        dlg = self._update_progress_dialog
        if dlg is None:
            return
        dl_mb = downloaded / (1024.0 * 1024.0)
        if total > 0:
            tot_mb = total / (1024.0 * 1024.0)
            pct = max(0, min(100, int(round((downloaded / float(total)) * 100.0))))
            dlg.setValue(pct)
            dlg.setLabelText(
                f"Загрузка обновления: {dl_mb:.1f} / {tot_mb:.1f} МБ ({pct}%)"
            )
        else:
            dlg.setRange(0, 0)
            dlg.setLabelText(f"Загрузка обновления: {dl_mb:.1f} МБ...")

    def _close_update_progress_dialog(self) -> None:
        if self._update_progress_dialog is not None:
            try:
                self._update_progress_dialog.close()
            except Exception:
                pass
            self._update_progress_dialog = None

    def _on_update_download_finished(self, new_exe_path: str) -> None:
        self._close_update_progress_dialog()
        self.update_btn.setEnabled(True)
        self.status_bar.showMessage("Применение обновления и перезапуск...")

        try:
            self.config.save()
        except Exception:
            pass

        started = apply_update_and_restart(Path(new_exe_path))
        if started:
            app = QApplication.instance()
            if app is not None:
                app.quit()
        else:
            QMessageBox.warning(
                self,
                "Ошибка обновления",
                "Не удалось запустить процесс замены .exe. Подробности записаны в logs/scanner.log.",
            )

    def _on_update_download_failed(self, error_msg: str) -> None:
        self._close_update_progress_dialog()
        self.update_btn.setEnabled(True)
        self.status_bar.showMessage("Ошибка загрузки обновления")
        QMessageBox.critical(
            self,
            "Ошибка загрузки обновления",
            f"Не удалось скачать обновление:\n{error_msg}",
        )

    def _on_update_download_cancelled(self) -> None:
        self._close_update_progress_dialog()
        self.update_btn.setEnabled(True)
        self.status_bar.showMessage("Загрузка обновления отменена")

    # ------------------------------------------------------------------
    # Lifecycle & Cleanup
    # ------------------------------------------------------------------

    @staticmethod
    def _repolish(widget: QWidget) -> None:
        style = widget.style()
        if style is not None:
            style.unpolish(widget)
            style.polish(widget)
        widget.update()

    def _cleanup_background_workers(self) -> None:
        """Stop timers and wait for all background QThreads before widget teardown."""
        self._stats_timer.stop()
        self._update_check_timer.stop()
        if self._stats_worker is not None and self._stats_worker.isRunning():
            self._stats_worker.wait(2000)
        if self._update_download_worker is not None and self._update_download_worker.isRunning():
            self._update_download_worker.cancel()
            self._update_download_worker.wait(3000)
        if self._update_check_worker is not None and self._update_check_worker.isRunning():
            self._update_check_worker.wait(2000)
        self._close_update_progress_dialog()
        self.stop_scanning()

    def close(self) -> bool:  # noqa: A003
        # Qt does not emit closeEvent when closing a hidden widget; clean up threads explicitly.
        if not self.isVisible():
            self._cleanup_background_workers()
        return super().close()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        self._cleanup_background_workers()
        if self._training_dialog is not None:
            try:
                self._training_dialog.close()
            except Exception:
                pass
        try:
            self.overlay_window.close()
        except Exception:
            pass
        try:
            self.config.save()
        except Exception as exc:
            logger.warning("Не удалось сохранить настройки при закрытии: %s", exc)
        event.accept()
