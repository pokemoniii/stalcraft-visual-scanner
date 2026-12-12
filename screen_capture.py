"""Thread-safe, high-FPS screen capture module for STALCRAFT X VISUAL SCANNER.

Uses MSS with per-thread GDI contexts (threading.local) so capture calls from
PySide6 background QThreads on Windows 11 never encounter thread-affinity errors.
Strictly captures visible screen pixels only.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any

import cv2
import mss
import numpy as np

logger = logging.getLogger("stalcraft_scanner.capture")


@dataclass(frozen=True)
class MonitorInfo:
    """Geometry descriptor for a display monitor."""

    index: int
    left: int
    top: int
    width: int
    height: int


class ScreenCapture:
    """Fast, thread-safe screen grabber with optional proportional downscaling."""

    def __init__(
        self,
        monitor_index: int = 1,
        max_width: int = 1280,
        max_height: int = 720,
    ) -> None:
        self._lock = threading.RLock()
        self._local = threading.local()
        self._monitor_index: int = max(0, int(monitor_index))
        self._max_width: int = max(320, int(max_width))
        self._max_height: int = max(240, int(max_height))
        self._closed: bool = False

    def _get_sct(self) -> Any:
        """Return (or lazily create) the thread-local MSS instance."""
        if self._closed:
            raise RuntimeError("ScreenCapture instance has been closed.")
        sct = getattr(self._local, "sct", None)
        if sct is None:
            sct = mss.mss()
            self._local.sct = sct
        return sct

    def _reset_thread_sct(self) -> Any:
        """Recreate the current thread's MSS instance after a display/GDI error."""
        old = getattr(self._local, "sct", None)
        if old is not None:
            try:
                old.close()
            except Exception:
                pass
            self._local.sct = None
        return self._get_sct()

    def _resolve_monitor_dict(self, sct: Any) -> dict[str, int]:
        """Resolve the configured monitor index, falling back safely to primary monitor 1."""
        monitors = sct.monitors
        if not monitors:
            raise RuntimeError("No monitors detected by MSS.")

        with self._lock:
            idx = self._monitor_index

        if 0 <= idx < len(monitors):
            return monitors[idx]

        fallback_idx = 1 if len(monitors) > 1 else 0
        logger.warning(
            "Monitor index %d out of range (available: 0..%d); falling back to monitor %d.",
            idx,
            len(monitors) - 1,
            fallback_idx,
        )
        with self._lock:
            self._monitor_index = fallback_idx
        return monitors[fallback_idx]

    def list_monitors(self) -> list[MonitorInfo]:
        """Return available physical monitors (index 1..N), or virtual desktop 0 if single."""
        sct = self._get_sct()
        monitors = sct.monitors
        result: list[MonitorInfo] = []

        if len(monitors) > 1:
            for idx in range(1, len(monitors)):
                m = monitors[idx]
                result.append(
                    MonitorInfo(
                        index=idx,
                        left=int(m["left"]),
                        top=int(m["top"]),
                        width=int(m["width"]),
                        height=int(m["height"]),
                    )
                )
        elif len(monitors) == 1:
            m = monitors[0]
            result.append(
                MonitorInfo(
                    index=0,
                    left=int(m["left"]),
                    top=int(m["top"]),
                    width=int(m["width"]),
                    height=int(m["height"]),
                )
            )
        return result

    def set_monitor(self, monitor_index: int) -> None:
        """Change the target monitor index (1 = primary display)."""
        with self._lock:
            self._monitor_index = max(0, int(monitor_index))

    def set_max_resolution(self, width: int, height: int) -> None:
        """Update the maximum output resolution for live scanning frames."""
        with self._lock:
            self._max_width = max(320, int(width))
            self._max_height = max(240, int(height))

    def _grab_raw_bgr(self) -> np.ndarray:
        """Grab the configured monitor and convert BGRA -> BGR with one automatic retry."""
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                sct = self._get_sct() if attempt == 0 else self._reset_thread_sct()
                monitor = self._resolve_monitor_dict(sct)
                raw = sct.grab(monitor)
                bgra = np.asarray(raw, dtype=np.uint8)
                if bgra.size == 0 or bgra.ndim != 3 or bgra.shape[2] < 3:
                    raise RuntimeError(f"Invalid screen capture buffer shape: {bgra.shape}")
                if bgra.shape[2] == 4:
                    return cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
                return np.ascontiguousarray(bgra[:, :, :3])
            except Exception as exc:
                last_exc = exc
                logger.warning("Screen capture attempt %d failed: %s", attempt + 1, exc)

        raise RuntimeError(f"Screen capture failed after retry: {last_exc}") from last_exc

    def grab_frame(self) -> tuple[np.ndarray, float]:
        """Capture a BGR frame, downscaling proportionally if larger than max_width x max_height.

        Returns:
            Tuple of (bgr_frame, capture_ms).
        """
        t0 = time.perf_counter()
        frame = self._grab_raw_bgr()

        with self._lock:
            max_w = self._max_width
            max_h = self._max_height

        h, w = frame.shape[:2]
        if w > max_w or h > max_h:
            scale = min(max_w / float(w), max_h / float(h))
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

        capture_ms = (time.perf_counter() - t0) * 1000.0
        return frame, capture_ms

    def grab_full_resolution(self) -> np.ndarray:
        """Capture a full-resolution BGR screenshot without downscaling (for dataset capture)."""
        return self._grab_raw_bgr()

    def close(self) -> None:
        """Release the current thread's MSS context and mark this capture handle closed."""
        self._closed = True
        sct = getattr(self._local, "sct", None)
        if sct is not None:
            try:
                sct.close()
            except Exception:
                pass
            self._local.sct = None

    def __enter__(self) -> ScreenCapture:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
