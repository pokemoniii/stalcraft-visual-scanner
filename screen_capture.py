"""Thread-safe, high-FPS screen capture module for STALCRAFT X VISUAL SCANNER.

Primary backend on Windows 11: DXGI Desktop Duplication via `dxcam` (captures
Vulkan, DirectX 12, DirectX 11, and OpenGL swapchains directly from DWM/GPU).
Automatic seamless fallback: `mss` with per-thread GDI contexts (`threading.local`)
so capture calls from PySide6 background QThreads never hit GDI thread-affinity errors.

Strictly captures visible screen pixels only.
"""

from __future__ import annotations

import logging
import sys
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
    """Fast, thread-safe screen grabber with DXGI (dxcam) primary + MSS fallback."""

    def __init__(
        self,
        monitor_index: int = 1,
        max_width: int = 1280,
        max_height: int = 720,
        prefer_dxgi: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        self._local = threading.local()
        self._monitor_index: int = max(0, int(monitor_index))
        self._max_width: int = max(320, int(max_width))
        self._max_height: int = max(240, int(max_height))
        self._prefer_dxgi: bool = bool(prefer_dxgi)
        self._closed: bool = False

        # DXGI (dxcam) state — lazily initialized on first grab
        self._dxgi_cam: Any = None
        self._dxgi_output_idx: int | None = None
        self._dxgi_failed: bool = False
        self._last_dxgi_frame: np.ndarray | None = None
        self._backend_name: str = "init"

    @property
    def backend_name(self) -> str:
        """Return active capture backend identifier ('dxgi', 'mss', or 'init')."""
        with self._lock:
            return self._backend_name

    # ------------------------------------------------------------------
    # MSS (GDI fallback + monitor geometry enumeration)
    # ------------------------------------------------------------------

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

    # ------------------------------------------------------------------
    # DXGI Desktop Duplication (dxcam)
    # ------------------------------------------------------------------

    def _release_dxgi_locked(self) -> None:
        """Release active dxcam camera handle. Caller must hold self._lock."""
        cam = self._dxgi_cam
        self._dxgi_cam = None
        self._dxgi_output_idx = None
        self._last_dxgi_frame = None
        if cam is not None:
            try:
                cam.release()
            except Exception:
                pass

    def _ensure_dxgi_camera_locked(self, output_idx: int) -> Any | None:
        """Lazily create/reuse dxcam camera for output_idx. Caller must hold self._lock."""
        if self._dxgi_cam is not None and self._dxgi_output_idx == output_idx:
            return self._dxgi_cam

        self._release_dxgi_locked()

        try:
            import dxcam  # type: ignore[import-not-found]
        except Exception as exc:
            logger.info("dxcam not available (%s); using MSS fallback.", exc)
            self._dxgi_failed = True
            return None

        try:
            cam = dxcam.create(output_idx=output_idx, output_color="BGR")
            if cam is None:
                logger.warning(
                    "dxcam.create(output_idx=%d) returned None; falling back to MSS.",
                    output_idx,
                )
                self._dxgi_failed = True
                return None

            self._dxgi_cam = cam
            self._dxgi_output_idx = output_idx
            self._backend_name = "dxgi"
            logger.info(
                "Initialized DXGI Desktop Duplication (dxcam) for monitor %d (output_idx=%d).",
                self._monitor_index,
                output_idx,
            )
            return cam
        except Exception as exc:
            logger.warning(
                "DXGI capture init failed for monitor %d (output_idx=%d): %s; falling back to MSS.",
                self._monitor_index,
                output_idx,
                exc,
            )
            self._dxgi_failed = True
            return None

    def _grab_dxgi_bgr(self, copy_frame: bool = True) -> np.ndarray | None:
        """Attempt to capture a BGR frame via DXGI Desktop Duplication (dxcam).

        Returns a valid HxWx3 uint8 BGR numpy array on success, or None to trigger
        seamless fallback to MSS.
        """
        if not self._prefer_dxgi or sys.platform != "win32":
            return None

        with self._lock:
            if self._closed:
                raise RuntimeError("ScreenCapture instance has been closed.")
            if self._dxgi_failed or self._monitor_index <= 0:
                return None

            output_idx = max(0, self._monitor_index - 1)

            for attempt in range(2):
                cam = self._ensure_dxgi_camera_locked(output_idx)
                if cam is None:
                    return None

                try:
                    frame = cam.grab()
                    if frame is None:
                        if self._last_dxgi_frame is not None:
                            return (
                                self._last_dxgi_frame.copy()
                                if copy_frame
                                else self._last_dxgi_frame
                            )

                        # Initial capture may return None before first desktop update;
                        # retry briefly before falling back to MSS for this frame.
                        for _ in range(3):
                            time.sleep(0.015)
                            frame = cam.grab()
                            if frame is not None:
                                break

                    if frame is None:
                        return None

                    arr = np.asarray(frame, dtype=np.uint8)
                    if arr.size == 0 or arr.ndim != 3 or arr.shape[2] < 3:
                        raise RuntimeError(f"Invalid DXGI frame buffer shape: {arr.shape}")
                    if arr.shape[2] == 4:
                        arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
                    elif not arr.flags["C_CONTIGUOUS"]:
                        arr = np.ascontiguousarray(arr)

                    self._last_dxgi_frame = arr
                    self._backend_name = "dxgi"
                    return arr.copy() if copy_frame else arr
                except Exception as exc:
                    logger.warning(
                        "DXGI grab attempt %d failed (output_idx=%d): %s",
                        attempt + 1,
                        output_idx,
                        exc,
                    )
                    self._release_dxgi_locked()
                    if attempt == 1:
                        self._dxgi_failed = True
                        return None

        return None

    # ------------------------------------------------------------------
    # Configuration & Capture API
    # ------------------------------------------------------------------

    def set_monitor(self, monitor_index: int) -> None:
        """Change the target monitor index (1 = primary display)."""
        new_idx = max(0, int(monitor_index))
        with self._lock:
            if new_idx != self._monitor_index:
                self._monitor_index = new_idx
                self._release_dxgi_locked()
                self._dxgi_failed = False

    def set_max_resolution(self, width: int, height: int) -> None:
        """Update the maximum output resolution for live scanning frames."""
        with self._lock:
            self._max_width = max(320, int(width))
            self._max_height = max(240, int(height))

    def _grab_mss_raw(self) -> np.ndarray:
        """Grab the configured monitor via MSS as a raw uint8 array (BGRA or BGR) with one retry."""
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                sct = self._get_sct() if attempt == 0 else self._reset_thread_sct()
                monitor = self._resolve_monitor_dict(sct)
                raw = sct.grab(monitor)
                arr = np.asarray(raw, dtype=np.uint8)
                if arr.size == 0 or arr.ndim != 3 or arr.shape[2] < 3:
                    raise RuntimeError(f"Invalid screen capture buffer shape: {arr.shape}")
                with self._lock:
                    self._backend_name = "mss"
                return arr
            except Exception as exc:
                last_exc = exc
                logger.warning("Screen capture attempt %d failed: %s", attempt + 1, exc)

        raise RuntimeError(f"Screen capture failed after retry: {last_exc}") from last_exc

    @staticmethod
    def _ensure_bgr(arr: np.ndarray) -> np.ndarray:
        """Convert BGRA/extra-channel capture buffer to contiguous 3-channel BGR."""
        if arr.shape[2] == 4:
            return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        if arr.shape[2] > 3:
            return np.ascontiguousarray(arr[:, :, :3])
        return np.ascontiguousarray(arr)

    def _grab_mss_bgr(self) -> np.ndarray:
        """Grab the configured monitor via MSS and convert BGRA -> BGR with one retry."""
        return self._ensure_bgr(self._grab_mss_raw())

    def _grab_raw_bgr(self) -> np.ndarray:
        """Capture raw BGR frame via DXGI (dxcam) if available, falling back to MSS."""
        if self._closed:
            raise RuntimeError("ScreenCapture instance has been closed.")

        dxgi_frame = self._grab_dxgi_bgr(copy_frame=True)
        if dxgi_frame is not None:
            return dxgi_frame

        return self._grab_mss_bgr()

    @staticmethod
    def _downscale_if_needed(
        frame: np.ndarray, max_w: int, max_h: int
    ) -> tuple[np.ndarray, bool]:
        """Downscale frame proportionally if it exceeds (max_w, max_h). Returns (frame, was_resized)."""
        h, w = frame.shape[:2]
        if w > max_w or h > max_h:
            scale = min(max_w / float(w), max_h / float(h))
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA), True
        return frame, False

    def grab_frame(self) -> tuple[np.ndarray, float]:
        """Capture a BGR frame, downscaling proportionally if larger than max_width x max_height.

        Returns:
            Tuple of (bgr_frame, capture_ms).
        """
        t0 = time.perf_counter()
        if self._closed:
            raise RuntimeError("ScreenCapture instance has been closed.")

        with self._lock:
            max_w = self._max_width
            max_h = self._max_height

        # Avoid copying the full-resolution DXGI buffer if we are about to downscale it,
        # and downscale MSS BGRA before BGRA->BGR conversion to cut color-conversion work.
        dxgi_frame = self._grab_dxgi_bgr(copy_frame=False)
        if dxgi_frame is not None:
            frame, resized = self._downscale_if_needed(dxgi_frame, max_w, max_h)
            if not resized:
                frame = dxgi_frame.copy()
        else:
            raw = self._grab_mss_raw()
            raw, _ = self._downscale_if_needed(raw, max_w, max_h)
            frame = self._ensure_bgr(raw)

        capture_ms = (time.perf_counter() - t0) * 1000.0
        return frame, capture_ms

    def grab_full_resolution(self) -> np.ndarray:
        """Capture a full-resolution BGR screenshot without downscaling (for dataset capture)."""
        return self._grab_raw_bgr()

    def close(self) -> None:
        """Release DXGI and current thread's MSS resources and mark handle closed."""
        with self._lock:
            self._closed = True
            self._release_dxgi_locked()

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
