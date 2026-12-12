"""Pure visual 2D tactical radar derived strictly from on-screen detections.

Projects horizontal screen position (X) into angular bearing within the camera
FOV and estimates relative screen distance from bounding-box height and vertical
position. Performs ZERO game memory reading.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from config import ArtifactRegistry, Detection

try:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtWidgets import QSizePolicy, QWidget

    _PYSIDE6_AVAILABLE = True
except ImportError:
    _PYSIDE6_AVAILABLE = False
    QWidget = object  # type: ignore[assignment,misc]


class RadarRenderer:
    """Renders a dark tactical 2D radar image (BGR numpy array) from detections."""

    BG_COLOR_BGR = (23, 17, 13)  # #0d1117
    GRID_COLOR_BGR = (61, 54, 48)  # #30363d
    FOV_COLOR_BGR = (95, 78, 35)
    PLAYER_COLOR_BGR = (248, 189, 56)  # cyan #38bdf8
    ENEMY_COLOR_BGR = (68, 68, 239)  # crimson #ef4444
    DEFAULT_ARTIFACT_BGR = (94, 197, 34)  # emerald #22c55e

    def __init__(
        self,
        size: int = 240,
        fov_degrees: float = 90.0,
        artifact_registry: ArtifactRegistry | None = None,
    ) -> None:
        self.size = max(120, int(size))
        self.fov_degrees = float(np.clip(fov_degrees, 30.0, 140.0))
        self.registry = artifact_registry
        self._bg_cache_key: tuple[int, float] | None = None
        self._bg_cache: np.ndarray | None = None

    def _get_background(self) -> np.ndarray:
        """Return cached static radar background for the current (size, fov_degrees)."""
        key = (self.size, round(self.fov_degrees, 3))
        if self._bg_cache is not None and self._bg_cache_key == key:
            return self._bg_cache
        bg = np.full((self.size, self.size, 3), self.BG_COLOR_BGR, dtype=np.uint8)
        self._draw_background(bg)
        self._bg_cache_key = key
        self._bg_cache = bg
        return bg

    def project_detection(
        self,
        det: Detection,
        frame_width: int,
        frame_height: int,
    ) -> tuple[int, int, float]:
        """Project a screen-space Detection into ``(radar_x, radar_y, norm_distance)``."""
        fw = max(1, int(frame_width))
        fh = max(1, int(frame_height))

        x1, y1, x2, y2 = det.bbox
        cx_norm = ((x1 + x2) * 0.5) / float(fw)
        box_h_norm = max(1, y2 - y1) / float(fh)
        bottom_norm = y2 / float(fh)

        # Horizontal angle in radians: 0 is straight ahead (up on radar)
        half_fov_rad = math.radians(self.fov_degrees * 0.5)
        angle_rad = (cx_norm - 0.5) * 2.0 * half_fov_rad

        # Estimate relative distance: larger boxes & lower bottom-Y are closer
        # Enemies are typically taller than ground artifacts
        ref_height = 0.42 if det.category == "enemy" else 0.16
        height_closeness = min(1.0, box_h_norm / ref_height)
        vertical_closeness = float(np.clip((bottom_norm - 0.35) / 0.65, 0.0, 1.0))
        closeness = 0.7 * height_closeness + 0.3 * vertical_closeness
        norm_dist = float(np.clip(1.0 - closeness * 0.85, 0.12, 0.92))

        origin_x = self.size // 2
        origin_y = int(self.size * 0.86)
        max_radius = int(self.size * 0.78)

        r = norm_dist * max_radius
        rx = int(round(origin_x + r * math.sin(angle_rad)))
        ry = int(round(origin_y - r * math.cos(angle_rad)))

        rx = max(8, min(self.size - 9, rx))
        ry = max(8, min(self.size - 9, ry))
        return rx, ry, norm_dist

    def _draw_background(self, canvas: np.ndarray) -> tuple[int, int, int]:
        origin_x = self.size // 2
        origin_y = int(self.size * 0.86)
        max_radius = int(self.size * 0.78)

        # Concentric range arcs
        for frac in (0.25, 0.5, 0.75, 1.0):
            rad = max(1, int(max_radius * frac))
            cv2.circle(
                canvas,
                (origin_x, origin_y),
                rad,
                self.GRID_COLOR_BGR,
                1,
                cv2.LINE_AA,
            )

        # Center vertical sighting line
        cv2.line(
            canvas,
            (origin_x, origin_y),
            (origin_x, max(6, origin_y - max_radius)),
            self.GRID_COLOR_BGR,
            1,
            cv2.LINE_AA,
        )

        # FOV cone boundaries
        half_fov_rad = math.radians(self.fov_degrees * 0.5)
        for sign in (-1.0, 1.0):
            ex = int(round(origin_x + sign * max_radius * math.sin(half_fov_rad)))
            ey = int(round(origin_y - max_radius * math.cos(half_fov_rad)))
            cv2.line(
                canvas,
                (origin_x, origin_y),
                (ex, ey),
                self.FOV_COLOR_BGR,
                1,
                cv2.LINE_AA,
            )

        # Player chevron at origin
        chevron = np.array(
            [
                [origin_x, origin_y - 7],
                [origin_x - 6, origin_y + 5],
                [origin_x, origin_y + 2],
                [origin_x + 6, origin_y + 5],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(canvas, [chevron], self.PLAYER_COLOR_BGR)

        # Subtle HUD header
        cv2.putText(
            canvas,
            f"FOV {int(self.fov_degrees)}",
            (8, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (130, 145, 160),
            1,
            cv2.LINE_AA,
        )
        return origin_x, origin_y, max_radius

    def _artifact_color_bgr(self, class_name: str) -> tuple[int, int, int]:
        if self.registry is not None:
            r, g, b = self.registry.get_color(class_name)
            return (int(b), int(g), int(r))
        return self.DEFAULT_ARTIFACT_BGR

    def render(
        self,
        detections: list[Detection],
        frame_width: int,
        frame_height: int,
    ) -> np.ndarray:
        """Render the 2D tactical radar as a ``(size, size, 3)`` uint8 BGR array."""
        canvas = self._get_background().copy()

        if frame_width <= 0 or frame_height <= 0 or not detections:
            return canvas

        for det in detections:
            rx, ry, _dist = self.project_detection(det, frame_width, frame_height)

            if det.category == "enemy":
                tri = np.array(
                    [[rx, ry - 6], [rx - 5, ry + 5], [rx + 5, ry + 5]],
                    dtype=np.int32,
                )
                cv2.fillPoly(canvas, [tri], self.ENEMY_COLOR_BGR)
                cv2.polylines(canvas, [tri], True, (240, 240, 255), 1, cv2.LINE_AA)
                short_tag = f"E {int(det.confidence * 100)}%"
            else:
                color = self._artifact_color_bgr(det.class_name)
                diamond = np.array(
                    [[rx, ry - 5], [rx + 5, ry], [rx, ry + 5], [rx - 5, ry]],
                    dtype=np.int32,
                )
                cv2.fillPoly(canvas, [diamond], color)
                cv2.polylines(canvas, [diamond], True, (240, 246, 252), 1, cv2.LINE_AA)
                raw_id = det.class_name.upper()[:4]
                short_tag = raw_id if raw_id else "ART"

            tx = min(self.size - 42, rx + 7)
            ty = max(12, ry + 4)
            cv2.putText(
                canvas,
                short_tag,
                (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.33,
                (210, 220, 230),
                1,
                cv2.LINE_AA,
            )

        return canvas


if _PYSIDE6_AVAILABLE:

    class RadarWidget(QWidget):
        """PySide6 widget displaying the real-time 2D visual radar."""

        def __init__(
            self,
            size: int = 240,
            fov_degrees: float = 90.0,
            artifact_registry: ArtifactRegistry | None = None,
            parent: QWidget | None = None,
        ) -> None:
            super().__init__(parent)
            self.renderer = RadarRenderer(
                size=size,
                fov_degrees=fov_degrees,
                artifact_registry=artifact_registry,
            )
            self._qimage: QImage | None = None
            self._scaled_qimage: QImage | None = None
            self._scaled_side: int = 0
            self._last_was_empty: bool = False
            self.setMinimumSize(180, 180)
            self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            self.clear()

        def set_fov(self, fov_degrees: float) -> None:
            self.renderer.fov_degrees = float(np.clip(fov_degrees, 30.0, 140.0))
            self._last_was_empty = False
            self.clear()

        def _set_bgr_image(self, bgr: np.ndarray) -> None:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            bytes_per_line = ch * w
            # Copy to ensure QImage owns its buffer safely
            self._qimage = QImage(
                rgb.data, w, h, bytes_per_line, QImage.Format_RGB888
            ).copy()
            self._scaled_qimage = None
            self._scaled_side = 0
            self.update()

        def update_detections(
            self,
            detections: list[Detection],
            frame_width: int,
            frame_height: int,
        ) -> None:
            if not detections and self._last_was_empty:
                return
            self._last_was_empty = not detections
            radar_bgr = self.renderer.render(detections, frame_width, frame_height)
            self._set_bgr_image(radar_bgr)

        def clear(self) -> None:
            if self._last_was_empty and self._qimage is not None:
                return
            self._last_was_empty = True
            radar_bgr = self.renderer.render([], 1280, 720)
            self._set_bgr_image(radar_bgr)

        def paintEvent(self, event: object) -> None:  # noqa: N802
            painter = QPainter(self)
            painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
            painter.fillRect(self.rect(), Qt.black)

            if self._qimage is not None:
                side = min(self.width(), self.height())
                x = (self.width() - side) // 2
                y = (self.height() - side) // 2
                if self._scaled_qimage is None or self._scaled_side != side:
                    self._scaled_qimage = self._qimage.scaled(
                        side, side, Qt.KeepAspectRatio, Qt.SmoothTransformation
                    )
                    self._scaled_side = side
                painter.drawImage(x, y, self._scaled_qimage)
            painter.end()

else:

    class RadarWidget:  # type: ignore[no-redef]
        """Fallback stub when PySide6 is not installed in a headless environment."""

        def __init__(
            self,
            size: int = 240,
            fov_degrees: float = 90.0,
            artifact_registry: ArtifactRegistry | None = None,
            parent: object | None = None,
        ) -> None:
            self.renderer = RadarRenderer(
                size=size,
                fov_degrees=fov_degrees,
                artifact_registry=artifact_registry,
            )
            self._last_frame = self.renderer.render([], 1280, 720)

        def update_detections(
            self,
            detections: list[Detection],
            frame_width: int,
            frame_height: int,
        ) -> None:
            self._last_frame = self.renderer.render(
                detections, frame_width, frame_height
            )

        def clear(self) -> None:
            self._last_frame = self.renderer.render([], 1280, 720)
