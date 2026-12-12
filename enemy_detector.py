"""Enemy visual detector with low-light enhancement, zoomed ROI scan, and temporal confirmation.

STALCRAFT X VISUAL SCANNER — operates strictly on visible screen pixels.
"""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

from config import AppConfig, Detection, setup_logging
from detector import (
    TemporalConfirmationTracker,
    YOLOModelWrapper,
    extract_zoom_roi,
    merge_overlapping_detections,
)

logger = setup_logging("stalcraft_scanner.enemy_detector")

# Custom STALCRAFT enemy class aliases + COCO fallback ("person")
CUSTOM_ENEMY_CLASS_NAMES: frozenset[str] = frozenset(
    {
        "enemy",
        "player",
        "stalker",
        "bandit",
        "opponent",
        "hostile",
        "soldier",
        "merc",
        "mercenary",
    }
)
FALLBACK_ENEMY_CLASS_NAMES: frozenset[str] = frozenset({"person", "human"})
ALL_ENEMY_CLASS_NAMES: frozenset[str] = (
    CUSTOM_ENEMY_CLASS_NAMES | FALLBACK_ENEMY_CLASS_NAMES
)


class EnemyDetector:
    """Detects enemy silhouettes using full-frame + zoomed-center YOLO passes."""

    MIN_BOX_AREA: int = 160
    MIN_BOX_WIDTH: int = 8
    MIN_BOX_HEIGHT: int = 12
    MIN_ASPECT_RATIO: float = 0.15
    MAX_ASPECT_RATIO: float = 3.5
    MAX_FRAME_AREA_RATIO: float = 0.85
    MAX_ZOOM_DIMENSION: int = 1280

    def __init__(
        self,
        model_wrapper: YOLOModelWrapper,
        config: AppConfig,
    ) -> None:
        self.model_wrapper = model_wrapper
        self.config = config
        self.tracker = TemporalConfirmationTracker(
            min_confirm_frames=config.min_confirm_frames,
            max_track_age=config.max_track_age,
            iou_threshold=0.25,
            max_centroid_distance=95.0,
            bbox_ema_alpha=0.55,
            hold_missed_frames=1,
        )
        self._clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8))
        self._gamma_lut_cache: dict[int, np.ndarray] = {}
        self._frame_counter: int = 0
        self._class_id_cache_key: tuple[int, int] | None = None
        self._cached_enemy_ids: list[int] | None = None

    def update_config(self, config: AppConfig) -> None:
        self.config = config
        self.tracker.update_params(
            min_confirm_frames=config.min_confirm_frames,
            max_track_age=config.max_track_age,
        )

    def reset(self) -> None:
        self.tracker.reset()
        self._frame_counter = 0

    def _get_gamma_lut(self, gamma: float) -> np.ndarray:
        key = int(round(gamma * 100))
        if key not in self._gamma_lut_cache:
            inv_gamma = max(0.2, gamma)
            table = np.array(
                [
                    np.clip(((i / 255.0) ** inv_gamma) * 255.0, 0, 255)
                    for i in range(256)
                ],
                dtype=np.uint8,
            )
            self._gamma_lut_cache[key] = table
        return self._gamma_lut_cache[key]

    def enhance_for_visibility(self, frame: np.ndarray) -> np.ndarray:
        """Enhance dark / foggy scenes using LAB CLAHE + adaptive gamma boost."""
        if frame is None or frame.size == 0:
            return frame

        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_view = lab[:, :, 0]
        mean_l = float(cv2.mean(l_view)[0])
        lab[:, :, 0] = self._clahe.apply(l_view)
        result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        # Apply gentle adaptive gamma boost when scene is dark (night / fog / bunker)
        if mean_l < 95.0:
            gamma = float(np.clip(0.55 + (mean_l / 95.0) * 0.45, 0.55, 0.98))
            lut = self._get_gamma_lut(gamma)
            result = cv2.LUT(result, lut)

        return result

    def _get_enemy_class_ids(self) -> list[int] | None:
        model_ver = getattr(self.model_wrapper, "model_version", None)
        cache_key = (id(self.model_wrapper), int(model_ver)) if model_ver is not None else None
        if cache_key is not None and cache_key == self._class_id_cache_key:
            return self._cached_enemy_ids

        model_classes = self.model_wrapper.get_model_classes()
        if not model_classes:
            result: list[int] | None = None
        else:
            custom_ids = [
                cid
                for cid, name in model_classes.items()
                if name.strip().lower() in CUSTOM_ENEMY_CLASS_NAMES
            ]
            if custom_ids:
                result = custom_ids
            else:
                fallback_ids = [
                    cid
                    for cid, name in model_classes.items()
                    if name.strip().lower() in FALLBACK_ENEMY_CLASS_NAMES
                ]
                result = fallback_ids if fallback_ids else []

        if cache_key is not None:
            self._class_id_cache_key = cache_key
            self._cached_enemy_ids = result
        return result

    @staticmethod
    def _is_enemy_class_name(class_name: str) -> bool:
        return class_name.strip().lower() in ALL_ENEMY_CLASS_NAMES

    def _is_valid_enemy_box(
        self,
        bbox: tuple[int, int, int, int],
        frame_w: int,
        frame_h: int,
    ) -> bool:
        x1, y1, x2, y2 = bbox
        bw = x2 - x1
        bh = y2 - y1
        if bw < self.MIN_BOX_WIDTH or bh < self.MIN_BOX_HEIGHT:
            return False

        area = bw * bh
        if area < self.MIN_BOX_AREA:
            return False

        frame_area = max(1, frame_w * frame_h)
        if (area / frame_area) > self.MAX_FRAME_AREA_RATIO:
            return False

        aspect = bw / float(bh)
        if aspect < self.MIN_ASPECT_RATIO or aspect > self.MAX_ASPECT_RATIO:
            return False

        return True

    def _extract_zoom_roi(
        self, frame: np.ndarray
    ) -> tuple[np.ndarray, tuple[int, int, int, int], float, float]:
        """Extract center ROI and upscale it for distant silhouette detection."""
        zoom_factor = float(np.clip(self.config.zoom_factor, 1.2, 4.0))
        interp = cv2.INTER_CUBIC if zoom_factor >= 2.0 else cv2.INTER_LINEAR
        return extract_zoom_roi(
            frame,
            zoom_roi_ratio=self.config.zoom_roi_ratio,
            zoom_factor=zoom_factor,
            max_dim=self.MAX_ZOOM_DIMENSION,
            interpolation=interp,
        )

    def _raw_to_detections(
        self,
        raw_preds: list[dict[str, Any]],
        frame_w: int,
        frame_h: int,
        source: str,
        now: float,
        roi_offset: tuple[int, int] = (0, 0),
        scale: tuple[float, float] = (1.0, 1.0),
    ) -> list[Detection]:
        ox, oy = roi_offset
        sx, sy = scale
        results: list[Detection] = []

        for pred in raw_preds:
            cls_name = str(pred.get("class_name", ""))
            if not self._is_enemy_class_name(cls_name):
                continue

            bx1, by1, bx2, by2 = pred["bbox"]
            x1 = max(0, min(frame_w - 1, int(round(ox + bx1 / sx))))
            y1 = max(0, min(frame_h - 1, int(round(oy + by1 / sy))))
            x2 = max(0, min(frame_w, int(round(ox + bx2 / sx))))
            y2 = max(0, min(frame_h, int(round(oy + by2 / sy))))
            if x2 <= x1 or y2 <= y1:
                continue

            bbox = (x1, y1, x2, y2)
            if not self._is_valid_enemy_box(bbox, frame_w, frame_h):
                continue

            results.append(
                Detection(
                    class_id=int(pred.get("class_id", 0)),
                    class_name=cls_name,
                    display_name="Противник",
                    category="enemy",
                    confidence=float(pred.get("confidence", 0.0)),
                    bbox=bbox,
                    confirmed=False,
                    hits=1,
                    track_id=-1,
                    source=source,
                    timestamp=now,
                )
            )
        return results

    def process_raw_predictions(
        self,
        full_preds: list[dict[str, Any]],
        zoom_preds: list[dict[str, Any]] | None,
        frame_w: int,
        frame_h: int,
        now: float,
        roi_offset: tuple[int, int] = (0, 0),
        scale: tuple[float, float] = (1.0, 1.0),
    ) -> tuple[list[Detection], int]:
        """Convert precomputed full/zoom YOLO predictions into tracked enemy detections."""
        candidates = self._raw_to_detections(
            full_preds, frame_w, frame_h, source="full", now=now
        )
        if zoom_preds:
            candidates.extend(
                self._raw_to_detections(
                    zoom_preds,
                    frame_w,
                    frame_h,
                    source="zoom",
                    now=now,
                    roi_offset=roi_offset,
                    scale=scale,
                )
            )
        merged = merge_overlapping_detections(
            candidates,
            iou_threshold=self.config.iou_threshold,
            class_agnostic=True,
        )
        return self.tracker.update(merged)

    def detect(self, frame: np.ndarray) -> tuple[list[Detection], int]:
        """Detect enemies on a BGR frame and return ``(confirmed_enemies, unconfirmed_count)``."""
        if frame is None or frame.size == 0:
            return [], 0
        if not getattr(self.model_wrapper, "is_loaded", True):
            return [], 0

        enemy_ids = self._get_enemy_class_ids()
        if enemy_ids == []:
            return [], 0

        frame_h, frame_w = frame.shape[:2]
        proc_frame = (
            self.enhance_for_visibility(frame)
            if self.config.enable_low_light_enhance
            else frame
        )
        now = time.time()

        # Pass 1: Full-frame detection
        full_preds = self.model_wrapper.predict(
            proc_frame,
            conf=self.config.confidence_threshold,
            imgsz=self.config.imgsz,
            classes=enemy_ids,
        )

        # Pass 2: Zoomed center ROI for distant silhouettes
        # On CPU, run secondary zoom pass every 2nd frame (+40-50% FPS with tracker hold/smoothing)
        device_str = str(getattr(self.model_wrapper, "device", "cuda")).lower()
        run_zoom = self.config.enable_zoom_scan and (
            not device_str.startswith("cpu") or (self._frame_counter % 2 == 0)
        )
        self._frame_counter += 1

        zoom_preds: list[dict[str, Any]] | None = None
        roi_offset = (0, 0)
        scale = (1.0, 1.0)
        if run_zoom:
            zoom_crop, (rx1, ry1, _rx2, _ry2), scale_x, scale_y = self._extract_zoom_roi(
                proc_frame
            )
            zoom_preds = self.model_wrapper.predict(
                zoom_crop,
                conf=self.config.confidence_threshold,
                imgsz=self.config.imgsz,
                classes=enemy_ids,
            )
            roi_offset = (rx1, ry1)
            scale = (scale_x, scale_y)

        return self.process_raw_predictions(
            full_preds,
            zoom_preds,
            frame_w,
            frame_h,
            now,
            roi_offset=roi_offset,
            scale=scale,
        )
