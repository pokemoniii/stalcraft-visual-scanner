"""Dynamic multi-class artifact detector with glow-contrast plausibility and temporal confirmation.

STALCRAFT X VISUAL SCANNER — operates strictly on visible screen pixels.
"""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

from config import AppConfig, ArtifactRegistry, Detection, setup_logging
from detector import (
    TemporalConfirmationTracker,
    YOLOModelWrapper,
    merge_overlapping_detections,
)

logger = setup_logging("stalcraft_scanner.artifact_detector")

GENERIC_ARTIFACT_NAMES: frozenset[str] = frozenset({"artifact", "artefact"})


class ArtifactDetector:
    """Detects STALCRAFT artifacts dynamically using ``ArtifactRegistry``."""

    MIN_BOX_AREA: int = 64
    MIN_BOX_DIM: int = 6
    MAX_FRAME_AREA_RATIO: float = 0.50
    MAX_ZOOM_DIMENSION: int = 1280

    def __init__(
        self,
        model_wrapper: YOLOModelWrapper,
        registry: ArtifactRegistry,
        config: AppConfig,
    ) -> None:
        self.model_wrapper = model_wrapper
        self.registry = registry
        self.config = config
        self.tracker = TemporalConfirmationTracker(
            min_confirm_frames=config.min_confirm_frames,
            max_track_age=config.max_track_age,
            iou_threshold=0.25,
            max_centroid_distance=75.0,
            bbox_ema_alpha=0.55,
            hold_missed_frames=1,
        )

    def update_config(self, config: AppConfig) -> None:
        self.config = config
        self.tracker.update_params(
            min_confirm_frames=config.min_confirm_frames,
            max_track_age=config.max_track_age,
        )

    def reset(self) -> None:
        self.tracker.reset()

    def _known_artifact_names(self) -> set[str]:
        names = {n.strip().lower() for n in self.registry.get_class_names()}
        return names | set(GENERIC_ARTIFACT_NAMES)

    def _get_artifact_class_ids(self) -> list[int] | None:
        model_classes = self.model_wrapper.get_model_classes()
        if not model_classes:
            return None

        known = self._known_artifact_names()
        matched_ids = [
            cid
            for cid, name in model_classes.items()
            if name.strip().lower() in known
        ]
        return matched_ids

    def _is_valid_artifact_box(
        self,
        bbox: tuple[int, int, int, int],
        frame_w: int,
        frame_h: int,
    ) -> bool:
        x1, y1, x2, y2 = bbox
        bw = x2 - x1
        bh = y2 - y1
        if bw < self.MIN_BOX_DIM or bh < self.MIN_BOX_DIM:
            return False
        area = bw * bh
        if area < self.MIN_BOX_AREA:
            return False
        frame_area = max(1, frame_w * frame_h)
        if (area / frame_area) > self.MAX_FRAME_AREA_RATIO:
            return False
        return True

    @staticmethod
    def compute_glow_contrast_score(
        frame: np.ndarray,
        bbox: tuple[int, int, int, int],
    ) -> float:
        """Estimate visual glow / saturation contrast of an artifact vs its surroundings.

        Returns a normalized score in ``[0.0, 1.0]``. Useful as a plausibility
        signal in low-light scenes where artifacts emit visible luminescence.
        """
        if frame is None or frame.size == 0:
            return 0.5

        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(x1 + 1, min(w, x2))
        y2 = max(y1 + 1, min(h, y2))

        bw = x2 - x1
        bh = y2 - y1
        pad_x = max(6, bw // 2)
        pad_y = max(6, bh // 2)

        ox1 = max(0, x1 - pad_x)
        oy1 = max(0, y1 - pad_y)
        ox2 = min(w, x2 + pad_x)
        oy2 = min(h, y2 + pad_y)

        outer = frame[oy1:oy2, ox1:ox2]
        inner = frame[y1:y2, x1:x2]
        if outer.size == 0 or inner.size == 0:
            return 0.5

        hsv_outer = cv2.cvtColor(outer, cv2.COLOR_BGR2HSV)
        hsv_inner = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)

        inner_v = float(np.mean(hsv_inner[:, :, 2]))
        inner_s = float(np.mean(hsv_inner[:, :, 1]))
        outer_v = float(np.mean(hsv_outer[:, :, 2]))
        outer_s = float(np.mean(hsv_outer[:, :, 1]))

        v_diff = max(0.0, inner_v - outer_v) / 128.0
        s_diff = max(0.0, inner_s - outer_s) / 128.0
        bright_bonus = max(0.0, (inner_v - 140.0) / 115.0) * 0.35

        score = 0.5 * min(1.0, v_diff) + 0.35 * min(1.0, s_diff) + bright_bonus
        return float(np.clip(score, 0.0, 1.0))

    def _extract_zoom_roi(
        self, frame: np.ndarray
    ) -> tuple[np.ndarray, tuple[int, int, int, int], float, float]:
        h, w = frame.shape[:2]
        roi_ratio = float(np.clip(self.config.zoom_roi_ratio, 0.2, 0.9))
        zoom_factor = float(np.clip(self.config.zoom_factor, 1.2, 4.0))

        roi_w = max(32, int(round(w * roi_ratio)))
        roi_h = max(32, int(round(h * roi_ratio)))
        x1 = max(0, (w - roi_w) // 2)
        y1 = max(0, (h - roi_h) // 2)
        x2 = min(w, x1 + roi_w)
        y2 = min(h, y1 + roi_h)

        crop = frame[y1:y2, x1:x2]
        actual_w = max(1, x2 - x1)
        actual_h = max(1, y2 - y1)

        target_w = int(round(actual_w * zoom_factor))
        target_h = int(round(actual_h * zoom_factor))
        max_dim = max(target_w, target_h)
        if max_dim > self.MAX_ZOOM_DIMENSION:
            cap_scale = self.MAX_ZOOM_DIMENSION / float(max_dim)
            target_w = max(32, int(round(target_w * cap_scale)))
            target_h = max(32, int(round(target_h * cap_scale)))

        zoomed = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        return zoomed, (x1, y1, x2, y2), target_w / float(actual_w), target_h / float(actual_h)

    def _raw_to_detections(
        self,
        raw_preds: list[dict[str, Any]],
        frame: np.ndarray,
        known_names: set[str],
        source: str,
        now: float,
        roi_offset: tuple[int, int] = (0, 0),
        scale: tuple[float, float] = (1.0, 1.0),
    ) -> list[Detection]:
        frame_h, frame_w = frame.shape[:2]
        ox, oy = roi_offset
        sx, sy = scale
        results: list[Detection] = []

        for pred in raw_preds:
            cls_name_raw = str(pred.get("class_name", "")).strip()
            cls_key = cls_name_raw.lower()
            if cls_key not in known_names:
                continue

            bx1, by1, bx2, by2 = pred["bbox"]
            x1 = max(0, min(frame_w - 1, int(round(ox + bx1 / sx))))
            y1 = max(0, min(frame_h - 1, int(round(oy + by1 / sy))))
            x2 = max(0, min(frame_w, int(round(ox + bx2 / sx))))
            y2 = max(0, min(frame_h, int(round(oy + by2 / sy))))
            if x2 <= x1 or y2 <= y1:
                continue

            bbox = (x1, y1, x2, y2)
            if not self._is_valid_artifact_box(bbox, frame_w, frame_h):
                continue

            conf = float(pred.get("confidence", 0.0))
            # Mild glow-contrast plausibility boost for borderline low-light detections
            if self.config.enable_low_light_enhance and conf < 0.75:
                glow = self.compute_glow_contrast_score(frame, bbox)
                conf = float(np.clip(conf + (glow - 0.35) * 0.05, 0.0, 1.0))

            if conf < self.config.confidence_threshold:
                continue

            display_name = (
                "Артефакт"
                if cls_key in GENERIC_ARTIFACT_NAMES
                else self.registry.get_display_name(cls_key)
            )
            results.append(
                Detection(
                    class_id=int(pred.get("class_id", 0)),
                    class_name=cls_key,
                    display_name=display_name,
                    category="artifact",
                    confidence=conf,
                    bbox=bbox,
                    confirmed=False,
                    hits=1,
                    track_id=-1,
                    source=source,
                    timestamp=now,
                )
            )

        return results

    def detect(self, frame: np.ndarray) -> tuple[list[Detection], int]:
        """Detect artifacts on a BGR frame and return ``(confirmed_artifacts, unconfirmed_count)``."""
        if frame is None or frame.size == 0:
            return [], 0
        if not getattr(self.model_wrapper, "is_loaded", True):
            return [], 0

        artifact_ids = self._get_artifact_class_ids()
        if artifact_ids == []:
            # Loaded model (e.g. COCO yolov8n.pt) has no artifact classes
            return [], 0

        known_names = self._known_artifact_names()
        now = time.time()
        candidates: list[Detection] = []

        # Pass 1: Full-frame scan
        full_preds = self.model_wrapper.predict(
            frame,
            conf=self.config.confidence_threshold,
            imgsz=self.config.imgsz,
            classes=artifact_ids,
        )
        candidates.extend(
            self._raw_to_detections(
                full_preds, frame, known_names, source="full", now=now
            )
        )

        # Pass 2: Zoomed center ROI for small ground artifacts
        if self.config.enable_zoom_scan:
            zoom_crop, (rx1, ry1, _rx2, _ry2), scale_x, scale_y = self._extract_zoom_roi(
                frame
            )
            zoom_preds = self.model_wrapper.predict(
                zoom_crop,
                conf=self.config.confidence_threshold,
                imgsz=self.config.imgsz,
                classes=artifact_ids,
            )
            candidates.extend(
                self._raw_to_detections(
                    zoom_preds,
                    frame,
                    known_names,
                    source="zoom",
                    now=now,
                    roi_offset=(rx1, ry1),
                    scale=(scale_x, scale_y),
                )
            )

        merged = merge_overlapping_detections(
            candidates,
            iou_threshold=self.config.iou_threshold,
            class_agnostic=False,
        )
        return self.tracker.update(merged)
