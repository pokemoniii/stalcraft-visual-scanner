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
    extract_zoom_roi,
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
        self._known_cache_version: int = -1
        self._cached_known_names: set[str] = set()
        self._class_id_cache_key: tuple[int, int, int] | None = None
        self._cached_artifact_ids: list[int] | None = None

    def update_config(self, config: AppConfig) -> None:
        self.config = config
        self.tracker.update_params(
            min_confirm_frames=config.min_confirm_frames,
            max_track_age=config.max_track_age,
        )

    def reset(self) -> None:
        self.tracker.reset()

    def _known_artifact_names(self) -> set[str]:
        reg_ver = getattr(self.registry, "version", None)
        if reg_ver is not None and reg_ver == self._known_cache_version:
            return self._cached_known_names
        names = {n.strip().lower() for n in self.registry.get_class_names()}
        known = names | GENERIC_ARTIFACT_NAMES
        if reg_ver is not None:
            self._known_cache_version = reg_ver
            self._cached_known_names = known
        return known

    def _get_artifact_class_ids(self) -> list[int] | None:
        model_ver = getattr(self.model_wrapper, "model_version", None)
        reg_ver = getattr(self.registry, "version", None)
        cache_key = (
            (id(self.model_wrapper), int(model_ver), int(reg_ver))
            if model_ver is not None and reg_ver is not None
            else None
        )
        if cache_key is not None and cache_key == self._class_id_cache_key:
            return self._cached_artifact_ids

        model_classes = self.model_wrapper.get_model_classes()
        if not model_classes:
            result: list[int] | None = None
        else:
            known = self._known_artifact_names()
            result = [
                cid
                for cid, name in model_classes.items()
                if name.strip().lower() in known
            ]

        if cache_key is not None:
            self._class_id_cache_key = cache_key
            self._cached_artifact_ids = result
        return result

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

        _, inner_s, inner_v, _ = cv2.mean(hsv_inner)
        _, outer_s, outer_v, _ = cv2.mean(hsv_outer)

        v_diff = max(0.0, inner_v - outer_v) / 128.0
        s_diff = max(0.0, inner_s - outer_s) / 128.0
        bright_bonus = max(0.0, (inner_v - 140.0) / 115.0) * 0.35

        score = 0.5 * min(1.0, v_diff) + 0.35 * min(1.0, s_diff) + bright_bonus
        return float(np.clip(score, 0.0, 1.0))

    def _extract_zoom_roi(
        self, frame: np.ndarray
    ) -> tuple[np.ndarray, tuple[int, int, int, int], float, float]:
        return extract_zoom_roi(
            frame,
            zoom_roi_ratio=self.config.zoom_roi_ratio,
            zoom_factor=self.config.zoom_factor,
            max_dim=self.MAX_ZOOM_DIMENSION,
            interpolation=cv2.INTER_LINEAR,
        )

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

    def process_raw_predictions(
        self,
        full_preds: list[dict[str, Any]],
        zoom_preds: list[dict[str, Any]] | None,
        frame: np.ndarray,
        now: float,
        roi_offset: tuple[int, int] = (0, 0),
        scale: tuple[float, float] = (1.0, 1.0),
    ) -> tuple[list[Detection], int]:
        """Convert precomputed full/zoom YOLO predictions into tracked artifact detections."""
        known_names = self._known_artifact_names()
        candidates = self._raw_to_detections(
            full_preds, frame, known_names, source="full", now=now
        )
        if zoom_preds:
            candidates.extend(
                self._raw_to_detections(
                    zoom_preds,
                    frame,
                    known_names,
                    source="zoom",
                    now=now,
                    roi_offset=roi_offset,
                    scale=scale,
                )
            )
        merged = merge_overlapping_detections(
            candidates,
            iou_threshold=self.config.iou_threshold,
            class_agnostic=False,
        )
        return self.tracker.update(merged)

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

        now = time.time()

        # Pass 1: Full-frame scan
        full_preds = self.model_wrapper.predict(
            frame,
            conf=self.config.confidence_threshold,
            imgsz=self.config.imgsz,
            classes=artifact_ids,
        )

        # Pass 2: Zoomed center ROI for small ground artifacts
        zoom_preds: list[dict[str, Any]] | None = None
        roi_offset = (0, 0)
        scale = (1.0, 1.0)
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
            roi_offset = (rx1, ry1)
            scale = (scale_x, scale_y)

        return self.process_raw_predictions(
            full_preds,
            zoom_preds,
            frame,
            now,
            roi_offset=roi_offset,
            scale=scale,
        )
