"""Core YOLO model wrapper, temporal confirmation tracker, and scanner engine.

STALCRAFT X VISUAL SCANNER — pure computer-vision screen analyzer.
Operates strictly on visible screen pixels (BGR numpy arrays).
"""

from __future__ import annotations

import gc
import logging
import math
import os
import shutil
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from config import (
    MODELS_DIR,
    AppConfig,
    ArtifactRegistry,
    Detection,
    ScanResult,
    setup_logging,
)

if TYPE_CHECKING:
    from artifact_detector import ArtifactDetector
    from enemy_detector import EnemyDetector

try:
    from PIL import Image, ImageDraw, ImageFont

    _PIL_AVAILABLE = True
except ImportError:
    _PIL_AVAILABLE = False

logger = setup_logging("stalcraft_scanner.detector")

# Default BGR color for confirmed enemy boxes (crimson #ef4444 -> BGR)
ENEMY_COLOR_BGR: tuple[int, int, int] = (68, 68, 239)
ZOOM_ROI_COLOR_BGR: tuple[int, int, int] = (248, 189, 56)  # cyan #38bdf8 -> BGR

_FONT_CACHE: dict[int, Any] = {}
_CPU_THREADS_CONFIGURED: bool = False


def _get_pil_font(size: int = 14) -> Any | None:
    """Load a Cyrillic-capable TrueType font for crisp HUD labels, cached by size."""
    if not _PIL_AVAILABLE:
        return None
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]

    candidate_paths = [
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\tahoma.ttf",
        r"C:\Windows\Fonts\consola.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for font_path in candidate_paths:
        if Path(font_path).is_file():
            try:
                font = ImageFont.truetype(font_path, size=size)
                _FONT_CACHE[size] = font
                return font
            except OSError:
                continue

    try:
        font = ImageFont.load_default()
        _FONT_CACHE[size] = font
        return font
    except Exception:
        _FONT_CACHE[size] = None
        return None


def compute_iou(
    box_a: tuple[int, int, int, int],
    box_b: tuple[int, int, int, int],
) -> float:
    """Compute Intersection-over-Union (IoU) between two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0
    return float(inter_area) / float(union)


def _box_centroid(box: tuple[int, int, int, int]) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    return (0.5 * (x1 + x2), 0.5 * (y1 + y2))


def extract_zoom_roi(
    frame: np.ndarray,
    zoom_roi_ratio: float,
    zoom_factor: float,
    max_dim: int = 1280,
    interpolation: int = cv2.INTER_LINEAR,
) -> tuple[np.ndarray, tuple[int, int, int, int], float, float]:
    """Extract center ROI and upscale it for distant/small target detection."""
    h, w = frame.shape[:2]
    roi_ratio = max(0.2, min(0.9, float(zoom_roi_ratio)))
    z_factor = max(1.2, min(4.0, float(zoom_factor)))

    roi_w = max(32, int(round(w * roi_ratio)))
    roi_h = max(32, int(round(h * roi_ratio)))
    x1 = max(0, (w - roi_w) // 2)
    y1 = max(0, (h - roi_h) // 2)
    x2 = min(w, x1 + roi_w)
    y2 = min(h, y1 + roi_h)

    crop = frame[y1:y2, x1:x2]
    actual_w = max(1, x2 - x1)
    actual_h = max(1, y2 - y1)

    target_w = int(round(actual_w * z_factor))
    target_h = int(round(actual_h * z_factor))

    cur_max = max(target_w, target_h)
    if cur_max > max_dim:
        cap_scale = max_dim / float(cur_max)
        target_w = max(32, int(round(target_w * cap_scale)))
        target_h = max(32, int(round(target_h * cap_scale)))

    zoomed = cv2.resize(crop, (target_w, target_h), interpolation=interpolation)
    return zoomed, (x1, y1, x2, y2), target_w / float(actual_w), target_h / float(actual_h)


def merge_overlapping_detections(
    detections: list[Detection],
    iou_threshold: float = 0.45,
    class_agnostic: bool = False,
) -> list[Detection]:
    """Apply Non-Maximum Suppression to fuse full-frame and zoomed-crop detections.

    Keeps highest-confidence boxes and removes duplicate overlapping predictions.
    """
    if len(detections) <= 1:
        return list(detections)

    sorted_dets = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: list[Detection] = []

    for candidate in sorted_dets:
        is_duplicate = False
        for existing in kept:
            same_group = (
                class_agnostic
                or candidate.class_name == existing.class_name
                or (candidate.category == "enemy" and existing.category == "enemy")
            )
            if not same_group:
                continue
            if compute_iou(candidate.bbox, existing.bbox) >= iou_threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            kept.append(candidate)

    return kept


@dataclass
class _TrackedObject:
    track_id: int
    detection: Detection
    hits: int = 1
    age: int = 0
    last_seen: float = 0.0


class TemporalConfirmationTracker:
    """Lightweight IoU + centroid-distance multi-frame confirmation tracker.

    A detection is marked ``confirmed=True`` ONLY once it has been matched across
    at least ``min_confirm_frames`` frames, preventing single-frame false positives
    from reaching the HUD or radar.
    """

    def __init__(
        self,
        min_confirm_frames: int = 2,
        max_track_age: int = 4,
        iou_threshold: float = 0.25,
        max_centroid_distance: float = 90.0,
        bbox_ema_alpha: float = 0.55,
        hold_missed_frames: int = 0,
    ) -> None:
        self.min_confirm_frames = max(1, int(min_confirm_frames))
        self.max_track_age = max(0, int(max_track_age))
        self.iou_threshold = float(iou_threshold)
        self.max_centroid_distance = float(max_centroid_distance)
        self.bbox_ema_alpha = float(np.clip(bbox_ema_alpha, 0.05, 1.0))
        self.hold_missed_frames = max(0, int(hold_missed_frames))
        self._tracks: dict[int, _TrackedObject] = {}
        self._next_track_id: int = 1

    def update_params(
        self,
        min_confirm_frames: int | None = None,
        max_track_age: int | None = None,
    ) -> None:
        if min_confirm_frames is not None:
            self.min_confirm_frames = max(1, int(min_confirm_frames))
        if max_track_age is not None:
            self.max_track_age = max(0, int(max_track_age))

    def reset(self) -> None:
        self._tracks.clear()
        self._next_track_id = 1

    def update(self, detections: list[Detection]) -> tuple[list[Detection], int]:
        """Update tracker with current frame detections.

        Returns:
            ``(confirmed_detections, unconfirmed_count)`` where
            ``confirmed_detections`` contains ONLY detections with
            ``hits >= min_confirm_frames`` (and ``confirmed=True``).
        """
        now = time.time()
        matched_track_ids: set[int] = set()
        matched_det_indices: set[int] = set()

        # Build candidate (score, track_id, det_idx) pairs sorted best-first
        pair_scores: list[tuple[float, int, int]] = []
        for track_id, track in self._tracks.items():
            t_cx, t_cy = _box_centroid(track.detection.bbox)
            tw = max(1, track.detection.bbox[2] - track.detection.bbox[0])
            th = max(1, track.detection.bbox[3] - track.detection.bbox[1])
            adaptive_dist = max(self.max_centroid_distance, 0.75 * math.hypot(tw, th))

            for det_idx, det in enumerate(detections):
                if det.category != track.detection.category:
                    continue
                if det.category == "artifact" and det.class_name != track.detection.class_name:
                    continue

                iou = compute_iou(track.detection.bbox, det.bbox)
                d_cx, d_cy = _box_centroid(det.bbox)
                dist = math.hypot(t_cx - d_cx, t_cy - d_cy)

                if iou >= self.iou_threshold or dist <= adaptive_dist:
                    dist_score = max(0.0, 1.0 - dist / max(adaptive_dist, 1.0))
                    score = iou * 2.0 + dist_score
                    pair_scores.append((score, track_id, det_idx))

        pair_scores.sort(key=lambda item: item[0], reverse=True)

        active_this_frame: list[_TrackedObject] = []
        active_track_ids: set[int] = set()

        for _score, track_id, det_idx in pair_scores:
            if track_id in matched_track_ids or det_idx in matched_det_indices:
                continue
            matched_track_ids.add(track_id)
            matched_det_indices.add(det_idx)
            active_track_ids.add(track_id)

            track = self._tracks[track_id]
            det = detections[det_idx]
            track.hits += 1
            track.age = 0
            track.last_seen = now

            # EMA bounding-box smoothing to eliminate frame-to-frame jitter
            px1, py1, px2, py2 = track.detection.bbox
            nx1, ny1, nx2, ny2 = det.bbox
            a = self.bbox_ema_alpha
            sx1 = int(round(a * nx1 + (1.0 - a) * px1))
            sy1 = int(round(a * ny1 + (1.0 - a) * py1))
            sx2 = max(sx1 + 1, int(round(a * nx2 + (1.0 - a) * px2)))
            sy2 = max(sy1 + 1, int(round(a * ny2 + (1.0 - a) * py2)))

            is_confirmed = track.hits >= self.min_confirm_frames
            updated_det = Detection(
                class_id=det.class_id,
                class_name=det.class_name,
                display_name=det.display_name,
                category=det.category,
                confidence=det.confidence,
                bbox=(sx1, sy1, sx2, sy2),
                confirmed=is_confirmed,
                hits=track.hits,
                track_id=track_id,
                source=det.source,
                timestamp=det.timestamp or now,
            )
            track.detection = updated_det
            active_this_frame.append(track)

        # Register unmatched detections as new tracks
        for det_idx, det in enumerate(detections):
            if det_idx in matched_det_indices:
                continue
            track_id = self._next_track_id
            self._next_track_id += 1
            is_confirmed = 1 >= self.min_confirm_frames
            new_det = Detection(
                class_id=det.class_id,
                class_name=det.class_name,
                display_name=det.display_name,
                category=det.category,
                confidence=det.confidence,
                bbox=det.bbox,
                confirmed=is_confirmed,
                hits=1,
                track_id=track_id,
                source=det.source,
                timestamp=det.timestamp or now,
            )
            track = _TrackedObject(
                track_id=track_id,
                detection=new_det,
                hits=1,
                age=0,
                last_seen=now,
            )
            self._tracks[track_id] = track
            active_this_frame.append(track)
            active_track_ids.add(track_id)

        # Age out unseen tracks; optionally hold recently confirmed tracks to avoid single-frame flicker
        expired_ids: list[int] = []
        held_confirmed: list[Detection] = []
        for track_id, track in self._tracks.items():
            if track_id not in active_track_ids:
                track.age += 1
                if track.age > self.max_track_age:
                    expired_ids.append(track_id)
                elif (
                    self.hold_missed_frames > 0
                    and track.age <= self.hold_missed_frames
                    and track.detection.confirmed
                ):
                    decayed = Detection(
                        class_id=track.detection.class_id,
                        class_name=track.detection.class_name,
                        display_name=track.detection.display_name,
                        category=track.detection.category,
                        confidence=round(track.detection.confidence * 0.92, 4),
                        bbox=track.detection.bbox,
                        confirmed=True,
                        hits=track.hits,
                        track_id=track_id,
                        source=track.detection.source,
                        timestamp=now,
                    )
                    track.detection = decayed
                    held_confirmed.append(decayed)
        for track_id in expired_ids:
            del self._tracks[track_id]

        confirmed: list[Detection] = []
        unconfirmed_count = 0
        for track in active_this_frame:
            if track.detection.confirmed:
                confirmed.append(track.detection)
            else:
                unconfirmed_count += 1
        confirmed.extend(held_confirmed)

        return confirmed, unconfirmed_count


class YOLOModelWrapper:
    """Wrapper around Ultralytics YOLOv8 optimized for RTX 3050 (8 GB VRAM, FP16)."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._model: Any = None
        self._device: str = "cpu"
        self._use_fp16: bool = False
        self._model_path: str | None = None
        self._class_names: dict[int, str] = {}
        self._model_version: int = 0
        self._lock = threading.RLock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def model_path(self) -> str | None:
        return self._model_path

    @property
    def device(self) -> str:
        return self._device

    @property
    def model_version(self) -> int:
        return self._model_version

    def update_config(self, config: AppConfig) -> None:
        with self._lock:
            self.config = config
            self._use_fp16 = bool(
                config.use_fp16 and self._device.startswith("cuda")
            )

    def _resolve_device(self) -> str:
        requested = (self.config.device or "auto").strip().lower()
        try:
            import torch

            cuda_ok = bool(torch.cuda.is_available())
        except Exception:
            cuda_ok = False

        if requested in ("auto", ""):
            return "cuda:0" if cuda_ok else "cpu"
        if requested.startswith("cuda"):
            if cuda_ok:
                return requested if ":" in requested else "cuda:0"
            logger.warning("CUDA запрошена (%s), но недоступна — переход на CPU.", requested)
            return "cpu"
        return "cpu"

    MIN_VALID_WEIGHTS_BYTES: int = 1_000_000
    MIN_VALID_YOLOV8N_BYTES: int = MIN_VALID_WEIGHTS_BYTES

    @classmethod
    def _is_valid_weights_file(cls, path: Path) -> bool:
        try:
            return path.is_file() and path.stat().st_size >= cls.MIN_VALID_WEIGHTS_BYTES
        except OSError:
            return False

    @classmethod
    def _is_valid_yolov8n_file(cls, path: Path) -> bool:
        return cls._is_valid_weights_file(path)

    @classmethod
    def _cleanup_corrupt_yolov8n(cls) -> None:
        """Remove partial/corrupt yolov8n.pt (< 1 MB) to prevent HTTP 416 download errors."""
        candidates = (MODELS_DIR / "yolov8n.pt", Path.cwd() / "yolov8n.pt")
        seen: set[Path] = set()
        for path in candidates:
            try:
                resolved = path.resolve()
            except OSError:
                resolved = path
            if resolved in seen:
                continue
            seen.add(resolved)
            try:
                if path.is_file() and path.stat().st_size < cls.MIN_VALID_WEIGHTS_BYTES:
                    logger.warning(
                        "Удаление повреждённого/неполного файла весов (%d байт): %s",
                        path.stat().st_size,
                        path,
                    )
                    path.unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("Не удалось удалить повреждённый файл %s: %s", path, exc)

    @classmethod
    def _ensure_bundled_model(cls, filename: str) -> Path | None:
        """In frozen PyInstaller builds, extract bundled models/<filename> to MODELS_DIR (or use _MEIPASS)."""
        if not (getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS")):
            return None

        bundled = Path(getattr(sys, "_MEIPASS")) / "models" / filename
        if not cls._is_valid_weights_file(bundled):
            return None

        target = MODELS_DIR / filename
        if cls._is_valid_weights_file(target):
            return target

        try:
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copy2(bundled, target)
            if cls._is_valid_weights_file(target):
                logger.info("Встроенные веса %s скопированы в %s", filename, target)
                return target
        except OSError as exc:
            logger.warning(
                "Не удалось скопировать встроенные веса %s в %s (%s) — загрузка напрямую из _MEIPASS.",
                filename,
                target,
                exc,
            )

        return bundled

    @classmethod
    def _ensure_bundled_yolov8n(cls) -> Path | None:
        """Backward-compatible helper to extract bundled yolov8n.pt in frozen builds."""
        return cls._ensure_bundled_model("yolov8n.pt")

    def _resolve_model_path(self, model_path: str | None = None) -> tuple[str, bool]:
        """Return ``(resolved_path, is_explicit_user_file)``."""
        self._cleanup_corrupt_yolov8n()

        # In frozen builds, ensure both bundled models are extracted to MODELS_DIR if present
        bundled_best = self._ensure_bundled_model("stalcraft_best.pt")
        bundled_nano = self._ensure_bundled_model("yolov8n.pt")

        if model_path and str(model_path).strip():
            req = str(model_path).strip()
            req_lower = req.lower()
            if req_lower in ("stalcraft_best.pt", "yolov8n.pt"):
                local_file = MODELS_DIR / req_lower
                if self._is_valid_weights_file(local_file):
                    return str(local_file), False
                bundled = bundled_best if req_lower == "stalcraft_best.pt" else bundled_nano
                if bundled is not None:
                    return str(bundled), False
            return req, True

        if self.config.model_path and str(self.config.model_path).strip():
            cfg_path = Path(self.config.model_path)
            if cfg_path.is_file():
                if cfg_path.name.lower() != "yolov8n.pt" or self._is_valid_weights_file(cfg_path):
                    return str(cfg_path), True

        if bundled_best is not None:
            return str(bundled_best), False

        best_custom = MODELS_DIR / "stalcraft_best.pt"
        if best_custom.is_file():
            return str(best_custom), False

        local_nano = MODELS_DIR / "yolov8n.pt"
        if self._is_valid_weights_file(local_nano):
            return str(local_nano), False

        if bundled_nano is not None:
            return str(bundled_nano), False

        return "yolov8n.pt", False

    def load_model(self, model_path: str | None = None) -> tuple[bool, str]:
        """Load a YOLOv8 ``.pt`` model with CUDA/FP16 support and warmup pass."""
        with self._lock:
            self.unload()

            try:
                import torch
                from ultralytics import YOLO
            except ImportError as exc:
                msg = f"Не установлены зависимости PyTorch / Ultralytics: {exc}"
                logger.error(msg)
                return False, msg

            resolved, is_explicit = self._resolve_model_path(model_path)
            resolved_p = Path(resolved)

            # Standard hub weights like "yolov8n.pt" may be auto-downloaded by Ultralytics
            is_builtin_hub = resolved_p.name.lower() in {
                "yolov8n.pt",
                "yolov8s.pt",
                "yolov8m.pt",
                "yolo11n.pt",
            } and not resolved_p.is_absolute()

            if is_explicit and not is_builtin_hub and not resolved_p.is_file():
                msg = f"Файл модели не найден: {resolved}"
                logger.error(msg)
                return False, msg

            self._device = self._resolve_device()
            self._use_fp16 = bool(
                self.config.use_fp16 and self._device.startswith("cuda")
            )

            global _CPU_THREADS_CONFIGURED
            if self._device == "cpu" and not _CPU_THREADS_CONFIGURED:
                try:
                    num_threads = max(2, min(8, (os.cpu_count() or 4) // 2))
                    torch.set_num_threads(num_threads)
                    _CPU_THREADS_CONFIGURED = True
                    logger.info("PyTorch CPU threads set to %d", num_threads)
                except Exception:
                    pass

            try:
                logger.info(
                    "Загрузка модели YOLO: %s (device=%s, fp16=%s)",
                    resolved,
                    self._device,
                    self._use_fp16,
                )
                model = YOLO(resolved)

                # Fuse Conv2d + BatchNorm2d layers for ~10-15% faster inference
                if hasattr(model, "fuse") and callable(model.fuse):
                    try:
                        model.fuse()
                    except Exception as fuse_exc:
                        logger.debug("Model fuse skipped: %s", fuse_exc)

                # Extract class names dictionary
                raw_names = getattr(model, "names", None)
                if isinstance(raw_names, dict):
                    self._class_names = {int(k): str(v) for k, v in raw_names.items()}
                elif isinstance(raw_names, (list, tuple)):
                    self._class_names = {i: str(v) for i, v in enumerate(raw_names)}
                else:
                    self._class_names = {}

                # Warmup pass to initialize Ultralytics predictor & prevent first-frame latency spike
                dummy = np.zeros((320, 320, 3), dtype=np.uint8)
                warmup_kwargs: dict[str, Any] = {
                    "source": dummy,
                    "imgsz": self.config.imgsz,
                    "device": self._device,
                    "verbose": False,
                }
                if self._use_fp16:
                    warmup_kwargs["half"] = True
                with torch.inference_mode():
                    model.predict(**warmup_kwargs)

                self._model = model
                self._model_path = resolved
                self._model_version += 1
                info = self.get_device_info()
                msg = f"Модель загружена: {Path(resolved).name} [{info}]"
                logger.info(msg)
                return True, msg
            except Exception as exc:
                logger.exception("Ошибка загрузки модели %s: %s", resolved, exc)
                self.unload()
                return False, f"Ошибка загрузки модели ({Path(resolved).name}): {exc}"

    def predict(
        self,
        frame: np.ndarray,
        conf: float | None = None,
        imgsz: int | None = None,
        classes: list[int] | None = None,
    ) -> list[dict[str, Any]]:
        """Run YOLO inference on a BGR numpy frame and return normalized dicts."""
        with self._lock:
            if self._model is None or frame is None or frame.size == 0:
                return []

            h, w = frame.shape[:2]
            if h == 0 or w == 0:
                return []

            conf_val = (
                float(self.config.confidence_threshold)
                if conf is None
                else float(conf)
            )
            imgsz_val = int(self.config.imgsz) if imgsz is None else int(imgsz)

            try:
                import torch

                predict_kwargs: dict[str, Any] = {
                    "source": frame,
                    "conf": conf_val,
                    "iou": float(self.config.iou_threshold),
                    "imgsz": imgsz_val,
                    "device": self._device,
                    "classes": classes,
                    "verbose": False,
                }
                if self._use_fp16:
                    predict_kwargs["half"] = True

                with torch.inference_mode():
                    results = self._model.predict(**predict_kwargs)
            except RuntimeError as exc:
                logger.error("Ошибка инференса YOLO: %s", exc)
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                return []
            except Exception as exc:
                logger.error("Непредвиденная ошибка инференса YOLO: %s", exc)
                return []

            outputs: list[dict[str, Any]] = []
            if not results:
                return outputs

            boxes = getattr(results[0], "boxes", None)
            if boxes is None or len(boxes) == 0:
                return outputs

            try:
                # Transfer [x1, y1, x2, y2, conf, cls] in a single GPU->CPU sync when available
                raw_data = getattr(boxes, "data", None)
                if raw_data is not None and raw_data.ndim == 2 and raw_data.shape[1] >= 6:
                    data_np = raw_data.detach().cpu().numpy()
                    xyxy_arr = data_np[:, :4]
                    conf_arr = data_np[:, 4]
                    cls_arr = data_np[:, 5]
                else:
                    xyxy_arr = boxes.xyxy.detach().cpu().numpy()
                    conf_arr = boxes.conf.detach().cpu().numpy()
                    cls_arr = boxes.cls.detach().cpu().numpy()
            except Exception:
                return outputs

            for xyxy, score, cls_raw in zip(xyxy_arr, conf_arr, cls_arr):
                x1 = max(0, min(w - 1, int(round(float(xyxy[0])))))
                y1 = max(0, min(h - 1, int(round(float(xyxy[1])))))
                x2 = max(0, min(w, int(round(float(xyxy[2])))))
                y2 = max(0, min(h, int(round(float(xyxy[3])))))
                if x2 <= x1 or y2 <= y1:
                    continue

                class_id = int(cls_raw)
                class_name = self._class_names.get(class_id, str(class_id))
                outputs.append(
                    {
                        "class_id": class_id,
                        "class_name": class_name,
                        "confidence": float(score),
                        "bbox": (x1, y1, x2, y2),
                    }
                )

            return outputs

    def get_model_classes(self) -> dict[int, str]:
        with self._lock:
            return dict(self._class_names)

    def get_device_info(self) -> str:
        with self._lock:
            if self._device.startswith("cuda"):
                gpu_name = "CUDA GPU"
                try:
                    import torch

                    if torch.cuda.is_available():
                        gpu_name = torch.cuda.get_device_name(0)
                except Exception:
                    pass
                precision = "FP16" if self._use_fp16 else "FP32"
                return f"CUDA: {gpu_name} ({precision})"
            return "CPU (FP32)"

    def unload(self) -> None:
        with self._lock:
            if self._model is not None:
                del self._model
                self._model = None
            self._class_names.clear()
            self._model_path = None
            self._model_version += 1
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass


class VisualScannerEngine:
    """High-level orchestration engine for real-time screen analysis."""

    def __init__(
        self,
        config: AppConfig,
        artifact_registry: ArtifactRegistry | None = None,
    ) -> None:
        from artifact_detector import ArtifactDetector
        from enemy_detector import EnemyDetector

        self.config = config
        self.registry = artifact_registry or ArtifactRegistry()
        self.model_wrapper = YOLOModelWrapper(self.config)
        self.enemy_detector: EnemyDetector = EnemyDetector(
            self.model_wrapper, self.config
        )
        self.artifact_detector: ArtifactDetector = ArtifactDetector(
            self.model_wrapper, self.registry, self.config
        )
        self._lock = threading.RLock()
        self._last_frame_ts: float = 0.0
        self._ema_fps: float = 0.0
        self._shared_frame_counter: int = 0
        self._label_pill_cache: OrderedDict[
            tuple[str, tuple[int, int, int]], np.ndarray
        ] = OrderedDict()
        self._label_pill_cache_max: int = 256

    def load_model(self, model_path: str | None = None) -> tuple[bool, str]:
        with self._lock:
            self.reset_trackers()
            return self.model_wrapper.load_model(model_path)

    def update_config(self, config: AppConfig) -> None:
        with self._lock:
            self.config = config
            self.model_wrapper.update_config(config)
            self.enemy_detector.update_config(config)
            self.artifact_detector.update_config(config)

    def _run_shared_detection(
        self, frame: np.ndarray, now: float
    ) -> tuple[list[Detection], int] | None:
        """Run a single shared full+zoom YOLO pass when enemy and artifact detectors share inputs.

        Returns None if detectors should fall back to independent execution (e.g., low-light
        enhancement applies CLAHE only to enemy frames, or detectors use different wrappers).
        """
        wrapper = self.enemy_detector.model_wrapper
        if wrapper is not self.artifact_detector.model_wrapper:
            return None
        if self.config.enable_low_light_enhance:
            return None

        enemy_ids = self.enemy_detector._get_enemy_class_ids()
        artifact_ids = self.artifact_detector._get_artifact_class_ids()
        if enemy_ids == [] or artifact_ids == []:
            # At least one detector has no matching classes; let standard path short-circuit it.
            return None

        if enemy_ids is None or artifact_ids is None:
            combined_classes: list[int] | None = None
        else:
            combined_classes = list(dict.fromkeys([*enemy_ids, *artifact_ids]))

        frame_h, frame_w = frame.shape[:2]
        full_preds = wrapper.predict(
            frame,
            conf=self.config.confidence_threshold,
            imgsz=self.config.imgsz,
            classes=combined_classes,
        )

        device_str = str(getattr(wrapper, "device", "cuda")).lower()
        run_zoom = self.config.enable_zoom_scan and (
            not device_str.startswith("cpu") or (self._shared_frame_counter % 2 == 0)
        )
        self._shared_frame_counter += 1
        self.enemy_detector._frame_counter = self._shared_frame_counter

        zoom_preds: list[dict[str, Any]] | None = None
        roi_offset = (0, 0)
        scale = (1.0, 1.0)
        if run_zoom:
            zoom_factor = float(np.clip(self.config.zoom_factor, 1.2, 4.0))
            interp = cv2.INTER_CUBIC if zoom_factor >= 2.0 else cv2.INTER_LINEAR
            zoom_crop, (rx1, ry1, _rx2, _ry2), scale_x, scale_y = extract_zoom_roi(
                frame,
                zoom_roi_ratio=self.config.zoom_roi_ratio,
                zoom_factor=zoom_factor,
                max_dim=self.enemy_detector.MAX_ZOOM_DIMENSION,
                interpolation=interp,
            )
            zoom_preds = wrapper.predict(
                zoom_crop,
                conf=self.config.confidence_threshold,
                imgsz=self.config.imgsz,
                classes=combined_classes,
            )
            roi_offset = (rx1, ry1)
            scale = (scale_x, scale_y)

        enemies, unc_e = self.enemy_detector.process_raw_predictions(
            full_preds,
            zoom_preds,
            frame_w,
            frame_h,
            now,
            roi_offset=roi_offset,
            scale=scale,
        )
        artifacts, unc_a = self.artifact_detector.process_raw_predictions(
            full_preds,
            zoom_preds,
            frame,
            now,
            roi_offset=roi_offset,
            scale=scale,
        )
        return [*enemies, *artifacts], unc_e + unc_a

    def process_frame(
        self,
        frame: np.ndarray,
        capture_ms: float = 0.0,
        draw_preview: bool = True,
    ) -> ScanResult:
        """Run enabled detectors on a BGR frame and return annotated ScanResult."""
        with self._lock:
            t_start = time.perf_counter()
            now = time.time()
            confirmed_all: list[Detection] = []
            unconfirmed_total = 0

            if frame is not None and frame.size > 0 and self.model_wrapper.is_loaded:
                shared_res = None
                if self.config.detect_enemies and self.config.detect_artifacts:
                    shared_res = self._run_shared_detection(frame, now)

                if shared_res is not None:
                    confirmed_all, unconfirmed_total = shared_res
                else:
                    if self.config.detect_enemies:
                        enemies, unc_e = self.enemy_detector.detect(frame)
                        confirmed_all.extend(enemies)
                        unconfirmed_total += unc_e

                    if self.config.detect_artifacts:
                        artifacts, unc_a = self.artifact_detector.detect(frame)
                        confirmed_all.extend(artifacts)
                        unconfirmed_total += unc_a

            t_end = time.perf_counter()
            inference_ms = (t_end - t_start) * 1000.0

            if self._last_frame_ts > 0.0:
                dt = max(t_end - self._last_frame_ts, 1e-4)
                inst_fps = 1.0 / dt
                self._ema_fps = (
                    inst_fps
                    if self._ema_fps <= 0.0
                    else (0.8 * self._ema_fps + 0.2 * inst_fps)
                )
            else:
                total_ms = max(inference_ms + capture_ms, 1.0)
                self._ema_fps = min(120.0, 1000.0 / total_ms)
            self._last_frame_ts = t_end

            out_frame = (
                self.draw_annotations(frame, confirmed_all)
                if draw_preview
                else frame
            )
            return ScanResult(
                frame=out_frame,
                detections=confirmed_all,
                unconfirmed_count=unconfirmed_total,
                fps=round(self._ema_fps, 1),
                inference_ms=round(inference_ms, 2),
                capture_ms=round(capture_ms, 2),
                timestamp=now,
            )

    def _draw_corner_brackets(
        self,
        img: np.ndarray,
        bbox: tuple[int, int, int, int],
        color: tuple[int, int, int],
        thickness: int = 2,
    ) -> None:
        x1, y1, x2, y2 = bbox
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        corner = max(6, min(18, int(min(bw, bh) * 0.25)))

        # Subtle full outline
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)

        # Top-left
        cv2.line(img, (x1, y1), (x1 + corner, y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y1), (x1, y1 + corner), color, thickness, cv2.LINE_AA)
        # Top-right
        cv2.line(img, (x2, y1), (x2 - corner, y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y1), (x2, y1 + corner), color, thickness, cv2.LINE_AA)
        # Bottom-left
        cv2.line(img, (x1, y2), (x1 + corner, y2), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y2), (x1, y2 - corner), color, thickness, cv2.LINE_AA)
        # Bottom-right
        cv2.line(img, (x2, y2), (x2 - corner, y2), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y2), (x2, y2 - corner), color, thickness, cv2.LINE_AA)

    def _draw_zoom_roi_indicator(self, img: np.ndarray) -> None:
        h, w = img.shape[:2]
        ratio = max(0.2, min(0.9, float(self.config.zoom_roi_ratio)))
        rw = int(w * ratio)
        rh = int(h * ratio)
        x1 = (w - rw) // 2
        y1 = (h - rh) // 2
        x2 = x1 + rw
        y2 = y1 + rh

        corner = 16
        c = ZOOM_ROI_COLOR_BGR
        # Corner ticks only so the center remains unobstructed
        cv2.line(img, (x1, y1), (x1 + corner, y1), c, 1, cv2.LINE_AA)
        cv2.line(img, (x1, y1), (x1, y1 + corner), c, 1, cv2.LINE_AA)
        cv2.line(img, (x2, y1), (x2 - corner, y1), c, 1, cv2.LINE_AA)
        cv2.line(img, (x2, y1), (x2, y1 + corner), c, 1, cv2.LINE_AA)
        cv2.line(img, (x1, y2), (x1 + corner, y2), c, 1, cv2.LINE_AA)
        cv2.line(img, (x1, y2), (x1, y2 - corner), c, 1, cv2.LINE_AA)
        cv2.line(img, (x2, y2), (x2 - corner, y2), c, 1, cv2.LINE_AA)
        cv2.line(img, (x2, y2), (x2, y2 - corner), c, 1, cv2.LINE_AA)
        cv2.putText(
            img,
            f"ZOOM x{self.config.zoom_factor:.1f}",
            (x1 + 4, max(14, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            c,
            1,
            cv2.LINE_AA,
        )

    def _get_cached_label_pill(
        self,
        label: str,
        color_rgb: tuple[int, int, int],
        font: Any,
    ) -> np.ndarray:
        """Render and cache a small BGR label pill via PIL (LRU capped at 256 entries)."""
        key = (label, color_rgb)
        cached = self._label_pill_cache.get(key)
        if cached is not None:
            self._label_pill_cache.move_to_end(key)
            return cached

        pad_x, pad_y = 6, 3
        dummy_draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        text_bbox = dummy_draw.textbbox((0, 0), label, font=font)
        tw = max(1, int(text_bbox[2] - text_bbox[0]))
        th = max(1, int(text_bbox[3] - text_bbox[1]))

        pill_w = tw + 2 * pad_x
        pill_h = th + 2 * pad_y
        pill_img = Image.new("RGB", (pill_w, pill_h), (15, 20, 28))
        draw = ImageDraw.Draw(pill_img)
        draw.rectangle(
            [0, 0, pill_w - 1, pill_h - 1],
            outline=color_rgb,
            width=1,
        )
        draw.text(
            (pad_x - text_bbox[0], pad_y - text_bbox[1]),
            label,
            font=font,
            fill=(240, 246, 252),
        )
        pill_bgr = cv2.cvtColor(np.asarray(pill_img), cv2.COLOR_RGB2BGR)

        self._label_pill_cache[key] = pill_bgr
        if len(self._label_pill_cache) > self._label_pill_cache_max:
            self._label_pill_cache.popitem(last=False)
        return pill_bgr

    def draw_annotations(
        self, frame: np.ndarray, detections: list[Detection]
    ) -> np.ndarray:
        """Draw tactical HUD bounding boxes, corner brackets, and labels on a frame copy."""
        if frame is None or frame.size == 0:
            return np.zeros((1, 1, 3), dtype=np.uint8)

        canvas = frame.copy()
        h, w = canvas.shape[:2]

        if self.config.enable_zoom_scan:
            self._draw_zoom_roi_indicator(canvas)

        if not detections:
            return canvas

        # Prepare labels and draw boxes first via OpenCV
        label_items: list[tuple[str, tuple[int, int, int, int], tuple[int, int, int]]] = []
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            if det.category == "enemy":
                color_bgr = ENEMY_COLOR_BGR
            else:
                r, g, b = self.registry.get_color(det.class_name)
                color_bgr = (int(b), int(g), int(r))

            self._draw_corner_brackets(canvas, det.bbox, color_bgr, thickness=2)

            # Small diamond marker for artifacts at top-center
            if det.category == "artifact":
                cx = (x1 + x2) // 2
                cy = max(6, y1 - 2)
                pts = np.array(
                    [[cx, cy - 5], [cx + 5, cy], [cx, cy + 5], [cx - 5, cy]],
                    dtype=np.int32,
                )
                cv2.fillPoly(canvas, [pts], color_bgr)

            pct = int(round(det.confidence * 100.0))
            zoom_tag = " [Z]" if det.source == "zoom" else ""
            label = f"{det.display_name} {pct}%{zoom_tag}"
            label_items.append((label, det.bbox, color_bgr))

        # Blit cached PIL label pills directly onto the BGR canvas (no full-frame conversion)
        font = _get_pil_font(14)
        if _PIL_AVAILABLE and font is not None:
            for label, (x1, y1, _x2, y2), color_bgr in label_items:
                color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0])
                patch = self._get_cached_label_pill(label, color_rgb, font)
                ph, pw = patch.shape[:2]

                pill_x1 = max(0, min(w - pw, x1))
                pill_y1 = y1 - ph - 3
                if pill_y1 < 0:
                    pill_y1 = min(max(0, h - ph), y2 + 3)
                pill_x2 = min(w, pill_x1 + pw)
                pill_y2 = min(h, pill_y1 + ph)

                dst_w = pill_x2 - pill_x1
                dst_h = pill_y2 - pill_y1
                if dst_w > 0 and dst_h > 0:
                    canvas[pill_y1:pill_y2, pill_x1:pill_x2] = patch[:dst_h, :dst_w]
        else:
            for label, (x1, y1, _x2, y2), color_bgr in label_items:
                ascii_label = label.encode("ascii", errors="ignore").decode("ascii").strip()
                if not ascii_label:
                    ascii_label = "TARGET"
                (tw, th), _ = cv2.getTextSize(
                    ascii_label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1
                )
                py1 = max(0, y1 - th - 8)
                py2 = max(th + 8, y1)
                px2 = min(w, x1 + tw + 10)
                cv2.rectangle(canvas, (x1, py1), (px2, py2), (20, 17, 13), -1)
                cv2.rectangle(canvas, (x1, py1), (px2, py2), color_bgr, 1)
                cv2.putText(
                    canvas,
                    ascii_label,
                    (x1 + 5, py2 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (245, 245, 245),
                    1,
                    cv2.LINE_AA,
                )

        return canvas

    def reset_trackers(self) -> None:
        with self._lock:
            self.enemy_detector.reset()
            self.artifact_detector.reset()
            self._shared_frame_counter = 0
            self._last_frame_ts = 0.0
            self._ema_fps = 0.0

    def release(self) -> None:
        with self._lock:
            self.reset_trackers()
            self.model_wrapper.unload()
