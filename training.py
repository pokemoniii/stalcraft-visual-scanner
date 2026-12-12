"""Training Studio & Dataset Management for STALCRAFT X VISUAL SCANNER.

Provides:
- DatasetManager: screenshot collection, YOLO annotation persistence, train/val splitting, data.yaml generation.
- ModelTrainer: YOLOv8n fine-tuning optimized for Windows 11 + RTX 3050 8 GB VRAM + 8 GB RAM.
- AnnotationCanvas: interactive PySide6 bounding-box annotation widget.
- AddArtifactDialog: dialog to register new custom artifact classes.
- TrainingWorker: background QThread for non-blocking model training.
- TrainingStudioDialog: full dark-themed PySide6 studio window (embeddable or standalone).
"""

from __future__ import annotations

import gc
import json
import logging
import random
import re
import shutil
import sys
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

try:
    import yaml  # type: ignore[import-not-found]
except ImportError:
    yaml = None

_CURRENT_DIR = Path(__file__).resolve().parent
if str(_CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(_CURRENT_DIR))

try:
    from config import (
        DATASETS_DIR,
        MODELS_DIR,
        AppConfig,
        ArtifactRegistry,
        ensure_directories,
        setup_logging,
    )
    from detector import YOLOModelWrapper
    from screen_capture import ScreenCapture
except ImportError:
    from .config import (
        DATASETS_DIR,
        MODELS_DIR,
        AppConfig,
        ArtifactRegistry,
        ensure_directories,
        setup_logging,
    )
    from .detector import YOLOModelWrapper
    from .screen_capture import ScreenCapture

from PySide6.QtCore import QPointF, QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QIcon,
    QImage,
    QKeySequence,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QColorDialog,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

logger = setup_logging("stalcraft_scanner.training")

SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
)
ENEMY_COLOR_RGB: tuple[int, int, int] = (239, 68, 68)

STUDIO_QSS = """
QDialog, QWidget {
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
    background-color: #0d1117;
    border-radius: 4px;
}
QListWidget, QPlainTextEdit, QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #0d1117;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 5px 8px;
    selection-background-color: #1f6feb;
}
QListWidget::item {
    padding: 5px 6px;
    border-radius: 4px;
}
QListWidget::item:selected {
    background-color: #1f3a5f;
    color: #38bdf8;
}
QListWidget::item:hover {
    background-color: #21262d;
}
QPushButton {
    background-color: #21262d;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 6px 12px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #30363d;
    border-color: #58a6ff;
}
QPushButton:pressed {
    background-color: #161b22;
}
QPushButton:disabled {
    background-color: #161b22;
    color: #6e7681;
    border-color: #21262d;
}
QPushButton#primaryBtn {
    background-color: #1f6feb;
    border-color: #388bfd;
    color: #ffffff;
}
QPushButton#primaryBtn:hover {
    background-color: #388bfd;
}
QPushButton#successBtn {
    background-color: #16a34a;
    border-color: #22c55e;
    color: #ffffff;
}
QPushButton#successBtn:hover {
    background-color: #22c55e;
}
QPushButton#dangerBtn {
    background-color: #991b1b;
    border-color: #ef4444;
    color: #ffffff;
}
QPushButton#dangerBtn:hover {
    background-color: #dc2626;
}
QPushButton#accentBtn {
    background-color: #0c4a6e;
    border-color: #38bdf8;
    color: #e0f2fe;
}
QPushButton#accentBtn:hover {
    background-color: #0369a1;
}
QProgressBar {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 6px;
    text-align: center;
    color: #e6edf3;
    min-height: 20px;
}
QProgressBar::chunk {
    background-color: #22c55e;
    border-radius: 5px;
}
QLabel#statsLabel {
    background-color: #0d1117;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 8px;
    color: #c9d1d9;
}
QLabel#hintLabel {
    color: #8b949e;
    font-size: 11px;
}
QSplitter::handle {
    background-color: #30363d;
    width: 2px;
}
"""


def _read_image_unicode(path: Path) -> np.ndarray | None:
    """Read an image via numpy+cv2.imdecode to support Windows Unicode paths."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


def _write_image_unicode(path: Path, frame_bgr: np.ndarray) -> bool:
    """Write a BGR image safely to Windows Unicode paths."""
    try:
        ext = path.suffix.lower() or ".png"
        ok, encoded = cv2.imencode(ext, frame_bgr)
        if not ok:
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        encoded.tofile(str(path))
        return True
    except Exception:
        return False


def _sanitize_slug(raw: str, fallback: str = "item") -> str:
    """Convert arbitrary text to a safe lowercase ASCII identifier."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw.strip().lower()).strip("_")
    return cleaned or fallback


class TrainingCancelledError(RuntimeError):
    """Raised internally when training is cancelled cooperatively."""


class DatasetManager:
    """Manages raw screenshots, YOLO annotations, train/val splits, and data.yaml."""

    def __init__(
        self,
        dataset_name: str = "stalcraft_custom",
        registry: ArtifactRegistry | None = None,
        datasets_dir: Path | None = None,
    ) -> None:
        ensure_directories()
        self.dataset_name = _sanitize_slug(dataset_name, fallback="stalcraft_custom")
        self.registry = registry if registry is not None else ArtifactRegistry()
        base_dir = Path(datasets_dir) if datasets_dir is not None else DATASETS_DIR

        self.root_dir = base_dir / self.dataset_name
        self.raw_images_dir = self.root_dir / "raw" / "images"
        self.raw_labels_dir = self.root_dir / "raw" / "labels"

        self.split_dir = self.root_dir / "split"
        self.train_images_dir = self.split_dir / "images" / "train"
        self.val_images_dir = self.split_dir / "images" / "val"
        self.train_labels_dir = self.split_dir / "labels" / "train"
        self.val_labels_dir = self.split_dir / "labels" / "val"
        self.data_yaml_path = self.split_dir / "data.yaml"

        self._ensure_workspace()

    def _ensure_workspace(self) -> None:
        for directory in (
            self.raw_images_dir,
            self.raw_labels_dir,
            self.train_images_dir,
            self.val_images_dir,
            self.train_labels_dir,
            self.val_labels_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def get_label_path(self, image_path: Path) -> Path:
        """Return the raw YOLO label file path corresponding to an image."""
        return self.raw_labels_dir / f"{Path(image_path).stem}.txt"

    def add_images(self, file_paths: list[str | Path]) -> list[Path]:
        """Validate and copy screenshots into raw/images with unique filenames."""
        self._ensure_workspace()
        added: list[Path] = []
        for src_raw in file_paths:
            src = Path(src_raw)
            if not src.is_file():
                logger.warning("Skipping missing file: %s", src)
                continue
            ext = src.suffix.lower()
            if ext not in SUPPORTED_IMAGE_EXTENSIONS:
                logger.warning("Skipping unsupported image extension: %s", src)
                continue

            img = _read_image_unicode(src)
            if img is None or img.size == 0:
                logger.warning("Skipping unreadable image file: %s", src)
                continue

            stem = _sanitize_slug(src.stem, fallback="img")
            unique_suffix = uuid.uuid4().hex[:8]
            dest = self.raw_images_dir / f"{stem}_{unique_suffix}{ext}"
            while dest.exists():
                unique_suffix = uuid.uuid4().hex[:8]
                dest = self.raw_images_dir / f"{stem}_{unique_suffix}{ext}"

            shutil.copy2(src, dest)
            added.append(dest)
            logger.info("Imported dataset image: %s -> %s", src.name, dest.name)

        return added

    def save_screenshot_frame(
        self, frame_bgr: np.ndarray, prefix: str = "cap"
    ) -> Path:
        """Save a live BGR numpy frame as PNG into raw/images/."""
        if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
            raise ValueError("Cannot save empty screenshot frame.")
        self._ensure_workspace()
        safe_prefix = _sanitize_slug(prefix, fallback="cap")
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        uid = uuid.uuid4().hex[:6]
        dest = self.raw_images_dir / f"{safe_prefix}_{ts}_{uid}.png"
        if not _write_image_unicode(dest, frame_bgr):
            raise OSError(f"Failed to encode/write screenshot to {dest}")
        logger.info("Saved captured screenshot: %s", dest.name)
        return dest

    def delete_image(self, image_path: Path) -> bool:
        """Delete an image from raw/images along with its label file if present."""
        target = Path(image_path)
        label = self.get_label_path(target)
        deleted = False
        if target.exists():
            target.unlink()
            deleted = True
        if label.exists():
            label.unlink()
        if deleted:
            logger.info("Deleted dataset image: %s", target.name)
        return deleted

    def list_images(self) -> list[Path]:
        """List all valid image files in raw/images sorted by name."""
        self._ensure_workspace()
        images = [
            p
            for p in self.raw_images_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        ]
        images.sort(key=lambda p: p.name.lower())
        return images

    def load_annotations(
        self, image_path: Path
    ) -> list[tuple[int, float, float, float, float]]:
        """Load YOLO normalized bounding boxes [(class_idx, cx, cy, w, h), ...]."""
        label_path = self.get_label_path(image_path)
        if not label_path.is_file():
            return []

        boxes: list[tuple[int, float, float, float, float]] = []
        try:
            content = label_path.read_text(encoding="utf-8")
        except OSError as exc:
            logger.warning("Failed to read label file %s: %s", label_path, exc)
            return []

        for line in content.splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            try:
                cls_id = int(parts[0])
                cx = float(parts[1])
                cy = float(parts[2])
                w = float(parts[3])
                h = float(parts[4])
            except ValueError:
                continue
            if cls_id < 0 or w <= 0.0 or h <= 0.0:
                continue
            cx = min(max(cx, 0.0), 1.0)
            cy = min(max(cy, 0.0), 1.0)
            w = min(max(w, 1e-4), 1.0)
            h = min(max(h, 1e-4), 1.0)
            boxes.append((cls_id, cx, cy, w, h))
        return boxes

    def save_annotations(
        self,
        image_path: Path,
        boxes: list[tuple[int, float, float, float, float]],
    ) -> None:
        """Persist YOLO normalized bounding boxes for an image."""
        self._ensure_workspace()
        label_path = self.get_label_path(image_path)

        valid_lines: list[str] = []
        for cls_id, cx, cy, w, h in boxes:
            cls_int = int(cls_id)
            if cls_int < 0 or w <= 0.0 or h <= 0.0:
                continue
            cx_c = min(max(float(cx), 0.0), 1.0)
            cy_c = min(max(float(cy), 0.0), 1.0)
            w_c = min(max(float(w), 1e-4), 1.0)
            h_c = min(max(float(h), 1e-4), 1.0)
            valid_lines.append(
                f"{cls_int} {cx_c:.6f} {cy_c:.6f} {w_c:.6f} {h_c:.6f}"
            )

        if not valid_lines:
            if label_path.exists():
                label_path.unlink()
            return

        label_path.write_text("\n".join(valid_lines) + "\n", encoding="utf-8")

    def split_dataset(
        self, val_ratio: float = 0.2, seed: int = 42
    ) -> tuple[int, int, Path]:
        """Split annotated images into train/val and generate YOLO data.yaml.

        Handles small datasets safely:
        - 0 annotated images -> raises ValueError.
        - 1 annotated image -> copied to both train and val so YOLO validation works.
        - >=2 annotated images -> guarantees at least 1 image in train and >=1 in val.
        """
        self._ensure_workspace()
        val_ratio = min(max(float(val_ratio), 0.05), 0.50)

        annotated_pairs: list[tuple[Path, Path]] = []
        for img_path in self.list_images():
            boxes = self.load_annotations(img_path)
            if boxes:
                annotated_pairs.append((img_path, self.get_label_path(img_path)))

        if not annotated_pairs:
            raise ValueError(
                "Нет размеченных изображений. Сначала разметьте хотя бы один скриншот."
            )

        # Clean previous split files so stale samples do not contaminate training.
        for directory in (
            self.train_images_dir,
            self.val_images_dir,
            self.train_labels_dir,
            self.val_labels_dir,
        ):
            for existing in directory.iterdir():
                if existing.is_file():
                    existing.unlink()

        rng = random.Random(seed)
        shuffled = list(annotated_pairs)
        rng.shuffle(shuffled)

        total = len(shuffled)
        if total == 1:
            train_items = list(shuffled)
            val_items = list(shuffled)
        else:
            val_count = max(1, min(total - 1, int(round(total * val_ratio))))
            val_items = shuffled[:val_count]
            train_items = shuffled[val_count:]

        for img_src, lbl_src in train_items:
            shutil.copy2(img_src, self.train_images_dir / img_src.name)
            shutil.copy2(lbl_src, self.train_labels_dir / lbl_src.name)

        for img_src, lbl_src in val_items:
            shutil.copy2(img_src, self.val_images_dir / img_src.name)
            shutil.copy2(lbl_src, self.val_labels_dir / lbl_src.name)

        class_names = self.registry.all_yolo_class_names()
        yaml_payload: dict[str, Any] = {
            "path": str(self.split_dir.resolve()),
            "train": "images/train",
            "val": "images/val",
            "nc": len(class_names),
            "names": {idx: name for idx, name in enumerate(class_names)},
        }
        if yaml is not None:
            yaml_text = yaml.safe_dump(
                yaml_payload, allow_unicode=True, sort_keys=False
            )
        else:
            lines = [
                f"path: {json.dumps(str(self.split_dir.resolve()), ensure_ascii=False)}",
                "train: images/train",
                "val: images/val",
                f"nc: {len(class_names)}",
                "names:",
            ]
            for idx, name in enumerate(class_names):
                lines.append(f"  {idx}: {json.dumps(name, ensure_ascii=False)}")
            yaml_text = "\n".join(lines) + "\n"
        self.data_yaml_path.write_text(yaml_text, encoding="utf-8")

        logger.info(
            "Dataset split complete: train=%d, val=%d, yaml=%s",
            len(train_items),
            len(val_items),
            self.data_yaml_path,
        )
        return len(train_items), len(val_items), self.data_yaml_path

    def get_stats(self) -> dict[str, Any]:
        """Return dataset summary statistics including per-class box counts."""
        images = self.list_images()
        class_names = self.registry.all_yolo_class_names()
        annotated_images = 0
        total_boxes = 0
        class_counts: dict[str, int] = {}

        for img_path in images:
            boxes = self.load_annotations(img_path)
            if boxes:
                annotated_images += 1
                total_boxes += len(boxes)
                for cls_id, *_ in boxes:
                    if 0 <= cls_id < len(class_names):
                        cls_key = class_names[cls_id]
                    else:
                        cls_key = f"class_{cls_id}"
                    class_counts[cls_key] = class_counts.get(cls_key, 0) + 1

        return {
            "total_images": len(images),
            "annotated_images": annotated_images,
            "total_boxes": total_boxes,
            "class_counts": class_counts,
        }


class ModelTrainer:
    """YOLOv8n fine-tuner tuned for Windows 11 + RTX 3050 8 GB VRAM + 8 GB RAM."""

    def __init__(self, models_dir: Path | None = None) -> None:
        ensure_directories()
        self.models_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._stop_event = threading.Event()

    def request_stop(self) -> None:
        """Signal cooperative cancellation to an active training run."""
        self._stop_event.set()
        logger.info("ModelTrainer cancellation requested.")

    def reset_stop(self) -> None:
        """Reset cancellation flag before starting a new training run."""
        self._stop_event.clear()

    @staticmethod
    def _cleanup_memory() -> None:
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def resolve_base_model(self, base_model: str = "yolov8n.pt") -> str:
        """Resolve base model weights locally before Ultralytics attempts any download.

        Cleans up corrupt/partial (<1 MB) yolov8n.pt files that cause HTTP 416 errors,
        prefers local MODELS_DIR / yolov8n.pt, and extracts bundled weights from
        sys._MEIPASS in frozen PyInstaller builds.
        """
        YOLOModelWrapper._cleanup_corrupt_yolov8n()

        # Also clean up corrupt yolov8n.pt in custom self.models_dir if different from MODELS_DIR
        custom_nano = self.models_dir / "yolov8n.pt"
        try:
            if (
                custom_nano.is_file()
                and custom_nano.stat().st_size < YOLOModelWrapper.MIN_VALID_YOLOV8N_BYTES
            ):
                logger.warning(
                    "Удаление повреждённого/неполного файла весов (%d байт): %s",
                    custom_nano.stat().st_size,
                    custom_nano,
                )
                custom_nano.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Не удалось удалить повреждённый файл %s: %s", custom_nano, exc)

        req = str(base_model or "yolov8n.pt").strip() or "yolov8n.pt"
        if req.lower() == "yolov8n.pt":
            if YOLOModelWrapper._is_valid_yolov8n_file(custom_nano):
                return str(custom_nano.resolve())
            local_nano = MODELS_DIR / "yolov8n.pt"
            if YOLOModelWrapper._is_valid_yolov8n_file(local_nano):
                return str(local_nano.resolve())
            bundled = YOLOModelWrapper._ensure_bundled_yolov8n()
            if bundled is not None:
                return str(bundled.resolve())
            return req

        req_path = Path(req)
        if req_path.is_file():
            return str(req_path.resolve())
        in_models = self.models_dir / req
        if in_models.is_file():
            return str(in_models.resolve())
        return req

    def train(
        self,
        data_yaml: Path | str,
        model_name: str = "stalcraft_yolov8n",
        base_model: str = "yolov8n.pt",
        epochs: int = 50,
        batch: int = 4,
        imgsz: int = 640,
        workers: int = 0,
        device: str = "auto",
        patience: int = 15,
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> Path:
        """Run YOLOv8 fine-tuning and copy the resulting weights into MODELS_DIR."""
        self.reset_stop()
        data_path = Path(data_yaml)
        if not data_path.is_file():
            raise FileNotFoundError(f"data.yaml не найден: {data_path}")

        safe_batch = max(2, min(8, int(batch)))
        safe_epochs = max(1, int(epochs))
        safe_imgsz = max(320, int(imgsz))
        safe_workers = 0 if getattr(sys, "frozen", False) else max(0, int(workers))
        clean_name = _sanitize_slug(
            model_name.removesuffix(".pt"), fallback="stalcraft_yolov8n"
        )

        self._cleanup_memory()

        try:
            import torch
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "Не установлены зависимости torch / ultralytics. "
                "Установите их согласно README.md."
            ) from exc

        resolved_base_model = self.resolve_base_model(base_model)

        cuda_available = torch.cuda.is_available()
        if device == "auto":
            resolved_device: str | int = 0 if cuda_available else "cpu"
        elif device.lower() == "cpu":
            resolved_device = "cpu"
        else:
            resolved_device = device

        use_amp = resolved_device != "cpu" and cuda_available

        if progress_callback:
            dev_label = (
                f"CUDA ({torch.cuda.get_device_name(0)})"
                if resolved_device != "cpu" and cuda_available
                else "CPU"
            )
            progress_callback(
                0,
                safe_epochs,
                f"Инициализация {resolved_base_model} | device={dev_label}, batch={safe_batch}, "
                f"imgsz={safe_imgsz}, workers={safe_workers}, amp={use_amp}, cache=False",
            )

        runs_project = self.models_dir / "runs"
        runs_project.mkdir(parents=True, exist_ok=True)
        run_name = f"{clean_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        model = YOLO(resolved_base_model)

        def _on_train_batch_end(trainer: Any) -> None:
            if self._stop_event.is_set():
                trainer.stop = True
                raise TrainingCancelledError("Обучение остановлено пользователем.")

        def _on_train_epoch_end(trainer: Any) -> None:
            current_epoch = int(getattr(trainer, "epoch", 0)) + 1
            total_ep = int(getattr(trainer, "epochs", safe_epochs))
            metrics_str = ""
            loss_items = getattr(trainer, "tloss", None)
            if loss_items is not None:
                try:
                    if hasattr(loss_items, "tolist"):
                        vals = loss_items.tolist()
                        if isinstance(vals, list):
                            metrics_str = " | loss: " + ", ".join(
                                f"{float(v):.4f}" for v in vals[:3]
                            )
                        else:
                            metrics_str = f" | loss: {float(vals):.4f}"
                except Exception:
                    pass
            msg = f"Эпоха {current_epoch}/{total_ep} завершена{metrics_str}"
            if progress_callback:
                progress_callback(current_epoch, total_ep, msg)
            if self._stop_event.is_set():
                trainer.stop = True
                raise TrainingCancelledError("Обучение остановлено пользователем.")

        model.add_callback("on_train_batch_end", _on_train_batch_end)
        model.add_callback("on_train_epoch_end", _on_train_epoch_end)

        try:
            model.train(
                data=str(data_path.resolve()),
                epochs=safe_epochs,
                imgsz=safe_imgsz,
                batch=safe_batch,
                workers=safe_workers,
                cache=False,
                amp=use_amp,
                cos_lr=True,
                patience=patience,
                plots=False,
                device=resolved_device,
                project=str(runs_project.resolve()),
                name=run_name,
                exist_ok=True,
                verbose=False,
            )

            save_dir = Path(getattr(model.trainer, "save_dir", runs_project / run_name))
            weights_dir = save_dir / "weights"
            best_pt = weights_dir / "best.pt"
            last_pt = weights_dir / "last.pt"

            source_weights: Path | None = None
            if best_pt.is_file():
                source_weights = best_pt
            elif last_pt.is_file():
                source_weights = last_pt

            if source_weights is None:
                raise RuntimeError(
                    f"Обучение завершилось, но файлы весов не найдены в {weights_dir}"
                )

            output_path = self.models_dir / f"{clean_name}.pt"
            shutil.copy2(source_weights, output_path)
            logger.info("Saved trained model weights to %s", output_path)
            if progress_callback:
                progress_callback(
                    safe_epochs,
                    safe_epochs,
                    f"Готово! Веса сохранены: {output_path.name}",
                )
            return output_path
        finally:
            del model
            self._cleanup_memory()


class AnnotationCanvas(QWidget):
    """Interactive screenshot viewer and YOLO bounding-box editor."""

    annotations_changed = Signal(int)
    box_selected = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(480, 320)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._pixmap: QPixmap | None = None
        self._image_rect: QRectF = QRectF()
        self._boxes: list[tuple[int, float, float, float, float]] = []
        self._history: list[list[tuple[int, float, float, float, float]]] = []
        self._selected_index: int = -1

        self._current_class_id: int = 0
        # class_id -> (class_id_str, display_name, (r, g, b))
        self._class_meta: dict[int, tuple[str, str, tuple[int, int, int]]] = {
            0: ("enemy", "Противник", ENEMY_COLOR_RGB)
        }

        self._dragging: bool = False
        self._drag_start: QPointF = QPointF()
        self._drag_end: QPointF = QPointF()
        self._placeholder_font = QFont("Segoe UI", 12)
        self._label_font = QFont("Segoe UI", 9, QFont.Weight.Bold)

    def set_class_metadata(
        self, classes: list[tuple[int, str, str, tuple[int, int, int]]]
    ) -> None:
        """Update class labels and colors rendered on boxes."""
        self._class_meta = {
            cls_id: (cls_slug, disp_name, color_rgb)
            for cls_id, cls_slug, disp_name, color_rgb in classes
        }
        self.update()

    def set_current_class(self, class_id: int) -> None:
        self._current_class_id = max(0, int(class_id))

    def set_image(
        self,
        image_path: Path | None,
        boxes: list[tuple[int, float, float, float, float]] | None = None,
    ) -> None:
        """Load a screenshot and its normalized YOLO annotations."""
        self._history.clear()
        self._selected_index = -1
        self._dragging = False

        if image_path is None:
            self._pixmap = None
            self._boxes = []
            self._image_rect = QRectF()
            self.annotations_changed.emit(0)
            self.update()
            return

        bgr = _read_image_unicode(Path(image_path))
        if bgr is None:
            self._pixmap = None
            self._boxes = []
            self._image_rect = QRectF()
            self.annotations_changed.emit(0)
            self.update()
            return

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(
            rgb.data, w, h, ch * w, QImage.Format.Format_RGB888
        ).copy()
        self._pixmap = QPixmap.fromImage(qimg)
        self._boxes = list(boxes) if boxes else []
        self.annotations_changed.emit(len(self._boxes))
        self.update()

    def get_boxes(self) -> list[tuple[int, float, float, float, float]]:
        return list(self._boxes)

    def _push_history(self) -> None:
        self._history.append(list(self._boxes))
        if len(self._history) > 50:
            self._history.pop(0)

    def undo(self) -> bool:
        if not self._history:
            return False
        self._boxes = self._history.pop()
        self._selected_index = -1
        self.annotations_changed.emit(len(self._boxes))
        self.box_selected.emit(-1)
        self.update()
        return True

    def clear_boxes(self) -> None:
        if not self._boxes:
            return
        self._push_history()
        self._boxes.clear()
        self._selected_index = -1
        self.annotations_changed.emit(0)
        self.box_selected.emit(-1)
        self.update()

    def delete_selected_box(self) -> bool:
        if 0 <= self._selected_index < len(self._boxes):
            self._push_history()
            self._boxes.pop(self._selected_index)
            self._selected_index = -1
            self.annotations_changed.emit(len(self._boxes))
            self.box_selected.emit(-1)
            self.update()
            return True
        return False

    def _compute_image_rect(self) -> QRectF:
        if self._pixmap is None or self._pixmap.isNull():
            return QRectF()
        pw = float(self._pixmap.width())
        ph = float(self._pixmap.height())
        ww = max(1.0, float(self.width()) - 16.0)
        wh = max(1.0, float(self.height()) - 16.0)
        scale = min(ww / pw, wh / ph)
        dw = pw * scale
        dh = ph * scale
        x = (self.width() - dw) / 2.0
        y = (self.height() - dh) / 2.0
        return QRectF(x, y, dw, dh)

    def _box_to_widget_rect(
        self, box: tuple[int, float, float, float, float]
    ) -> QRectF:
        _, cx, cy, w, h = box
        ir = self._image_rect
        bx = ir.x() + (cx - w / 2.0) * ir.width()
        by = ir.y() + (cy - h / 2.0) * ir.height()
        bw = w * ir.width()
        bh = h * ir.height()
        return QRectF(bx, by, bw, bh)

    def _clamp_to_image(self, pt: QPointF) -> QPointF:
        ir = self._image_rect
        x = min(max(pt.x(), ir.left()), ir.right())
        y = min(max(pt.y(), ir.top()), ir.bottom())
        return QPointF(x, y)

    def _hit_test_box(self, pt: QPointF) -> int:
        # Reverse order so top-most (most recently drawn) box wins.
        for idx in range(len(self._boxes) - 1, -1, -1):
            rect = self._box_to_widget_rect(self._boxes[idx])
            if rect.contains(pt):
                return idx
        return -1

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._pixmap is None or self._image_rect.isEmpty():
            return

        pos = event.position()
        if event.button() == Qt.MouseButton.RightButton:
            hit = self._hit_test_box(pos)
            if hit >= 0:
                self._push_history()
                self._boxes.pop(hit)
                if self._selected_index == hit:
                    self._selected_index = -1
                elif self._selected_index > hit:
                    self._selected_index -= 1
                self.annotations_changed.emit(len(self._boxes))
                self.box_selected.emit(self._selected_index)
                self.update()
            return

        if event.button() == Qt.MouseButton.LeftButton:
            if not self._image_rect.contains(pos):
                return
            self._dragging = True
            clamped = self._clamp_to_image(pos)
            self._drag_start = clamped
            self._drag_end = clamped
            self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging and not self._image_rect.isEmpty():
            self._drag_end = self._clamp_to_image(event.position())
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton or not self._dragging:
            return
        self._dragging = False
        self._drag_end = self._clamp_to_image(event.position())

        x1 = min(self._drag_start.x(), self._drag_end.x())
        y1 = min(self._drag_start.y(), self._drag_end.y())
        x2 = max(self._drag_start.x(), self._drag_end.x())
        y2 = max(self._drag_start.y(), self._drag_end.y())
        rw = x2 - x1
        rh = y2 - y1

        if rw < 6.0 or rh < 6.0:
            # Treat short click as selection toggle.
            hit = self._hit_test_box(event.position())
            self._selected_index = hit
            self.box_selected.emit(hit)
            self.update()
            return

        ir = self._image_rect
        if ir.width() <= 0 or ir.height() <= 0:
            return

        cx = ((x1 + x2) / 2.0 - ir.x()) / ir.width()
        cy = ((y1 + y2) / 2.0 - ir.y()) / ir.height()
        nw = rw / ir.width()
        nh = rh / ir.height()

        cx = min(max(cx, 0.0), 1.0)
        cy = min(max(cy, 0.0), 1.0)
        nw = min(max(nw, 1e-4), 1.0)
        nh = min(max(nh, 1e-4), 1.0)

        self._push_history()
        self._boxes.append((self._current_class_id, cx, cy, nw, nh))
        self._selected_index = len(self._boxes) - 1
        self.annotations_changed.emit(len(self._boxes))
        self.box_selected.emit(self._selected_index)
        self.update()

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            if self.delete_selected_box():
                return
        super().keyPressEvent(event)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#090d12"))

        if self._pixmap is None or self._pixmap.isNull():
            painter.setPen(QColor("#8b949e"))
            painter.setFont(self._placeholder_font)
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "Выберите скриншот слева или добавьте новые изображения\n"
                "ЛКМ + перетаскивание: нарисовать рамку | ПКМ по рамке: удалить",
            )
            return

        self._image_rect = self._compute_image_rect()
        painter.drawPixmap(self._image_rect.toRect(), self._pixmap)

        painter.setFont(self._label_font)
        fm = painter.fontMetrics()

        for idx, box in enumerate(self._boxes):
            cls_id = box[0]
            _, disp_name, rgb = self._class_meta.get(
                cls_id, (f"class_{cls_id}", f"Класс {cls_id}", (56, 189, 248))
            )
            color = QColor(rgb[0], rgb[1], rgb[2])
            rect = self._box_to_widget_rect(box)

            fill_color = QColor(rgb[0], rgb[1], rgb[2], 45 if idx == self._selected_index else 24)
            painter.fillRect(rect, fill_color)

            pen = QPen(color, 3 if idx == self._selected_index else 2)
            if idx == self._selected_index:
                pen.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawRect(rect)

            tag_text = f"{disp_name}"
            tw = fm.horizontalAdvance(tag_text) + 10
            th = fm.height() + 4
            tag_y = max(self._image_rect.top(), rect.top() - th)
            tag_rect = QRectF(rect.left(), tag_y, tw, th)
            painter.fillRect(tag_rect, QColor(rgb[0], rgb[1], rgb[2], 215))
            painter.setPen(QColor("#0d1117"))
            painter.drawText(
                tag_rect, Qt.AlignmentFlag.AlignCenter, tag_text
            )

        if self._dragging:
            _, _, rgb = self._class_meta.get(
                self._current_class_id, ("enemy", "Противник", ENEMY_COLOR_RGB)
            )
            preview_rect = QRectF(self._drag_start, self._drag_end).normalized()
            pen = QPen(QColor(rgb[0], rgb[1], rgb[2]), 2, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.fillRect(
                preview_rect, QColor(rgb[0], rgb[1], rgb[2], 40)
            )
            painter.drawRect(preview_rect)


class AddArtifactDialog(QDialog):
    """Modal dialog for registering a new custom artifact class."""

    def __init__(
        self, registry: ArtifactRegistry, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.registry = registry
        self.created_artifact: dict[str, Any] | None = None
        self._color: QColor = QColor(56, 189, 248)

        self.setWindowTitle("Добавить новый вид артефакта")
        self.setMinimumWidth(380)
        self.setStyleSheet(STUDIO_QSS)

        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.id_edit = QLineEdit()
        self.id_edit.setPlaceholderText("Например: prism или golden_gravi")
        form.addRow("ID класса (латиница):", self.id_edit)

        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Например: Призма")
        form.addRow("Название (отображаемое):", self.name_edit)

        color_row = QHBoxLayout()
        self.color_preview = QLabel("  ")
        self.color_preview.setFixedSize(36, 26)
        self._update_color_preview()
        self.color_btn = QPushButton("Выбрать цвет...")
        self.color_btn.clicked.connect(self._pick_color)
        color_row.addWidget(self.color_preview)
        color_row.addWidget(self.color_btn)
        color_row.addStretch()
        form.addRow("Цвет рамки:", color_row)

        layout.addLayout(form)

        hint = QLabel(
            "Новый артефакт сохраняется в реестр и сразу становится доступен\n"
            "для разметки, обучения нейросети и распознавания."
        )
        hint.setObjectName("hintLabel")
        layout.addWidget(hint)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        cancel_btn = QPushButton("Отмена")
        cancel_btn.clicked.connect(self.reject)
        save_btn = QPushButton("Добавить")
        save_btn.setObjectName("successBtn")
        save_btn.clicked.connect(self._on_save)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(save_btn)
        layout.addLayout(btn_row)

    def _update_color_preview(self) -> None:
        self.color_preview.setStyleSheet(
            f"background-color: {self._color.name()}; "
            "border: 1px solid #e6edf3; border-radius: 4px;"
        )

    def _pick_color(self) -> None:
        chosen = QColorDialog.getColor(self._color, self, "Цвет рамки артефакта")
        if chosen.isValid():
            self._color = chosen
            self._update_color_preview()

    def _on_save(self) -> None:
        raw_id = self.id_edit.text().strip()
        disp_name = self.name_edit.text().strip()
        clean_id = _sanitize_slug(raw_id, fallback="")

        if not clean_id or clean_id == "enemy":
            QMessageBox.warning(
                self,
                "Некорректный ID",
                "Введите корректный латинский ID класса (например: prism, gold_fish).\n"
                "Идентификатор 'enemy' зарезервирован.",
            )
            return
        if not disp_name:
            QMessageBox.warning(
                self, "Нет названия", "Введите отображаемое название артефакта."
            )
            return

        rgb = (self._color.red(), self._color.green(), self._color.blue())
        try:
            self.created_artifact = self.registry.add_artifact(
                class_id=clean_id, display_name=disp_name, color=rgb
            )
        except Exception as exc:
            QMessageBox.critical(
                self, "Ошибка сохранения", f"Не удалось добавить артефакт:\n{exc}"
            )
            return
        self.accept()


class TrainingWorker(QThread):
    """Background QThread running ModelTrainer.train without blocking GUI."""

    progress = Signal(int, int, str)
    log_message = Signal(str)
    finished_ok = Signal(str)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        trainer: ModelTrainer,
        data_yaml: Path,
        model_name: str,
        base_model: str,
        epochs: int,
        batch: int,
        imgsz: int,
        workers: int,
        device: str = "auto",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.trainer = trainer
        self.data_yaml = Path(data_yaml)
        self.model_name = model_name
        self.base_model = base_model
        self.epochs = epochs
        self.batch = batch
        self.imgsz = imgsz
        self.workers = workers
        self.device = device

    def request_stop(self) -> None:
        self.trainer.request_stop()

    def run(self) -> None:
        def _cb(epoch: int, total: int, message: str) -> None:
            self.progress.emit(epoch, total, message)
            self.log_message.emit(message)

        try:
            saved_path = self.trainer.train(
                data_yaml=self.data_yaml,
                model_name=self.model_name,
                base_model=self.base_model,
                epochs=self.epochs,
                batch=self.batch,
                imgsz=self.imgsz,
                workers=self.workers,
                device=self.device,
                progress_callback=_cb,
            )
            self.finished_ok.emit(str(saved_path))
        except TrainingCancelledError:
            self.log_message.emit("Обучение остановлено пользователем.")
            self.cancelled.emit()
        except Exception as exc:
            logger.exception("Training failed")
            self.log_message.emit(f"ОШИБКА: {exc}")
            self.failed.emit(str(exc))


class TrainingStudioDialog(QDialog):
    """Dark tactical PySide6 Training Studio for dataset annotation & YOLOv8 training."""

    model_trained = Signal(str)
    artifacts_updated = Signal()

    def __init__(
        self,
        config: AppConfig | None = None,
        registry: ArtifactRegistry | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        ensure_directories()
        self.config = config if config is not None else AppConfig.load()
        self.registry = registry if registry is not None else ArtifactRegistry()
        self.dataset_manager = DatasetManager(registry=self.registry)
        self.trainer = ModelTrainer()
        self.screen_capture = ScreenCapture(
            monitor_index=self.config.monitor_index,
            max_width=self.config.max_capture_width,
            max_height=self.config.max_capture_height,
        )

        self._current_image_path: Path | None = None
        self._annotations_cache: dict[Path, list[tuple[int, float, float, float, float]]] = {}
        self._last_data_yaml: Path | None = (
            self.dataset_manager.data_yaml_path
            if self.dataset_manager.data_yaml_path.is_file()
            else None
        )
        self._worker: TrainingWorker | None = None

        self.setWindowTitle("STALCRAFT X — Студия обучения нейросети (YOLOv8n)")
        self.resize(1360, 820)
        self.setStyleSheet(STUDIO_QSS)

        self._build_ui()
        self._refresh_class_selector()
        self._refresh_image_list()
        self._refresh_stats()

        undo_shortcut = QShortcut(QKeySequence.StandardKey.Undo, self)
        undo_shortcut.activated.connect(self._on_undo)

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(10, 10, 10, 10)
        root_layout.setSpacing(8)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        root_layout.addWidget(splitter, stretch=1)

        # ---- LEFT PANEL: Dataset Images & Stats ----
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 4, 0)

        images_group = QGroupBox("Скриншоты датасета")
        images_v = QVBoxLayout(images_group)

        self.add_images_btn = QPushButton("Добавить скриншоты...")
        self.add_images_btn.setObjectName("primaryBtn")
        self.add_images_btn.clicked.connect(self._on_add_images)

        self.capture_screen_btn = QPushButton("Снять скриншот экрана")
        self.capture_screen_btn.setObjectName("accentBtn")
        self.capture_screen_btn.clicked.connect(self._on_capture_screen)

        self.delete_image_btn = QPushButton("Удалить изображение")
        self.delete_image_btn.setObjectName("dangerBtn")
        self.delete_image_btn.clicked.connect(self._on_delete_image)

        self.image_list = QListWidget()
        self.image_list.currentItemChanged.connect(self._on_image_selected)

        images_v.addWidget(self.add_images_btn)
        images_v.addWidget(self.capture_screen_btn)
        images_v.addWidget(self.image_list, stretch=1)
        images_v.addWidget(self.delete_image_btn)
        left_layout.addWidget(images_group, stretch=1)

        stats_group = QGroupBox("Статистика датасета")
        stats_v = QVBoxLayout(stats_group)
        self.stats_label = QLabel()
        self.stats_label.setObjectName("statsLabel")
        self.stats_label.setWordWrap(True)
        stats_v.addWidget(self.stats_label)
        left_layout.addWidget(stats_group)

        splitter.addWidget(left_widget)

        # ---- CENTER PANEL: Annotation Toolbar + Canvas ----
        center_widget = QWidget()
        center_layout = QVBoxLayout(center_widget)
        center_layout.setContentsMargins(4, 0, 4, 0)

        toolbar = QHBoxLayout()
        toolbar.addWidget(QLabel("Класс:"))

        self.class_combo = QComboBox()
        self.class_combo.setMinimumWidth(210)
        self.class_combo.currentIndexChanged.connect(self._on_class_changed)
        toolbar.addWidget(self.class_combo)

        self.add_artifact_btn = QPushButton("+ Новый артефакт")
        self.add_artifact_btn.setObjectName("accentBtn")
        self.add_artifact_btn.clicked.connect(self._on_add_artifact)
        toolbar.addWidget(self.add_artifact_btn)

        toolbar.addStretch()

        self.undo_btn = QPushButton("Отменить")
        self.undo_btn.clicked.connect(self._on_undo)
        toolbar.addWidget(self.undo_btn)

        self.del_box_btn = QPushButton("Удалить рамку")
        self.del_box_btn.clicked.connect(self._on_delete_selected_box)
        toolbar.addWidget(self.del_box_btn)

        self.clear_boxes_btn = QPushButton("Очистить всё")
        self.clear_boxes_btn.clicked.connect(self._on_clear_boxes)
        toolbar.addWidget(self.clear_boxes_btn)

        self.save_ann_btn = QPushButton("Сохранить разметку")
        self.save_ann_btn.setObjectName("successBtn")
        self.save_ann_btn.clicked.connect(self._on_save_annotations)
        toolbar.addWidget(self.save_ann_btn)

        center_layout.addLayout(toolbar)

        self.canvas = AnnotationCanvas()
        self.canvas.annotations_changed.connect(self._on_canvas_changed)
        center_layout.addWidget(self.canvas, stretch=1)

        canvas_hint = QLabel(
            "ЛКМ + перетаскивание — новая рамка | Клик — выделить рамку | "
            "ПКМ по рамке или Delete — удалить | Ctrl+Z — отменить"
        )
        canvas_hint.setObjectName("hintLabel")
        center_layout.addWidget(canvas_hint)

        splitter.addWidget(center_widget)

        # ---- RIGHT PANEL: Split + Training Controls + Logs ----
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(4, 0, 0, 0)

        split_group = QGroupBox("1. Подготовка датасета (Train / Val)")
        split_layout = QVBoxLayout(split_group)
        split_row = QHBoxLayout()
        split_row.addWidget(QLabel("Доля Val:"))
        self.val_ratio_spin = QDoubleSpinBox()
        self.val_ratio_spin.setRange(0.05, 0.50)
        self.val_ratio_spin.setSingleStep(0.05)
        self.val_ratio_spin.setDecimals(2)
        self.val_ratio_spin.setValue(self.config.val_split_ratio)
        split_row.addWidget(self.val_ratio_spin)
        split_layout.addLayout(split_row)

        self.split_btn = QPushButton("Разделить датасет")
        self.split_btn.setObjectName("primaryBtn")
        self.split_btn.clicked.connect(self._on_split_dataset)
        split_layout.addWidget(self.split_btn)

        self.split_status_label = QLabel(
            f"data.yaml готов: {self._last_data_yaml.name}"
            if self._last_data_yaml
            else "Датасет ещё не разделён."
        )
        self.split_status_label.setObjectName("hintLabel")
        self.split_status_label.setWordWrap(True)
        split_layout.addWidget(self.split_status_label)
        right_layout.addWidget(split_group)

        train_group = QGroupBox("2. Обучение YOLOv8n (RTX 3050 / 8 GB RAM)")
        train_form = QFormLayout(train_group)

        base_row = QHBoxLayout()
        self.base_model_edit = QLineEdit("yolov8n.pt")
        browse_base_btn = QPushButton("...")
        browse_base_btn.setFixedWidth(34)
        browse_base_btn.clicked.connect(self._on_browse_base_model)
        base_row.addWidget(self.base_model_edit)
        base_row.addWidget(browse_base_btn)
        train_form.addRow("Базовая модель:", base_row)

        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(1, 300)
        self.epochs_spin.setValue(self.config.train_epochs)
        train_form.addRow("Эпохи:", self.epochs_spin)

        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(2, 8)
        self.batch_spin.setValue(max(2, min(8, self.config.train_batch_size)))
        self.batch_spin.setToolTip(
            "Оптимально 4 для RTX 3050 8 GB VRAM и 8 GB системной RAM"
        )
        train_form.addRow("Batch size (2–8):", self.batch_spin)

        self.imgsz_combo = QComboBox()
        self.imgsz_combo.addItems(["480", "512", "640"])
        idx = self.imgsz_combo.findText(str(self.config.train_imgsz))
        self.imgsz_combo.setCurrentIndex(idx if idx >= 0 else 2)
        train_form.addRow("Размер кадра:", self.imgsz_combo)

        self.model_name_edit = QLineEdit("stalcraft_yolov8n")
        train_form.addRow("Имя модели (.pt):", self.model_name_edit)

        opt_hint = QLabel("Оптимизации: workers=0, cache=False, FP16 AMP, cos_lr")
        opt_hint.setObjectName("hintLabel")
        opt_hint.setWordWrap(True)
        train_form.addRow(opt_hint)

        btn_row = QHBoxLayout()
        self.start_train_btn = QPushButton("Начать обучение")
        self.start_train_btn.setObjectName("successBtn")
        self.start_train_btn.clicked.connect(self._on_start_training)

        self.stop_train_btn = QPushButton("Остановить")
        self.stop_train_btn.setObjectName("dangerBtn")
        self.stop_train_btn.setEnabled(False)
        self.stop_train_btn.clicked.connect(self._on_stop_training)

        btn_row.addWidget(self.start_train_btn)
        btn_row.addWidget(self.stop_train_btn)
        train_form.addRow(btn_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Ожидание запуска")
        train_form.addRow(self.progress_bar)

        right_layout.addWidget(train_group)

        log_group = QGroupBox("Журнал обучения")
        log_v = QVBoxLayout(log_group)
        self.log_console = QPlainTextEdit()
        self.log_console.setReadOnly(True)
        self.log_console.setFont(QFont("Consolas", 9))
        log_v.addWidget(self.log_console)
        right_layout.addWidget(log_group, stretch=1)

        splitter.addWidget(right_widget)
        splitter.setSizes([270, 740, 350])

    def _make_color_icon(self, rgb: tuple[int, int, int]) -> QIcon:
        pix = QPixmap(14, 14)
        pix.fill(QColor(rgb[0], rgb[1], rgb[2]))
        return QIcon(pix)

    def _refresh_class_selector(self) -> None:
        current_data = self.class_combo.currentData()
        self.class_combo.blockSignals(True)
        self.class_combo.clear()

        class_meta: list[tuple[int, str, str, tuple[int, int, int]]] = [
            (0, "enemy", "Противник", ENEMY_COLOR_RGB)
        ]
        self.class_combo.addItem(
            self._make_color_icon(ENEMY_COLOR_RGB), "0: Противник (enemy)", 0
        )

        for offset, item in enumerate(self.registry.list_classes(), start=1):
            cls_slug = str(item["id"])
            disp_name = str(item["name"])
            color = self.registry.get_color(cls_slug)
            class_meta.append((offset, cls_slug, disp_name, color))
            self.class_combo.addItem(
                self._make_color_icon(color),
                f"{offset}: {disp_name} ({cls_slug})",
                offset,
            )

        self.canvas.set_class_metadata(class_meta)

        if current_data is not None:
            idx = self.class_combo.findData(current_data)
            if idx >= 0:
                self.class_combo.setCurrentIndex(idx)
        self.class_combo.blockSignals(False)
        self._on_class_changed(self.class_combo.currentIndex())

    def _refresh_image_list(self, select_path: Path | None = None) -> None:
        target = select_path or self._current_image_path
        self.image_list.blockSignals(True)
        self.image_list.clear()
        self._annotations_cache.clear()

        selected_row = -1
        for row, img_path in enumerate(self.dataset_manager.list_images()):
            boxes = self.dataset_manager.load_annotations(img_path)
            self._annotations_cache[img_path] = boxes
            box_count = len(boxes)
            badge = f"[{box_count}]" if box_count > 0 else "[—]"
            item = QListWidgetItem(f"{badge} {img_path.name}")
            item.setData(Qt.ItemDataRole.UserRole, str(img_path))
            self.image_list.addItem(item)
            if target is not None and img_path == target:
                selected_row = row

        self.image_list.blockSignals(False)
        if selected_row >= 0:
            self.image_list.setCurrentRow(selected_row)
        elif self.image_list.count() > 0:
            self.image_list.setCurrentRow(0)
        else:
            self._current_image_path = None
            self.canvas.set_image(None)

    def _refresh_stats(self) -> None:
        class_names = self.registry.all_yolo_class_names()
        annotated_images = 0
        total_boxes = 0
        class_counts: dict[str, int] = {}

        for boxes in self._annotations_cache.values():
            if boxes:
                annotated_images += 1
                total_boxes += len(boxes)
                for cls_id, *_ in boxes:
                    if 0 <= cls_id < len(class_names):
                        cls_key = class_names[cls_id]
                    else:
                        cls_key = f"class_{cls_id}"
                    class_counts[cls_key] = class_counts.get(cls_key, 0) + 1

        lines = [
            f"Всего скриншотов: {len(self._annotations_cache)}",
            f"Размечено: {annotated_images}",
            f"Всего рамок: {total_boxes}",
        ]
        if class_counts:
            top_items = sorted(class_counts.items(), key=lambda kv: kv[1], reverse=True)[:6]
            breakdown = ", ".join(f"{k}: {v}" for k, v in top_items)
            lines.append(f"Классы: {breakdown}")
        self.stats_label.setText("\n".join(lines))

    def _save_current_image_annotations(self) -> None:
        if self._current_image_path is None:
            return
        boxes = self.canvas.get_boxes()
        self.dataset_manager.save_annotations(self._current_image_path, boxes)
        self._annotations_cache[self._current_image_path] = list(boxes)
        # Update badge on current item without resetting selection.
        cur_item = self.image_list.currentItem()
        if cur_item is not None:
            badge = f"[{len(boxes)}]" if boxes else "[—]"
            cur_item.setText(f"{badge} {self._current_image_path.name}")
        self._refresh_stats()

    def _append_log(self, text: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_console.appendPlainText(f"[{ts}] {text}")

    # ---- Slots ----

    def _on_class_changed(self, _index: int) -> None:
        cls_id = self.class_combo.currentData()
        if cls_id is not None:
            self.canvas.set_current_class(int(cls_id))

    def _on_image_selected(
        self, current: QListWidgetItem | None, _previous: QListWidgetItem | None
    ) -> None:
        self._save_current_image_annotations()
        if current is None:
            self._current_image_path = None
            self.canvas.set_image(None)
            return
        path_str = current.data(Qt.ItemDataRole.UserRole)
        img_path = Path(path_str)
        self._current_image_path = img_path
        boxes = self.dataset_manager.load_annotations(img_path)
        self.canvas.set_image(img_path, boxes)

    def _on_canvas_changed(self, _count: int) -> None:
        self._save_current_image_annotations()

    def _on_add_images(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Выберите скриншоты",
            "",
            "Изображения (*.png *.jpg *.jpeg *.bmp *.webp)",
        )
        if not files:
            return
        added = self.dataset_manager.add_images(files)
        self._append_log(f"Добавлено изображений: {len(added)}")
        self._refresh_image_list(select_path=added[-1] if added else None)
        self._refresh_stats()

    def _on_capture_screen(self) -> None:
        self.hide()
        QApplication.processEvents()
        QTimer.singleShot(250, self._perform_screen_capture)

    def _perform_screen_capture(self) -> None:
        try:
            frame = self.screen_capture.grab_full_resolution()
            saved = self.dataset_manager.save_screenshot_frame(frame, prefix="screen")
            self._append_log(f"Снят скриншот экрана: {saved.name}")
            self._refresh_image_list(select_path=saved)
            self._refresh_stats()
        except Exception as exc:
            logger.exception("Screen capture failed in TrainingStudioDialog")
            QMessageBox.critical(
                self, "Ошибка захвата экрана", f"Не удалось снять скриншот:\n{exc}"
            )
        finally:
            self.show()
            self.raise_()
            self.activateWindow()

    def _on_delete_image(self) -> None:
        if self._current_image_path is None:
            return
        target = self._current_image_path
        self._current_image_path = None
        self.dataset_manager.delete_image(target)
        self._append_log(f"Удалено изображение: {target.name}")
        self._refresh_image_list()
        self._refresh_stats()

    def _on_add_artifact(self) -> None:
        dlg = AddArtifactDialog(self.registry, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.created_artifact:
            self._refresh_class_selector()
            # Select newly added artifact class.
            last_idx = self.class_combo.count() - 1
            if last_idx >= 0:
                self.class_combo.setCurrentIndex(last_idx)
            self._append_log(
                f"Добавлен новый артефакт: {dlg.created_artifact['name']} "
                f"({dlg.created_artifact['id']})"
            )
            self.artifacts_updated.emit()

    def _on_undo(self) -> None:
        self.canvas.undo()

    def _on_delete_selected_box(self) -> None:
        self.canvas.delete_selected_box()

    def _on_clear_boxes(self) -> None:
        self.canvas.clear_boxes()

    def _on_save_annotations(self) -> None:
        self._save_current_image_annotations()
        if self._current_image_path:
            self._append_log(
                f"Разметка сохранена для {self._current_image_path.name}"
            )

    def _on_split_dataset(self) -> None:
        self._save_current_image_annotations()
        try:
            train_cnt, val_cnt, yaml_path = self.dataset_manager.split_dataset(
                val_ratio=self.val_ratio_spin.value()
            )
        except Exception as exc:
            QMessageBox.warning(self, "Разделение датасета", str(exc))
            return

        self._last_data_yaml = yaml_path
        self.split_status_label.setText(
            f"Готово: train={train_cnt}, val={val_cnt}\n{yaml_path}"
        )
        self._append_log(
            f"Датасет разделён: train={train_cnt}, val={val_cnt} -> {yaml_path}"
        )

    def _on_browse_base_model(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Выберите базовые веса PyTorch (.pt)",
            str(MODELS_DIR),
            "PyTorch Weights (*.pt)",
        )
        if file_path:
            self.base_model_edit.setText(file_path)

    def _set_training_ui_state(self, running: bool) -> None:
        self.start_train_btn.setEnabled(not running)
        self.stop_train_btn.setEnabled(running)
        self.split_btn.setEnabled(not running)
        self.add_images_btn.setEnabled(not running)
        self.capture_screen_btn.setEnabled(not running)
        self.delete_image_btn.setEnabled(not running)

    def _on_start_training(self) -> None:
        self._save_current_image_annotations()
        if self._last_data_yaml is None or not self._last_data_yaml.is_file():
            try:
                train_cnt, val_cnt, yaml_path = self.dataset_manager.split_dataset(
                    val_ratio=self.val_ratio_spin.value()
                )
                self._last_data_yaml = yaml_path
                self.split_status_label.setText(
                    f"Готово: train={train_cnt}, val={val_cnt}\n{yaml_path}"
                )
                self._append_log(
                    f"Авторазделение датасета: train={train_cnt}, val={val_cnt}"
                )
            except Exception as exc:
                QMessageBox.warning(self, "Нет данных для обучения", str(exc))
                return

        epochs = self.epochs_spin.value()
        batch = self.batch_spin.value()
        imgsz = int(self.imgsz_combo.currentText())
        base_model = self.base_model_edit.text().strip() or "yolov8n.pt"
        model_name = self.model_name_edit.text().strip() or "stalcraft_yolov8n"

        self.progress_bar.setRange(0, epochs)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat(f"Эпоха 0/{epochs}")
        self._set_training_ui_state(True)
        self._append_log(
            f"Запуск обучения '{model_name}' (epochs={epochs}, batch={batch}, imgsz={imgsz})..."
        )

        self._worker = TrainingWorker(
            trainer=self.trainer,
            data_yaml=self._last_data_yaml,
            model_name=model_name,
            base_model=base_model,
            epochs=epochs,
            batch=batch,
            imgsz=imgsz,
            workers=self.config.train_workers,
            device=self.config.device,
            parent=self,
        )
        self._worker.progress.connect(self._on_train_progress)
        self._worker.log_message.connect(self._append_log)
        self._worker.finished_ok.connect(self._on_train_finished)
        self._worker.failed.connect(self._on_train_failed)
        self._worker.cancelled.connect(self._on_train_cancelled)
        self._worker.start()

    def _on_stop_training(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self.stop_train_btn.setEnabled(False)
            self._append_log("Запрос на остановку обучения...")
            self._worker.request_stop()

    def _on_train_progress(self, epoch: int, total: int, _msg: str) -> None:
        self.progress_bar.setRange(0, max(1, total))
        self.progress_bar.setValue(min(epoch, total))
        self.progress_bar.setFormat(f"Эпоха {epoch}/{total}")

    def _on_train_finished(self, weights_path: str) -> None:
        self._set_training_ui_state(False)
        self.progress_bar.setFormat("Обучение завершено")
        self._append_log(f"Обучение успешно завершено: {weights_path}")

        answer = QMessageBox.question(
            self,
            "Обучение завершено",
            f"Модель успешно обучена и сохранена:\n{weights_path}\n\n"
            "Загрузить эту модель в сканер прямо сейчас?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.model_trained.emit(weights_path)

    def _on_train_failed(self, error_msg: str) -> None:
        self._set_training_ui_state(False)
        self.progress_bar.setFormat("Ошибка обучения")
        QMessageBox.critical(
            self, "Ошибка обучения", f"Во время обучения произошла ошибка:\n{error_msg}"
        )

    def _on_train_cancelled(self) -> None:
        self._set_training_ui_state(False)
        self.progress_bar.setFormat("Остановлено")

    def closeEvent(self, event) -> None:
        self._save_current_image_annotations()
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_stop()
            self._worker.wait(5000)
        self.screen_capture.close()
        super().closeEvent(event)


def main() -> int:
    """Standalone launcher for Training Studio."""
    app = QApplication.instance()
    owns_app = app is None
    if owns_app:
        app = QApplication(sys.argv)
    dialog = TrainingStudioDialog()
    dialog.show()
    if owns_app:
        return app.exec()
    return 0


if __name__ == "__main__":
    sys.exit(main())
