"""Core configuration, data structures, artifact registry, logging, and system telemetry
for STALCRAFT X VISUAL SCANNER.

Strictly pure computer-vision architecture — operates exclusively on visible screen pixels.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import re
import subprocess
import sys
import threading
from dataclasses import asdict, dataclass, fields
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Application Metadata & Directory Paths
# ---------------------------------------------------------------------------

APP_VERSION: str = "1.0.9"
GITHUB_REPO: str = "pokemoniii/stalcraft-visual-scanner"

if getattr(sys, "frozen", False):
    BASE_DIR: Path = Path(sys.executable).resolve().parent
else:
    BASE_DIR: Path = Path(__file__).resolve().parent
MODELS_DIR: Path = BASE_DIR / "models"
DATASETS_DIR: Path = BASE_DIR / "datasets"
LOGS_DIR: Path = BASE_DIR / "logs"

DEFAULT_CONFIG_PATH: Path = BASE_DIR / "scanner_config.json"
DEFAULT_ARTIFACTS_PATH: Path = MODELS_DIR / "artifacts_registry.json"


def ensure_directories() -> None:
    """Ensure all required runtime directories exist."""
    for directory in (MODELS_DIR, DATASETS_DIR, LOGS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Default STALCRAFT: X Artifact Classes
# ---------------------------------------------------------------------------

DEFAULT_ARTIFACT_CLASSES: list[dict[str, Any]] = [
    {"id": "battery", "name": "Батарейка", "color": [0, 212, 255]},
    {"id": "crystal", "name": "Кристалл", "color": [255, 92, 51]},
    {"id": "fireball", "name": "Огненный шар", "color": [255, 128, 0]},
    {"id": "gravi", "name": "Грави", "color": [180, 140, 255]},
    {"id": "jellyfish", "name": "Медуза", "color": [102, 255, 178]},
    {"id": "kolobok", "name": "Колобок", "color": [153, 255, 51]},
    {"id": "mama_beads", "name": "Мамины бусы", "color": [255, 77, 166]},
    {"id": "meat_chunk", "name": "Ломоть мяса", "color": [220, 90, 90]},
    {"id": "moonlight", "name": "Лунный свет", "color": [120, 220, 255]},
    {"id": "night_star", "name": "Ночная звезда", "color": [255, 215, 0]},
    {"id": "shell", "name": "Пружина / Панцирь", "color": [80, 200, 120]},
    {"id": "snowflake", "name": "Снежинка", "color": [173, 240, 255]},
    {"id": "soul", "name": "Душа", "color": [100, 255, 130]},
    {"id": "sparkler", "name": "Вспышка", "color": [255, 240, 100]},
    {"id": "stone_flower", "name": "Каменный цветок", "color": [140, 180, 255]},
    {"id": "urchin", "name": "Морской ёж", "color": [255, 160, 80]},
]

ENEMY_CLASS_NAME: str = "enemy"
ENEMY_DISPLAY_NAME: str = "Враг"
ENEMY_COLOR_RGB: tuple[int, int, int] = (255, 55, 55)

_FALLBACK_PALETTE: list[tuple[int, int, int]] = [
    (0, 230, 180),
    (255, 180, 40),
    (160, 120, 255),
    (80, 210, 255),
    (255, 110, 190),
    (180, 255, 80),
    (255, 140, 90),
    (110, 170, 255),
]


# ---------------------------------------------------------------------------
# Shared Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class Detection:
    """Single object detection produced by the vision pipeline."""

    class_id: int
    class_name: str
    display_name: str
    category: str  # "enemy" or "artifact"
    confidence: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) in frame pixel coordinates
    confirmed: bool = False
    hits: int = 1
    track_id: int = -1
    source: str = "full"  # "full" or "zoom"
    timestamp: float = 0.0


@dataclass
class GPUStats:
    """Snapshot of GPU / VRAM / System RAM telemetry."""

    cuda_available: bool
    device_name: str
    vram_used_mb: float
    vram_total_mb: float
    ram_used_mb: float
    ram_total_mb: float
    gpu_util_percent: float | None = None
    temperature_c: float | None = None


@dataclass
class ScanResult:
    """Output bundle for a single processed frame."""

    frame: np.ndarray
    detections: list[Detection]
    unconfirmed_count: int = 0
    fps: float = 0.0
    inference_ms: float = 0.0
    capture_ms: float = 0.0
    timestamp: float = 0.0


@dataclass
class AppConfig:
    """Persistent application configuration optimized for RTX 3050 8 GB / 8 GB RAM."""

    model_path: str = ""
    device: str = "auto"
    use_fp16: bool = True
    imgsz: int = 512
    confidence_threshold: float = 0.35
    iou_threshold: float = 0.45
    target_fps: int = 30
    detect_enemies: bool = True
    detect_artifacts: bool = True
    enable_zoom_scan: bool = True
    zoom_factor: float = 2.0
    zoom_roi_ratio: float = 0.45
    enable_low_light_enhance: bool = False
    enable_overlay: bool = True
    min_confirm_frames: int = 1
    max_track_age: int = 4
    monitor_index: int = 1
    max_capture_width: int = 1280
    max_capture_height: int = 720
    train_batch_size: int = 4
    train_epochs: int = 50
    train_imgsz: int = 640
    train_workers: int = 0
    val_split_ratio: float = 0.2

    def validate(self) -> None:
        """Clamp and normalize all fields to safe runtime bounds."""
        self.model_path = str(self.model_path or "").strip()

        device_norm = str(self.device or "auto").strip().lower()
        if device_norm not in {"auto", "cuda", "cpu"} and not device_norm.startswith("cuda:"):
            device_norm = "auto"
        self.device = device_norm

        self.use_fp16 = bool(self.use_fp16)

        self.imgsz = self._round_stride32(self._clamp_int(self.imgsz, 320, 1280))
        self.confidence_threshold = self._clamp_float(self.confidence_threshold, 0.05, 0.99)
        self.iou_threshold = self._clamp_float(self.iou_threshold, 0.05, 0.95)
        self.target_fps = self._clamp_int(self.target_fps, 1, 144)

        self.detect_enemies = bool(self.detect_enemies)
        self.detect_artifacts = bool(self.detect_artifacts)
        self.enable_zoom_scan = bool(self.enable_zoom_scan)
        self.zoom_factor = self._clamp_float(self.zoom_factor, 1.1, 4.0)
        self.zoom_roi_ratio = self._clamp_float(self.zoom_roi_ratio, 0.15, 0.90)
        self.enable_low_light_enhance = bool(self.enable_low_light_enhance)
        self.enable_overlay = bool(self.enable_overlay)

        self.min_confirm_frames = self._clamp_int(self.min_confirm_frames, 1, 10)
        self.max_track_age = self._clamp_int(self.max_track_age, 1, 30)

        self.monitor_index = self._clamp_int(self.monitor_index, 0, 16)
        self.max_capture_width = self._clamp_int(self.max_capture_width, 320, 3840)
        self.max_capture_height = self._clamp_int(self.max_capture_height, 240, 2160)

        self.train_batch_size = self._clamp_int(self.train_batch_size, 1, 64)
        self.train_epochs = self._clamp_int(self.train_epochs, 1, 500)
        self.train_imgsz = self._round_stride32(self._clamp_int(self.train_imgsz, 320, 1280))
        self.train_workers = self._clamp_int(self.train_workers, 0, 16)
        self.val_split_ratio = self._clamp_float(self.val_split_ratio, 0.05, 0.50)

    @staticmethod
    def _clamp_int(value: Any, low: int, high: int) -> int:
        try:
            iv = int(round(float(value)))
        except (TypeError, ValueError):
            iv = low
        return max(low, min(high, iv))

    @staticmethod
    def _clamp_float(value: Any, low: float, high: float) -> float:
        try:
            fv = float(value)
        except (TypeError, ValueError):
            fv = low
        if fv != fv:  # NaN guard
            fv = low
        return max(low, min(high, fv))

    @staticmethod
    def _round_stride32(value: int) -> int:
        return max(320, int(round(value / 32.0)) * 32)

    @classmethod
    def load(cls, path: Path | str | None = None) -> AppConfig:
        """Load configuration from JSON, falling back cleanly to defaults."""
        target = Path(path) if path is not None else DEFAULT_CONFIG_PATH
        cfg = cls()
        if not target.exists():
            cfg.validate()
            return cfg

        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                valid_names = {f.name for f in fields(cls)}
                filtered = {k: v for k, v in raw.items() if k in valid_names}
                cfg = cls(**filtered)
        except Exception as exc:
            logging.getLogger("stalcraft_scanner").warning(
                "Failed to load config from %s (%s); using defaults.", target, exc
            )
            cfg = cls()

        cfg.validate()
        if (
            cfg.model_path.lower().endswith("yolov8n.pt")
            and (MODELS_DIR / "stalcraft_best.pt").is_file()
        ):
            logging.getLogger("stalcraft_scanner").info(
                "Resetting legacy model_path '%s' to auto-select stalcraft_best.pt.",
                cfg.model_path,
            )
            cfg.model_path = ""
        return cfg

    def save(self, path: Path | str | None = None) -> None:
        """Validate and atomically persist configuration to JSON."""
        self.validate()
        target = Path(path) if path is not None else DEFAULT_CONFIG_PATH
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_suffix(target.suffix + ".tmp")
        payload = json.dumps(asdict(self), indent=2, ensure_ascii=False)
        tmp_path.write_text(payload, encoding="utf-8")
        os.replace(tmp_path, target)


# ---------------------------------------------------------------------------
# Artifact Registry
# ---------------------------------------------------------------------------


def _sanitize_class_id(raw_id: str) -> str:
    """Normalize a user-provided artifact ID into a valid YOLO class identifier."""
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", str(raw_id or "").strip().lower())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned


def _normalize_rgb(color: Any, fallback_index: int = 0) -> list[int]:
    """Validate an RGB triplet and return a 3-element list of ints in [0, 255]."""
    if isinstance(color, (list, tuple)) and len(color) == 3:
        try:
            return [max(0, min(255, int(c))) for c in color]
        except (TypeError, ValueError):
            pass
    fb = _FALLBACK_PALETTE[fallback_index % len(_FALLBACK_PALETTE)]
    return [fb[0], fb[1], fb[2]]


class ArtifactRegistry:
    """Thread-safe persistent registry of STALCRAFT: X artifact classes."""

    def __init__(self, path: Path | str | None = None) -> None:
        ensure_directories()
        self._path: Path = Path(path) if path is not None else DEFAULT_ARTIFACTS_PATH
        self._lock = threading.RLock()
        self._classes: list[dict[str, Any]] = []
        self._by_id: dict[str, dict[str, Any]] = {}
        self._version: int = 0
        self.reload()

    @property
    def path(self) -> Path:
        return self._path

    @property
    def version(self) -> int:
        """Monotonic counter incremented whenever the registry contents change."""
        return self._version

    def _rebuild_index_locked(self) -> None:
        self._by_id = {str(item["id"]): item for item in self._classes}
        self._version += 1

    def reload(self) -> None:
        """Load artifact classes from disk, initializing defaults if missing or invalid."""
        with self._lock:
            if not self._path.exists():
                self._classes = copy.deepcopy(DEFAULT_ARTIFACT_CLASSES)
                self._rebuild_index_locked()
                self._save_locked()
                return

            try:
                raw = json.loads(self._path.read_text(encoding="utf-8"))
                items = raw.get("artifacts", raw) if isinstance(raw, dict) else raw
                parsed: list[dict[str, Any]] = []
                seen: set[str] = set()
                if isinstance(items, list):
                    for idx, item in enumerate(items):
                        if not isinstance(item, dict):
                            continue
                        cid = _sanitize_class_id(item.get("id", ""))
                        if not cid or cid == ENEMY_CLASS_NAME or cid in seen:
                            continue
                        name = str(item.get("name") or cid).strip()
                        color = _normalize_rgb(item.get("color"), idx)
                        parsed.append({"id": cid, "name": name, "color": color})
                        seen.add(cid)

                if parsed:
                    self._classes = parsed
                else:
                    self._classes = copy.deepcopy(DEFAULT_ARTIFACT_CLASSES)
                    self._save_locked()
            except Exception as exc:
                logging.getLogger("stalcraft_scanner").warning(
                    "Failed to load artifact registry from %s (%s); restoring defaults.",
                    self._path,
                    exc,
                )
                self._classes = copy.deepcopy(DEFAULT_ARTIFACT_CLASSES)
                self._save_locked()
            self._rebuild_index_locked()

    def _save_locked(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self._path.with_suffix(self._path.suffix + ".tmp")
        payload = json.dumps(
            {"artifacts": self._classes},
            indent=2,
            ensure_ascii=False,
        )
        tmp_path.write_text(payload, encoding="utf-8")
        os.replace(tmp_path, self._path)

    def list_classes(self) -> list[dict[str, Any]]:
        """Return a deep copy of all registered artifact definitions."""
        with self._lock:
            return copy.deepcopy(self._classes)

    def get_class_names(self) -> list[str]:
        """Return ordered list of artifact class IDs (excluding 'enemy')."""
        with self._lock:
            return [c["id"] for c in self._classes]

    def get_display_name(self, class_name: str) -> str:
        """Return human-readable display name for an enemy or artifact class."""
        if class_name == ENEMY_CLASS_NAME:
            return ENEMY_DISPLAY_NAME
        with self._lock:
            item = self._by_id.get(class_name)
            if item is not None:
                return str(item["name"])
        return class_name

    def get_color(self, class_name: str) -> tuple[int, int, int]:
        """Return RGB color tuple for an enemy or artifact class."""
        if class_name == ENEMY_CLASS_NAME:
            return ENEMY_COLOR_RGB
        with self._lock:
            item = self._by_id.get(class_name)
            if item is not None:
                c = item["color"]
                return (int(c[0]), int(c[1]), int(c[2]))
        idx = abs(hash(class_name)) % len(_FALLBACK_PALETTE)
        return _FALLBACK_PALETTE[idx]

    def add_artifact(
        self,
        class_id: str,
        display_name: str,
        color: tuple[int, int, int] | None = None,
    ) -> dict[str, Any]:
        """Add or update an artifact class and persist immediately."""
        cid = _sanitize_class_id(class_id)
        if not cid:
            raise ValueError("Artifact class_id must contain at least one alphanumeric character.")
        if cid == ENEMY_CLASS_NAME:
            raise ValueError(f"'{ENEMY_CLASS_NAME}' is a reserved class name.")

        name = str(display_name or cid).strip() or cid

        with self._lock:
            rgb = _normalize_rgb(color, len(self._classes))
            existing = self._by_id.get(cid)
            if existing is not None:
                existing["name"] = name
                if color is not None:
                    existing["color"] = rgb
                self._version += 1
                self._save_locked()
                return copy.deepcopy(existing)

            entry: dict[str, Any] = {"id": cid, "name": name, "color": rgb}
            self._classes.append(entry)
            self._by_id[cid] = entry
            self._version += 1
            self._save_locked()
            return copy.deepcopy(entry)

    def remove_artifact(self, class_id: str) -> bool:
        """Remove an artifact class by ID. Returns True if removed."""
        cid = _sanitize_class_id(class_id)
        with self._lock:
            before = len(self._classes)
            self._classes = [c for c in self._classes if c["id"] != cid]
            if len(self._classes) < before:
                self._rebuild_index_locked()
                self._save_locked()
                return True
            return False

    def all_yolo_class_names(self) -> list[str]:
        """Return complete ordered YOLO class list with 'enemy' at index 0."""
        with self._lock:
            return [ENEMY_CLASS_NAME] + [c["id"] for c in self._classes]


# ---------------------------------------------------------------------------
# Logging Setup
# ---------------------------------------------------------------------------

_LOG_LOCK = threading.Lock()


def setup_logging(
    name: str = "stalcraft_scanner",
    level: int = logging.INFO,
) -> logging.Logger:
    """Configure an idempotent rotating file + console logger."""
    ensure_directories()
    with _LOG_LOCK:
        logger = logging.getLogger(name)
        logger.setLevel(level)
        logger.propagate = False

        if not getattr(logger, "_stalcraft_configured", False):
            formatter = logging.Formatter(
                fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )

            log_file = LOGS_DIR / "scanner.log"
            try:
                file_handler = RotatingFileHandler(
                    log_file,
                    maxBytes=5 * 1024 * 1024,
                    backupCount=3,
                    encoding="utf-8",
                )
                file_handler.setLevel(level)
                file_handler.setFormatter(formatter)
                logger.addHandler(file_handler)
            except OSError:
                # Fallback gracefully if log file is locked or unwritable
                pass

            console_handler = logging.StreamHandler(stream=sys.stdout)
            console_handler.setLevel(level)
            console_handler.setFormatter(formatter)
            logger.addHandler(console_handler)

            setattr(logger, "_stalcraft_configured", True)
        else:
            for handler in logger.handlers:
                handler.setLevel(level)

        return logger


# ---------------------------------------------------------------------------
# GPU / System Telemetry
# ---------------------------------------------------------------------------

_NVML_LOCK = threading.Lock()
_NVML_STATE: str = "uninitialized"  # "uninitialized" | "ready" | "unavailable"
_NVML_MODULE: Any = None


def _try_nvml_stats() -> tuple[str, float, float, float | None, float | None] | None:
    """Query GPU metrics via pynvml (nvidia-ml-py) if available."""
    global _NVML_STATE, _NVML_MODULE

    with _NVML_LOCK:
        if _NVML_STATE == "unavailable":
            return None
        if _NVML_STATE == "uninitialized":
            try:
                import pynvml  # type: ignore[import-not-found]

                pynvml.nvmlInit()
                _NVML_MODULE = pynvml
                _NVML_STATE = "ready"
            except Exception:
                _NVML_STATE = "unavailable"
                return None

        pynvml = _NVML_MODULE

    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        raw_name = pynvml.nvmlDeviceGetName(handle)
        device_name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        vram_used_mb = float(mem.used) / (1024.0 * 1024.0)
        vram_total_mb = float(mem.total) / (1024.0 * 1024.0)

        gpu_util: float | None = None
        try:
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            gpu_util = float(util.gpu)
        except Exception:
            gpu_util = None

        temp_c: float | None = None
        try:
            temp_c = float(
                pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            )
        except Exception:
            temp_c = None

        return (device_name, vram_used_mb, vram_total_mb, gpu_util, temp_c)
    except Exception:
        return None


def _try_nvidia_smi_stats() -> tuple[str, float, float, float | None, float | None] | None:
    """Fallback telemetry query via nvidia-smi without spawning a console window."""
    try:
        kwargs: dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "timeout": 1.5,
            "check": False,
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            **kwargs,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None

        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 5:
            return None

        name = parts[0]
        used = float(parts[1])
        total = float(parts[2])
        util = float(parts[3]) if parts[3] not in {"", "N/A", "[N/A]"} else None
        temp = float(parts[4]) if parts[4] not in {"", "N/A", "[N/A]"} else None
        return (name, used, total, util, temp)
    except Exception:
        return None


def get_system_stats() -> GPUStats:
    """Collect CUDA VRAM, GPU utilization/temperature, and host RAM statistics.

    Designed to never raise even when PyTorch, pynvml, nvidia-smi, or psutil are absent.
    """
    ram_used_mb = 0.0
    ram_total_mb = 0.0
    try:
        import psutil  # type: ignore[import-not-found]

        vm = psutil.virtual_memory()
        ram_used_mb = float(vm.used) / (1024.0 * 1024.0)
        ram_total_mb = float(vm.total) / (1024.0 * 1024.0)
    except Exception:
        pass

    cuda_available = False
    device_name = "CPU"
    vram_used_mb = 0.0
    vram_total_mb = 0.0
    gpu_util_percent: float | None = None
    temperature_c: float | None = None

    try:
        import torch  # type: ignore[import-not-found]

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            device_name = str(torch.cuda.get_device_name(0))
            try:
                free_bytes, total_bytes = torch.cuda.mem_get_info(0)
                vram_total_mb = float(total_bytes) / (1024.0 * 1024.0)
                vram_used_mb = float(total_bytes - free_bytes) / (1024.0 * 1024.0)
            except Exception:
                props = torch.cuda.get_device_properties(0)
                vram_total_mb = float(props.total_memory) / (1024.0 * 1024.0)
                vram_used_mb = float(torch.cuda.memory_reserved(0)) / (1024.0 * 1024.0)
    except Exception:
        cuda_available = False

    nvml_data = _try_nvml_stats()
    if nvml_data is None and cuda_available:
        nvml_data = _try_nvidia_smi_stats()

    if nvml_data is not None:
        nv_name, nv_used, nv_total, nv_util, nv_temp = nvml_data
        if not device_name or device_name == "CPU":
            device_name = nv_name
        if nv_total > 0.0:
            vram_used_mb = nv_used
            vram_total_mb = nv_total
        gpu_util_percent = nv_util
        temperature_c = nv_temp

    return GPUStats(
        cuda_available=cuda_available,
        device_name=device_name,
        vram_used_mb=round(vram_used_mb, 1),
        vram_total_mb=round(vram_total_mb, 1),
        ram_used_mb=round(ram_used_mb, 1),
        ram_total_mb=round(ram_total_mb, 1),
        gpu_util_percent=round(gpu_util_percent, 1) if gpu_util_percent is not None else None,
        temperature_c=round(temperature_c, 1) if temperature_c is not None else None,
    )
