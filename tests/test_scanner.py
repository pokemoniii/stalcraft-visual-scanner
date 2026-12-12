"""Comprehensive automated verification test suite for STALCRAFT X VISUAL SCANNER.

Covers:
1. AppConfig load/save/validation & ArtifactRegistry dynamic add/remove/persistence.
2. get_system_stats() & setup_logging().
3. ScreenCapture monitor enumeration, frame capture, downscaling, and cleanup.
4. TemporalConfirmationTracker & merge_overlapping_detections (NMS).
5. EnemyDetector low-light CLAHE enhancement, zoom ROI coordinate back-projection,
   and multi-frame confirmation filtering (with lightweight mock YOLOModelWrapper).
6. ArtifactDetector multi-class detection, newly added custom artifact class
   recognition, glow-contrast score, and confirmation filtering.
7. VisualScannerEngine end-to-end frame processing and HUD annotation rendering.
8. RadarRenderer pure visual projection and output image shape/dtype.
9. DatasetManager image import, YOLO label save/load round-trip, train/val split,
   and data.yaml generation.
10. app.py --check CLI execution and MainWindow / TrainingStudioDialog offscreen
    PySide6 instantiation.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from artifact_detector import ArtifactDetector
from config import (
    DEFAULT_ARTIFACT_CLASSES,
    AppConfig,
    ArtifactRegistry,
    Detection,
    GPUStats,
    ScanResult,
    get_system_stats,
    setup_logging,
)
from detector import (
    TemporalConfirmationTracker,
    VisualScannerEngine,
    compute_iou,
    merge_overlapping_detections,
)
from enemy_detector import EnemyDetector
from radar import RadarRenderer
from screen_capture import MonitorInfo, ScreenCapture
from training import DatasetManager


# ---------------------------------------------------------------------------
# Lightweight Mock YOLO Model Wrapper for fast deterministic tests
# ---------------------------------------------------------------------------


class MockYOLOModelWrapper:
    """Drop-in mock matching YOLOModelWrapper's public interface."""

    def __init__(
        self,
        model_classes: dict[int, str],
        full_preds: list[dict[str, Any]] | None = None,
        zoom_preds: list[dict[str, Any]] | None = None,
    ) -> None:
        self._classes = dict(model_classes)
        self.full_preds = list(full_preds or [])
        self.zoom_preds = list(zoom_preds or [])
        self.is_loaded: bool = True
        self.predict_calls: list[dict[str, Any]] = []

    def get_model_classes(self) -> dict[int, str]:
        return dict(self._classes)

    def get_device_info(self) -> str:
        return "mock-cpu"

    def predict(
        self,
        frame: np.ndarray,
        conf: float = 0.45,
        imgsz: int = 640,
        classes: list[int] | None = None,
    ) -> list[dict[str, Any]]:
        call_idx = len(self.predict_calls)
        self.predict_calls.append(
            {
                "shape": frame.shape,
                "conf": conf,
                "imgsz": imgsz,
                "classes": classes,
            }
        )
        # First call per detect() is full frame; second call is zoomed ROI
        # Distinguish by checking if zoom_preds is set and this is an odd call
        # or caller provided a zoomed image.
        source_preds = self.zoom_preds if (self.zoom_preds and call_idx % 2 == 1) else self.full_preds
        filtered = []
        for p in source_preds:
            if p.get("confidence", 0.0) < conf:
                continue
            if classes is not None and p.get("class_id") not in classes:
                continue
            filtered.append(dict(p))
        return filtered

    def unload(self) -> None:
        self.is_loaded = False


# ---------------------------------------------------------------------------
# 1. Config & ArtifactRegistry Tests
# ---------------------------------------------------------------------------


class TestConfigAndRegistry(unittest.TestCase):
    def test_app_config_save_load_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "test_config.json"
            cfg = AppConfig(
                device="INVALID_DEVICE",
                imgsz=650,  # should round to stride 32 -> 640
                confidence_threshold=2.5,  # should clamp to 0.99
                target_fps=999,  # should clamp to 144
                min_confirm_frames=0,  # should clamp to 1
                train_imgsz=630,  # should round to 640
                val_split_ratio=0.9,  # should clamp to 0.50
            )
            cfg.save(cfg_path)
            self.assertTrue(cfg_path.is_file())

            loaded = AppConfig.load(cfg_path)
            self.assertEqual(loaded.device, "auto")
            self.assertEqual(loaded.imgsz % 32, 0)
            self.assertEqual(loaded.imgsz, 640)
            self.assertAlmostEqual(loaded.confidence_threshold, 0.99, places=4)
            self.assertEqual(loaded.target_fps, 144)
            self.assertEqual(loaded.min_confirm_frames, 1)
            self.assertEqual(loaded.train_imgsz % 32, 0)
            self.assertAlmostEqual(loaded.val_split_ratio, 0.50, places=4)

            # Corrupt JSON should fall back cleanly to defaults
            cfg_path.write_text("{not valid json", encoding="utf-8")
            fallback = AppConfig.load(cfg_path)
            self.assertEqual(fallback.imgsz, 512)
            self.assertEqual(fallback.min_confirm_frames, 1)
            self.assertEqual(fallback.device, "auto")

    def test_artifact_registry_dynamic_add_remove_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg_path = Path(tmp) / "artifacts.json"
            reg = ArtifactRegistry(path=reg_path)

            initial_count = len(reg.list_classes())
            self.assertEqual(initial_count, len(DEFAULT_ARTIFACT_CLASSES))
            self.assertIn("moonlight", reg.get_class_names())

            # Dynamically add a brand new artifact class
            added = reg.add_artifact(
                class_id="plasma_orb",
                display_name="Плазменная сфера",
                color=(255, 40, 200),
            )
            self.assertEqual(added["id"], "plasma_orb")
            self.assertEqual(reg.get_display_name("plasma_orb"), "Плазменная сфера")
            self.assertEqual(reg.get_color("plasma_orb"), (255, 40, 200))

            # Verify persistence across a fresh ArtifactRegistry instance
            reg2 = ArtifactRegistry(path=reg_path)
            self.assertIn("plasma_orb", reg2.get_class_names())
            self.assertEqual(reg2.get_display_name("plasma_orb"), "Плазменная сфера")

            yolo_names = reg2.all_yolo_class_names()
            self.assertEqual(yolo_names[0], "enemy")
            self.assertIn("plasma_orb", yolo_names)

            # Remove and verify persistence
            self.assertTrue(reg2.remove_artifact("plasma_orb"))
            self.assertFalse(reg2.remove_artifact("plasma_orb"))
            reg3 = ArtifactRegistry(path=reg_path)
            self.assertNotIn("plasma_orb", reg3.get_class_names())


# ---------------------------------------------------------------------------
# 2. System Telemetry & Logging Tests
# ---------------------------------------------------------------------------


class TestTelemetryAndLogging(unittest.TestCase):
    def test_get_system_stats_returns_valid_dataclass(self) -> None:
        stats = get_system_stats()
        self.assertIsInstance(stats, GPUStats)
        self.assertIsInstance(stats.cuda_available, bool)
        self.assertIsInstance(stats.device_name, str)
        self.assertGreater(len(stats.device_name), 0)
        self.assertGreaterEqual(stats.vram_used_mb, 0.0)
        self.assertGreaterEqual(stats.vram_total_mb, 0.0)
        self.assertGreaterEqual(stats.ram_used_mb, 0.0)
        self.assertGreaterEqual(stats.ram_total_mb, 0.0)

    def test_setup_logging_creates_logger_and_file(self) -> None:
        logger = setup_logging("stalcraft_scanner.test_verify")
        self.assertIsNotNone(logger)
        logger.info("Verification test log entry.")
        log_file = PROJECT_ROOT / "logs" / "scanner.log"
        self.assertTrue(log_file.is_file())


# ---------------------------------------------------------------------------
# 3. ScreenCapture Tests
# ---------------------------------------------------------------------------


class TestScreenCapture(unittest.TestCase):
    def test_list_monitors_and_grab_frame_with_downscale(self) -> None:
        with ScreenCapture(monitor_index=1, max_width=640, max_height=360) as cap:
            monitors = cap.list_monitors()
            self.assertGreaterEqual(len(monitors), 1)
            self.assertIsInstance(monitors[0], MonitorInfo)
            self.assertGreater(monitors[0].width, 0)
            self.assertGreater(monitors[0].height, 0)

            try:
                frame, capture_ms = cap.grab_frame()
                self.assertIsInstance(frame, np.ndarray)
                self.assertEqual(frame.ndim, 3)
                self.assertEqual(frame.shape[2], 3)
                self.assertEqual(frame.dtype, np.uint8)
                self.assertLessEqual(frame.shape[1], 640)
                self.assertLessEqual(frame.shape[0], 360)
                self.assertGreaterEqual(capture_ms, 0.0)
            except RuntimeError as exc:
                # Locked / headless Windows desktop sessions deny GDI BitBlt;
                # full frame grab + downscaling is verified in test_screen_capture_mock_and_close_guard.
                if "BitBlt" not in str(exc) and "ScreenShotError" not in str(exc):
                    raise

    def test_screen_capture_mock_and_close_guard(self) -> None:
        fake_bgra = np.zeros((1080, 1920, 4), dtype=np.uint8)
        fake_bgra[:, :, 0] = 50
        fake_bgra[:, :, 1] = 100
        fake_bgra[:, :, 2] = 150
        fake_bgra[:, :, 3] = 255

        class FakeMSS:
            monitors = [
                {"left": 0, "top": 0, "width": 1920, "height": 1080},
                {"left": 0, "top": 0, "width": 1920, "height": 1080},
            ]

            def grab(self, monitor: dict[str, int]) -> np.ndarray:
                return fake_bgra

            def close(self) -> None:
                pass

        with patch("screen_capture.mss.mss", return_value=FakeMSS()):
            cap = ScreenCapture(monitor_index=99, max_width=1280, max_height=720)
            frame, _ms = cap.grab_frame()
            # 1920x1080 proportionally downscales to 1280x720
            self.assertEqual(frame.shape, (720, 1280, 3))
            full = cap.grab_full_resolution()
            self.assertEqual(full.shape, (1080, 1920, 3))
            cap.close()
            with self.assertRaises(RuntimeError):
                cap.grab_frame()


# ---------------------------------------------------------------------------
# 4. TemporalConfirmationTracker & NMS Tests
# ---------------------------------------------------------------------------


class TestTrackerAndNMS(unittest.TestCase):
    @staticmethod
    def _make_det(
        bbox: tuple[int, int, int, int],
        conf: float = 0.8,
        cls_name: str = "enemy",
        category: str = "enemy",
        source: str = "full",
    ) -> Detection:
        return Detection(
            class_id=0,
            class_name=cls_name,
            display_name="Противник" if category == "enemy" else cls_name,
            category=category,
            confidence=conf,
            bbox=bbox,
            source=source,
        )

    def test_temporal_confirmation_filters_single_frame_false_positives(self) -> None:
        tracker = TemporalConfirmationTracker(min_confirm_frames=3, max_track_age=2)

        # Frame 1: single-frame false positive + persistent target
        fp = self._make_det((50, 50, 100, 140), conf=0.75)
        real = self._make_det((300, 200, 360, 320), conf=0.85)
        confirmed, unconfirmed = tracker.update([fp, real])
        self.assertEqual(len(confirmed), 0)
        self.assertEqual(unconfirmed, 2)

        # Frame 2: only persistent target reappears (slightly shifted)
        real2 = self._make_det((304, 202, 364, 322), conf=0.88)
        confirmed, unconfirmed = tracker.update([real2])
        self.assertEqual(len(confirmed), 0)
        self.assertEqual(unconfirmed, 1)

        # Frame 3: persistent target reaches min_confirm_frames=3 -> confirmed!
        real3 = self._make_det((306, 203, 366, 323), conf=0.90)
        confirmed, unconfirmed = tracker.update([real3])
        self.assertEqual(len(confirmed), 1)
        self.assertEqual(unconfirmed, 0)
        self.assertTrue(confirmed[0].confirmed)
        self.assertEqual(confirmed[0].hits, 3)

        # Empty frames age out tracks cleanly
        for _ in range(4):
            c, u = tracker.update([])
            self.assertEqual(len(c), 0)
            self.assertEqual(u, 0)

    def test_merge_overlapping_detections_nms(self) -> None:
        d_high = self._make_det((100, 100, 200, 250), conf=0.92, source="zoom")
        d_low = self._make_det((105, 104, 198, 248), conf=0.71, source="full")
        d_far = self._make_det((500, 300, 560, 420), conf=0.80, source="full")

        self.assertGreater(compute_iou(d_high.bbox, d_low.bbox), 0.7)
        merged = merge_overlapping_detections([d_low, d_high, d_far], iou_threshold=0.45)
        self.assertEqual(len(merged), 2)
        self.assertAlmostEqual(merged[0].confidence, 0.92)
        self.assertEqual(merged[0].source, "zoom")


# ---------------------------------------------------------------------------
# 5. EnemyDetector Tests
# ---------------------------------------------------------------------------


class TestEnemyDetector(unittest.TestCase):
    def test_low_light_clahe_enhancement_brightens_dark_frame(self) -> None:
        cfg = AppConfig(enable_low_light_enhance=True)
        mock_model = MockYOLOModelWrapper({0: "enemy"})
        detector = EnemyDetector(mock_model, cfg)  # type: ignore[arg-type]

        # Dark night-time frame with subtle gradient
        dark = np.full((360, 640, 3), 25, dtype=np.uint8)
        dark[100:220, 250:350] = 45
        enhanced = detector.enhance_for_visibility(dark)

        self.assertEqual(enhanced.shape, dark.shape)
        self.assertEqual(enhanced.dtype, np.uint8)
        self.assertGreater(float(np.mean(enhanced)), float(np.mean(dark)))

    def test_zoom_roi_coordinate_back_projection_and_confirmation(self) -> None:
        cfg = AppConfig(
            enable_zoom_scan=True,
            zoom_factor=2.0,
            zoom_roi_ratio=0.5,
            enable_low_light_enhance=False,
            min_confirm_frames=2,
            confidence_threshold=0.45,
        )
        # Frame is 1000x600 -> center 50% ROI is x=[250..750], y=[150..450] (500x300)
        # At zoom_factor=2.0 -> zoomed image is 1000x600 (scale_x=2.0, scale_y=2.0)
        # A box at (200, 100, 300, 300) in zoomed coords maps back to:
        # x1 = 250 + 200/2 = 350, y1 = 150 + 100/2 = 200
        # x2 = 250 + 300/2 = 400, y2 = 150 + 300/2 = 300
        zoom_pred = [
            {
                "class_id": 0,
                "class_name": "enemy",
                "confidence": 0.88,
                "bbox": (200, 100, 300, 300),
            }
        ]
        mock_model = MockYOLOModelWrapper(
            model_classes={0: "enemy"},
            full_preds=[],
            zoom_preds=zoom_pred,
        )
        detector = EnemyDetector(mock_model, cfg)  # type: ignore[arg-type]
        frame = np.zeros((600, 1000, 3), dtype=np.uint8)

        # Frame 1 -> unconfirmed
        confirmed1, unconfirmed1 = detector.detect(frame)
        self.assertEqual(len(confirmed1), 0)
        self.assertEqual(unconfirmed1, 1)

        # Frame 2 -> confirmed with exact back-projected coordinates!
        confirmed2, unconfirmed2 = detector.detect(frame)
        self.assertEqual(len(confirmed2), 1)
        self.assertEqual(unconfirmed2, 0)
        det = confirmed2[0]
        self.assertEqual(det.source, "zoom")
        self.assertTrue(det.confirmed)
        self.assertEqual(det.bbox, (350, 200, 400, 300))


# ---------------------------------------------------------------------------
# 6. ArtifactDetector Tests
# ---------------------------------------------------------------------------


class TestArtifactDetector(unittest.TestCase):
    def test_multiclass_and_custom_artifact_recognition_with_confirmation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = ArtifactRegistry(path=Path(tmp) / "artifacts.json")
            # Dynamically register a new custom artifact class
            reg.add_artifact("void_shard", "Осколок Пустоты", (180, 60, 255))

            cfg = AppConfig(
                enable_zoom_scan=False,
                enable_low_light_enhance=True,
                min_confirm_frames=2,
                confidence_threshold=0.45,
            )
            preds = [
                {
                    "class_id": 1,
                    "class_name": "moonlight",
                    "confidence": 0.86,
                    "bbox": (100, 200, 140, 240),
                },
                {
                    "class_id": 2,
                    "class_name": "void_shard",
                    "confidence": 0.81,
                    "bbox": (400, 300, 445, 345),
                },
            ]
            mock_model = MockYOLOModelWrapper(
                model_classes={0: "enemy", 1: "moonlight", 2: "void_shard"},
                full_preds=preds,
            )
            detector = ArtifactDetector(mock_model, reg, cfg)  # type: ignore[arg-type]

            frame = np.full((600, 800, 3), 30, dtype=np.uint8)
            # Add bright glowing spot for glow contrast test
            frame[200:240, 100:140] = (255, 220, 120)

            glow_score = ArtifactDetector.compute_glow_contrast_score(
                frame, (100, 200, 140, 240)
            )
            self.assertGreater(glow_score, 0.3)
            self.assertLessEqual(glow_score, 1.0)

            # Frame 1: unconfirmed
            c1, u1 = detector.detect(frame)
            self.assertEqual(len(c1), 0)
            self.assertEqual(u1, 2)

            # Frame 2: both confirmed, including newly added custom artifact
            c2, u2 = detector.detect(frame)
            self.assertEqual(len(c2), 2)
            self.assertEqual(u2, 0)
            by_name = {d.class_name: d for d in c2}
            self.assertIn("moonlight", by_name)
            self.assertIn("void_shard", by_name)
            self.assertEqual(by_name["void_shard"].display_name, "Осколок Пустоты")
            self.assertEqual(by_name["moonlight"].category, "artifact")

    def test_artifact_detector_skips_coco_only_model_safely(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = ArtifactRegistry(path=Path(tmp) / "artifacts.json")
            cfg = AppConfig(enable_zoom_scan=False)
            coco_model = MockYOLOModelWrapper(model_classes={0: "person", 2: "car"})
            detector = ArtifactDetector(coco_model, reg, cfg)  # type: ignore[arg-type]
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            confirmed, unconfirmed = detector.detect(frame)
            self.assertEqual(confirmed, [])
            self.assertEqual(unconfirmed, 0)
            self.assertEqual(len(coco_model.predict_calls), 0)


# ---------------------------------------------------------------------------
# 7. VisualScannerEngine End-to-End Test
# ---------------------------------------------------------------------------


class TestVisualScannerEngine(unittest.TestCase):
    def test_process_frame_and_draw_annotations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = ArtifactRegistry(path=Path(tmp) / "artifacts.json")
            cfg = AppConfig(
                enable_zoom_scan=False,
                min_confirm_frames=1,
                confidence_threshold=0.45,
            )
            engine = VisualScannerEngine(config=cfg, artifact_registry=reg)
            mock_model = MockYOLOModelWrapper(
                model_classes={0: "enemy", 1: "crystal"},
                full_preds=[
                    {
                        "class_id": 0,
                        "class_name": "enemy",
                        "confidence": 0.91,
                        "bbox": (200, 150, 270, 320),
                    },
                    {
                        "class_id": 1,
                        "class_name": "crystal",
                        "confidence": 0.82,
                        "bbox": (500, 400, 540, 440),
                    },
                ],
            )
            # Inject mock model into engine & sub-detectors
            engine.model_wrapper = mock_model  # type: ignore[assignment]
            engine.enemy_detector.model_wrapper = mock_model  # type: ignore[assignment]
            engine.artifact_detector.model_wrapper = mock_model  # type: ignore[assignment]

            frame = np.full((720, 1280, 3), 20, dtype=np.uint8)
            result = engine.process_frame(frame, capture_ms=1.5)
            self.assertIsInstance(result, ScanResult)
            self.assertEqual(len(result.detections), 2)
            self.assertEqual(result.frame.shape, frame.shape)
            # Verify annotations actually modified pixels on the output frame
            self.assertGreater(int(np.sum(result.frame != frame)), 0)
            # Shared inference pass should invoke predict once for both enemy & artifact classes
            self.assertEqual(len(mock_model.predict_calls), 1)

            # With draw_preview=False, detections are still returned without copying/drawing frame
            result_no_draw = engine.process_frame(frame, capture_ms=1.5, draw_preview=False)
            self.assertEqual(len(result_no_draw.detections), 2)
            self.assertIs(result_no_draw.frame, frame)


# ---------------------------------------------------------------------------
# 8. RadarRenderer Tests
# ---------------------------------------------------------------------------


class TestRadarRenderer(unittest.TestCase):
    def test_projection_and_render_shape_dtype(self) -> None:
        renderer = RadarRenderer(size=240, fov_degrees=90.0)
        det_left_far = Detection(
            class_id=0,
            class_name="enemy",
            display_name="Противник",
            category="enemy",
            confidence=0.85,
            bbox=(100, 300, 130, 350),  # left, small box -> far
            confirmed=True,
        )
        det_right_close = Detection(
            class_id=0,
            class_name="enemy",
            display_name="Противник",
            category="enemy",
            confidence=0.92,
            bbox=(1000, 250, 1150, 680),  # right, tall box -> close
            confirmed=True,
        )
        det_center_art = Detection(
            class_id=1,
            class_name="moonlight",
            display_name="Лунный свет",
            category="artifact",
            confidence=0.79,
            bbox=(610, 420, 670, 480),
            confirmed=True,
        )

        lx, ly, ldist = renderer.project_detection(det_left_far, 1280, 720)
        rx, ry, rdist = renderer.project_detection(det_right_close, 1280, 720)
        cx, _cy, _cdist = renderer.project_detection(det_center_art, 1280, 720)

        # Left < Center < Right on X axis
        self.assertLess(lx, cx)
        self.assertLess(cx, rx)
        # Closer object has smaller normalized distance
        self.assertLess(rdist, ldist)

        img = renderer.render([det_left_far, det_right_close, det_center_art], 1280, 720)
        self.assertEqual(img.shape, (240, 240, 3))
        self.assertEqual(img.dtype, np.uint8)


# ---------------------------------------------------------------------------
# 9. DatasetManager Tests
# ---------------------------------------------------------------------------


class TestDatasetManager(unittest.TestCase):
    def test_import_labels_roundtrip_split_and_data_yaml(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            reg = ArtifactRegistry(path=tmp_path / "artifacts.json")
            dm = DatasetManager(
                dataset_name="test_ds",
                registry=reg,
                datasets_dir=tmp_path / "datasets",
            )

            # Create 5 synthetic PNG screenshots on disk
            src_paths: list[Path] = []
            for i in range(5):
                img = np.full((240, 320, 3), 20 * (i + 1), dtype=np.uint8)
                p = tmp_path / f"shot_{i}.png"
                cv2.imwrite(str(p), img)
                src_paths.append(p)

            added = dm.add_images(src_paths)
            self.assertEqual(len(added), 5)

            # Also test save_screenshot_frame
            live_frame = np.full((240, 320, 3), 128, dtype=np.uint8)
            saved_cap = dm.save_screenshot_frame(live_frame, prefix="live")
            self.assertTrue(saved_cap.is_file())
            self.assertEqual(len(dm.list_images()), 6)

            # YOLO label save/load round-trip
            sample_boxes = [
                (0, 0.5, 0.5, 0.2, 0.4),
                (1, 0.25, 0.75, 0.1, 0.1),
            ]
            for img_p in added:
                dm.save_annotations(img_p, sample_boxes)

            loaded_boxes = dm.load_annotations(added[0])
            self.assertEqual(len(loaded_boxes), 2)
            self.assertEqual(loaded_boxes[0][0], 0)
            self.assertAlmostEqual(loaded_boxes[0][1], 0.5, places=5)
            self.assertAlmostEqual(loaded_boxes[1][4], 0.1, places=5)

            # Split dataset -> train + val + data.yaml
            n_train, n_val, yaml_path = dm.split_dataset(val_ratio=0.2, seed=42)
            self.assertEqual(n_train, 4)
            self.assertEqual(n_val, 1)
            self.assertTrue(yaml_path.is_file())

            yaml_text = yaml_path.read_text(encoding="utf-8")
            self.assertIn("train: images/train", yaml_text)
            self.assertIn("val: images/val", yaml_text)
            self.assertIn("enemy", yaml_text)
            self.assertIn("moonlight", yaml_text)

            # Verify stats & delete_image
            stats = dm.get_stats()
            self.assertEqual(stats["total_images"], 6)
            self.assertEqual(stats["annotated_images"], 5)
            self.assertEqual(stats["total_boxes"], 10)

            self.assertTrue(dm.delete_image(saved_cap))
            self.assertEqual(len(dm.list_images()), 5)


# ---------------------------------------------------------------------------
# 10. CLI (--check) & Offscreen PySide6 GUI Instantiation Tests
# ---------------------------------------------------------------------------


class TestCLIAndOffscreenGUI(unittest.TestCase):
    def test_app_check_cli_runs_cleanly(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "app.py"), "--check"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        # Exit code is 0 if all deps (including ultralytics) are installed, 1 if ultralytics is absent
        self.assertIn(proc.returncode, (0, 1))
        self.assertIn("STALCRAFT X VISUAL SCANNER", proc.stdout)
        self.assertIn("[OK]   config.py", proc.stdout)
        self.assertIn("[OK]   interface.py", proc.stdout)
        self.assertIn("[OK]   training.py", proc.stdout)
        self.assertIn("[OK]   radar.py", proc.stdout)

    def test_offscreen_main_window_and_training_studio(self) -> None:
        try:
            import PySide6  # noqa: F401
        except ImportError:
            self.skipTest("PySide6 not installed in test environment")

        # Run in an isolated subprocess with QT_QPA_PLATFORM=offscreen so Qt
        # platform plugin is cleanly initialized without interfering with anything.
        script = "\n".join(
            [
                "import os, sys, tempfile",
                "from pathlib import Path",
                f"sys.path.insert(0, {str(PROJECT_ROOT)!r})",
                "from PySide6.QtWidgets import QApplication",
                "from config import AppConfig, ArtifactRegistry",
                "from interface import MainWindow",
                "from training import TrainingStudioDialog",
                "app = QApplication([])",
                "cfg = AppConfig(device='cpu', use_fp16=False)",
                "win = MainWindow(config=cfg)",
                "assert win.windowTitle().startswith('STALCRAFT X VISUAL SCANNER')",
                "with tempfile.TemporaryDirectory() as td:",
                "    reg = ArtifactRegistry(path=Path(td) / 'art.json')",
                "    dlg = TrainingStudioDialog(config=cfg, registry=reg)",
                "    assert dlg.windowTitle()",
                "    dlg.close()",
                "win.close()",
                "print('OFFSCREEN_GUI_OK')",
            ]
        )
        env = dict(os.environ)
        env["QT_QPA_PLATFORM"] = "offscreen"
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"Offscreen GUI test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("OFFSCREEN_GUI_OK", proc.stdout)


# ---------------------------------------------------------------------------
# 10. Auto-Updater Tests
# ---------------------------------------------------------------------------


class TestUpdater(unittest.TestCase):
    def test_parse_version_and_is_newer_version(self) -> None:
        from updater import is_newer_version, parse_version

        self.assertEqual(parse_version("v1.0.6"), (1, 0, 6))
        self.assertEqual(parse_version("1.2.10"), (1, 2, 10))
        self.assertEqual(parse_version("v2.0-beta"), (2, 0))

        self.assertTrue(is_newer_version("v1.0.7", "1.0.6"))
        self.assertTrue(is_newer_version("v1.1", "1.0.9"))
        self.assertFalse(is_newer_version("v1.0.6", "1.0.6"))
        self.assertFalse(is_newer_version("v1.0.5", "1.0.6"))

    def test_cleanup_update_artifacts(self) -> None:
        from updater import cleanup_update_artifacts

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "app"
            temp = Path(tmp) / "temp"
            base.mkdir()
            temp.mkdir()

            part_file = base / "STALCRAFT_Visual_Scanner.exe.part"
            new_file = base / "STALCRAFT_Visual_Scanner.exe.new"
            legacy_file = base / "STALCRAFT_Visual_Scanner_update_1.exe.tmp"
            keep_file = base / "STALCRAFT_Visual_Scanner.exe"
            cmd_file = temp / "sc_updater_12345.cmd"

            for f in (part_file, new_file, legacy_file, keep_file, cmd_file):
                f.write_bytes(b"test")

            cleanup_update_artifacts(base_dir=base, temp_dir=temp)

            self.assertFalse(part_file.exists())
            self.assertFalse(new_file.exists())
            self.assertFalse(legacy_file.exists())
            self.assertFalse(cmd_file.exists())
            self.assertTrue(keep_file.exists())

    def test_check_for_update_mocked(self) -> None:
        import json
        from updater import ReleaseInfo, check_for_update

        payload = json.dumps(
            {
                "tag_name": "v1.0.9",
                "body": "Bug fixes and improvements",
                "assets": [
                    {
                        "name": "STALCRAFT_Visual_Scanner.exe",
                        "browser_download_url": "https://example.invalid/STALCRAFT_Visual_Scanner.exe",
                        "size": 400_000_000,
                    }
                ],
            }
        ).encode("utf-8")

        class FakeResponse:
            def read(self) -> bytes:
                return payload

            def __enter__(self) -> "FakeResponse":
                return self

            def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
                pass

        with patch("updater.urllib.request.urlopen", return_value=FakeResponse()):
            rel = check_for_update(current_version="1.0.6")
            self.assertIsInstance(rel, ReleaseInfo)
            assert rel is not None
            self.assertEqual(rel.tag_name, "v1.0.9")
            self.assertEqual(rel.version, "1.0.9")
            self.assertEqual(rel.size_bytes, 400_000_000)

            # Up-to-date should return None
            none_rel = check_for_update(current_version="1.0.9")
            self.assertIsNone(none_rel)


if __name__ == "__main__":
    unittest.main(verbosity=2)
