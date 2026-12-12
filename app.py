"""Application entrypoint for STALCRAFT X VISUAL SCANNER.

Pure computer-vision real-time screen analyzer for Windows 11.
Supports GUI launch, direct Training Studio mode (--train), custom model
selection (--model), forced CPU mode (--cpu), and environment self-check (--check).
"""

from __future__ import annotations

import argparse
import importlib
import logging
import multiprocessing
import sys
import traceback
from pathlib import Path
from types import TracebackType

_CURRENT_DIR = Path(__file__).resolve().parent
if str(_CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(_CURRENT_DIR))

from config import (
    AppConfig,
    ArtifactRegistry,
    ensure_directories,
    get_system_stats,
    setup_logging,
)


def _configure_console_utf8() -> None:
    """Avoid UnicodeEncodeError on Windows consoles with legacy codepages."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="STALCRAFT X VISUAL SCANNER",
        description=(
            "Анализатор видимого экрана STALCRAFT: X на базе компьютерного зрения "
            "(YOLOv8n + OpenCV + PySide6 + MSS)."
        ),
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Открыть напрямую студию обучения нейросети и разметки датасета.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="",
        help="Путь к файлу весов модели YOLOv8 (.pt).",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Принудительно использовать CPU вместо CUDA GPU.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Выполнить проверку окружения, зависимостей и CUDA, затем выйти (0/1).",
    )
    return parser


def run_environment_check(logger: logging.Logger) -> int:
    """Run a quick dependency, CUDA, monitor, and internal module self-check."""
    _configure_console_utf8()
    ensure_directories()

    lines: list[str] = []

    def _emit(line: str) -> None:
        lines.append(line)
        if sys.stdout is not None:
            try:
                print(line)
            except Exception:
                pass

    _emit("=" * 64)
    _emit("STALCRAFT X VISUAL SCANNER — Проверка окружения (--check)")
    _emit("=" * 64)
    _emit(f"Python: {sys.version.split()[0]} ({sys.executable})")
    _emit(f"Frozen EXE: {bool(getattr(sys, 'frozen', False))}")

    required_packages = [
        ("numpy", "NumPy"),
        ("cv2", "OpenCV"),
        ("mss", "MSS (Screen Capture)"),
        ("PySide6", "PySide6 (Qt6 GUI)"),
        ("torch", "PyTorch"),
        ("ultralytics", "Ultralytics YOLOv8"),
    ]
    optional_packages = [
        ("PIL", "Pillow (кириллические подписи HUD)"),
        ("yaml", "PyYAML (data.yaml)"),
        ("psutil", "psutil (мониторинг RAM)"),
        ("pynvml", "pynvml (телеметрия GPU)"),
    ]

    all_required_ok = True

    _emit("\n[Обязательные библиотеки]")
    for mod_name, label in required_packages:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "ok")
            _emit(f"  [OK]   {label:<28} ({mod_name} {ver})")
        except Exception as exc:
            all_required_ok = False
            _emit(f"  [FAIL] {label:<28} ({mod_name}: {exc})")

    _emit("\n[Дополнительные библиотеки]")
    for mod_name, label in optional_packages:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "ok")
            _emit(f"  [OK]   {label:<38} ({ver})")
        except Exception:
            _emit(f"  [WARN] {label:<38} (не установлена)")

    _emit("\n[Модули проекта]")
    project_modules = [
        "config",
        "screen_capture",
        "detector",
        "enemy_detector",
        "artifact_detector",
        "radar",
        "updater",
        "training",
        "interface",
    ]
    for mod_name in project_modules:
        try:
            importlib.import_module(mod_name)
            _emit(f"  [OK]   {mod_name}.py")
        except Exception as exc:
            all_required_ok = False
            _emit(f"  [FAIL] {mod_name}.py ({exc})")

    _emit("\n[Проверка операторов PyTorch / TorchVision]")
    try:
        import torch
        import torchvision

        boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 9.0, 9.0]])
        scores = torch.tensor([0.9, 0.8])
        keep = torchvision.ops.nms(boxes, scores, 0.5)
        _emit(f"  [OK] torchvision.ops.nms -> keep={keep.tolist()}")
    except Exception as exc:
        all_required_ok = False
        _emit(f"  [FAIL] torchvision.ops.nms ({exc})")

    _emit("\n[Аппаратные ресурсы]")
    stats = get_system_stats()
    cuda_str = "ДОСТУПНА" if stats.cuda_available else "НЕДОСТУПНА (будет использован CPU)"
    _emit(f"  GPU:  {stats.device_name}")
    _emit(f"  CUDA: {cuda_str}")
    if stats.vram_total_mb > 0:
        _emit(f"  VRAM: {stats.vram_used_mb:.0f} / {stats.vram_total_mb:.0f} МБ")
    if stats.ram_total_mb > 0:
        _emit(f"  RAM:  {stats.ram_used_mb:.0f} / {stats.ram_total_mb:.0f} МБ")

    _emit("\n[Мониторы]")
    try:
        from screen_capture import ScreenCapture

        with ScreenCapture() as cap:
            monitors = cap.list_monitors()
        for m in monitors:
            _emit(f"  Монитор {m.index}: {m.width}x{m.height} (offset {m.left},{m.top})")
    except Exception as exc:
        _emit(f"  [WARN] Не удалось опросить мониторы: {exc}")

    _emit("=" * 64)
    if all_required_ok:
        _emit("ИТОГ: Проверка пройдена успешно.")
        logger.info("Environment check summary:\n%s", "\n".join(lines))
        logger.info("Environment check passed.")
        return 0

    _emit("ИТОГ: Обнаружены отсутствующие обязательные зависимости или ошибки импорта.")
    logger.warning("Environment check summary:\n%s", "\n".join(lines))
    logger.error("Environment check failed.")
    return 1


def _install_global_excepthook(logger: logging.Logger) -> None:
    """Log any uncaught exception and show a clean PySide6 error dialog."""

    def _excepthook(
        exc_type: type[BaseException],
        exc_value: BaseException,
        exc_tb: TracebackType | None,
    ) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return

        tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logger.critical("Неперехваченное исключение:\n%s", tb_text)

        try:
            from PySide6.QtWidgets import QApplication, QMessageBox

            app = QApplication.instance()
            if app is not None:
                box = QMessageBox()
                box.setIcon(QMessageBox.Icon.Critical)
                box.setWindowTitle("STALCRAFT X VISUAL SCANNER — Критическая ошибка")
                box.setText(
                    "Произошла непредвиденная ошибка. Подробности записаны в logs/scanner.log."
                )
                box.setInformativeText(f"{exc_type.__name__}: {exc_value}")
                box.setDetailedText(tb_text)
                box.exec()
                return
        except Exception:
            pass

        sys.__excepthook__(exc_type, exc_value, exc_tb)

    sys.excepthook = _excepthook


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()
    _configure_console_utf8()
    ensure_directories()
    logger = setup_logging("stalcraft_scanner")

    try:
        from updater import cleanup_update_artifacts

        cleanup_update_artifacts()
    except Exception as exc:
        logger.debug("Cleanup of update artifacts skipped: %s", exc)

    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.check:
        return run_environment_check(logger)

    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    # Configure High-DPI scaling before constructing QApplication
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )

    app = QApplication(sys.argv if argv is None else [sys.argv[0], *argv])
    app.setApplicationName("STALCRAFT X VISUAL SCANNER")
    app.setOrganizationName("STALCRAFT_CV")
    app.setStyle("Fusion")

    _install_global_excepthook(logger)

    config = AppConfig.load()
    if args.cpu:
        config.device = "cpu"
        config.use_fp16 = False
        logger.info("Запуск в принудительном режиме CPU (--cpu).")
    if args.model:
        config.model_path = str(Path(args.model).expanduser())
        logger.info("Указана модель через CLI (--model): %s", config.model_path)
    config.validate()

    from interface import DARK_TACTICAL_QSS, MainWindow

    app.setStyleSheet(DARK_TACTICAL_QSS)

    if args.train:
        from training import TrainingStudioDialog

        registry = ArtifactRegistry()
        dialog = TrainingStudioDialog(config=config, registry=registry)
        dialog.show()
        return app.exec()

    window = MainWindow(config=config)
    window.show()
    return app.exec()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
