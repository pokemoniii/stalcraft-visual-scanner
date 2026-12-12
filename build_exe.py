"""Build standalone Windows executable STALCRAFT_Visual_Scanner.exe via PyInstaller."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
SPEC_FILE = PROJECT_DIR / "stalcraft_scanner.spec"
DIST_DIR = PROJECT_DIR / "dist"
BUILD_DIR = PROJECT_DIR / "build"
OUTPUT_EXE = DIST_DIR / "STALCRAFT_Visual_Scanner.exe"
BUNDLED_MODEL = PROJECT_DIR / "models" / "yolov8n.pt"
BUNDLED_STALCRAFT_MODEL = PROJECT_DIR / "models" / "stalcraft_best.pt"
MIN_MODEL_BYTES = 5_000_000
MIN_STALCRAFT_BYTES = 1_000_000
MODEL_DOWNLOAD_URLS = (
    "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt",
    "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt",
)
GITHUB_RELEASE_LIMIT_MB = 2000.0


def ensure_bundled_model() -> None:
    """Ensure models/yolov8n.pt exists (>5 MB) so it is bundled inside the .exe."""
    import urllib.request

    if BUNDLED_MODEL.exists() and BUNDLED_MODEL.stat().st_size >= MIN_MODEL_BYTES:
        size_mb = BUNDLED_MODEL.stat().st_size / (1024 * 1024)
        print(f"Bundled model ready: {BUNDLED_MODEL} ({size_mb:.2f} MB)")
        return

    BUNDLED_MODEL.parent.mkdir(parents=True, exist_ok=True)
    if BUNDLED_MODEL.exists():
        BUNDLED_MODEL.unlink()

    for url in MODEL_DOWNLOAD_URLS:
        try:
            print(f"Downloading bundled model from {url}...")
            urllib.request.urlretrieve(url, BUNDLED_MODEL)
            if BUNDLED_MODEL.exists() and BUNDLED_MODEL.stat().st_size >= MIN_MODEL_BYTES:
                size_mb = BUNDLED_MODEL.stat().st_size / (1024 * 1024)
                print(f"Downloaded {BUNDLED_MODEL} ({size_mb:.2f} MB)")
                return
        except Exception as exc:
            print(f"Download failed ({url}): {exc}")

    print(f"ERROR: Could not obtain valid {BUNDLED_MODEL} (>5 MB).")
    sys.exit(1)


def ensure_stalcraft_model() -> None:
    """Verify models/stalcraft_best.pt exists (>1 MB) for bundling inside the .exe."""
    if (
        BUNDLED_STALCRAFT_MODEL.exists()
        and BUNDLED_STALCRAFT_MODEL.stat().st_size >= MIN_STALCRAFT_BYTES
    ):
        size_mb = BUNDLED_STALCRAFT_MODEL.stat().st_size / (1024 * 1024)
        print(f"Pretrained STALCRAFT model ready: {BUNDLED_STALCRAFT_MODEL} ({size_mb:.2f} MB)")
        return

    print(
        f"ERROR: Pretrained STALCRAFT model missing or corrupt: {BUNDLED_STALCRAFT_MODEL} "
        f"(expected >= {MIN_STALCRAFT_BYTES} bytes)."
    )
    sys.exit(1)


def verify_environment() -> tuple[str, bool]:
    """Verify required runtime and packaging packages are importable."""
    required = [
        ("PyInstaller", "pyinstaller"),
        ("PySide6", "PySide6"),
        ("cv2", "opencv-python"),
        ("mss", "mss"),
        ("dxcam", "dxcam"),
        ("comtypes", "comtypes"),
        ("PIL", "Pillow"),
        ("yaml", "PyYAML"),
        ("psutil", "psutil"),
        ("torch", "torch"),
        ("torchvision", "torchvision"),
        ("ultralytics", "ultralytics"),
    ]
    missing: list[str] = []
    for mod_name, pip_name in required:
        try:
            __import__(mod_name)
        except Exception as exc:
            missing.append(f"{mod_name} ({pip_name}): {exc}")

    if missing:
        print("ERROR: Missing required packages for build:")
        for item in missing:
            print(f"  - {item}")
        sys.exit(1)

    import torch
    import torchvision

    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 9.0, 9.0]])
    scores = torch.tensor([0.9, 0.8])
    keep = torchvision.ops.nms(boxes, scores, 0.5)
    print(f"torchvision.ops.nms preflight OK -> keep={keep.tolist()}")

    torch_version = getattr(torch, "__version__", "unknown")
    cuda_available = bool(torch.cuda.is_available())
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    print(f"PyTorch: {torch_version} | CUDA available: {cuda_available}")
    return torch_version, cuda_available


def clean_build_dirs() -> None:
    """Remove previous PyInstaller build/dist outputs."""
    if BUILD_DIR.exists():
        print(f"Cleaning {BUILD_DIR}...")
        shutil.rmtree(BUILD_DIR, ignore_errors=True)
    if OUTPUT_EXE.exists():
        print(f"Removing previous {OUTPUT_EXE}...")
        OUTPUT_EXE.unlink()


def run_pyinstaller() -> None:
    """Invoke PyInstaller with stalcraft_scanner.spec."""
    if not SPEC_FILE.exists():
        print(f"ERROR: Spec file not found: {SPEC_FILE}")
        sys.exit(1)

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--clean",
        "--noconfirm",
        str(SPEC_FILE),
    ]
    print("Running:", " ".join(cmd))
    result = subprocess.run(cmd, cwd=str(PROJECT_DIR))
    if result.returncode != 0:
        print(f"ERROR: PyInstaller failed with exit code {result.returncode}")
        sys.exit(result.returncode)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build STALCRAFT_Visual_Scanner.exe")
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Do not delete existing build/ directory before building.",
    )
    args = parser.parse_args()

    torch_version, cuda_available = verify_environment()
    ensure_bundled_model()
    ensure_stalcraft_model()
    if not args.no_clean:
        clean_build_dirs()

    run_pyinstaller()

    if not OUTPUT_EXE.exists():
        print(f"ERROR: Expected executable not found at {OUTPUT_EXE}")
        return 1

    size_mb = OUTPUT_EXE.stat().st_size / (1024 * 1024)
    print(f"\nBuild succeeded: {OUTPUT_EXE}")
    print(f"Executable size: {size_mb:.2f} MB")
    print(f"Bundled PyTorch: {torch_version} ({'CUDA' if cuda_available else 'CPU'})")

    if size_mb >= GITHUB_RELEASE_LIMIT_MB:
        print(
            f"WARNING: Executable size ({size_mb:.2f} MB) exceeds GitHub Release "
            f"asset limit ({GITHUB_RELEASE_LIMIT_MB:.0f} MB)."
        )
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
