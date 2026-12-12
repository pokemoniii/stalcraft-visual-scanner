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
GITHUB_RELEASE_LIMIT_MB = 2000.0


def verify_environment() -> tuple[str, bool]:
    """Verify required runtime and packaging packages are importable."""
    required = [
        ("PyInstaller", "pyinstaller"),
        ("PySide6", "PySide6"),
        ("cv2", "opencv-python"),
        ("mss", "mss"),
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
