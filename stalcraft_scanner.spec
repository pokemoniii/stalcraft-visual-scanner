# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for STALCRAFT X VISUAL SCANNER (--onefile Windows GUI)."""

from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

PROJECT_DIR = Path(SPECPATH).resolve()

# Collect Ultralytics YAML configs and assets required at runtime
datas = collect_data_files("ultralytics")
binaries = []

# Collect full torchvision package including _C_stable.pyd, image_stable.pyd, and DLLs
# (fixes "operator torchvision::nms does not exist" in frozen .exe)
tv_datas, tv_binaries, tv_hidden = collect_all("torchvision")
datas += tv_datas
binaries += tv_binaries

# Bundle base YOLOv8n + pretrained STALCRAFT: X weights directly inside the .exe
BUNDLED_YOLO = PROJECT_DIR / "models" / "yolov8n.pt"
if not BUNDLED_YOLO.exists() or BUNDLED_YOLO.stat().st_size < 5_000_000:
    raise FileNotFoundError(
        f"Bundled model missing or corrupt: {BUNDLED_YOLO}. "
        "Download yolov8n.pt (>5 MB) into models/ before running PyInstaller."
    )
datas.append((str(BUNDLED_YOLO), "models"))

BUNDLED_STALCRAFT = PROJECT_DIR / "models" / "stalcraft_best.pt"
if BUNDLED_STALCRAFT.exists() and BUNDLED_STALCRAFT.stat().st_size >= 1_000_000:
    datas.append((str(BUNDLED_STALCRAFT), "models"))
else:
    raise FileNotFoundError(
        f"Pretrained STALCRAFT model missing or corrupt: {BUNDLED_STALCRAFT}. "
        "Ensure models/stalcraft_best.pt (>1 MB) exists before running PyInstaller."
    )

hiddenimports = [
    # Local application modules
    "config",
    "screen_capture",
    "detector",
    "enemy_detector",
    "artifact_detector",
    "radar",
    "training",
    "interface",
    "updater",
    # Core CV / GUI / System dependencies
    "PySide6.QtCore",
    "PySide6.QtGui",
    "PySide6.QtWidgets",
    "cv2",
    "mss",
    "mss.windows",
    "dxcam",
    "comtypes",
    "comtypes.stream",
    "PIL",
    "PIL.Image",
    "yaml",
    "psutil",
    "torch",
    "torchvision",
    "pynvml",
    # Ultralytics YOLO runtime modules
    "ultralytics",
    "ultralytics.models",
    "ultralytics.models.yolo",
    "ultralytics.models.yolo.detect",
    "ultralytics.nn",
    "ultralytics.nn.tasks",
    "ultralytics.nn.modules",
    "ultralytics.utils",
    "ultralytics.engine",
    "ultralytics.engine.predictor",
    "ultralytics.engine.trainer",
    "ultralytics.data",
]
hiddenimports += collect_submodules("ultralytics.nn.modules")
hiddenimports += collect_submodules("dxcam")
hiddenimports += collect_submodules("comtypes")
hiddenimports += tv_hidden

excludes = [
    # Unused stdlib / test / notebook tooling
    "tkinter",
    "_tkinter",
    "matplotlib.tests",
    "scipy.tests",
    "numpy.tests",
    "pytest",
    "IPython",
    "jupyter",
    "notebook",
    "tensorboard",
    "tensorflow",
    "keras",
    "jax",
    # Unused heavy PySide6 modules (keeps .exe compact)
    "PySide6.QtWebEngine",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtQuick3D",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "PySide6.QtPdf",
    "PySide6.QtSql",
    "PySide6.QtDesigner",
    "PySide6.QtBluetooth",
    "PySide6.QtNfc",
    "PySide6.QtPositioning",
    "PySide6.QtRemoteObjects",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtWebChannel",
    "PySide6.QtWebSockets",
]

a = Analysis(
    [str(PROJECT_DIR / "app.py")],
    pathex=[str(PROJECT_DIR)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="STALCRAFT_Visual_Scanner",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
