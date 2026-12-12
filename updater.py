"""Clean self-updater backend for STALCRAFT X VISUAL SCANNER.

Checks GitHub Releases for newer Windows `.exe` builds, streams downloads cleanly
with cancel/progress support, replaces the running frozen `.exe` in-place via a
self-deleting temporary `.cmd` helper, and cleans up any leftover artifacts.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from config import APP_VERSION, BASE_DIR, GITHUB_REPO

logger = logging.getLogger("stalcraft_scanner.updater")

EXPECTED_ASSET_NAME: str = "STALCRAFT_Visual_Scanner.exe"
DOWNLOAD_CHUNK_SIZE: int = 256 * 1024  # 256 KB
MIN_VALID_EXE_BYTES: int = 10 * 1024 * 1024  # 10 MB


@dataclass(frozen=True)
class ReleaseInfo:
    """Metadata for a downloadable GitHub Release executable."""

    tag_name: str
    version: str
    download_url: str
    asset_name: str
    size_bytes: int
    release_notes: str


def parse_version(tag: str) -> tuple[int, ...]:
    """Parse a version/tag string such as 'v1.0.6' into a comparable integer tuple."""
    cleaned = str(tag or "").strip()
    if cleaned.lower().startswith("v"):
        cleaned = cleaned[1:]
    # Strip pre-release / build suffixes like -beta or +meta
    core = re.split(r"[-+]", cleaned, maxsplit=1)[0]
    parts = re.findall(r"\d+", core)
    if not parts:
        return (0,)
    return tuple(int(p) for p in parts)


def is_newer_version(remote_tag: str, current_version: str = APP_VERSION) -> bool:
    """Return True strictly when remote_tag represents a higher version than current_version."""
    remote = parse_version(remote_tag)
    current = parse_version(current_version)
    max_len = max(len(remote), len(current))
    remote_padded = remote + (0,) * (max_len - len(remote))
    current_padded = current + (0,) * (max_len - len(current))
    return remote_padded > current_padded


def check_for_update(
    repo: str = GITHUB_REPO,
    current_version: str = APP_VERSION,
    timeout: float = 10.0,
) -> ReleaseInfo | None:
    """Query GitHub Releases API for a newer STALCRAFT_Visual_Scanner.exe release.

    Returns a ReleaseInfo if a newer version with the expected `.exe` asset is found,
    otherwise returns None.
    """
    api_url = f"https://api.github.com/repos/{repo}/releases/latest"
    req = urllib.request.Request(
        api_url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": f"STALCRAFT-Visual-Scanner/{current_version}",
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_bytes = resp.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        logger.warning("Update check failed (%s): %s", api_url, exc)
        return None

    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.warning("Invalid JSON from GitHub Releases API: %s", exc)
        return None

    if not isinstance(data, dict):
        return None

    tag_name = str(data.get("tag_name") or "").strip()
    if not tag_name or not is_newer_version(tag_name, current_version):
        return None

    assets = data.get("assets")
    if not isinstance(assets, list):
        return None

    chosen_asset: dict | None = None
    for asset in assets:
        if not isinstance(asset, dict):
            continue
        name = str(asset.get("name") or "")
        if name.lower() == EXPECTED_ASSET_NAME.lower():
            chosen_asset = asset
            break

    if chosen_asset is None:
        return None

    download_url = str(chosen_asset.get("browser_download_url") or "").strip()
    if not download_url:
        return None

    version_str = tag_name[1:] if tag_name.lower().startswith("v") else tag_name
    size_bytes = int(chosen_asset.get("size") or 0)
    release_notes = str(data.get("body") or "").strip()

    return ReleaseInfo(
        tag_name=tag_name,
        version=version_str,
        download_url=download_url,
        asset_name=str(chosen_asset.get("name") or EXPECTED_ASSET_NAME),
        size_bytes=size_bytes,
        release_notes=release_notes,
    )


def _select_download_dir() -> Path:
    """Return BASE_DIR if writable, otherwise fall back to the system temp directory."""
    try:
        BASE_DIR.mkdir(parents=True, exist_ok=True)
        probe = BASE_DIR / f".update_write_test_{os.getpid()}"
        probe.write_bytes(b"")
        probe.unlink(missing_ok=True)
        return BASE_DIR
    except OSError:
        return Path(tempfile.gettempdir())


def download_update(
    release: ReleaseInfo,
    progress_callback: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    timeout: float = 30.0,
) -> Path:
    """Stream the release `.exe` to `.part`, validate size, and atomically rename to `.new`.

    On any error or cancellation, the temporary `.part` file is deleted immediately.
    """
    target_dir = _select_download_dir()
    part_path = target_dir / f"{EXPECTED_ASSET_NAME}.part"
    new_path = target_dir / f"{EXPECTED_ASSET_NAME}.new"

    # Clear any stale partial file first
    part_path.unlink(missing_ok=True)

    req = urllib.request.Request(
        release.download_url,
        headers={
            "Accept": "application/octet-stream",
            "User-Agent": f"STALCRAFT-Visual-Scanner/{APP_VERSION}",
        },
    )

    downloaded = 0
    total_bytes = max(0, int(release.size_bytes))

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if total_bytes <= 0:
                header_len = resp.headers.get("Content-Length")
                if header_len and header_len.isdigit():
                    total_bytes = int(header_len)

            with part_path.open("wb") as fh:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("Загрузка обновления отменена пользователем.")
                    chunk = resp.read(DOWNLOAD_CHUNK_SIZE)
                    if not chunk:
                        break
                    fh.write(chunk)
                    downloaded += len(chunk)
                    if progress_callback is not None:
                        progress_callback(downloaded, total_bytes)

        actual_size = part_path.stat().st_size
        if actual_size <= MIN_VALID_EXE_BYTES:
            raise RuntimeError(
                f"Загруженный файл слишком мал ({actual_size} байт); обновление прервано."
            )
        if release.size_bytes > 0 and actual_size != release.size_bytes:
            raise RuntimeError(
                f"Несовпадение размера файла: получено {actual_size}, ожидалось {release.size_bytes}."
            )

        os.replace(part_path, new_path)
        logger.info("Update downloaded and verified: %s (%d bytes)", new_path, actual_size)
        return new_path
    except BaseException:
        try:
            part_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def apply_update_and_restart(new_exe_path: Path) -> bool:
    """Replace the running frozen `.exe` in-place via a self-deleting `.cmd` script and relaunch.

    Only operates when running as a frozen PyInstaller executable (`sys.frozen` is True).
    """
    if not getattr(sys, "frozen", False):
        logger.info("apply_update_and_restart skipped: not running from frozen executable.")
        return False

    new_exe = Path(new_exe_path).resolve()
    if not new_exe.is_file():
        logger.error("New update executable not found: %s", new_exe)
        return False

    current_exe = Path(sys.executable).resolve()
    current_dir = current_exe.parent
    temp_dir = Path(tempfile.gettempdir())
    cmd_path = temp_dir / f"sc_updater_{os.getpid()}.cmd"

    # Build minimal, self-deleting Windows batch updater
    script_lines = [
        "@echo off",
        "chcp 65001 >nul",
        "setlocal",
        f'set "NEW_EXE={new_exe}"',
        f'set "CUR_EXE={current_exe}"',
        f'set "CUR_DIR={current_dir}"',
        "set /a RETRIES=0",
        ":retry_move",
        "timeout /t 1 /nobreak >nul",
        'move /Y "%NEW_EXE%" "%CUR_EXE%" >nul 2>&1',
        "if not errorlevel 1 goto cleanup_and_launch",
        "set /a RETRIES+=1",
        "if %RETRIES% LSS 15 goto retry_move",
        "goto self_delete",
        ":cleanup_and_launch",
        'del /F /Q "%CUR_DIR%\\*.part" >nul 2>&1',
        'del /F /Q "%CUR_DIR%\\*.new" >nul 2>&1',
        'start "" "%CUR_EXE%"',
        ":self_delete",
        '(goto) 2>nul & del "%~f0"',
        "",
    ]
    cmd_path.write_text("\r\n".join(script_lines), encoding="utf-8")

    creationflags = 0
    if os.name == "nt":
        creationflags = (
            getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            | getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
        )

    subprocess.Popen(
        ["cmd.exe", "/c", str(cmd_path)],
        creationflags=creationflags,
        close_fds=True,
    )
    logger.info("Launched detached updater script: %s", cmd_path)
    return True


def cleanup_update_artifacts(
    base_dir: Path | None = None,
    temp_dir: Path | None = None,
) -> None:
    """Remove any leftover temporary update files in BASE_DIR and the system temp folder."""
    target_base = Path(base_dir) if base_dir is not None else BASE_DIR
    target_temp = Path(temp_dir) if temp_dir is not None else Path(tempfile.gettempdir())

    base_patterns = (
        f"{EXPECTED_ASSET_NAME}.part",
        f"{EXPECTED_ASSET_NAME}.new",
        "STALCRAFT_Visual_Scanner_update*.exe*",
    )
    if target_base.is_dir():
        for pattern in base_patterns:
            for path in target_base.glob(pattern):
                if path.is_file():
                    try:
                        path.unlink()
                    except OSError:
                        pass

    if target_temp.is_dir():
        for pattern in (
            "sc_updater_*.cmd",
            f"{EXPECTED_ASSET_NAME}.part",
            f"{EXPECTED_ASSET_NAME}.new",
        ):
            for path in target_temp.glob(pattern):
                if path.is_file():
                    try:
                        path.unlink()
                    except OSError:
                        pass
