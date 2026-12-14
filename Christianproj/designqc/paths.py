"""Runtime path resolution supporting both source checkout and PyInstaller frozen builds."""

from __future__ import annotations

import sys
from pathlib import Path


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def get_bundle_root() -> Path:
    """Return root directory containing bundled read-only assets (`models`, `configs`, `engine/native`)."""
    if is_frozen():
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass).resolve()
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def get_app_dir() -> Path:
    """Return writable application directory (executable folder when frozen, repo root otherwise)."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def find_photocraft_dir() -> Path:
    """Locate the portable PhotoCraft directory next to the exe, inside _MEIPASS, or in repo vendor/."""
    candidates = [
        get_app_dir() / "vendor" / "photocraft",
        get_bundle_root() / "vendor" / "photocraft",
        get_app_dir().parent / "vendor" / "photocraft",
        get_app_dir().parents[1] / "vendor" / "photocraft" if len(get_app_dir().parents) > 1 else get_app_dir(),
    ]
    for c in candidates:
        if (c / "photocraft-cli.exe").is_file():
            return c
    return candidates[0]
