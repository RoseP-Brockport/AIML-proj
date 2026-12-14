"""Build a standalone Windows DesignQC-Studio.exe bundle strictly inside D:\\DesignQC-Project."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    pyinstaller_exe = REPO_ROOT / ".venv" / "Scripts" / "pyinstaller.exe"
    if not pyinstaller_exe.is_file():
        raise FileNotFoundError(f"PyInstaller not found at {pyinstaller_exe}")

    tmp_dir = REPO_ROOT / ".tmp_pyinst"
    cfg_dir = REPO_ROOT / ".pyinstaller_cache"
    work_dir = REPO_ROOT / ".pyinstaller_build"
    dist_dir = REPO_ROOT / "dist"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cfg_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["TEMP"] = str(tmp_dir)
    env["TMP"] = str(tmp_dir)
    env["PYINSTALLER_CONFIG_DIR"] = str(cfg_dir)

    model_data_args: list[str] = []
    for ckpt_name in (
        "defect_cnn_v1.npz",
        "defect_cnn_v2.npz",
        "defect_cnn_v4_realworld.npz",
        "aesthetic_cnn_v1.npz",
    ):
        model_data_args.extend(["--add-data", f"{REPO_ROOT / 'models' / ckpt_name};models"])
    v4_ckpt = REPO_ROOT / "models" / "defect_cnn_v4.npz"
    if v4_ckpt.is_file():
        model_data_args.extend(["--add-data", f"{v4_ckpt};models"])

    cmd = [
        str(pyinstaller_exe),
        "--noconfirm",
        "--clean",
        "--windowed",
        "--onedir",
        "--name", "DesignQC-Studio",
        "--distpath", str(dist_dir),
        "--workpath", str(work_dir),
        "--specpath", str(work_dir),
        "--paths", str(REPO_ROOT),
        *model_data_args,
        "--add-data", f"{REPO_ROOT / 'designqc' / 'profiles' / 'configs'};designqc/profiles/configs",
        "--add-binary", f"{REPO_ROOT / 'engine' / 'native' / 'conv2d.dll'};engine/native",
        "--exclude-module", "matplotlib",
        "--exclude-module", "pandas",
        "--exclude-module", "sklearn",
        "--exclude-module", "IPython",
        "--exclude-module", "jupyter",
        "--exclude-module", "notebook",
        "--exclude-module", "tkinter",
        "--exclude-module", "PySide6.QtWebEngine",
        "--exclude-module", "PySide6.QtWebEngineCore",
        "--exclude-module", "PySide6.QtWebEngineWidgets",
        str(REPO_ROOT / "scripts" / "launch_ui.py"),
    ]

    try:
        subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        shutil.rmtree(cfg_dir, ignore_errors=True)
        shutil.rmtree(work_dir, ignore_errors=True)

    bundle_dir = dist_dir / "DesignQC-Studio"
    pc_src = REPO_ROOT / "vendor" / "photocraft"
    pc_dst = bundle_dir / "vendor" / "photocraft"
    if pc_src.is_dir():
        if pc_dst.exists():
            shutil.rmtree(pc_dst)
        print(f"Copying portable PhotoCraft into {pc_dst}...")
        shutil.copytree(pc_src, pc_dst)

    exe_path = bundle_dir / "DesignQC-Studio.exe"
    if not exe_path.is_file():
        raise RuntimeError(f"Expected built executable at {exe_path}")
    print(f"Successfully built standalone executable: {exe_path}")


if __name__ == "__main__":
    main()
