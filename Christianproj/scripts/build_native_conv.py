"""Cross-platform build script for the native C convolution shared library."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "engine" / "native"
C_SRC = NATIVE_DIR / "conv2d.c"

VCVARS_CANDIDATES = [
    Path(r"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"),
    Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"),
    Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"),
]


def _build_windows() -> Path:
    dll_out = NATIVE_DIR / "conv2d.dll"
    vcvars = next((p for p in VCVARS_CANDIDATES if p.is_file()), None)
    if vcvars is None:
        raise FileNotFoundError("Could not locate MSVC vcvars64.bat")

    tmp_dir = REPO_ROOT / ".tmp_build"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["TEMP"] = str(tmp_dir)
    env["TMP"] = str(tmp_dir)

    obj_out = tmp_dir / "conv2d.obj"
    exp_out = tmp_dir / "conv2d.exp"
    lib_out = tmp_dir / "conv2d.lib"

    bat_file = tmp_dir / "build_conv2d.bat"
    bat_file.write_text(
        "@echo off\n"
        f'call "{vcvars}" >nul\n'
        f'cl /nologo /O2 /std:c11 /LD "{C_SRC}" /Fo:"{obj_out}" /Fe:"{dll_out}" /link /IMPLIB:"{lib_out}"\n',
        encoding="utf-8",
    )
    try:
        res = subprocess.run(
            ["cmd.exe", "/c", str(bat_file)],
            cwd=str(tmp_dir),
            env=env,
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"cl failed ({res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
        if res.stdout.strip():
            print(res.stdout.strip())
    finally:
        for p in (obj_out, exp_out, lib_out):
            if p.exists():
                p.unlink()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if not dll_out.is_file():
        raise RuntimeError(f"Expected compiled DLL at {dll_out}")
    return dll_out


def _build_posix() -> Path:
    out_name = "conv2d.dylib" if sys.platform == "darwin" else "conv2d.so"
    lib_out = NATIVE_DIR / out_name
    compiler = next((c for c in ("gcc", "clang", "cc") if shutil.which(c)), None)
    if compiler is None:
        raise FileNotFoundError("Could not locate a C compiler (gcc, clang, or cc)")

    cmd = [compiler, "-O3", "-std=c11", "-shared", "-fPIC", str(C_SRC), "-o", str(lib_out)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"{compiler} failed ({res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    if not lib_out.is_file():
        raise RuntimeError(f"Expected compiled shared library at {lib_out}")
    return lib_out


def build_conv2d() -> Path:
    if sys.platform == "win32":
        return _build_windows()
    return _build_posix()


if __name__ == "__main__":
    out = build_conv2d()
    print(f"Built native C convolution library: {out}")
