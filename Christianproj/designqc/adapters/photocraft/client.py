"""Persistent stdio JSON-lines client for PhotoCraft (`photocraft-cli serve`)."""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from PIL import Image

from designqc.paths import find_photocraft_dir

from .exceptions import (
    PhotoCraftCommandError,
    PhotoCraftError,
    PhotoCraftPathError,
    PhotoCraftSessionClosedError,
    PhotoCraftTimeoutError,
)
from .manifest import SessionManifest, file_sha256

logger = logging.getLogger("designqc.photocraft")

PINNED_PHOTOCRAFT_VERSION = "0.24.3"

# Verified PhotoCraft adjustment commands (Milestone 0 audit)
ADJUSTMENT_COMMANDS: dict[str, tuple[str, str]] = {
    "brightnessContrast": (
        "layer.newAdjustmentLayer.brightnessContrast",
        "image.adjustments.brightnessContrast",
    ),
    "vibrance": (
        "layer.newAdjustmentLayer.vibrance",
        "image.adjustments.vibrance",
    ),
    "levels": (
        "layer.newAdjustmentLayer.levels",
        "image.adjustments.levels",
    ),
    "curves": (
        "layer.newAdjustmentLayer.curves",
        "image.adjustments.curves",
    ),
    "hueSaturation": (
        "layer.newAdjustmentLayer.hueSaturation",
        "image.adjustments.hueSaturation",
    ),
    "colorBalance": (
        "layer.newAdjustmentLayer.colorBalance",
        "image.adjustments.colorBalance",
    ),
    "exposure": (
        "layer.newAdjustmentLayer.exposure",
        "image.adjustments.exposure",
    ),
}

# Verified PhotoCraft effect/filter commands (Milestone 0 audit)
EFFECT_COMMANDS: dict[str, str] = {
    "unsharpMask": "filter.sharpen.unsharpMask",
    "gaussianBlur": "filter.blur.gaussianBlur",
    "despeckle": "filter.noise.despeckle",
    "addNoise": "filter.noise.addNoise",
    "dropShadow": "layer.layerStyle.dropShadow",
    "outerGlow": "layer.layerStyle.outerGlow",
}


def default_photocraft_cli() -> Path:
    """Locate the pinned PhotoCraft CLI binary without touching user C:\\ paths."""
    env_override = os.environ.get("PHOTOCRAFT_CLI")
    if env_override:
        return Path(env_override).resolve()
    return (find_photocraft_dir() / "photocraft-cli.exe").resolve()


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


class PhotoCraftClient:
    """Thread-safe persistent headless PhotoCraft session over JSON lines."""

    def __init__(
        self,
        read_roots: list[str | Path],
        write_root: str | Path,
        *,
        cli_path: str | Path | None = None,
        default_timeout: float = 30.0,
        use_gpu: bool = False,
        manifest: SessionManifest | None = None,
    ) -> None:
        self.cli_path = Path(cli_path).resolve() if cli_path else default_photocraft_cli()
        if not self.cli_path.is_file():
            raise PhotoCraftError(f"PhotoCraft CLI binary not found at: {self.cli_path}")

        self.write_root = Path(write_root).resolve()
        self.write_root.mkdir(parents=True, exist_ok=True)

        resolved_reads = [Path(r).resolve() for r in read_roots]
        if self.write_root not in resolved_reads:
            resolved_reads.append(self.write_root)
        self.read_roots = resolved_reads

        self.default_timeout = float(default_timeout)
        self.use_gpu = bool(use_gpu)
        self.manifest = manifest or SessionManifest()

        self._proc: subprocess.Popen[str] | None = None
        self._stdout_queue: queue.Queue[str | None] = queue.Queue()
        self._reader_thread: threading.Thread | None = None
        self._stderr_lines: list[str] = []
        self._stderr_thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._req_id = 0
        self._cancelled = False
        self._managed_temp_dirs: list[Path] = []
        self._version: str | None = None

    def __enter__(self) -> PhotoCraftClient:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def version(self) -> str:
        """Query the PhotoCraft CLI version string."""
        if self._version is None:
            flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
            proc = subprocess.run(
                [str(self.cli_path), "--version"],
                capture_output=True,
                text=True,
                timeout=10.0,
                check=True,
                creationflags=flags,
            )
            self._version = proc.stdout.strip()
            self.manifest.photocraft_version = self._version
        return self._version

    def start(self) -> None:
        """Start the persistent `photocraft-cli serve` process."""
        if self.is_running:
            return
        self._cancelled = False
        self.version()

        cmd = [str(self.cli_path), "serve", "--gpu" if self.use_gpu else "--no-gpu"]
        for root in self.read_roots:
            root.mkdir(parents=True, exist_ok=True)
            cmd.extend(["--automation-read-root", str(root)])
        cmd.extend(["--automation-write-root", str(self.write_root)])

        logger.debug("Starting PhotoCraft serve: %s", cmd)
        self._stdout_queue = queue.Queue()
        self._stderr_lines = []
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            creationflags=flags,
        )
        self._reader_thread = threading.Thread(
            target=self._pump_stdout, name="photocraft-stdout", daemon=True
        )
        self._stderr_thread = threading.Thread(
            target=self._pump_stderr, name="photocraft-stderr", daemon=True
        )
        self._reader_thread.start()
        self._stderr_thread.start()

    def _pump_stdout(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        try:
            for line in self._proc.stdout:
                self._stdout_queue.put(line)
        finally:
            self._stdout_queue.put(None)

    def _pump_stderr(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        for line in self._proc.stderr:
            stripped = line.rstrip()
            if stripped:
                self._stderr_lines.append(stripped)
                logger.warning("PhotoCraft stderr: %s", stripped)

    def cancel(self) -> None:
        """Cancel any in-flight operation by terminating the worker process."""
        self._cancelled = True
        self._terminate_process()

    def close(self) -> None:
        """Gracefully close the session and remove managed temporary directories."""
        try:
            if self._proc is not None and self._proc.poll() is None:
                if self._proc.stdin is not None:
                    try:
                        self._proc.stdin.close()
                    except OSError:
                        pass
                try:
                    self._proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    self._terminate_process()
        finally:
            self._proc = None
            self.cleanup_temp_dirs()

    def _terminate_process(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=3.0)
        self._proc = None

    def cleanup_temp_dirs(self) -> None:
        """Delete temporary working directories created inside `write_root`."""
        for d in self._managed_temp_dirs:
            shutil.rmtree(d, ignore_errors=True)
        self._managed_temp_dirs.clear()

    def create_working_copy(
        self,
        source_path: str | Path,
        *,
        work_dir: str | Path | None = None,
        name: str | None = None,
    ) -> Path:
        """Copy `source_path` into `write_root` without altering the original file."""
        src = self._validate_read_path(source_path)
        if not src.is_file():
            raise PhotoCraftPathError(f"Source file does not exist: {src}")

        dest_dir = (
            self._validate_write_path(work_dir)
            if work_dir is not None
            else self.allocate_temp_dir("work")
        )
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = self._validate_write_path(dest_dir / (name or src.name))
        if dest == src:
            raise PhotoCraftPathError("Working copy path must not match source path.")

        shutil.copy2(src, dest)
        self.manifest.source_path = str(src)
        self.manifest.source_sha256 = file_sha256(src)
        self.manifest.working_copy_path = str(dest)
        return dest

    def allocate_temp_dir(self, prefix: str = "session") -> Path:
        """Allocate a managed temporary directory strictly inside `write_root`."""
        temp_dir = (self.write_root / f"_{prefix}_{int(time.time() * 1000)}_{os.getpid()}").resolve()
        temp_dir.mkdir(parents=True, exist_ok=True)
        self._managed_temp_dirs.append(temp_dir)
        return temp_dir

    def _validate_read_path(self, path: str | Path) -> Path:
        resolved = Path(path).resolve()
        if not any(_is_within(resolved, root) for root in self.read_roots):
            raise PhotoCraftPathError(
                f"Read path '{resolved}' is outside approved read roots: {self.read_roots}"
            )
        return resolved

    def _validate_write_path(self, path: str | Path) -> Path:
        resolved = Path(path).resolve()
        if not _is_within(resolved, self.write_root):
            raise PhotoCraftPathError(
                f"Write path '{resolved}' is outside approved write root: {self.write_root}"
            )
        return resolved

    def request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Send one JSON-lines RPC request and return its `result` payload."""
        if self._cancelled:
            raise PhotoCraftSessionClosedError("PhotoCraft session was cancelled.")
        if not self.is_running:
            self.start()

        eff_timeout = self.default_timeout if timeout is None else float(timeout)
        with self._lock:
            assert self._proc is not None and self._proc.stdin is not None
            self._req_id += 1
            req_id = self._req_id
            payload: dict[str, Any] = {"id": req_id, "method": method}
            if params is not None:
                payload["params"] = params

            t0 = time.perf_counter()
            line_out = json.dumps(payload, ensure_ascii=False)
            logger.debug("-> %s", line_out)
            try:
                self._proc.stdin.write(line_out + "\n")
                self._proc.stdin.flush()
            except OSError as exc:
                self._terminate_process()
                raise PhotoCraftSessionClosedError(
                    f"Failed writing to PhotoCraft serve stdin: {exc}"
                ) from exc

            try:
                raw_line = self._stdout_queue.get(timeout=eff_timeout)
            except queue.Empty as exc:
                self._terminate_process()
                elapsed = (time.perf_counter() - t0) * 1000.0
                self.manifest.record(
                    method,
                    params or {},
                    ok=False,
                    command=params.get("command") if params else None,
                    error=f"Timeout after {eff_timeout:.1f}s",
                    duration_ms=elapsed,
                )
                raise PhotoCraftTimeoutError(
                    f"PhotoCraft `{method}` timed out after {eff_timeout:.1f}s"
                ) from exc

            elapsed = (time.perf_counter() - t0) * 1000.0
            if raw_line is None:
                stderr_msg = "\n".join(self._stderr_lines[-10:])
                self._proc = None
                raise PhotoCraftSessionClosedError(
                    f"PhotoCraft serve exited unexpectedly. stderr: {stderr_msg}"
                )

            logger.debug("<- %s", raw_line.strip())
            resp = json.loads(raw_line)
            if resp.get("id") != req_id:
                raise PhotoCraftError(
                    f"Protocol desync: expected id {req_id}, got {resp.get('id')}"
                )

            ok = bool(resp.get("ok"))
            result = resp.get("result")
            warnings = result.get("warnings", []) if isinstance(result, dict) else []
            cmd_name = params.get("command") if isinstance(params, dict) else None

            if not ok:
                err_msg = str(resp.get("error", "Unknown PhotoCraft error"))
                self.manifest.record(
                    method,
                    params or {},
                    ok=False,
                    command=cmd_name,
                    warnings=warnings,
                    error=err_msg,
                    duration_ms=elapsed,
                )
                raise PhotoCraftCommandError(method, err_msg, request_id=req_id)

            self.manifest.record(
                method,
                params or {},
                ok=True,
                command=cmd_name,
                warnings=warnings,
                duration_ms=elapsed,
            )
            return result if isinstance(result, dict) else {"value": result}

    def execute(
        self,
        command: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Run an engine command via `engine.execute`."""
        payload: dict[str, Any] = {"command": command}
        if params is not None:
            payload["params"] = params
        return self.request("engine.execute", payload, timeout=timeout)

    def batch(
        self,
        steps: list[dict[str, Any]],
        *,
        stop_on_error: bool = True,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Execute a batch of engine commands or RPC methods in one round-trip."""
        return self.request(
            "batch",
            {"steps": steps, "stopOnError": stop_on_error},
            timeout=timeout,
        )

    # --- Conceptual Document & Layer Operations ---

    def open_document(
        self, path: str | Path, *, approve_high_memory: bool = False
    ) -> dict[str, Any]:
        resolved = self._validate_read_path(path)
        return self.request(
            "doc.open",
            {"path": str(resolved), "approveHighMemory": approve_high_memory},
        )

    def new_document(
        self,
        width: int,
        height: int,
        *,
        name: str = "Untitled",
        background: str = "white",
        mode: str = "rgb",
        depth: int = 8,
        resolution: float = 72.0,
    ) -> dict[str, Any]:
        return self.request(
            "doc.new",
            {
                "width": int(width),
                "height": int(height),
                "name": name,
                "background": background,
                "mode": mode,
                "depth": int(depth),
                "resolution": float(resolution),
            },
        )

    def inspect_document(self, *, index: int | None = None) -> dict[str, Any]:
        params = {"index": index} if index is not None else {}
        return self.request("doc.inspect", params)

    def list_layers(self, *, index: int | None = None) -> list[dict[str, Any]]:
        info = self.inspect_document(index=index)
        return list(info.get("layers", []))

    def list_sessions(self) -> dict[str, Any]:
        return self.request("session.list", {})

    def select_document(self, index: int) -> dict[str, Any]:
        return self.request("doc.select", {"index": int(index)})

    def close_document(self, *, index: int | None = None) -> dict[str, Any]:
        params = {"index": index} if index is not None else {}
        return self.request("doc.close", params)

    def create_layer(
        self,
        *,
        name: str | None = None,
        opacity: float = 1.0,
        blend: str = "Normal",
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"opacity": float(opacity), "mode": blend}
        if name is not None:
            params["name"] = name
        return self.execute("layer.new.layer", params)

    def import_transparent_layer(
        self,
        path: str | Path,
        *,
        scale: float | None = None,
        fit: bool = True,
        center: list[float] | None = None,
        index: int | None = None,
    ) -> dict[str, Any]:
        resolved = self._validate_read_path(path)
        params: dict[str, Any] = {"path": str(resolved), "fit": fit}
        if scale is not None:
            params["scale"] = float(scale)
        if center is not None:
            params["center"] = center
        if index is not None:
            params["index"] = int(index)
        return self.request("doc.place", params)

    def select_layer(self, layer_id: int) -> dict[str, Any]:
        return self.execute("layer.select", {"layer": int(layer_id)})

    def set_layer_properties(
        self,
        layer_id: int | None = None,
        *,
        name: str | None = None,
        visible: bool | None = None,
        opacity: float | None = None,
        blend: str | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if layer_id is not None:
            params["layer"] = int(layer_id)
        if name is not None:
            params["name"] = name
        if visible is not None:
            params["visible"] = bool(visible)
        if opacity is not None:
            params["opacity"] = float(opacity)
        if blend is not None:
            params["blend"] = blend
        return self.execute("layer.setProps", params)

    def translate_layer(
        self,
        dx: int,
        dy: int,
        *,
        layer_id: int | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"dx": int(dx), "dy": int(dy)}
        if layer_id is not None:
            params["layer"] = int(layer_id)
        return self.execute("layer.translate", params)

    def transform_layer(
        self,
        *,
        layer_id: int | None = None,
        scale_x: float | None = None,
        scale_y: float | None = None,
        rotate: float | None = None,
        dx: float | None = None,
        dy: float | None = None,
        reference: str = "center",
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"reference": reference}
        if layer_id is not None:
            params["layer"] = int(layer_id)
        if scale_x is not None:
            params["scaleX"] = float(scale_x)
        if scale_y is not None:
            params["scaleY"] = float(scale_y)
        if rotate is not None:
            params["rotate"] = float(rotate)
        if dx is not None:
            params["dx"] = float(dx)
        if dy is not None:
            params["dy"] = float(dy)
        return self.execute("edit.transform", params)

    def apply_adjustment(
        self,
        adjustment_name: str,
        params: dict[str, Any],
        *,
        as_layer: bool = True,
    ) -> dict[str, Any]:
        if adjustment_name not in ADJUSTMENT_COMMANDS:
            raise PhotoCraftCommandError(
                "apply_adjustment",
                f"Unsupported adjustment '{adjustment_name}'. Supported: {sorted(ADJUSTMENT_COMMANDS)}",
            )
        layer_cmd, direct_cmd = ADJUSTMENT_COMMANDS[adjustment_name]
        cmd = layer_cmd if as_layer else direct_cmd
        return self.execute(cmd, params)

    def apply_effect(
        self,
        effect_name: str,
        params: dict[str, Any] | None = None,
        *,
        layer_id: int | None = None,
    ) -> dict[str, Any]:
        if effect_name not in EFFECT_COMMANDS:
            raise PhotoCraftCommandError(
                "apply_effect",
                f"Unsupported effect '{effect_name}'. Supported: {sorted(EFFECT_COMMANDS)}",
            )
        cmd = EFFECT_COMMANDS[effect_name]
        eff_params = dict(params or {})
        if layer_id is not None and cmd.startswith("layer.layerStyle."):
            eff_params["layer"] = int(layer_id)
        elif layer_id is not None:
            self.select_layer(layer_id)
        return self.execute(cmd, eff_params)

    def undo(self) -> dict[str, Any]:
        return self.execute("edit.undo", {})

    def redo(self) -> dict[str, Any]:
        return self.execute("edit.redo", {})

    def render_preview(
        self,
        *,
        max_side: int = 512,
        path: str | Path | None = None,
        index: int | None = None,
    ) -> bytes | Path:
        params: dict[str, Any] = {"maxSide": int(max_side)}
        if index is not None:
            params["index"] = int(index)
        if path is not None:
            resolved = self._validate_write_path(path)
            resolved.parent.mkdir(parents=True, exist_ok=True)
            params["path"] = str(resolved)
            try:
                self.request("doc.render", params)
                return resolved
            except PhotoCraftCommandError as exc:
                if not self._is_render_limit_error(exc):
                    raise
                raw = self._render_via_png_export(max_side=int(max_side), index=index)
                resolved.write_bytes(raw)
                return resolved

        try:
            res = self.request("doc.render", params)
            b64 = res.get("base64", "")
            return base64.b64decode(b64)
        except PhotoCraftCommandError as exc:
            if not self._is_render_limit_error(exc):
                raise
            return self._render_via_png_export(max_side=int(max_side), index=index)

    @staticmethod
    def _is_render_limit_error(exc: PhotoCraftCommandError) -> bool:
        msg = str(exc).lower()
        return (
            "5242880" in msg
            or "67108864" in msg
            or "exceeds" in msg
            or "automation png" in msg
        )

    def _render_via_png_export(self, *, max_side: int, index: int | None) -> bytes:
        """Fallback when doc.render exceeds 5 MiB PNG or 67 MP source ceilings."""
        tmp_dir = self.allocate_temp_dir("render_fb")
        tmp_png = tmp_dir / "composite.png"
        try:
            self.export_png(tmp_png, index=index)
            with Image.open(tmp_png) as im:
                if max_side > 0 and max(im.size) > max_side:
                    im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, format="PNG")
                return buf.getvalue()
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            if tmp_dir in self._managed_temp_dirs:
                self._managed_temp_dirs.remove(tmp_dir)

    def save_document(
        self,
        path: str | Path,
        *,
        quality: int | None = None,
        maximize_compatibility: bool | None = None,
        index: int | None = None,
    ) -> dict[str, Any]:
        resolved = self._validate_write_path(path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        params: dict[str, Any] = {"path": str(resolved)}
        if quality is not None:
            params["quality"] = int(quality)
        if maximize_compatibility is not None:
            params["maximizeCompatibility"] = bool(maximize_compatibility)
        if index is not None:
            params["index"] = int(index)
        return self.request("doc.save", params)

    def export_png(self, path: str | Path, *, index: int | None = None) -> dict[str, Any]:
        target = Path(path)
        if target.suffix.lower() != ".png":
            raise PhotoCraftPathError(f"Expected .png extension for PNG export, got: {target}")
        return self.save_document(target, index=index)

    def export_jpeg(
        self, path: str | Path, *, quality: int = 92, index: int | None = None
    ) -> dict[str, Any]:
        target = Path(path)
        if target.suffix.lower() not in {".jpg", ".jpeg"}:
            raise PhotoCraftPathError(f"Expected .jpg/.jpeg extension, got: {target}")
        if not 1 <= int(quality) <= 100:
            raise ValueError(f"JPEG quality must be in 1..100, got {quality}")
        return self.save_document(target, quality=int(quality), index=index)
