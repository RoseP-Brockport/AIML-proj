"""Model checkpoint serialization for Sequential networks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from engine.layers import Sequential


def save_checkpoint(
    model: Sequential,
    path: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save parameters, state buffers, and optional JSON metadata to an .npz checkpoint."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    for idx, (param, _grad) in enumerate(model.parameters()):
        arrays[f"param_{idx}"] = np.asarray(param)
    if hasattr(model, "buffers"):
        for idx, buf in enumerate(model.buffers()):
            arrays[f"buffer_{idx}"] = np.asarray(buf)
    if metadata is not None:
        arrays["__metadata_json__"] = np.array(json.dumps(metadata))
    np.savez_compressed(target, **arrays)
    return target


def load_checkpoint(
    model: Sequential, path: str | Path
) -> dict[str, Any] | None:
    """Load parameters and state buffers in-place and return metadata if present."""
    src = Path(path)
    params = list(model.parameters())
    buffers = list(model.buffers()) if hasattr(model, "buffers") else []
    with np.load(src, allow_pickle=False) as data:
        expected = [k for k in data.files if k.startswith("param_")]
        if len(expected) != len(params):
            raise ValueError(
                f"Checkpoint parameter count ({len(expected)}) does not match model ({len(params)})."
            )
        expected_buffers = [k for k in data.files if k.startswith("buffer_")]
        if len(expected_buffers) != len(buffers):
            raise ValueError(
                f"Checkpoint buffer count ({len(expected_buffers)}) does not match model ({len(buffers)})."
            )
        buffer_arrays = []
        for idx, buf in enumerate(buffers):
            key = f"buffer_{idx}"
            if key not in data.files:
                raise ValueError(f"Checkpoint is missing {key}.")
            arr = data[key]
            if arr.shape != buf.shape:
                raise ValueError(
                    f"Shape mismatch on {key}: checkpoint {arr.shape} vs model {buf.shape}"
                )
            buffer_arrays.append(arr)

        for idx, (param, _grad) in enumerate(params):
            arr = data[f"param_{idx}"]
            if arr.shape != param.shape:
                raise ValueError(
                    f"Shape mismatch on param_{idx}: checkpoint {arr.shape} vs model {param.shape}"
                )
            param[...] = arr.astype(param.dtype, copy=False)

        for buf, arr in zip(buffers, buffer_arrays):
            buf[...] = arr.astype(buf.dtype, copy=False)

        if "__metadata_json__" in data.files:
            return json.loads(str(data["__metadata_json__"].item()))
    return None
