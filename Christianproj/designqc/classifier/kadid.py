"""Build source-disjoint defect patch datasets from KADID-10k."""

from __future__ import annotations

import csv
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .model import CLASS_TO_IDX, DEFECT_CLASSES

KADID_DISTORTION_TO_CLASS: dict[int, str] = {
    1: "blur",  # Gaussian blur
    2: "blur",  # Lens blur
    3: "blur",  # Motion blur
    10: "jpeg_artifacts",
    11: "noise",  # White noise
    12: "noise",  # Color white noise
    13: "noise",  # Impulse noise
    14: "noise",  # Multiplicative noise
    21: "pixelated",
}

_SPLITS = ("train", "val", "test")
_ARRAY_KEYS = tuple(f"{kind}_{split}" for split in _SPLITS for kind in ("x", "y"))


def parse_kadid_filename(name: str) -> tuple[int, int, int] | None:
    """Return the reference ID, distortion ID, and level of a distorted PNG."""
    match = re.fullmatch(r"I([0-9]+)_([0-9]+)_([0-9]+)\.png", name)
    if match is None:
        return None
    ref_id, distortion_id, level = match.groups()
    return int(ref_id), int(distortion_id), int(level)


def parse_kadid_ref_id(name: str) -> int | None:
    """Return the source ID of a pristine KADID PNG."""
    match = re.fullmatch(r"I([0-9]+)\.png", name)
    return int(match[1]) if match else None


def _read_dmos(path: Path) -> dict[str, float]:
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return {
            row["dist_img"]: float(row["dmos"])
            for row in csv.DictReader(handle)
            if row.get("dmos")
        }


def _split_sources(
    source_ids: list[int], train_ratio: float, val_ratio: float, rng: np.random.Generator
) -> dict[int, str]:
    rng.shuffle(source_ids)
    count = len(source_ids)
    min_train = int(train_ratio > 0)
    min_val = int(val_ratio > 0)
    min_test = int(train_ratio + val_ratio < 1)
    n_train = min(max(round(count * train_ratio), min_train), count - min_val - min_test)
    n_val = min(max(round(count * val_ratio), min_val), count - n_train - min_test)
    if not min_test:
        n_val = count - n_train
    n_train_val = n_train + n_val
    return {
        source_id: split
        for split, ids in zip(
            _SPLITS,
            (source_ids[:n_train], source_ids[n_train:n_train_val], source_ids[n_train_val:]),
        )
        for source_id in ids
    }


def _meta_path(npz_path: Path) -> Path:
    return npz_path.with_name(f"{npz_path.stem}_meta.json")


def _assemble_patch_dataset(
    patches: dict[str, list[np.ndarray]],
    records: dict[str, list[dict[str, Any]]],
    patch_size: int,
    seed: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "classes": list(DEFECT_CLASSES),
        "patch_size": patch_size,
        "seed": seed,
        "metadata": [],
    }
    for split in _SPLITS:
        order = rng.permutation(len(records[split]))
        shuffled_records = [records[split][index] for index in order]
        result["metadata"].extend(shuffled_records)
        result[f"x_{split}"] = (
            np.stack([patches[split][index] for index in order])
            if len(order)
            else np.empty((0, 3, patch_size, patch_size), dtype=np.float32)
        )
        result[f"y_{split}"] = np.array([record["label"] for record in shuffled_records], dtype=np.int64)
    return result


def _save_patch_dataset(result: dict[str, Any], save_path: str | Path) -> None:
    npz_path = Path(save_path)
    if npz_path.suffix != ".npz":
        npz_path = npz_path.with_name(f"{npz_path.name}.npz")
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path, **{key: result[key] for key in _ARRAY_KEYS})
    _meta_path(npz_path).write_text(
        json.dumps({key: result[key] for key in ("classes", "patch_size", "seed", "metadata")}),
        encoding="utf-8",
    )


def generate_kadid_defect_dataset(
    kadid_dir: str | Path,
    *,
    patch_size: int = 32,
    patches_per_class_per_source: int = 12,
    levels: tuple[int, ...] = (2, 3, 4, 5),
    seed: int = 2026,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    save_path: str | Path | None = None,
    distortion_map: dict[int, str] | None = None,
    show_progress: bool = True,
    min_edge: float = 12.0,
    min_std: float = 14.0,
) -> dict[str, Any]:
    """Sample balanced NCHW patches and partition them by pristine source.

    Each source must have a reference large enough for a patch and at least
    one eligible distorted image for every defect class. Coordinate sampling
    prefers reference crops that meet the edge and standard deviation thresholds.
    """
    if patch_size <= 0 or patches_per_class_per_source <= 0:
        raise ValueError("patch_size and patches_per_class_per_source must be positive")
    if not (0 <= train_ratio <= 1 and 0 <= val_ratio <= 1 and train_ratio + val_ratio <= 1):
        raise ValueError("train_ratio and val_ratio must be nonnegative and sum to at most 1")

    images_dir = Path(kadid_dir) / "images"
    if not images_dir.is_dir():
        raise FileNotFoundError(f"KADID images directory does not exist: {images_dir}")

    mapping = KADID_DISTORTION_TO_CLASS if distortion_map is None else distortion_map
    defect_classes = set(DEFECT_CLASSES) - {"clean"}
    if unknown_classes := set(mapping.values()) - defect_classes:
        raise ValueError(f"Invalid KADID defect classes: {sorted(unknown_classes)}")

    references: dict[int, Path] = {}
    variants: dict[tuple[int, str], list[tuple[Path, int, int]]] = defaultdict(list)
    for path in sorted(images_dir.iterdir()):
        if not path.is_file():
            continue
        ref_id = parse_kadid_ref_id(path.name)
        if ref_id is not None:
            if ref_id in references:
                raise ValueError(f"Multiple KADID references for source {ref_id}")
            references[ref_id] = path
        elif parsed := parse_kadid_filename(path.name):
            ref_id, distortion_id, level = parsed
            if distortion_id in mapping and level in levels:
                variants[ref_id, mapping[distortion_id]].append((path, distortion_id, level))

    if len(references) < 3:
        raise ValueError("KADID requires at least 3 reference images")
    for ref_id, ref_path in references.items():
        missing = sorted(name for name in defect_classes if (ref_id, name) not in variants)
        if missing:
            raise ValueError(f"KADID source {ref_path.name} has no eligible images for: {', '.join(missing)}")

    from PIL import Image

    from .dataset import _sample_informative_coords

    rng = np.random.default_rng(seed)
    split_by_id = _split_sources(sorted(references), train_ratio, val_ratio, rng)
    dmos = _read_dmos(Path(kadid_dir) / "dmos.csv")
    patches: dict[str, list[np.ndarray]] = {split: [] for split in _SPLITS}
    records: dict[str, list[dict[str, Any]]] = {split: [] for split in _SPLITS}

    def read_rgb(path: Path) -> np.ndarray:
        with Image.open(path) as image:
            return np.asarray(image.convert("RGB"), dtype=np.uint8)

    t_start = time.perf_counter()
    total_refs = len(references)
    for source_idx, (ref_id, ref_path) in enumerate(references.items(), start=1):
        split = split_by_id[ref_id]
        clean_arr = read_rgb(ref_path)
        if min(clean_arr.shape[:2]) < patch_size:
            raise ValueError(f"KADID reference {ref_path.name} is smaller than patch_size {patch_size}")

        for name in DEFECT_CLASSES:
            if name == "clean":
                selections = [(ref_path, None, None, patches_per_class_per_source)]
            else:
                candidates = variants[ref_id, name]
                base, extra = divmod(patches_per_class_per_source, len(candidates))
                selections = [
                    (*candidates[index], base + (rank < extra))
                    for rank, index in enumerate(rng.permutation(len(candidates)))
                    if base or rank < extra
                ]

            for path, distortion_id, level, count in selections:
                if distortion_id is None:
                    image_arr = clean_arr
                    coords = _sample_informative_coords(
                        clean_arr, patch_size, count, rng, min_std=min_std, min_edge=min_edge
                    )
                else:
                    image_arr = read_rgb(path)
                    height, width = image_arr.shape[:2]
                    if min(height, width) < patch_size:
                        image_arr = np.pad(
                            image_arr,
                            ((0, max(0, patch_size - height)), (0, max(0, patch_size - width)), (0, 0)),
                            mode="edge",
                        )
                    coords = [
                        _sample_informative_coords(
                            clean_arr, patch_size, 1, rng, min_std=min_std, min_edge=min_edge
                        )[0]
                        for _ in range(count)
                    ]

                height, width = image_arr.shape[:2]
                for y, x in coords:
                    y, x = min(y, height - patch_size), min(x, width - patch_size)
                    crop = image_arr[y : y + patch_size, x : x + patch_size]
                    patches[split].append(crop.transpose(2, 0, 1).astype(np.float32) / 255.0)
                    records[split].append(
                        {
                            "source_id": ref_id,
                            "split": split,
                            "label": CLASS_TO_IDX[name],
                            "defect_name": name,
                            "ref_img": ref_path.name,
                            "dist_img": path.name if distortion_id is not None else None,
                            "distortion_id": distortion_id,
                            "level": level,
                            "dmos": dmos.get(path.name),
                            "region": [x, y, patch_size, patch_size],
                            "seed": seed,
                        }
                    )

        if show_progress and (source_idx == 1 or source_idx % 5 == 0 or source_idx == total_refs):
            elapsed = time.perf_counter() - t_start
            eta_s = elapsed * (total_refs - source_idx) / source_idx
            print(
                f"[KADID] {source_idx}/{total_refs} sources ({source_idx / total_refs:.0%}) | "
                f"{elapsed:.1f}s elapsed | ~{eta_s:.0f}s left",
                flush=True,
            )

    result = _assemble_patch_dataset(patches, records, patch_size, seed, rng)
    if save_path is not None:
        _save_patch_dataset(result, save_path)
    return result


def load_cached_patch_dataset(npz_path: str | Path) -> dict[str, Any]:
    """Load patch arrays and their class order, defaulting to the V2 order."""
    npz_path = Path(npz_path)
    meta_path = _meta_path(npz_path)
    classes = list(DEFECT_CLASSES)
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        classes = list(meta.get("classes", classes))
    with np.load(npz_path, allow_pickle=False) as arrays:
        return {"classes": classes, **{key: arrays[key] for key in _ARRAY_KEYS}}


def mix_patch_datasets(
    datasets: list[dict[str, Any]], *, seed: int = 2026
) -> dict[str, Any]:
    """Concatenate corresponding splits and shuffle each patch with its label."""
    if not datasets:
        raise ValueError("At least one patch dataset is required")
    classes = list(datasets[0]["classes"])
    if any(list(dataset["classes"]) != classes for dataset in datasets):
        raise ValueError("Patch datasets must use the same classes in the same order")

    patch_shape = datasets[0]["x_train"].shape[1:]
    rng = np.random.default_rng(seed)
    result: dict[str, Any] = {"classes": classes}
    for split in _SPLITS:
        x_key, y_key = f"x_{split}", f"y_{split}"
        xs = [dataset[x_key] for dataset in datasets]
        ys = [dataset[y_key] for dataset in datasets]
        for x, y in zip(xs, ys):
            if x.ndim != 4 or x.shape[1:] != patch_shape:
                raise ValueError(f"Patch datasets must have matching NCHW patch shapes ({x_key})")
            if y.shape != (len(x),):
                raise ValueError(f"{y_key} must have one label per patch")

        x_all = np.concatenate(xs, axis=0)
        y_all = np.concatenate(ys, axis=0)
        order = rng.permutation(len(y_all))
        result[x_key], result[y_key] = x_all[order], y_all[order]
    return result
