"""Tests for KADID patch sampling, provenance, and NumPy cache utilities."""

from __future__ import annotations

import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from designqc.classifier import (
    DEFECT_CLASSES,
    KADID_DISTORTION_TO_CLASS,
    generate_kadid_defect_dataset,
    load_cached_patch_dataset,
    mix_patch_datasets,
)
from designqc.classifier.kadid import parse_kadid_filename, parse_kadid_ref_id

SPLITS = ("train", "val", "test")


@pytest.fixture
def kadid_dir(tmp_path: Path) -> Path:
    image_module = pytest.importorskip("PIL.Image")
    pytest.importorskip("cv2")
    root = tmp_path / "kadid10k"
    images = root / "images"
    images.mkdir(parents=True)
    for source_id in range(1, 11):
        reference = f"I{source_id:02d}"
        image_module.new("L", (64, 64), source_id).save(images / f"{reference}.png")
        for distortion in (1, 4, 10, 11, 21):
            for level in range(1, 6):
                size = (24, 41) if (distortion, level) == (21, 5) else (64, 64)
                image_module.new("RGB", size, (source_id, distortion, level)).save(
                    images / f"{reference}_{distortion:02d}_{level:02d}.png"
                )
    (root / "dmos.csv").write_text(
        "dist_img,ref_img,dmos,var\nI01_01_02.png,I01.png,4.33,0.869\n",
        encoding="utf-8",
    )
    return root


def test_kadid_filename_parsing_and_default_mapping() -> None:
    assert parse_kadid_filename("I81_21_05.png") == (81, 21, 5)
    assert parse_kadid_filename("I1_2_3.png") == (1, 2, 3)
    assert parse_kadid_filename("I01.png") is None
    assert parse_kadid_filename("I01_02_03.png.bak") is None
    assert parse_kadid_ref_id("I81.png") == 81
    assert parse_kadid_ref_id("I81_21_05.png") is None
    assert parse_kadid_ref_id("other.png") is None
    assert KADID_DISTORTION_TO_CLASS == {
        1: "blur", 2: "blur", 3: "blur", 10: "jpeg_artifacts",
        11: "noise", 12: "noise", 13: "noise", 14: "noise", 21: "pixelated",
    }


def test_kadid_requires_three_references_and_all_defect_classes(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="images directory"):
        generate_kadid_defect_dataset(tmp_path)
    images = tmp_path / "images"
    images.mkdir()
    for source_id in (1, 2):
        (images / f"I{source_id:02d}.png").touch()
    with pytest.raises(ValueError, match="at least 3 reference images"):
        generate_kadid_defect_dataset(tmp_path)
    (images / "I03.png").touch()
    with pytest.raises(ValueError, match="no eligible images"):
        generate_kadid_defect_dataset(tmp_path)


def test_kadid_sampling_is_source_disjoint_balanced_and_filtered(kadid_dir: Path) -> None:
    dataset = generate_kadid_defect_dataset(kadid_dir, patches_per_class_per_source=6)

    assert dataset["classes"] == list(DEFECT_CLASSES)
    assert dataset["patch_size"] == 32
    assert dataset["seed"] == 2026
    metadata = dataset["metadata"]
    sources_by_split = []
    for split, source_count in zip(SPLITS, (7, 2, 1)):
        records = [record for record in metadata if record["split"] == split]
        sources = {record["source_id"] for record in records}
        sources_by_split.append(sources)
        assert len(sources) == source_count
        assert Counter((r["source_id"], r["defect_name"]) for r in records) == {
            (source_id, name): 6 for source_id in sources for name in DEFECT_CLASSES
        }
        x, y = dataset[f"x_{split}"], dataset[f"y_{split}"]
        count = source_count * len(DEFECT_CLASSES) * 6
        assert x.shape == (count, 3, 32, 32)
        assert y.shape == (count,)
        assert x.dtype == np.float32
        assert y.dtype == np.int64
        assert np.all((0 <= x) & (x <= 1))
        np.testing.assert_array_equal(y, [r["label"] for r in records])
        np.testing.assert_array_equal(np.bincount(y), [source_count * 6] * len(DEFECT_CLASSES))
        for patch, record in zip(x, records):
            source_id, distortion_id, level = record["source_id"], record["distortion_id"], record["level"]
            pixel = (source_id, distortion_id, level) if distortion_id else (source_id,) * 3
            np.testing.assert_allclose(patch[:, 0, 0], np.array(pixel) / 255.0)

    assert set.union(*sources_by_split) == set(range(1, 11))
    assert all(a.isdisjoint(b) for a, b in combinations(sources_by_split, 2))
    distorted = [record for record in metadata if record["dist_img"] is not None]
    assert {r["distortion_id"] for r in distorted} == {1, 10, 11, 21}
    assert {r["level"] for r in distorted} == {2, 3, 4, 5}
    variants = Counter(r["dist_img"] for r in distorted)
    assert len(variants) == 10 * 4 * 4
    assert set(variants.values()) == {1, 2}
    assert {r["dist_img"]: r["dmos"] for r in distorted if r["dmos"] is not None} == {
        "I01_01_02.png": 4.33,
    }


def test_kadid_saved_dataset_roundtrip(kadid_dir: Path, tmp_path: Path) -> None:
    npz_path = tmp_path / "cache" / "patches.npz"
    generated = generate_kadid_defect_dataset(
        kadid_dir, patches_per_class_per_source=2, save_path=npz_path
    )
    cached = load_cached_patch_dataset(npz_path)
    assert cached.keys() == {"classes", *(f"{kind}_{split}" for split in SPLITS for kind in ("x", "y"))}
    assert cached["classes"] == generated["classes"]
    for split in SPLITS:
        np.testing.assert_array_equal(cached[f"x_{split}"], generated[f"x_{split}"])
        np.testing.assert_array_equal(cached[f"y_{split}"], generated[f"y_{split}"])
    meta = json.loads(npz_path.with_name("patches_meta.json").read_text(encoding="utf-8"))
    assert meta == {key: generated[key] for key in ("classes", "patch_size", "seed", "metadata")}


def _numpy_dataset(offset: int) -> dict:
    dataset = {"classes": list(DEFECT_CLASSES)}
    for index, split in enumerate(SPLITS):
        values = np.arange(index * 10 + offset, index * 10 + offset + 4)
        dataset[f"x_{split}"] = np.broadcast_to(
            values[:, None, None, None].astype(np.float32), (4, 3, 32, 32)
        )
        dataset[f"y_{split}"] = values.astype(np.int64) % len(DEFECT_CLASSES)
    return dataset


def test_load_numpy_cache_without_image_dependencies(tmp_path: Path) -> None:
    npz_path = tmp_path / "existing.npz"
    dataset = _numpy_dataset(0)
    np.savez_compressed(npz_path, **{key: value for key, value in dataset.items() if key != "classes"})
    loaded = load_cached_patch_dataset(npz_path)
    assert loaded["classes"] == dataset["classes"]
    for split in SPLITS:
        np.testing.assert_array_equal(loaded[f"x_{split}"], dataset[f"x_{split}"])
        np.testing.assert_array_equal(loaded[f"y_{split}"], dataset[f"y_{split}"])


def test_mix_patch_datasets_keeps_patches_and_labels_together() -> None:
    datasets = [_numpy_dataset(0), _numpy_dataset(4)]
    mixed = mix_patch_datasets(datasets, seed=42)
    repeated = mix_patch_datasets(datasets, seed=42)
    assert mixed["classes"] == list(DEFECT_CLASSES)
    for index, split in enumerate(SPLITS):
        x, y = mixed[f"x_{split}"], mixed[f"y_{split}"]
        assert x.shape == (8, 3, 32, 32)
        assert x.dtype == np.float32
        assert y.dtype == np.int64
        values = x[:, 0, 0, 0].astype(np.int64)
        expected = np.arange(index * 10, index * 10 + 8)
        np.testing.assert_array_equal(np.sort(values), expected)
        assert not np.array_equal(values, expected)
        np.testing.assert_array_equal(y, values % len(DEFECT_CLASSES))
        np.testing.assert_array_equal(x, repeated[f"x_{split}"])
        np.testing.assert_array_equal(y, repeated[f"y_{split}"])


def test_mix_patch_datasets_validates_classes_and_shapes() -> None:
    baseline = _numpy_dataset(0)
    other = _numpy_dataset(4)
    with pytest.raises(ValueError, match="At least one"):
        mix_patch_datasets([])
    with pytest.raises(ValueError, match="same classes"):
        mix_patch_datasets([baseline, {**other, "classes": list(reversed(DEFECT_CLASSES))}])
    with pytest.raises(ValueError, match="patch shapes"):
        mix_patch_datasets([baseline, {**other, "x_test": other["x_test"][:, :, :16, :]}])
    with pytest.raises(ValueError, match="one label per patch"):
        mix_patch_datasets([baseline, {**other, "y_val": other["y_val"][:1]}])
