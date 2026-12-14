"""Integration tests for source-disjoint real-world patch datasets."""

from __future__ import annotations

import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from designqc.classifier import DEFECT_CLASSES, load_cached_patch_dataset, mix_patch_datasets

SPLITS = ("train", "val", "test")


def _assert_balanced_source_splits(dataset: dict, source_count: int, per_class: int) -> None:
    assert dataset["classes"] == list(DEFECT_CLASSES)
    assert dataset["patch_size"] == 32
    metadata = dataset["metadata"]
    split_sources = []
    for split in SPLITS:
        records = [record for record in metadata if record["split"] == split]
        sources = {record["source_id"] for record in records}
        assert sources
        split_sources.append(sources)
        assert Counter((record["source_id"], record["defect_name"]) for record in records) == {
            (source, name): per_class for source in sources for name in DEFECT_CLASSES
        }

        x, y = dataset[f"x_{split}"], dataset[f"y_{split}"]
        assert x.dtype == np.float32
        assert y.dtype == np.int64
        assert x.shape == (len(records), 3, 32, 32)
        assert y.shape == (len(records),)
        assert np.all((0 <= x) & (x <= 1))
        np.testing.assert_array_equal(y, [DEFECT_CLASSES.index(r["defect_name"]) for r in records])
        np.testing.assert_array_equal(y, [r["label"] for r in records])
    assert all(a.isdisjoint(b) for a, b in combinations(split_sources, 2))
    assert len(set.union(*split_sources)) == source_count


def test_typography_ui_balanced_source_splits_and_mixing() -> None:
    pytest.importorskip("PIL.Image")
    pytest.importorskip("cv2")
    from designqc.classifier import generate_defect_dataset, generate_typography_ui_dataset

    options = {"num_sources": 6, "patches_per_class_per_source": 2}
    typography = generate_typography_ui_dataset(**options)
    repeated = generate_typography_ui_dataset(**options)
    _assert_balanced_source_splits(typography, source_count=6, per_class=2)
    assert typography["metadata"] == repeated["metadata"]

    synthetic = generate_defect_dataset(**options)
    mixed = mix_patch_datasets([typography, synthetic])
    assert mixed["classes"] == typography["classes"]
    for split in SPLITS:
        x_key, y_key = f"x_{split}", f"y_{split}"
        np.testing.assert_array_equal(typography[x_key], repeated[x_key])
        np.testing.assert_array_equal(typography[y_key], repeated[y_key])
        assert mixed[x_key].shape == (len(typography[x_key]) + len(synthetic[x_key]), 3, 32, 32)
        np.testing.assert_array_equal(
            np.sort(mixed[y_key]), np.sort(np.concatenate([typography[y_key], synthetic[y_key]]))
        )

    with pytest.raises(ValueError, match="num_sources must be at least 6"):
        generate_typography_ui_dataset(num_sources=5)


def test_custom_artwork_resizing_splits_and_cache(tmp_path: Path) -> None:
    image = pytest.importorskip("PIL.Image")
    image_ops = pytest.importorskip("PIL.ImageOps")
    pytest.importorskip("cv2")
    from designqc.classifier import generate_custom_artwork_defect_dataset

    root = tmp_path / "artwork"
    (root / "nested").mkdir(parents=True)
    expected_sizes = {
        "wide.PNG": ([240, 120], [96, 48]),
        "nested/tall.webp": ([90, 180], [48, 96]),
        "regular.png": ([64, 64], [64, 64]),
    }
    rng = np.random.default_rng(11)
    for path, ((w, h), _) in expected_sizes.items():
        pixels = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        source = image.fromarray(pixels)
        if path == "wide.PNG":
            source = source.transpose(image.Transpose.ROTATE_90)
            exif = source.getexif()
            exif[274] = 6
            source.save(root / path, exif=exif)
        else:
            source.save(root / path)
    image.new("RGB", (31, 64)).save(root / "tiny.png")
    image.new("RGB", (240, 48)).save(root / "too_narrow_after_resize.png")
    (root / "unreadable.webp").write_bytes(b"invalid WebP")

    npz_path = tmp_path / "cache" / "artwork.npz"
    dataset = generate_custom_artwork_defect_dataset(
        root, max_side=96, patches_per_class_per_source=3, save_path=npz_path
    )
    _assert_balanced_source_splits(dataset, source_count=3, per_class=3)
    sources = {record["source_path"] for record in dataset["metadata"]}
    assert sources == set(expected_sizes)
    for source_id, path in enumerate(sorted(sources)):
        original, resized = expected_sizes[path]
        with image.open(root / path) as opened:
            reference = image_ops.exif_transpose(opened).convert("RGB")
        if original != resized:
            reference = reference.resize(tuple(resized), image.Resampling.LANCZOS)

        for split in SPLITS:
            records = [r for r in dataset["metadata"] if r["split"] == split]
            for patch, record in zip(dataset[f"x_{split}"], records):
                if record["source_path"] != path:
                    continue
                assert record["source_id"] == source_id
                assert record["original_size"] == original
                assert record["source_size"] == resized
                assert record["seed"] == dataset["seed"] == 2026
                x, y, w, h = record["region"]
                assert w == h == 32
                assert 0 <= x <= resized[0] - w and 0 <= y <= resized[1] - h
                if record["defect_name"] == "clean":
                    clean = reference
                    if record["params"].get("benign_resample"):
                        smaller = tuple(round(side * 0.92) for side in resized)
                        clean = clean.resize(smaller, image.Resampling.LANCZOS).resize(
                            tuple(resized), image.Resampling.LANCZOS
                        )
                    expected = np.asarray(clean.crop((x, y, x + w, y + h)), dtype=np.float32)
                    np.testing.assert_array_equal(patch, expected.transpose(2, 0, 1) / 255.0)

    cached = load_cached_patch_dataset(npz_path)
    assert cached["classes"] == dataset["classes"]
    for split in SPLITS:
        for kind in ("x", "y"):
            key = f"{kind}_{split}"
            np.testing.assert_array_equal(cached[key], dataset[key])
    metadata = json.loads(npz_path.with_name("artwork_meta.json").read_text(encoding="utf-8"))
    assert metadata == {key: dataset[key] for key in ("classes", "patch_size", "seed", "metadata")}


def test_custom_artwork_validates_source_directory(tmp_path: Path) -> None:
    image = pytest.importorskip("PIL.Image")
    pytest.importorskip("cv2")
    from designqc.classifier import generate_custom_artwork_defect_dataset

    with pytest.raises(FileNotFoundError, match="Artwork image directory"):
        generate_custom_artwork_defect_dataset(tmp_path / "missing")
    for name in ("one.png", "two.webp"):
        image.new("RGB", (64, 64)).save(tmp_path / name)
    image.new("RGB", (16, 64)).save(tmp_path / "tiny.png")
    (tmp_path / "unreadable.png").write_bytes(b"invalid PNG")
    with pytest.raises(ValueError, match="at least 3 valid source images"):
        generate_custom_artwork_defect_dataset(tmp_path)


@pytest.mark.parametrize(
    "options",
    [
        {"patch_size": 0},
        {"patches_per_class_per_source": 0},
        {"max_side": 31},
        {"train_ratio": -0.1},
        {"val_ratio": 1.1},
        {"train_ratio": 0.8, "val_ratio": 0.3},
    ],
)
def test_custom_artwork_validates_options(tmp_path: Path, options: dict) -> None:
    pytest.importorskip("PIL.Image")
    pytest.importorskip("cv2")
    from designqc.classifier import generate_custom_artwork_defect_dataset

    with pytest.raises(ValueError):
        generate_custom_artwork_defect_dataset(tmp_path / "missing", **options)


def test_kadid_prefers_sharp_regions_and_falls_back_on_uniform_inputs(tmp_path: Path) -> None:
    image = pytest.importorskip("PIL.Image")
    cv2 = pytest.importorskip("cv2")
    from designqc.classifier import generate_kadid_defect_dataset

    images = tmp_path / "images"
    images.mkdir()
    uniform = np.full((128, 192), 128, dtype=np.uint8)
    textured = uniform.copy()
    checker = np.indices((80, 64)).sum(axis=0) % 2
    textured[24:104, 22:86] = 124 + 8 * checker
    textured[24:104, 106:170] = 20 + 215 * checker
    for source_id, pixels in enumerate((textured, textured, uniform), start=1):
        reference = f"I{source_id:02d}"
        image.fromarray(pixels).save(images / f"{reference}.png")
        for distortion in (1, 10, 11, 21):
            image.fromarray(pixels).save(images / f"{reference}_{distortion:02d}_02.png")

    options = {"patches_per_class_per_source": 16, "min_std": 0.0, "show_progress": False}
    permissive = generate_kadid_defect_dataset(tmp_path, min_edge=0.0, **options)
    selective = generate_kadid_defect_dataset(tmp_path, min_edge=180.0, **options)
    _assert_balanced_source_splits(selective, source_count=3, per_class=16)

    edges = np.abs(cv2.Laplacian(textured, cv2.CV_32F))
    scores = []
    for dataset in (permissive, selective):
        textured_scores = []
        for record in dataset["metadata"]:
            if record["source_id"] in (1, 2):
                x, y, w, h = record["region"]
                textured_scores.append(float(edges[y : y + h, x : x + w].mean()))
        scores.append(np.asarray(textured_scores))
    low, high = scores
    # The weak checkerboard scores 32, while crops dominated by the flat border score less.
    assert np.any(low < 32.0)
    assert np.mean(high >= 180.0) > np.mean(low >= 180.0)

    uniform_split = next(r["split"] for r in selective["metadata"] if r["source_id"] == 3)
    np.testing.assert_array_equal(selective[f"x_{uniform_split}"], np.float32(128 / 255))
