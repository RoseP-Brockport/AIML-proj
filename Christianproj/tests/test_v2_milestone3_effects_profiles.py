"""V2 Milestone 3 tests: localized region masks, new effects, and expanded style profiles."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from designqc.adapters.photocraft import PhotoCraftClient
from designqc.effects import (
    EFFECTS_REGISTRY,
    apply_opencv_effect_array,
    compute_region_masks,
)
from designqc.optimization import refine_artwork
from designqc.profiles import list_style_profiles, load_style_profile


def test_all_nine_style_profiles_and_registry_effects_load() -> None:
    profiles = set(list_style_profiles())
    expected = {
        "clean_professional",
        "preserve_original",
        "y2k_depthcore",
        "grunge_experimental",
        "genx_softclub",
        "minimalist",
        "editorial",
        "frutiger_aero",
        "retro_digital",
    }
    assert expected.issubset(profiles)
    for pid in expected:
        prof = load_style_profile(pid)
        assert prof.id == pid
        assert len(prof.allowed_effects) >= 2

    for eff in ("gradientMap", "splitToning", "filmGrain", "rimGlow", "scanlineDither"):
        assert eff in EFFECTS_REGISTRY


def test_localized_region_masks_and_rgba_effects() -> None:
    # Artwork with bright center foreground disc on quiet dark border + alpha hole
    arr = np.zeros((256, 256, 4), dtype=np.uint8)
    arr[:, :, :3] = np.array([25, 32, 48], dtype=np.uint8)
    arr[:, :, 3] = 255
    yy, xx = np.mgrid[0:256, 0:256]
    disc = ((xx - 128) ** 2 + (yy - 128) ** 2) <= 45**2
    arr[disc, :3] = np.array([210, 175, 110], dtype=np.uint8)
    arr[10:40, 10:40, 3] = 0  # Transparent cutout must remain unchanged

    masks = compute_region_masks(arr[:, :, :3], protected_regions=((180, 180, 50, 50),))
    assert float(np.mean(masks["foreground"][disc])) > float(np.mean(masks["background"][disc]))
    assert float(np.mean(masks["editable"][188:222, 188:222])) < 0.05

    for eid, params in [
        ("gradientMap", {"blend": 0.35}),
        ("splitToning", {"blend": 0.30, "region": "background", "protected_regions": [[180, 180, 50, 50]]}),
        ("filmGrain", {"intensity": 0.14, "seed": 42}),
        ("rimGlow", {"intensity": 0.32, "region": "foreground"}),
        ("scanlineDither", {"intensity": 0.22, "mode": "bayer"}),
    ]:
        out = apply_opencv_effect_array(arr, eid, params)
        assert out.shape == arr.shape
        assert np.array_equal(out[:, :, 3], arr[:, :, 3])
        if eid == "splitToning":
            # Inside protected box interior (away from feather margin), pixels stay untouched
            assert np.max(np.abs(out[192:218, 192:218, :3].astype(int) - arr[192:218, 192:218, :3].astype(int))) <= 1


def test_end_to_end_new_profiles_genx_minimalist_retro(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()

    # Gen X Soft Club poster
    im_soft = Image.new("RGB", (384, 384), (24, 38, 62))
    dr = ImageDraw.Draw(im_soft)
    dr.ellipse([96, 96, 288, 288], fill=(135, 185, 225))
    soft_png = src_dir / "softclub.png"
    im_soft.save(soft_png)

    # Pixel-art crisp small sprites for retro_digital
    tiny = Image.new("RGB", (48, 48), (18, 18, 32))
    tdr = ImageDraw.Draw(tiny)
    tdr.rectangle([10, 10, 38, 38], fill=(70, 210, 180))
    tdr.rectangle([18, 18, 30, 30], fill=(245, 220, 90))
    pixel_png = src_dir / "pixel_art.png"
    tiny.resize((384, 384), resample=Image.NEAREST).save(pixel_png)

    with PhotoCraftClient([src_dir], out_dir) as pc:
        res_soft = refine_artwork(
            pc,
            soft_png,
            out_dir / "soft_out.png",
            style_profile="genx_softclub",
            preferred_tier="expressive",
            budget="quality",
            strength=0.75,
        )
        res_min = refine_artwork(
            pc,
            soft_png,
            out_dir / "min_out.png",
            style_profile="minimalist",
            budget="balanced",
            strength=0.65,
        )
        res_retro = refine_artwork(
            pc,
            pixel_png,
            out_dir / "retro_out.png",
            style_profile="retro_digital",
            preferred_tier="expressive",
            budget="balanced",
            strength=0.75,
        )

    assert res_soft.source_intact and (out_dir / "soft_out.png").is_file()
    assert res_min.source_intact and res_min.plan is not None
    assert "vignette" in res_min.plan.blocked_operations
    assert res_retro.source_intact and res_retro.plan is not None
    assert "pixelated" in res_retro.interpretation.effective_tolerated_defects
    assert all(op.name not in {"gaussianBlur", "despeckle"} for op in res_retro.selected_candidate.operations)
