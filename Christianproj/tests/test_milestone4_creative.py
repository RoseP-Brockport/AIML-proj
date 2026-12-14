"""Milestone 4 regression tests: style profiles, procedural effects, composition, and 3 alternatives."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from designqc.adapters.photocraft import PhotoCraftClient
from designqc.analysis import compute_composition_metrics, infer_layer_roles, propose_composition_moves
from designqc.classifier.dataset import _generate_source_artwork
from designqc.effects import EFFECTS_REGISTRY, apply_opencv_effect_array, list_effects
from designqc.importers import ProcessingMode, import_artwork
from designqc.optimization import refine_artwork
from designqc.profiles import list_style_profiles, load_style_profile


def test_style_profiles_and_effects_registry() -> None:
    profiles = list_style_profiles()
    assert {
        "clean_professional",
        "grunge_experimental",
        "preserve_original",
        "y2k_depthcore",
    }.issubset(set(profiles))
    for pid in profiles:
        prof = load_style_profile(pid)
        assert prof.max_operations <= 3
        assert prof.min_preservation >= 0.65

    assert 8 <= len(EFFECTS_REGISTRY) <= 32
    assert len(list_effects(style_id="y2k_depthcore")) >= 4


def test_opencv_effects_preserve_rgba_transparency() -> None:
    rgba = np.zeros((128, 128, 4), dtype=np.uint8)
    rgba[24:104, 24:104, :3] = [210, 140, 80]
    rgba[24:104, 24:104, 3] = 255

    for fx_id in ("vignette", "bloomGlow", "chromaticAberration", "halftone"):
        out = apply_opencv_effect_array(rgba, fx_id)
        assert out.shape == rgba.shape
        assert out[0, 0, 3] == 0
        assert out[64, 64, 3] == 255


def test_layered_composition_optimization_and_role_locking(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()

    # Create off-center subject + overlapping secondary badge on a white canvas
    subj = Image.new("RGBA", (220, 220), (0, 0, 0, 0))
    ImageDraw.Draw(subj).rounded_rectangle([10, 10, 210, 210], radius=24, fill=(40, 110, 210, 255))
    subj_png = src_dir / "subject.png"
    subj.save(subj_png)

    badge = Image.new("RGBA", (110, 110), (0, 0, 0, 0))
    ImageDraw.Draw(badge).ellipse([8, 8, 102, 102], fill=(240, 150, 50, 255))
    badge_png = src_dir / "badge.png"
    badge.save(badge_png)

    src_psd = src_dir / "offcenter.psd"
    with PhotoCraftClient([src_dir], src_dir) as pc:
        pc.new_document(640, 480, name="offcenter", background="white")
        s_res = pc.import_transparent_layer(subj_png, center=[140.0, 130.0])
        b_res = pc.import_transparent_layer(badge_png, center=[245.0, 210.0])
        subj_id = int(s_res["layer"])
        badge_id = int(b_res["layer"])
        pc.save_document(src_psd)
        pc.close_document()

    # Verify role locking prevents moving locked layers
    with PhotoCraftClient([src_dir], out_dir) as pc:
        doc = import_artwork(pc, src_psd, work_dir=out_dir / "check")
        layers = doc.iter_layers()
        roles = infer_layer_roles(layers, doc.width, doc.height)
        assert roles[layers[-1].id] == "background"
        locked_roles = {l.id: "locked" for l in layers}
        assert propose_composition_moves(layers, doc.width, doc.height, locked_roles) == []
        pc.close_document()

    out_psd = out_dir / "refined_comp.psd"
    with PhotoCraftClient([src_dir], out_dir) as pc:
        res = refine_artwork(
            pc,
            src_psd,
            out_psd,
            style_profile="clean_professional",
            budget="balanced",
            strength=0.75,
        )

    assert res.source_intact
    assert res.processing_mode == "layered"
    assert res.initial_composition is not None and res.final_composition is not None
    assert res.final_composition.composition_score >= res.initial_composition.composition_score
    assert out_psd.is_file()


def test_style_profiles_y2k_grunge_preserve_and_three_alternatives(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()

    # Grainy artwork for grunge vs clean test
    rng = np.random.default_rng(777)
    base = np.asarray(_generate_source_artwork(612, size=384), dtype=np.float32)
    grainy = np.clip(base + rng.normal(0.0, 14.0, size=base.shape), 0, 255).astype(np.uint8)
    src_png = src_dir / "artwork.png"
    Image.fromarray(grainy).save(src_png)

    # 1. Y2K / Depthcore generates up to 3 distinct alternatives & applies expressive creative tier
    with PhotoCraftClient([src_dir], out_dir) as pc:
        res_y2k = refine_artwork(
            pc,
            src_png,
            out_dir / "y2k.png",
            style_profile="y2k_depthcore",
            preferred_tier="expressive",
            budget="quality",
            strength=0.8,
        )
    assert res_y2k.source_intact
    assert len(res_y2k.alternatives) >= 2
    alt_ids = {a.candidate.candidate_id for a in res_y2k.alternatives}
    assert len(alt_ids) == len(res_y2k.alternatives)

    # 2. Grunge / Experimental tolerates grain without invoking despeckle
    with PhotoCraftClient([src_dir], out_dir) as pc:
        res_grunge = refine_artwork(
            pc,
            src_png,
            out_dir / "grunge.png",
            style_profile="grunge_experimental",
            preferred_tier="expressive",
            budget="balanced",
            strength=0.75,
        )
    assert all(op.name != "despeckle" for op in res_grunge.selected_candidate.operations)

    # 3. Preserve Original maintains high preservation P >= 0.85
    with PhotoCraftClient([src_dir], out_dir) as pc:
        res_pres = refine_artwork(
            pc,
            src_png,
            out_dir / "preserve.png",
            style_profile="preserve_original",
            budget="fast",
            strength=0.5,
        )
    assert res_pres.selected_evaluation.P >= 0.85
