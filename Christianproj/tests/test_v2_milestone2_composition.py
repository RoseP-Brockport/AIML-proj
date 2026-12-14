"""V2 Milestone 2 tests: relationship-aware joint multi-layer composition & regression guards."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from designqc.adapters.photocraft import PhotoCraftClient
from designqc.analysis import (
    LayerTransformSpec,
    compute_composition_metrics,
    propose_composition_moves,
    simulate_layer_transforms,
    validate_composition_proposal,
)
from designqc.importers.models import LayerRecord
from designqc.optimization import refine_artwork


def _sample_layers_well_spaced_offcenter() -> tuple[list[LayerRecord], dict[int, str]]:
    bg = LayerRecord(id=1, name="Background", kind="Pixel", bounds=[0, 0, 600, 600], visible=True)
    subj = LayerRecord(id=2, name="Hero", kind="Smart Object", bounds=[70, 90, 220, 220], visible=True)
    title = LayerRecord(id=3, name="Title", kind="Smart Object", bounds=[80, 340, 200, 60], visible=True)
    roles = {1: "background", 2: "subject", 3: "text"}
    return [title, subj, bg], roles


def test_joint_move_centers_well_spaced_layers_without_overlap() -> None:
    layers, roles = _sample_layers_well_spaced_offcenter()
    orig_m = compute_composition_metrics(layers, 600, 600, roles)
    assert orig_m.overlap_score == 1.0

    proposals = propose_composition_moves(layers, 600, 600, roles, max_shift_ratio=0.10, max_scale_delta=0.08)
    assert len(proposals) >= 1

    best_group = proposals[0]
    ok, proj_m, _ = validate_composition_proposal(layers, best_group, 600, 600, roles)
    assert ok is True
    assert proj_m.overlap_score == 1.0
    assert proj_m.composition_score > orig_m.composition_score
    assert len(best_group) >= 2  # Jointly shifts subject + title rather than colliding them


def test_adversarial_overlap_rejected_and_existing_overlap_separated() -> None:
    layers, roles = _sample_layers_well_spaced_offcenter()
    # Pushing subject down by +120px directly onto title at y=340..400 must be rejected!
    bad_move = [LayerTransformSpec(layer_id=2, dx=0, dy=120, reason="Adversarial overlap")]
    ok_bad, proj_bad, msg_bad = validate_composition_proposal(layers, bad_move, 600, 600, roles)
    assert ok_bad is False
    assert proj_bad.overlap_score < 1.0
    assert "overlap" in msg_bad.lower()

    # Overlapping start: Hero [180, 180, 240, 180] and Title [190, 300, 220, 80] overlap in y=300..360
    overlap_layers = [
        LayerRecord(id=3, name="Title", kind="Smart Object", bounds=[190, 300, 220, 80], visible=True),
        LayerRecord(id=2, name="Hero", kind="Smart Object", bounds=[180, 180, 240, 180], visible=True),
        LayerRecord(id=1, name="Background", kind="Pixel", bounds=[0, 0, 600, 600], visible=True),
    ]
    orig_ov = compute_composition_metrics(overlap_layers, 600, 600, roles)
    assert orig_ov.overlap_score < 0.85

    proposals = propose_composition_moves(overlap_layers, 600, 600, roles, max_shift_ratio=0.10, max_scale_delta=0.08)
    assert len(proposals) >= 1
    sim = simulate_layer_transforms(overlap_layers, proposals[0])
    fixed_ov = compute_composition_metrics(sim, 600, 600, roles)
    assert fixed_ov.overlap_score > orig_ov.overlap_score


def test_end_to_end_psd_joint_composition_refinement(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()

    # Create transparent subject & title banner
    subj = Image.new("RGBA", (180, 180), (0, 0, 0, 0))
    ImageDraw.Draw(subj).ellipse([8, 8, 172, 172], fill=(60, 145, 225, 255))
    subj_png = src_dir / "subj.png"
    subj.save(subj_png)

    banner = Image.new("RGBA", (220, 64), (0, 0, 0, 0))
    dr = ImageDraw.Draw(banner)
    dr.rectangle([4, 4, 216, 60], fill=(30, 35, 50, 255))
    dr.text((22, 24), "DESIGN POSTER V2", fill=(240, 245, 255, 255))
    banner_png = src_dir / "banner.png"
    banner.save(banner_png)

    src_psd = src_dir / "joint_layout.psd"
    with PhotoCraftClient([src_dir], src_dir) as pc:
        pc.new_document(600, 600, name="joint_layout", background="white")
        s_res = pc.import_transparent_layer(subj_png, center=[180.0, 210.0])
        b_res = pc.import_transparent_layer(banner_png, center=[190.0, 285.0])  # Slightly overlapping + off-center left
        subj_id = int(s_res["layer"])
        banner_id = int(b_res["layer"])
        pc.save_document(src_psd)
        pc.close_document()

    out_psd = out_dir / "joint_refined.psd"
    with PhotoCraftClient([src_dir], out_dir) as pc:
        res = refine_artwork(
            pc,
            src_psd,
            out_psd,
            style_profile="clean_professional",
            budget="balanced",
            strength=0.75,
            layer_roles={subj_id: "subject", banner_id: "text"},
        )

    assert res.source_intact
    assert res.processing_mode == "layered"
    assert res.initial_composition is not None and res.final_composition is not None
    assert res.final_composition.overlap_score >= res.initial_composition.overlap_score
    assert res.final_composition.composition_score >= res.initial_composition.composition_score
    assert out_psd.is_file()
