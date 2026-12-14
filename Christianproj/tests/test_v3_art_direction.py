"""V3 Art Direction, RegionMap, Creative Lighting/Procedural/Reuse, and PSD FX regression tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pytest

from designqc.adapters.photocraft import PhotoCraftClient, file_sha256
from designqc.analysis.composition import infer_layer_roles
from designqc.analysis.regions import build_region_map
from designqc.classifier.analyzer import analyze_artwork_quality
from designqc.classifier.model import DefectClassifierModel
from designqc.effects import apply_depth_and_lighting
from designqc.graphics import generate_element_reuse_layer, generate_procedural_overlay
from designqc.importers.models import ArtworkDocument, LayerRecord, ProcessingMode
from designqc.optimization import evaluate_candidate, refine_artwork
from designqc.planning import build_creative_direction_plan, interpret_quality_findings

CKPT = Path("models/defect_cnn_v2.npz")


def _make_aether_flat_png(path: Path, size: int = 512) -> None:
    """Create a slate flat graphic artwork matching the AETHER / DIGITAL MEMORIES motif."""
    img = Image.new("RGB", (size, size), (80, 92, 114))
    draw = ImageDraw.Draw(img)
    # Subtle grid
    step = size // 12
    for i in range(0, size, step):
        draw.line([(i, 0), (i, size)], fill=(96, 108, 128), width=1)
        draw.line([(0, i), (size, i)], fill=(96, 108, 128), width=1)
    # Top title block
    draw.rectangle([size // 5, size // 10, int(size * 0.68), int(size * 0.16)], fill=(235, 240, 248))
    draw.rectangle([size // 5, int(size * 0.18), int(size * 0.56), int(size * 0.21)], fill=(190, 200, 215))
    # Central shaded sphere
    cx, cy = int(size * 0.54), int(size * 0.52)
    r = int(size * 0.17)
    yy, xx = np.ogrid[:size, :size]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    sphere = np.asarray(img, dtype=np.float32)
    mask = dist <= r
    shade = np.clip(0.55 + 0.45 * (-(xx - cx) * 0.5 - (yy - cy) * 0.6) / max(1, r), 0.35, 1.0)
    sphere[mask, 0] = 175 * shade[mask]
    sphere[mask, 1] = 185 * shade[mask]
    sphere[mask, 2] = 200 * shade[mask]
    img = Image.fromarray(np.clip(sphere, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)
    # Simple orbital ellipses around sphere
    for ang in range(-30, 61, 45):
        draw.arc([cx - int(r * 1.45), cy - int(r * 0.7), cx + int(r * 1.45), cy + int(r * 0.7)], 0, 360, fill=(175, 190, 212), width=2)
    # Bottom baseline & footer bar
    draw.line([(int(size * 0.15), int(size * 0.85)), (int(size * 0.82), int(size * 0.85))], fill=(195, 205, 222), width=2)
    draw.rectangle([int(size * 0.26), int(size * 0.88), int(size * 0.58), int(size * 0.91)], fill=(225, 230, 240))
    img.save(path, format="PNG")


def test_fx_overlay_layers_never_trigger_overlap_regression() -> None:
    layers = [
        LayerRecord(id=1, name="Background", bounds=[0, 0, 512, 512], kind="raster", visible=True),
        LayerRecord(id=2, name="Hero Sphere", bounds=[140, 140, 360, 360], kind="raster", visible=True),
        LayerRecord(id=3, name="designqc_fx_proc_0", bounds=[0, 0, 512, 512], kind="smartObject", visible=True),
    ]
    roles = infer_layer_roles(layers, 512, 512)
    assert roles[2] == "subject"
    assert roles[3] == "locked"


def test_region_map_and_creative_plan_and_generators(tmp_path: Path) -> None:
    src = tmp_path / "aether_flat.png"
    _make_aether_flat_png(src, size=384)
    rgb = np.asarray(Image.open(src).convert("RGB"), dtype=np.uint8)
    rm = build_region_map(rgb)
    assert rm.primary_box is not None
    assert float(rm.primary_focal.mean()) > 0.02
    assert float(rm.background.mean()) > 0.30

    clf = DefectClassifierModel.load(CKPT, backend="im2col")
    qa = analyze_artwork_quality(rgb, clf, max_patches=16)
    doc = ArtworkDocument(
        source_path=src,
        working_path=src,
        format_family="png",
        extension=".png",
        processing_mode=ProcessingMode.FLAT,
        width=384,
        height=384,
        mode="RGB",
        depth=8,
        resolution=72.0,
        layers=[LayerRecord(id=1, name="Background", bounds=[0, 0, 384, 384], kind="raster")],
    )
    interp = interpret_quality_findings(qa, doc)
    plan = build_creative_direction_plan(rm, qa, interp, doc, operating_mode="creative_redesign")
    assert plan.operating_mode == "creative_redesign"
    assert len(plan.candidate_strategies) >= 2
    assert len(plan.procedural_additions) >= 1

    lit = apply_depth_and_lighting(rgb, rm, recipe="material_chrome", color_mood="deep_cobalt", intensity=0.9)
    proc = generate_procedural_overlay(384, 384, rm, ["orbital_rings", "volumetric_beams", "hairline_frame"], seed=42)
    reuse = generate_element_reuse_layer(rgb, rm, ["scaled_echoes", "soft_reflection"], seed=42)
    assert lit.shape[:2] == (384, 384)
    assert proc.shape == (384, 384, 4) and int(proc[:, :, 3].max()) > 40
    assert reuse.shape == (384, 384, 4) and int(reuse[:, :, 3].max()) > 20


def test_meaningful_change_gate_and_content_preservation() -> None:
    clf = DefectClassifierModel.load(CKPT, backend="im2col")
    rng = np.random.default_rng(7)
    orig = np.full((256, 256, 3), 85, dtype=np.uint8)
    cv2_circle = np.ogrid[:256, :256]
    mask = ((cv2_circle[0] - 128) ** 2 + (cv2_circle[1] - 128) ** 2) <= 45**2
    orig[mask] = np.array([185, 195, 210], dtype=np.uint8)
    rm = build_region_map(orig)
    qa = analyze_artwork_quality(orig, clf, max_patches=12)

    # Trivial 1% brightness shift must be REJECTED under creative_redesign Meaningful-Change Gate
    tiny = np.clip(orig.astype(np.int16) + 3, 0, 255).astype(np.uint8)
    ev_tiny = evaluate_candidate(
        "tiny", "Tiny Shift", False, tiny, orig, qa, clf,
        tier="expressive", num_operations=1, operating_mode="creative_redesign", region_map=rm,
    )
    assert ev_tiny.rejected is True
    assert "meaningful-change" in (ev_tiny.rejection_reason or "").lower()

    # Substantial lighting + depth transform that preserves structure must PASS P_content!
    relit = apply_depth_and_lighting(orig, rm, recipe="material_chrome", color_mood="deep_cobalt", intensity=0.88)[:, :, :3]
    ev_relit = evaluate_candidate(
        "relit", "Chrome Relit", False, relit, orig, qa, clf,
        tier="expressive", num_operations=2, operating_mode="creative_redesign", region_map=rm,
        operation_kinds=["lighting", "procedural"],
    )
    assert ev_relit.rejected is False
    assert ev_relit.P_content >= 0.55
    assert ev_relit.l1_drift >= 0.04


def test_end_to_end_creative_redesign_flat_and_layered_psd(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()
    flat_png = src_dir / "aether_flat.png"
    _make_aether_flat_png(flat_png, size=512)
    orig_hash = file_sha256(flat_png)

    with PhotoCraftClient([src_dir], out_dir) as pc:
        res_redesign = refine_artwork(
            pc,
            flat_png,
            out_dir / "aether_redesign.png",
            editable_out_path=out_dir / "aether_redesign.pcraft",
            style_profile="y2k_depthcore",
            operating_mode="creative_redesign",
            budget="fast",
            strength=0.90,
        )
        # Also verify layered PSD document end-to-end (built from flat hero + overlay layer)
        res_psd = refine_artwork(
            pc,
            out_dir / "aether_redesign.pcraft",
            out_dir / "aether_exp_from_pcraft.png",
            style_profile="y2k_depthcore",
            operating_mode="experimental_art_direction",
            budget="fast",
            strength=0.95,
        )

    assert file_sha256(flat_png) == orig_hash
    assert res_redesign.kept_original is False
    assert res_redesign.selected_evaluation.l1_drift >= 0.045
    assert any(op.kind in {"lighting", "procedural", "reuse"} for op in res_redesign.selected_candidate.operations)
    assert res_redesign.editable_path and res_redesign.editable_path.is_file()
    assert res_psd.kept_original is False
    assert res_psd.selected_evaluation.l1_drift >= 0.045
