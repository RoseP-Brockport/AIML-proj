"""V2 Milestone 6 tests: reference guidance, pairwise preference learning, assisted Mode C."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from designqc.adapters.photocraft import PhotoCraftClient
from designqc.classifier import DefectClassifierModel
from designqc.classifier.analyzer import analyze_artwork_quality
from designqc.optimization import PreferenceModel, evaluate_candidate, refine_artwork
from designqc.planning import extract_reference_guidance, score_reference_alignment
from designqc.segmentation import build_extracted_photocraft_doc, extract_with_foreground_box

REPO_ROOT = Path(__file__).resolve().parents[1]
CKPT_V2 = REPO_ROOT / "models" / "defect_cnn_v2.npz"


def test_reference_artwork_guidance_scores_matching_temperature_higher(tmp_path: Path) -> None:
    cool_ref = np.zeros((128, 128, 3), dtype=np.uint8)
    cool_ref[:, :] = np.array([25, 75, 165], dtype=np.uint8)
    warm_cand = np.zeros((128, 128, 3), dtype=np.uint8)
    warm_cand[:, :] = np.array([185, 95, 35], dtype=np.uint8)
    cool_cand = np.zeros((128, 128, 3), dtype=np.uint8)
    cool_cand[:, :] = np.array([35, 90, 180], dtype=np.uint8)

    ref_p = tmp_path / "ref_cool.png"
    Image.fromarray(cool_ref).save(ref_p)
    guidance = extract_reference_guidance(ref_p)
    assert guidance.palette_temperature == "cool"
    assert score_reference_alignment(cool_cand, guidance) > score_reference_alignment(warm_cand, guidance)


def test_pairwise_preference_model_adapts_safely_and_persists(tmp_path: Path) -> None:
    clf = DefectClassifierModel.load(CKPT_V2, backend="im2col")
    base = np.full((128, 128, 3), 90, dtype=np.uint8)
    base[24:104, 24:104] = np.array([130, 165, 210], dtype=np.uint8)
    qa = analyze_artwork_quality(base, clf, max_patches=12)

    cand_a = np.clip((base.astype(np.float32) - 90.0) * 1.25 + 95.0, 0, 255).astype(np.uint8)
    cand_b = np.clip(base.astype(np.float32) + 8.0, 0, 255).astype(np.uint8)

    ev_a = evaluate_candidate("a", "A", False, cand_a, base, qa, clf, tier="balanced", num_operations=1, operation_names=["brightnessContrast"])
    ev_b = evaluate_candidate("b", "B", False, cand_b, base, qa, clf, tier="conservative", num_operations=1, operation_names=["brightnessContrast"])

    pm = PreferenceModel()
    for _ in range(5):
        pm.record_pairwise(ev_a, ev_b)
    assert pm.num_feedback == 5
    adapted = pm.adapt_weights()
    assert adapted.wP >= 0.15
    assert adapted.wQ >= 0.18
    assert -0.08 <= pm.delta_wC <= 0.08

    save_p = tmp_path / "prefs.json"
    pm.save(save_p)
    loaded = PreferenceModel.load(save_p)
    assert loaded.num_feedback == 5
    assert loaded.adapt_weights() == adapted


def test_assisted_mode_c_grabcut_and_reference_end_to_end(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()

    # Clear orange object on smooth slate background
    im = Image.new("RGB", (256, 256), (26, 36, 52))
    ImageDraw.Draw(im).ellipse([68, 68, 188, 188], fill=(225, 130, 55))
    src_png = src_dir / "hero.png"
    im.save(src_png)

    ref_im = Image.new("RGB", (192, 192), (18, 42, 85))
    ImageDraw.Draw(ref_im).ellipse([40, 40, 152, 152], fill=(110, 195, 240))
    ref_png = src_dir / "ref_blue.png"
    ref_im.save(ref_png)

    ex = extract_with_foreground_box(src_png, out_dir / "ex", fg_box=(54, 54, 148, 148))
    assert ex.safety.method == "assisted_grabcut"
    assert len(ex.objects) == 1
    assert ex.safety.reposition_safe is True

    pm = PreferenceModel()
    with PhotoCraftClient([src_dir, out_dir], out_dir) as pc:
        doc, _roles = build_extracted_photocraft_doc(pc, ex, out_dir / "assisted.pcraft")
        assert len(doc.layers) >= 2
        pc.close_document()

        res = refine_artwork(
            pc,
            src_png,
            out_dir / "ref_guided.png",
            style_profile="y2k_depthcore",
            budget="fast",
            reference_artwork_path=ref_png,
            preference_model=pm,
        )
    assert res.source_intact
    assert (out_dir / "ref_guided.png").is_file()
