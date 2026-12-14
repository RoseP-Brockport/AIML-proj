"""V2 Milestone 1 regression & intelligence tests: planner, intent, evaluator, diversity."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from designqc.adapters.photocraft import PhotoCraftClient
from designqc.analysis.metrics import CVTechnicalMetrics
from designqc.classifier import DefectClassifierModel, analyze_artwork_quality
from designqc.classifier.analyzer import DefectPrediction, TechnicalQualityReport
from designqc.importers.models import ArtworkDocument, LayerRecord, ProcessingMode
from designqc.optimization import evaluate_candidate, generate_candidates, refine_artwork
from designqc.planning import (
    IntentPreferences,
    build_refinement_plan,
    interpret_quality_findings,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CKPT_PATH = REPO_ROOT / "models" / "defect_cnn_v1.npz"


def _make_dummy_doc(fmt: str = "png", width: int = 512, height: int = 512) -> ArtworkDocument:
    return ArtworkDocument(
        source_path=Path(f"dummy.{fmt}"),
        working_path=Path(f"dummy.{fmt}"),
        extension=f".{fmt}",
        format_family=fmt,
        width=width,
        height=height,
        mode="RGB",
        depth=8,
        resolution=72.0,
        processing_mode=ProcessingMode.FLAT,
        layers=[LayerRecord(id=1, name="Background", kind="Pixel", visible=True, bounds=[0, 0, width, height])],
    )


def _make_qa(
    *,
    defects: list[DefectPrediction],
    lap: float = 180.0,
    noise: float = 3.0,
    block: float = 1.02,
    contrast_rms: float = 48.0,
) -> TechnicalQualityReport:
    return TechnicalQualityReport(
        image_size=[512, 512],
        patch_size=32,
        patches_analyzed=24,
        clean_score=0.72,
        cnn_quality_score=0.72,
        cv_metrics=CVTechnicalMetrics(
            laplacian_sharpness=lap,
            noise_sigma_est=noise,
            jpeg_blockiness=block,
            contrast_rms=contrast_rms,
            dynamic_range_p5_p95=170.0,
            mean_luminance=126.0,
            shadow_clip_ratio=0.01,
            highlight_clip_ratio=0.01,
            saturation_mean=0.35,
            color_cast_spread=6.0,
        ),
        defects=defects,
    )


def test_intent_abstained_lossless_false_positives_and_user_toggles() -> None:
    doc_png = _make_dummy_doc("png")
    qa = _make_qa(
        defects=[
            DefectPrediction("jpeg_artifacts", 6, 0.25, 0.72, 0.68, "medium", [[10, 10, 32, 32]], "despeckle"),
            DefectPrediction("pixelated", 5, 0.21, 0.65, 0.61, "medium", [[60, 60, 32, 32]], "none"),
            DefectPrediction("noise", 8, 0.33, 0.80, 0.76, "medium", [[100, 100, 32, 32]], "despeckle"),
        ],
        lap=140.0,
        block=1.04,
    )
    interp = interpret_quality_findings(qa, doc_png, intent=IntentPreferences(preserve_grain=True))
    abstained_types = {a["defect_type"] for a in interp.abstained_defects}
    preserved_types = {p["characteristic"] for p in interp.preserved_characteristics}
    assert "jpeg_artifacts" in abstained_types
    assert "pixelated" in abstained_types
    assert "noise" in preserved_types
    assert len(interp.actionable_defects) == 0


def test_planner_blocks_vignette_on_border_typography() -> None:
    # Create artwork with sharp high-contrast typography near outer 14% margins
    img = Image.new("RGB", (512, 512), (26, 32, 54))
    dr = ImageDraw.Draw(img)
    dr.rectangle([16, 16, 496, 496], outline=(240, 244, 255), width=3)
    dr.text((28, 24), "HEADER EXHIBITION 2026 DESIGN ARCHIVE", fill=(245, 245, 250))
    dr.text((28, 468), "EDITION NO. 04  //  BERLIN - TOKYO - NY", fill=(245, 245, 250))
    dr.ellipse([150, 150, 362, 362], fill=(70, 140, 210))
    rgb = np.asarray(img, dtype=np.uint8)

    doc = _make_dummy_doc("png")
    qa = _make_qa(defects=[], lap=220.0)
    interp = interpret_quality_findings(qa, doc)
    plan = build_refinement_plan(rgb, qa, interp, doc)

    assert plan.border_has_detail is True
    assert "vignette" in plan.blocked_operations

    cands = generate_candidates(qa, doc, budget="quality", interpretation=interp, plan=plan)
    assert all(op.name != "vignette" for c in cands for op in c.operations)


def test_evaluator_rejects_noop_and_explains_scores() -> None:
    clf = DefectClassifierModel.load(CKPT_PATH, backend="im2col")
    rng = np.random.default_rng(12)
    base = np.zeros((256, 256, 3), dtype=np.uint8)
    base[:, :] = np.array([40, 60, 110], dtype=np.uint8)
    base[50:200, 50:200] = np.array([180, 200, 230], dtype=np.uint8)
    base = np.clip(base.astype(np.int16) + rng.integers(-6, 7, size=base.shape), 0, 255).astype(np.uint8)

    orig_qa = analyze_artwork_quality(base, clf, max_patches=16)

    # 1. Near-identical no-op candidate must be rejected (l1_drift < 0.004)
    ev_noop = evaluate_candidate("noop", "No-op Clone", False, base.copy(), base, orig_qa, clf, num_operations=1)
    assert ev_noop.rejected is True
    assert ev_noop.rejection_reason is not None
    assert "Negligible visual change" in ev_noop.rejection_reason

    # 2. Genuine contrast/tonal improvement scores cleanly with explanations
    improved = np.clip((base.astype(np.float32) - 120.0) * 1.18 + 128.0, 0, 255).astype(np.uint8)
    ev_good = evaluate_candidate(
        "tone_ok",
        "Tone Separation",
        False,
        improved,
        base,
        orig_qa,
        clf,
        tier="balanced",
        num_operations=1,
        operation_names=["brightnessContrast"],
    )
    assert ev_good.rejected is False
    assert ev_good.A >= 0.0
    assert ev_good.readability_score > 0.0
    assert ev_good.color_harmony_score > 0.0
    assert len(ev_good.reasons) >= 1


def test_end_to_end_diverse_alternatives_and_intent_preservation(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()

    # Poster with border text + cool blue palette + subtle grain
    img = Image.new("RGB", (512, 512), (22, 34, 62))
    dr = ImageDraw.Draw(img)
    dr.rectangle([14, 14, 498, 498], outline=(230, 240, 255), width=2)
    dr.text((26, 22), "TYPOGRAPHY POSTER SERIES 09", fill=(235, 245, 255))
    dr.text((26, 470), "ARCHIVE PRINT // STUDIO EDITION", fill=(235, 245, 255))
    dr.polygon([(256, 100), (390, 380), (122, 380)], fill=(80, 145, 210))
    arr = np.asarray(img.filter(ImageFilter.GaussianBlur(radius=0.6)), dtype=np.float32)
    rng = np.random.default_rng(101)
    grainy = np.clip(arr + rng.normal(0.0, 10.0, size=arr.shape), 0, 255).astype(np.uint8)
    src_png = src_dir / "poster_typo_grain.png"
    Image.fromarray(grainy).save(src_png)

    with PhotoCraftClient([src_dir], out_dir) as pc:
        res = refine_artwork(
            pc,
            src_png,
            out_dir / "refined.png",
            style_profile="y2k_depthcore",
            preferred_tier="balanced",
            budget="quality",
            strength=0.8,
            intent=IntentPreferences(preserve_grain=True),
        )

    assert res.source_intact
    assert res.plan is not None
    assert "vignette" in res.plan.blocked_operations
    assert "despeckle" in res.plan.blocked_operations
    assert len(res.decision_explanations) >= 1

    # No candidate executed vignette or despeckle
    for alt in res.alternatives:
        assert all(op.name not in {"vignette", "despeckle"} for op in alt.candidate.operations)

    # Conservative / Balanced / Expressive must be perceptually distinct when 3 alternatives exist
    assert len(res.alternatives) >= 2
    imgs = [
        np.asarray(Image.open(io.BytesIO(alt.preview_png)).convert("RGB"), dtype=np.float32)
        for alt in res.alternatives
        if alt.preview_png is not None
    ]
    for i in range(len(imgs)):
        for j in range(i + 1, len(imgs)):
            mad = float(np.mean(np.abs(imgs[i] - imgs[j])) / 255.0)
            assert mad >= 0.008, f"Alternatives {i} and {j} are nearly indistinguishable (MAD={mad:.4f})"
