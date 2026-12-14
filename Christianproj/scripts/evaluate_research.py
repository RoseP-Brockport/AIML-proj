"""Research ablation study comparing Methods A-E on held-out artworks (Section 28)."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from designqc.adapters.photocraft import PhotoCraftClient
from designqc.classifier import DefectClassifierModel, analyze_artwork_quality
from designqc.classifier.dataset import _generate_source_artwork
from designqc.optimization import evaluate_candidate, refine_artwork
from designqc.profiles import load_style_profile

REPO_ROOT = Path(__file__).resolve().parents[1]


def _build_heldout_suite(suite_dir: Path) -> list[dict[str, Any]]:
    suite_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(700)
    cases: list[dict[str, Any]] = []

    # 1. Blurry low-contrast flat PNG
    c1 = _generate_source_artwork(701, size=512)
    p1 = suite_dir / "01_blurry_dull.png"
    ImageEnhance.Contrast(c1.filter(ImageFilter.GaussianBlur(radius=1.7))).enhance(0.65).save(p1)
    cases.append({"id": "01_blurry_dull", "path": p1, "style": "clean_professional", "ext": ".png"})

    # 2. Noisy graphic PNG
    c2 = np.asarray(_generate_source_artwork(702, size=512), dtype=np.float32)
    noisy = np.clip(c2 + rng.normal(0.0, 22.0, size=c2.shape), 0, 255).astype(np.uint8)
    p2 = suite_dir / "02_noisy.png"
    Image.fromarray(noisy).save(p2)
    cases.append({"id": "02_noisy", "path": p2, "style": "clean_professional", "ext": ".png"})

    # 3. Heavy JPEG compression artifacted image
    c3 = ImageEnhance.Contrast(_generate_source_artwork(703, size=512)).enhance(0.80)
    p3 = suite_dir / "03_jpeg_artifacts.jpg"
    c3.save(p3, format="JPEG", quality=16, subsampling="4:2:0")
    cases.append({"id": "03_jpeg_artifacts", "path": p3, "style": "clean_professional", "ext": ".jpg"})

    # 4. Already clean, sharp, well-balanced artwork (tests restraint / preservation)
    c4 = _generate_source_artwork(704, size=512)
    p4 = suite_dir / "04_clean_original.png"
    c4.save(p4)
    cases.append({"id": "04_clean_original", "path": p4, "style": "preserve_original", "ext": ".png"})

    # 5. Intentional artistic grain (tests style-aware Grunge preservation)
    c5 = np.asarray(_generate_source_artwork(705, size=512), dtype=np.float32)
    grain = np.clip(c5 + rng.normal(0.0, 12.0, size=c5.shape), 0, 255).astype(np.uint8)
    p5 = suite_dir / "05_artistic_grain.png"
    Image.fromarray(grain).save(p5)
    cases.append({"id": "05_artistic_grain", "path": p5, "style": "grunge_experimental", "ext": ".png"})

    # 6. Layered off-center PSD
    bg = ImageEnhance.Contrast(_generate_source_artwork(706, size=512).filter(ImageFilter.GaussianBlur(radius=1.3))).enhance(0.75)
    bg_p = suite_dir / "_tmp_bg.png"
    bg.save(bg_p)
    badge = Image.new("RGBA", (180, 180), (0, 0, 0, 0))
    ImageDraw.Draw(badge).ellipse([8, 8, 172, 172], fill=(235, 160, 45, 245))
    badge_p = suite_dir / "_tmp_badge.png"
    badge.save(badge_p)
    p6 = suite_dir / "06_layered_offcenter.psd"
    with PhotoCraftClient([suite_dir], suite_dir) as pc:
        pc.open_document(bg_p)
        pc.import_transparent_layer(badge_p, center=[135.0, 145.0])
        pc.save_document(p6)
        pc.close_document()
    bg_p.unlink(missing_ok=True)
    badge_p.unlink(missing_ok=True)
    cases.append({"id": "06_layered_offcenter", "path": p6, "style": "clean_professional", "ext": ".psd"})

    return cases


def _read_rgb(pc: PhotoCraftClient, path: Path) -> np.ndarray:
    if path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
        with Image.open(path) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)
    pc.open_document(path)
    raw = pc.render_preview(max_side=512)
    pc.close_document()
    import io
    with Image.open(io.BytesIO(raw)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def main() -> None:
    eval_root = REPO_ROOT / ".tmp_eval"
    if eval_root.exists():
        shutil.rmtree(eval_root)
    suite_dir = eval_root / "suite"
    out_dir = eval_root / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    clf = DefectClassifierModel.load(REPO_ROOT / "models" / "defect_cnn_v1.npz", backend="im2col")
    cases = _build_heldout_suite(suite_dir)
    records: list[dict[str, Any]] = []

    with PhotoCraftClient([suite_dir, out_dir], out_dir) as pc:
        for case in cases:
            cid = case["id"]
            src: Path = case["path"]
            ext: str = case["ext"]
            style_id: str = case["style"]
            profile = load_style_profile(style_id)

            orig_rgb = _read_rgb(pc, src)
            orig_qa = analyze_artwork_quality(orig_rgb, clf, max_patches=24)

            # A. Original unmodified
            ev_a = evaluate_candidate(
                "A_original", "Original", True, orig_rgb, orig_rgb, orig_qa, clf, style_profile=profile
            )

            # B. Fixed automatic filter (blind BC + UnsharpMask)
            t0 = time.perf_counter()
            fixed_out = out_dir / f"{cid}_fixed{ext}"
            pc.open_document(src)
            pc.apply_adjustment("brightnessContrast", {"brightness": 8, "contrast": 12}, as_layer=True)
            layers = pc.list_layers()
            target_lid = next((l["id"] for l in layers if l.get("kind") in {"Pixel", "Smart Object"}), None)
            if target_lid is not None:
                pc.apply_effect("unsharpMask", {"amount": 50, "radius": 1.0, "threshold": 2}, layer_id=target_lid)
            pc.save_document(fixed_out)
            pc.close_document()
            fixed_dt = time.perf_counter() - t0
            fixed_rgb = _read_rgb(pc, fixed_out)
            ev_b = evaluate_candidate(
                "B_fixed", "Fixed Filter", False, fixed_rgb, orig_rgb, orig_qa, clf, num_operations=2, style_profile=profile
            )

            # C. Heuristic-only (no CNN guidance during search), then scored on same apples-to-apples metric
            c_out_path = out_dir / f"{cid}_heur{ext}"
            res_c = refine_artwork(
                pc, src, c_out_path, classifier=clf, budget="fast", strength=0.7, use_cnn=False
            )
            c_rgb = _read_rgb(pc, c_out_path)
            ev_c_apples = evaluate_candidate(
                "C_heur", "Heuristic", res_c.kept_original, c_rgb, orig_rgb, orig_qa, clf,
                num_operations=len(res_c.selected_candidate.operations),
                style_profile=profile,
                composition_metrics=res_c.final_composition,
                use_cnn=True,
            )

            # D. CNN-guided (default weights)
            d_out_path = out_dir / f"{cid}_cnn{ext}"
            res_d = refine_artwork(
                pc, src, d_out_path, classifier=clf, budget="fast", strength=0.7, use_cnn=True
            )
            d_rgb = _read_rgb(pc, d_out_path)
            ev_d_apples = evaluate_candidate(
                "D_cnn", "CNN-guided", res_d.kept_original, d_rgb, orig_rgb, orig_qa, clf,
                num_operations=len(res_d.selected_candidate.operations),
                style_profile=profile,
                composition_metrics=res_d.final_composition,
                use_cnn=True,
            )

            # E. Style-aware CNN-guided
            e_out_path = out_dir / f"{cid}_style{ext}"
            res_e = refine_artwork(
                pc,
                src,
                e_out_path,
                classifier=clf,
                budget="balanced",
                strength=0.7,
                style_profile=profile,
                use_cnn=True,
            )

            records.append(
                {
                    "case": cid,
                    "style_profile": style_id,
                    "A_original": {
                        "total_score": round(ev_a.total_score, 4),
                        "cnn_clean": orig_qa.clean_score,
                        "sharpness": orig_qa.cv_metrics.laplacian_sharpness,
                        "noise": orig_qa.cv_metrics.noise_sigma_est,
                    },
                    "B_fixed_filter": {
                        "total_score": round(ev_b.total_score, 4),
                        "P": round(ev_b.P, 4),
                        "cnn_clean": ev_b.qa_report.clean_score,
                        "sharpness": ev_b.qa_report.cv_metrics.laplacian_sharpness,
                        "noise": ev_b.qa_report.cv_metrics.noise_sigma_est,
                        "rejected_by_guard": ev_b.rejected,
                        "latency_s": round(fixed_dt, 3),
                    },
                    "C_heuristic_only": {
                        "total_score": round(ev_c_apples.total_score, 4),
                        "P": round(ev_c_apples.P, 4),
                        "cnn_clean": res_c.final_qa.clean_score,
                        "kept_original": res_c.kept_original,
                        "selected": res_c.selected_candidate.candidate_id,
                        "latency_s": round(res_c.latency_s, 3),
                    },
                    "D_cnn_guided": {
                        "total_score": round(ev_d_apples.total_score, 4),
                        "P": round(ev_d_apples.P, 4),
                        "cnn_clean": res_d.final_qa.clean_score,
                        "kept_original": res_d.kept_original,
                        "selected": res_d.selected_candidate.candidate_id,
                        "latency_s": round(res_d.latency_s, 3),
                    },
                    "E_style_aware_cnn": {
                        "total_score": round(res_e.selected_evaluation.total_score, 4),
                        "P": round(res_e.selected_evaluation.P, 4),
                        "cnn_clean": res_e.final_qa.clean_score,
                        "kept_original": res_e.kept_original,
                        "selected": res_e.selected_candidate.candidate_id,
                        "comp_before": res_e.initial_composition.composition_score if res_e.initial_composition else None,
                        "comp_after": res_e.final_composition.composition_score if res_e.final_composition else None,
                        "latency_s": round(res_e.latency_s, 3),
                    },
                }
            )

    shutil.rmtree(eval_root, ignore_errors=True)
    summary = {
        "cases": records,
        "aggregates": {
            "mean_score_A_original": round(float(np.mean([r["A_original"]["total_score"] for r in records])), 4),
            "mean_score_B_fixed": round(float(np.mean([r["B_fixed_filter"]["total_score"] for r in records])), 4),
            "mean_score_C_heuristic": round(float(np.mean([r["C_heuristic_only"]["total_score"] for r in records])), 4),
            "mean_score_D_cnn": round(float(np.mean([r["D_cnn_guided"]["total_score"] for r in records])), 4),
            "mean_score_E_style_cnn": round(float(np.mean([r["E_style_aware_cnn"]["total_score"] for r in records])), 4),
            "fixed_filter_guard_rejections": sum(1 for r in records if r["B_fixed_filter"]["rejected_by_guard"]),
        },
        "limitations_note": (
            "Heuristic scores measure technical/CV/composition proxies, not validated human aesthetic preference. "
            "On clean or intentionally stylized inputs, retaining Original or using style-aware tolerances prevents over-processing."
        ),
    }
    out_json = REPO_ROOT / "models" / "research_evaluation.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
