"""Extended 12-case held-out Methods A-E evaluation and blind A/B preference export."""

from __future__ import annotations

import io
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from designqc.adapters.photocraft import PhotoCraftClient
from designqc.classifier import DefectClassifierModel, analyze_artwork_quality
from designqc.classifier.dataset import _generate_source_artwork
from designqc.optimization import evaluate_candidate, refine_artwork
from designqc.profiles import load_style_profile


def _make_12_heldout_cases(suite_dir: Path) -> list[dict[str, Any]]:
    suite_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(900)
    cases: list[dict[str, Any]] = []

    def _save_png(name: str, im: Image.Image, style: str) -> None:
        p = suite_dir / f"{name}.png"
        im.save(p)
        cases.append({"id": name, "path": p, "style": style, "ext": ".png"})

    # 1-2: Blurry & dull posters (clean_professional & y2k_depthcore)
    _save_png(
        "01_blurry_dull_poster",
        ImageEnhance.Contrast(_generate_source_artwork(901, 512).filter(ImageFilter.GaussianBlur(1.7))).enhance(0.65),
        "clean_professional",
    )
    _save_png(
        "02_blurry_y2k_cover",
        ImageEnhance.Color(_generate_source_artwork(902, 512).filter(ImageFilter.GaussianBlur(1.4))).enhance(0.75),
        "y2k_depthcore",
    )

    # 3: Underexposed poster
    _save_png(
        "03_underexposed_graphic",
        ImageEnhance.Brightness(_generate_source_artwork(903, 512)).enhance(0.45),
        "clean_professional",
    )

    # 4: Low contrast flat design
    _save_png(
        "04_weak_contrast",
        ImageEnhance.Contrast(_generate_source_artwork(904, 512)).enhance(0.42),
        "clean_professional",
    )

    # 5: Heavy additive noise
    a5 = np.asarray(_generate_source_artwork(905, 512), dtype=np.float32)
    _save_png(
        "05_excessive_noise",
        Image.fromarray(np.clip(a5 + rng.normal(0, 22, a5.shape), 0, 255).astype(np.uint8)),
        "clean_professional",
    )

    # 6-7: Heavy JPEG compression artifacts
    for idx, q in [(6, 14), (7, 22)]:
        im = ImageEnhance.Contrast(_generate_source_artwork(900 + idx, 512)).enhance(0.82)
        p = suite_dir / f"0{idx}_jpeg_q{q}.jpg"
        im.save(p, format="JPEG", quality=q, subsampling="4:2:0")
        cases.append({"id": f"0{idx}_jpeg_q{q}", "path": p, "style": "clean_professional", "ext": ".jpg"})

    # 8: Transparent RGBA badge/logo (mild blur + dull)
    badge = Image.new("RGBA", (384, 384), (0, 0, 0, 0))
    d = ImageDraw.Draw(badge)
    d.ellipse([48, 48, 336, 336], fill=(55, 130, 215, 255))
    d.rectangle([115, 115, 269, 269], fill=(240, 175, 70, 235))
    badge = badge.filter(ImageFilter.GaussianBlur(1.2))
    p8 = suite_dir / "08_transparent_logo.png"
    badge.save(p8)
    cases.append({"id": "08_transparent_logo", "path": p8, "style": "y2k_depthcore", "ext": ".png"})

    # 9-10: Clean sharp masters (should retain original or minimal polish)
    _save_png("09_clean_master_preserve", _generate_source_artwork(909, 512), "preserve_original")
    _save_png("10_clean_master_pro", _generate_source_artwork(910, 512), "clean_professional")

    # 11: Intentional artistic grain (grunge_experimental)
    a11 = np.asarray(_generate_source_artwork(911, 512), dtype=np.float32)
    _save_png(
        "11_artistic_grain_grunge",
        Image.fromarray(np.clip(a11 + rng.normal(0, 12, a11.shape), 0, 255).astype(np.uint8)),
        "grunge_experimental",
    )

    # 12: Layered off-center multi-element PSD
    bg = ImageEnhance.Contrast(_generate_source_artwork(912, 512).filter(ImageFilter.GaussianBlur(1.3))).enhance(0.75)
    bg_p = suite_dir / "_tmp_bg.png"
    bg.save(bg_p)
    elem1 = Image.new("RGBA", (180, 180), (0, 0, 0, 0))
    ImageDraw.Draw(elem1).rounded_rectangle([10, 10, 170, 170], radius=22, fill=(45, 115, 220, 255))
    e1_p = suite_dir / "_tmp_e1.png"
    elem1.save(e1_p)
    elem2 = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    ImageDraw.Draw(elem2).ellipse([8, 8, 92, 92], fill=(245, 165, 50, 245))
    e2_p = suite_dir / "_tmp_e2.png"
    elem2.save(e2_p)
    p12 = suite_dir / "12_layered_poster.psd"
    with PhotoCraftClient([suite_dir], suite_dir) as pc:
        pc.open_document(bg_p)
        pc.import_transparent_layer(e1_p, center=[140.0, 145.0])
        pc.import_transparent_layer(e2_p, center=[235.0, 210.0])
        pc.save_document(p12)
        pc.close_document()
    for tmp_f in (bg_p, e1_p, e2_p):
        tmp_f.unlink(missing_ok=True)
    cases.append({"id": "12_layered_poster", "path": p12, "style": "clean_professional", "ext": ".psd"})

    return cases


def _read_rgb(pc: PhotoCraftClient, path: Path) -> np.ndarray:
    if path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
        with Image.open(path) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)
    pc.open_document(path)
    raw = pc.render_preview(max_side=512)
    pc.close_document()
    with Image.open(io.BytesIO(raw)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def main() -> None:
    eval_root = REPO_ROOT / ".tmp_eval12"
    if eval_root.exists():
        shutil.rmtree(eval_root)
    suite_dir = eval_root / "suite"
    out_dir = eval_root / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    ab_dir = REPO_ROOT / "examples" / "research_ab_pairs"
    if ab_dir.exists():
        shutil.rmtree(ab_dir)
    ab_dir.mkdir(parents=True, exist_ok=True)

    clf = DefectClassifierModel.load(REPO_ROOT / "models" / "defect_cnn_v1.npz", backend="im2col")
    cases = _make_12_heldout_cases(suite_dir)
    records: list[dict[str, Any]] = []
    ab_manifest: list[dict[str, Any]] = []
    rng_ab = np.random.default_rng(2026)

    with PhotoCraftClient([suite_dir, out_dir], out_dir) as pc:
        for case in cases:
            cid = case["id"]
            src: Path = case["path"]
            ext: str = case["ext"]
            style_id: str = case["style"]
            profile = load_style_profile(style_id)

            orig_rgb = _read_rgb(pc, src)
            orig_qa = analyze_artwork_quality(orig_rgb, clf, max_patches=24)
            ev_a = evaluate_candidate("A_orig", "Original", True, orig_rgb, orig_rgb, orig_qa, clf, style_profile=profile)

            # B. Fixed Filter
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
            ev_b = evaluate_candidate("B_fixed", "Fixed", False, fixed_rgb, orig_rgb, orig_qa, clf, num_operations=2, style_profile=profile)

            # C. Heuristic-only (no CNN)
            c_out = out_dir / f"{cid}_heur{ext}"
            res_c = refine_artwork(pc, src, c_out, classifier=clf, budget="fast", strength=0.7, use_cnn=False)
            c_rgb = _read_rgb(pc, c_out)
            ev_c = evaluate_candidate("C_heur", "Heuristic", res_c.kept_original, c_rgb, orig_rgb, orig_qa, clf, num_operations=len(res_c.selected_candidate.operations), style_profile=profile, composition_metrics=res_c.final_composition)

            # D. CNN-guided (unstyled)
            d_out = out_dir / f"{cid}_cnn{ext}"
            res_d = refine_artwork(pc, src, d_out, classifier=clf, budget="fast", strength=0.7, use_cnn=True)
            d_rgb = _read_rgb(pc, d_out)
            ev_d = evaluate_candidate("D_cnn", "CNN", res_d.kept_original, d_rgb, orig_rgb, orig_qa, clf, num_operations=len(res_d.selected_candidate.operations), style_profile=profile, composition_metrics=res_d.final_composition)

            # E. Style-aware CNN-guided
            e_out = out_dir / f"{cid}_style{ext}"
            res_e = refine_artwork(pc, src, e_out, classifier=clf, budget="balanced", strength=0.7, style_profile=profile, use_cnn=True)
            e_rgb = _read_rgb(pc, e_out)

            # Export blind A/B comparison strip (Original vs Style-Aware CNN in randomized Left/Right order)
            swap = bool(rng_ab.integers(0, 2))
            left_im = Image.fromarray(e_rgb if swap else orig_rgb)
            right_im = Image.fromarray(orig_rgb if swap else e_rgb)
            w, h = left_im.size
            strip = Image.new("RGB", (w * 2 + 12, h + 28), (22, 22, 26))
            strip.paste(left_im, (0, 28))
            strip.paste(right_im.resize((w, h)), (w + 12, 28))
            drw = ImageDraw.Draw(strip)
            drw.text((8, 6), "OPTION A", fill=(230, 230, 230))
            drw.text((w + 20, 6), "OPTION B", fill=(230, 230, 230))
            strip_path = ab_dir / f"{cid}_blind_ab.png"
            strip.save(strip_path)
            ab_manifest.append({
                "case": cid,
                "image": str(strip_path.relative_to(REPO_ROOT)),
                "option_A": "style_aware_cnn" if swap else "original",
                "option_B": "original" if swap else "style_aware_cnn",
            })

            records.append({
                "case": cid,
                "style_profile": style_id,
                "A_original": {"total_score": round(ev_a.total_score, 4), "cnn_clean": orig_qa.clean_score, "sharpness": orig_qa.cv_metrics.laplacian_sharpness, "noise": orig_qa.cv_metrics.noise_sigma_est},
                "B_fixed_filter": {"total_score": round(ev_b.total_score, 4), "P": round(ev_b.P, 4), "cnn_clean": ev_b.qa_report.clean_score, "sharpness": ev_b.qa_report.cv_metrics.laplacian_sharpness, "noise": ev_b.qa_report.cv_metrics.noise_sigma_est, "latency_s": round(fixed_dt, 3)},
                "C_heuristic_only": {"total_score": round(ev_c.total_score, 4), "P": round(ev_c.P, 4), "cnn_clean": res_c.final_qa.clean_score, "selected": res_c.selected_candidate.candidate_id, "kept_original": res_c.kept_original, "latency_s": round(res_c.latency_s, 3)},
                "D_cnn_guided": {"total_score": round(ev_d.total_score, 4), "P": round(ev_d.P, 4), "cnn_clean": res_d.final_qa.clean_score, "selected": res_d.selected_candidate.candidate_id, "kept_original": res_d.kept_original, "latency_s": round(res_d.latency_s, 3)},
                "E_style_aware_cnn": {
                    "total_score": round(res_e.selected_evaluation.total_score, 4),
                    "P": round(res_e.selected_evaluation.P, 4),
                    "cnn_clean": res_e.final_qa.clean_score,
                    "selected": res_e.selected_candidate.candidate_id,
                    "kept_original": res_e.kept_original,
                    "comp_before": res_e.initial_composition.composition_score if res_e.initial_composition else None,
                    "comp_after": res_e.final_composition.composition_score if res_e.final_composition else None,
                    "latency_s": round(res_e.latency_s, 3),
                },
            })

    shutil.rmtree(eval_root, ignore_errors=True)
    (ab_dir / "ab_key.json").write_text(json.dumps(ab_manifest, indent=2), encoding="utf-8")

    summary = {
        "num_cases": len(records),
        "cases": records,
        "aggregates": {
            "mean_score_A_original": round(float(np.mean([r["A_original"]["total_score"] for r in records])), 4),
            "mean_score_B_fixed": round(float(np.mean([r["B_fixed_filter"]["total_score"] for r in records])), 4),
            "mean_score_C_heuristic": round(float(np.mean([r["C_heuristic_only"]["total_score"] for r in records])), 4),
            "mean_score_D_cnn": round(float(np.mean([r["D_cnn_guided"]["total_score"] for r in records])), 4),
            "mean_score_E_style_cnn": round(float(np.mean([r["E_style_aware_cnn"]["total_score"] for r in records])), 4),
            "mean_latency_E_s": round(float(np.mean([r["E_style_aware_cnn"]["latency_s"] for r in records])), 3),
        },
    }
    (REPO_ROOT / "models" / "research_evaluation_12.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["aggregates"], indent=2))


if __name__ == "__main__":
    main()
