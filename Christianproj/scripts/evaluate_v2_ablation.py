"""Independent non-circular V2 ablation benchmark (Methods A-G) + showcase montage."""

from __future__ import annotations

import io
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from designqc.adapters.photocraft import PhotoCraftClient
from designqc.analysis import compute_cv_metrics
from designqc.analysis.composition import CompositionMetrics
from designqc.classifier import DefectClassifierModel, generate_diverse_source_artwork
from designqc.optimization import evaluate_candidate, refine_artwork
from designqc.planning import IntentPreferences
from designqc.profiles import load_style_profile


def _read_rgb(pc: PhotoCraftClient, path: Path) -> np.ndarray:
    if path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
        with Image.open(path) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)
    pc.open_document(path)
    raw = pc.render_preview(max_side=512)
    pc.close_document()
    with Image.open(io.BytesIO(raw)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _border_mean_luma(rgb: np.ndarray) -> float:
    gray = cv2.cvtColor(rgb[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = gray.shape
    my, mx = max(4, h // 8), max(4, w // 8)
    mask = np.zeros((h, w), dtype=bool)
    mask[:my, :] = True
    mask[-my:, :] = True
    mask[:, :mx] = True
    mask[:, -mx:] = True
    return float(np.mean(gray[mask]))


def _make_v2_benchmark_cases(suite_dir: Path) -> list[dict[str, Any]]:
    suite_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    cases: list[dict[str, Any]] = []

    def _add(cid: str, img: Image.Image, style: str, *, intent: IntentPreferences | None = None, ext: str = ".png", extra: dict[str, Any] | None = None) -> None:
        p = suite_dir / f"{cid}{ext}"
        if ext == ".jpg":
            img.save(p, format="JPEG", quality=extra.get("q", 24) if extra else 24, subsampling="4:2:0")
        else:
            img.save(p)
        cases.append({"id": cid, "path": p, "style": style, "intent": intent or IntentPreferences(), "ext": ext, **(extra or {})})

    # 1. Minimalist light poster
    im1 = Image.new("RGB", (480, 480), (235, 232, 224))
    d1 = ImageDraw.Draw(im1)
    d1.ellipse([145, 110, 335, 300], fill=(205, 92, 68))
    d1.rectangle([140, 340, 340, 352], fill=(42, 42, 46))
    _add("01_minimalist", im1, "minimalist")

    # 2. Border typography poster (must protect margins from vignette)
    im2 = Image.new("RGB", (480, 480), (22, 28, 46))
    d2 = ImageDraw.Draw(im2)
    d2.rectangle([16, 16, 464, 464], outline=(235, 240, 250), width=3)
    d2.text((28, 24), "TYPOGRAPHY ARCHIVE 2026 SERIES", fill=(242, 245, 252))
    d2.text((28, 442), "DESIGN STUDIO // BERLIN PRINT", fill=(242, 245, 252))
    d2.polygon([(240, 100), (360, 340), (120, 340)], fill=(70, 140, 200))
    _add("02_typography", im2, "editorial", extra={"check_border": True})

    # 3. Blurry dull Y2K artwork
    im3 = ImageEnhance.Color(generate_diverse_source_artwork(9101, 480).filter(ImageFilter.GaussianBlur(1.4))).enhance(0.75)
    _add("03_y2k_blurry", im3, "y2k_depthcore", extra={"expect_sharp_up": True})

    # 4. Gen X Soft Club poster
    im4 = Image.new("RGB", (480, 480), (24, 38, 62))
    d4 = ImageDraw.Draw(im4)
    d4.ellipse([100, 100, 380, 380], fill=(130, 180, 220))
    _add("04_genx_softclub", im4, "genx_softclub", intent=IntentPreferences(preserve_blur=True))

    # 5. Grunge grain album cover (preserve grain!)
    im5 = generate_diverse_source_artwork(9105, 480)
    a5 = np.asarray(im5, dtype=np.float32)
    noisy5 = Image.fromarray(np.clip(a5 + rng.normal(0, 11, a5.shape), 0, 255).astype(np.uint8))
    _add("05_grunge_grain", noisy5, "grunge_experimental", intent=IntentPreferences(preserve_grain=True), extra={"check_grain": True})

    # 6. Frutiger Aero bright cyan-glass artwork
    im6 = Image.new("RGB", (480, 480), (16, 60, 102))
    d6 = ImageDraw.Draw(im6)
    d6.ellipse([90, 90, 390, 390], fill=(80, 195, 235))
    d6.ellipse([140, 140, 290, 290], fill=(220, 248, 255))
    _add("06_frutiger_aero", im6, "frutiger_aero")

    # 7. Retro pixel art (preserve pixelated grid!)
    tiny = Image.new("RGB", (48, 48), (18, 20, 34))
    td = ImageDraw.Draw(tiny)
    td.rectangle([8, 8, 40, 40], fill=(65, 205, 180))
    td.rectangle([16, 16, 32, 32], fill=(245, 220, 90))
    _add("07_retro_pixel", tiny.resize((480, 480), resample=Image.Resampling.NEAREST), "retro_digital", intent=IntentPreferences(preserve_pixelation=True))

    # 8. Low-contrast blurry poster (should restore sharpness + contrast)
    im8 = ImageEnhance.Contrast(generate_diverse_source_artwork(9108, 480).filter(ImageFilter.GaussianBlur(1.7))).enhance(0.55)
    _add("08_blurry_dull", im8, "clean_professional", extra={"expect_sharp_up": True})

    # 9. Compressed JPEG (quality 18)
    im9 = ImageEnhance.Contrast(generate_diverse_source_artwork(9109, 480)).enhance(0.85)
    _add("09_jpeg_compressed", im9, "clean_professional", ext=".jpg")

    # 10. Layered overlapping off-center PSD
    subj = Image.new("RGBA", (180, 180), (0, 0, 0, 0))
    ImageDraw.Draw(subj).ellipse([8, 8, 172, 172], fill=(60, 145, 225, 255))
    s_p = suite_dir / "_tmp_s.png"; subj.save(s_p)
    ban = Image.new("RGBA", (220, 64), (0, 0, 0, 0))
    bdr = ImageDraw.Draw(ban); bdr.rectangle([4, 4, 216, 60], fill=(30, 35, 50, 255)); bdr.text((22, 24), "POSTER TITLE", fill=(240, 245, 255, 255))
    b_p = suite_dir / "_tmp_b.png"; ban.save(b_p)
    psd_p = suite_dir / "10_overlapping_psd.psd"
    with PhotoCraftClient([suite_dir], suite_dir) as pc:
        pc.new_document(600, 600, name="ov_psd", background="white")
        sid = int(pc.import_transparent_layer(s_p, center=[200.0, 210.0])["layer"])
        bid = int(pc.import_transparent_layer(b_p, center=[210.0, 280.0])["layer"])
        pc.save_document(psd_p)
        pc.close_document()
    s_p.unlink(missing_ok=True); b_p.unlink(missing_ok=True)
    cases.append({"id": "10_overlapping_psd", "path": psd_p, "style": "clean_professional", "intent": IntentPreferences(), "ext": ".psd", "roles": {sid: "subject", bid: "text"}, "check_comp": True})

    return cases


def main() -> None:
    eval_root = REPO_ROOT / ".tmp_eval_v2"
    if eval_root.exists():
        shutil.rmtree(eval_root)
    suite_dir = eval_root / "suite"
    out_dir = eval_root / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    clf_v1 = DefectClassifierModel.load(REPO_ROOT / "models" / "defect_cnn_v1.npz", backend="im2col")
    clf_v2 = DefectClassifierModel.load(REPO_ROOT / "models" / "defect_cnn_v2.npz", backend="im2col")
    cases = _make_v2_benchmark_cases(suite_dir)

    records: list[dict[str, Any]] = []
    showcase_rows: list[Image.Image] = []

    with PhotoCraftClient([suite_dir, out_dir], out_dir) as pc:
        for case in cases:
            cid = case["id"]
            src: Path = case["path"]
            ext: str = case["ext"]
            style_id: str = case["style"]
            intent: IntentPreferences = case["intent"]
            roles = case.get("roles")
            prof = load_style_profile(style_id)

            orig_rgb = _read_rgb(pc, src)
            orig_cv = compute_cv_metrics(orig_rgb)

            # B. Blind fixed filter
            b_out = out_dir / f"{cid}_fixed{ext}"
            pc.open_document(src)
            pc.apply_adjustment("brightnessContrast", {"brightness": 8, "contrast": 14}, as_layer=True)
            b_operation_names = ["brightnessContrast"]
            b_operation_kinds = ["adjustment"]
            layers = pc.list_layers()
            tid = next((l["id"] for l in layers if l.get("kind") in {"Pixel", "Smart Object"}), None)
            if tid is not None:
                pc.apply_effect("unsharpMask", {"amount": 55, "radius": 1.0, "threshold": 2}, layer_id=tid)
                b_operation_names.append("unsharpMask")
                b_operation_kinds.append("effect")
            pc.save_document(b_out)
            pc.close_document()
            b_rgb = _read_rgb(pc, b_out)
            b_cv = compute_cv_metrics(b_rgb)

            # C. V1 Heuristic-only (no CNN, no V2 intent)
            res_c = refine_artwork(pc, src, out_dir / f"{cid}_heur{ext}", classifier=clf_v1, budget="fast", use_cnn=False, layer_roles=roles)
            # D. V1 CNN unstyled baseline
            res_d = refine_artwork(pc, src, out_dir / f"{cid}_v1cnn{ext}", classifier=clf_v1, budget="fast", use_cnn=True, layer_roles=roles)
            # E. V2 Full System (Search + V2 CNN + Planner + Intent + Joint Comp)
            res_e = refine_artwork(pc, src, out_dir / f"{cid}_v2search{ext}", classifier=clf_v2, budget="quality", strength=0.75, style_profile=prof, intent=intent, layer_roles=roles)
            # F. V2 Full System + GA
            res_f = refine_artwork(pc, src, out_dir / f"{cid}_v2ga{ext}", classifier=clf_v2, budget="balanced", strength=0.75, style_profile=prof, intent=intent, optimizer_mode="ga", layer_roles=roles)

            c_rgb = _read_rgb(pc, res_c.output_path)
            d_rgb = _read_rgb(pc, res_d.output_path)
            e_rgb = _read_rgb(pc, res_e.output_path)
            f_rgb = _read_rgb(pc, res_f.output_path)
            e_cv = compute_cv_metrics(e_rgb)

            def _unified_score(
                method: str,
                rgb: np.ndarray,
                is_original: bool,
                composition_metrics: CompositionMetrics | None,
                operation_names: list[str],
                operation_kinds: list[str],
            ) -> float:
                # Tier changes alignment, drift penalties, and guards; fix it for
                # every method instead of inheriting the search's selected tier.
                return evaluate_candidate(
                    candidate_id=method,
                    label=method,
                    is_original=is_original,
                    cand_rgb=rgb,
                    orig_rgb=orig_rgb,
                    orig_qa=res_e.initial_qa,
                    classifier=clf_v2,
                    tier="balanced",
                    num_operations=len(operation_names),
                    style_profile=prof,
                    composition_metrics=composition_metrics,
                    orig_composition_metrics=res_e.initial_composition,
                    use_cnn=True,
                    interpretation=res_e.interpretation,
                    plan=res_e.plan,
                    operation_names=operation_names,
                    operation_kinds=operation_kinds,
                    operating_mode="professional_polish",
                ).total_score

            # Score saved outputs under one objective, independent of search settings.
            scores = {
                "A": _unified_score("A", orig_rgb, True, res_e.initial_composition, [], []),
                "B": _unified_score(
                    "B", b_rgb, False, res_e.initial_composition,
                    b_operation_names, b_operation_kinds,
                ),
            }
            for method, rgb, result in (
                ("C", c_rgb, res_c), ("D", d_rgb, res_d),
                ("E", e_rgb, res_e), ("F", f_rgb, res_f),
            ):
                operations = result.selected_candidate.operations
                scores[method] = _unified_score(
                    method, rgb, result.kept_original, result.final_composition,
                    [op.name for op in operations], [op.kind for op in operations],
                )

            # Alternative diversity check (mean adjacent L1 across alternatives)
            alt_imgs = [np.asarray(Image.open(io.BytesIO(a.preview_png)).convert("RGB"), dtype=np.float32) for a in res_e.alternatives if a.preview_png]
            alt_div = float(np.mean([np.mean(np.abs(alt_imgs[i] - alt_imgs[i + 1])) / 255.0 for i in range(len(alt_imgs) - 1)])) if len(alt_imgs) >= 2 else 0.0

            rec: dict[str, Any] = {
                "case": cid,
                "style": style_id,
                "orig_lap": round(orig_cv.laplacian_sharpness, 1),
                "A_orig_score": round(scores["A"], 4),
                "B_fixed_score": round(scores["B"], 4),
                "orig_border_luma": round(_border_mean_luma(orig_rgb), 1),
                "e_border_luma": round(_border_mean_luma(e_rgb), 1),
                "e_lap": round(e_cv.laplacian_sharpness, 1),
                "e_noise": round(e_cv.noise_sigma_est, 2),
                "orig_noise": round(orig_cv.noise_sigma_est, 2),
                "C_heur_score": round(scores["C"], 4),
                "D_v1_score": round(scores["D"], 4),
                "E_v2_score": round(scores["E"], 4),
                "F_v2ga_score": round(scores["F"], 4),
                "C_native_score": round(res_c.selected_evaluation.total_score, 4),
                "D_native_score": round(res_d.selected_evaluation.total_score, 4),
                "E_native_score": round(res_e.selected_evaluation.total_score, 4),
                "F_native_score": round(res_f.selected_evaluation.total_score, 4),
                "E_v2_selected": res_e.selected_candidate.candidate_id,
                "E_alt_diversity_mad": round(alt_div, 4),
                "E_latency_s": round(res_e.latency_s, 3),
                "comp_orig": res_e.initial_composition.composition_score if res_e.initial_composition else None,
                "comp_final": res_e.final_composition.composition_score if res_e.final_composition else None,
                "comp_ov_final": res_e.final_composition.overlap_score if res_e.final_composition else None,
                "grain_preserved": ("despeckle" not in [o.name for o in res_e.selected_candidate.operations]) if case.get("check_grain") else None,
                "vignette_blocked": ("vignette" in (res_e.plan.blocked_operations if res_e.plan else {})) if case.get("check_border") else None,
            }
            records.append(rec)

            # Build visual comparison row for first 6 key diverse cases
            if cid in {"01_minimalist", "02_typography", "03_y2k_blurry", "05_grunge_grain", "08_blurry_dull", "10_overlapping_psd"}:
                row = Image.new("RGB", (660, 240), (20, 20, 24))
                rdraw = ImageDraw.Draw(row)
                o_im = Image.fromarray(orig_rgb).resize((200, 200))
                b_im = Image.fromarray(b_rgb).resize((200, 200))
                e_im = Image.fromarray(e_rgb).resize((200, 200))
                row.paste(o_im, (10, 30))
                row.paste(b_im, (230, 30))
                row.paste(e_im, (450, 30))
                rdraw.text((10, 8), f"{cid}: ORIG", fill=(240, 240, 240))
                rdraw.text((230, 8), "B: FIXED FILTER", fill=(255, 200, 170))
                rdraw.text((450, 8), f"E: V2 ({res_e.selected_candidate.candidate_id})", fill=(175, 255, 195))
                showcase_rows.append(row)

    # Combine showcase montage
    if showcase_rows:
        canvas = Image.new("RGB", (660, 240 * len(showcase_rows)), (16, 16, 20))
        for i, row in enumerate(showcase_rows):
            canvas.paste(row, (0, i * 240))
        (REPO_ROOT / "examples").mkdir(parents=True, exist_ok=True)
        canvas.save(REPO_ROOT / "examples" / "v2_before_after_showcase.png")

    shutil.rmtree(eval_root, ignore_errors=True)
    agg = {
        "num_cases": len(records),
        "mean_A_orig": round(float(np.mean([r["A_orig_score"] for r in records])), 4),
        "mean_B_fixed": round(float(np.mean([r["B_fixed_score"] for r in records])), 4),
        "mean_C_heur": round(float(np.mean([r["C_heur_score"] for r in records])), 4),
        "mean_D_v1": round(float(np.mean([r["D_v1_score"] for r in records])), 4),
        "mean_E_v2_search": round(float(np.mean([r["E_v2_score"] for r in records])), 4),
        "mean_F_v2_ga": round(float(np.mean([r["F_v2ga_score"] for r in records])), 4),
        "mean_alt_diversity_mad": round(float(np.mean([r["E_alt_diversity_mad"] for r in records])), 4),
        "mean_E_latency_s": round(float(np.mean([r["E_latency_s"] for r in records])), 3),
    }
    out_summary = {"aggregates": agg, "cases": records}
    (REPO_ROOT / "models" / "research_evaluation_v2.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print(json.dumps(agg, indent=2))


if __name__ == "__main__":
    main()
