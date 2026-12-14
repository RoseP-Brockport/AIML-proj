"""Evaluate experimental layer extraction quality and safety rejections (Section 28)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from designqc.segmentation import extract_layers

REPO_ROOT = Path(__file__).resolve().parents[1]


def _iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = mask_a > 0
    b = mask_b > 0
    inter = int(np.sum(a & b))
    union = int(np.sum(a | b))
    return inter / max(1, union)


def main() -> None:
    tmp = REPO_ROOT / ".tmp_seg_eval"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    # Case 1: Transparent PNG with 2 separated objects
    rgba = Image.new("RGBA", (320, 240), (0, 0, 0, 0))
    d1 = ImageDraw.Draw(rgba)
    d1.rectangle([30, 40, 130, 180], fill=(220, 90, 50, 255))
    d1.ellipse([180, 70, 280, 170], fill=(60, 160, 230, 220))
    p_trans = tmp / "trans_2obj.png"
    rgba.save(p_trans)
    gt_trans = np.asarray(rgba, dtype=np.uint8)[:, :, 3] > 0

    res_trans = extract_layers(p_trans, tmp / "out_trans")
    pred_trans = np.zeros((240, 320), dtype=np.uint8)
    for o in res_trans.objects:
        pred_trans = np.maximum(pred_trans, o.mask)

    # Case 2: Flat-background geometric poster with known ground-truth bg
    bg_gt = Image.new("RGB", (320, 240), (242, 242, 245))
    poster = bg_gt.copy()
    d2 = ImageDraw.Draw(poster)
    d2.rectangle([40, 50, 150, 170], fill=(40, 80, 190))
    d2.ellipse([190, 80, 270, 160], fill=(230, 120, 40))
    p_flat = tmp / "flat_poster.png"
    poster.save(p_flat)
    gt_flat_fg = (np.linalg.norm(np.asarray(poster, dtype=np.float32) - np.asarray(bg_gt, dtype=np.float32), axis=2) > 10).astype(np.uint8)

    res_flat = extract_layers(p_flat, tmp / "out_flat")
    pred_flat = np.zeros((240, 320), dtype=np.uint8)
    for o in res_flat.objects:
        pred_flat = np.maximum(pred_flat, o.mask)

    bg_rec = np.asarray(Image.open(res_flat.background_png_path).convert("RGB"), dtype=np.float32)
    mse = float(np.mean((bg_rec - np.asarray(bg_gt, dtype=np.float32)) ** 2))
    psnr = 99.0 if mse < 1e-6 else float(10.0 * np.log10((255.0 ** 2) / mse))

    # Case 3: Complex textured/noisy scene (must be safely rejected!)
    rng = np.random.default_rng(42)
    complex_arr = rng.integers(0, 255, size=(240, 320, 3), dtype=np.uint8)
    p_complex = tmp / "complex_scene.png"
    Image.fromarray(complex_arr).save(p_complex)
    res_complex = extract_layers(p_complex, tmp / "out_complex")

    summary = {
        "transparent_png_2obj": {
            "detected_objects": len(res_trans.objects),
            "mask_iou": round(_iou(pred_trans, gt_trans), 4),
            "reposition_safe": res_trans.safety.reposition_safe,
        },
        "flat_bg_poster_2obj": {
            "detected_objects": len(res_flat.objects),
            "mask_iou": round(_iou(pred_flat, gt_flat_fg), 4),
            "bg_reconstruction_psnr_db": round(psnr, 2),
            "reposition_safe": res_flat.safety.reposition_safe,
        },
        "complex_textured_rejection": {
            "reposition_safe": res_complex.safety.reposition_safe,
            "background_recoverable": res_complex.safety.background_recoverable,
            "rejection_reason": res_complex.safety.rejection_reason,
        },
    }
    shutil.rmtree(tmp, ignore_errors=True)
    out_json = REPO_ROOT / "models" / "segmentation_evaluation.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
