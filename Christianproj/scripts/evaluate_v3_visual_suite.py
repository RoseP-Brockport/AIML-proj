"""V3 10-artwork visual transformation benchmark, contact-sheet generator, and CNN ablation."""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from designqc.adapters.photocraft import PhotoCraftClient
from designqc.optimization import refine_artwork


def _fonts() -> tuple[Any, Any]:
    try:
        return (
            ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 40),
            ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 15),
        )
    except Exception:
        d = ImageFont.load_default()
        return d, d


def _build_10_artworks(src_dir: Path, out_dir: Path, client: PhotoCraftClient) -> list[dict[str, Any]]:
    src_dir.mkdir(parents=True, exist_ok=True)
    f_big, f_sub = _fonts()
    rng = np.random.default_rng(101)
    items: list[dict[str, Any]] = []

    # 1. Y2K Aether Sphere Poster
    im1 = Image.new("RGB", (480, 560), (74, 86, 108))
    d1 = ImageDraw.Draw(im1)
    for g in range(0, 560, 40):
        d1.line([(0, g), (480, g)], fill=(90, 102, 126), width=1)
        if g < 480:
            d1.line([(g, 0), (g, 560)], fill=(90, 102, 126), width=1)
    d1.text((110, 46), "AETHER", fill=(238, 244, 252), font=f_big)
    d1.text((130, 96), "DIGITAL MEMORIES", fill=(195, 206, 222), font=f_sub)
    yy, xx = np.ogrid[:560, :480]
    cx, cy, r = 265, 290, 92
    a1 = np.asarray(im1, dtype=np.float32)
    m = ((xx - cx) ** 2 + (yy - cy) ** 2) <= r**2
    sh = np.clip(0.5 + 0.45 * (-(xx - cx) * 0.45 - (yy - cy) * 0.55) / r, 0.25, 1.0)
    a1[m] = np.stack([168 * sh[m], 178 * sh[m], 195 * sh[m]], axis=-1)
    im1 = Image.fromarray(np.clip(a1, 0, 255).astype(np.uint8))
    d1 = ImageDraw.Draw(im1)
    for ang in (-30, 30):
        pts = [
            (
                cx + 150 * np.cos(t) * np.cos(np.deg2rad(ang)) - 54 * np.sin(t) * np.sin(np.deg2rad(ang)),
                cy + 150 * np.cos(t) * np.sin(np.deg2rad(ang)) + 54 * np.sin(t) * np.cos(np.deg2rad(ang)),
            )
            for t in np.linspace(0, 2 * np.pi, 120)
        ]
        d1.line(pts, fill=(182, 198, 218), width=2)
    d1.line([(65, 480), (415, 480)], fill=(200, 210, 225), width=2)
    d1.text((185, 498), "VOLUME 001", fill=(225, 232, 245), font=f_sub)
    p1 = src_dir / "01_y2k_aether.png"
    im1.save(p1)
    items.append({"id": "01_y2k_aether", "path": p1, "style": "y2k_depthcore"})

    # 2. Depthcore Abstract Shards
    im2 = Image.new("RGB", (480, 480), (24, 28, 42))
    d2 = ImageDraw.Draw(im2)
    d2.polygon([(240, 95), (345, 260), (225, 385), (140, 240)], fill=(95, 130, 168))
    d2.polygon([(240, 95), (345, 260), (235, 245)], fill=(170, 205, 235))
    p2 = src_dir / "02_depthcore_abstract.png"
    im2.save(p2)
    items.append({"id": "02_depthcore_abstract", "path": p2, "style": "y2k_depthcore"})

    # 3. Gen X Soft Club (intentional mild film texture)
    im3 = Image.new("RGB", (480, 480), (132, 148, 166))
    d3 = ImageDraw.Draw(im3)
    d3.ellipse([140, 150, 340, 350], fill=(215, 222, 228))
    d3.text((125, 65), "SOFT CLUB 98", fill=(242, 245, 248), font=f_sub)
    arr3 = np.clip(np.asarray(im3, dtype=np.int16) + rng.integers(-6, 7, size=(480, 480, 3)), 0, 255).astype(np.uint8)
    p3 = src_dir / "03_genx_softclub.png"
    Image.fromarray(arr3).save(p3)
    items.append({"id": "03_genx_softclub", "path": p3, "style": "genx_softclub"})

    # 4. Grunge Album Cover
    im4 = Image.new("RGB", (480, 480), (62, 52, 46))
    d4 = ImageDraw.Draw(im4)
    d4.rectangle([120, 135, 360, 345], fill=(168, 92, 68))
    d4.text((115, 58), "STATIC YOUTH", fill=(235, 225, 210), font=f_big)
    arr4 = np.clip(np.asarray(im4, dtype=np.int16) + rng.integers(-9, 10, size=(480, 480, 3)), 0, 255).astype(np.uint8)
    p4 = src_dir / "04_grunge_album.png"
    Image.fromarray(arr4).save(p4)
    items.append({"id": "04_grunge_album", "path": p4, "style": "grunge_experimental"})

    # 5. Minimalist Light Poster
    im5 = Image.new("RGB", (480, 560), (240, 238, 233))
    d5 = ImageDraw.Draw(im5)
    d5.ellipse([155, 190, 325, 360], fill=(34, 38, 46))
    d5.text((155, 85), "FORM 04", fill=(32, 34, 40), font=f_big)
    d5.line([(95, 470), (385, 470)], fill=(45, 48, 56), width=2)
    p5 = src_dir / "05_minimalist_poster.png"
    im5.save(p5)
    items.append({"id": "05_minimalist_poster", "path": p5, "style": "minimalist"})

    # 6. Typography-Heavy Poster
    im6 = Image.new("RGB", (480, 560), (28, 34, 48))
    d6 = ImageDraw.Draw(im6)
    d6.text((52, 60), "ARCHIVE", fill=(242, 245, 250), font=f_big)
    d6.text((52, 125), "SYSTEMS OF LIGHT & FORM", fill=(185, 200, 225), font=f_sub)
    d6.rectangle([150, 210, 330, 390], fill=(110, 145, 195))
    d6.text((52, 455), "EDITION NO. 12 — TOKYO / NY", fill=(225, 230, 240), font=f_sub)
    p6 = src_dir / "06_typography_heavy.png"
    im6.save(p6)
    items.append({"id": "06_typography_heavy", "path": p6, "style": "editorial"})

    # 7. Layered Document (.pcraft built cleanly inside PhotoCraft)
    bg7 = src_dir / "_l7_bg.png"
    fg7 = src_dir / "_l7_fg.png"
    Image.new("RGB", (440, 440), (54, 62, 82)).save(bg7)
    fg_img = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
    dfg = ImageDraw.Draw(fg_img)
    dfg.ellipse([20, 20, 180, 180], fill=(185, 205, 228, 255))
    dfg.ellipse([55, 55, 145, 145], fill=(95, 130, 175, 255))
    fg_img.save(fg7)
    d7 = client.new_document(440, 440, name="layered_demo")
    idx7 = int(d7.get("index", client.inspect_document().get("index", 0)))
    client.import_transparent_layer(bg7, fit=True, index=idx7)
    client.import_transparent_layer(fg7, fit=False, center=[220, 220], index=idx7)
    p7 = out_dir / "07_layered_design.pcraft"
    client.save_document(p7, index=idx7)
    client.close_document(index=idx7)
    items.append({"id": "07_layered_design", "path": p7, "style": "y2k_depthcore"})

    # 8. Moody Flat Album Cover
    yy8, xx8 = np.mgrid[0:480, 0:480].astype(np.float32)
    sky = np.stack(
        [
            75 + 65 * (yy8 / 480.0),
            62 + 30 * np.sin(xx8 / 120.0),
            92 + 45 * (1.0 - yy8 / 480.0),
        ],
        axis=-1,
    )
    im8 = Image.fromarray(np.clip(sky, 0, 255).astype(np.uint8))
    d8 = ImageDraw.Draw(im8)
    d8.ellipse([160, 165, 320, 325], fill=(235, 195, 165))
    d8.text((130, 58), "NIGHTLINE", fill=(246, 240, 232), font=f_big)
    p8 = src_dir / "08_album_cover_flat.png"
    im8.save(p8)
    items.append({"id": "08_album_cover_flat", "path": p8, "style": "editorial"})

    # 9. Transparent PNG Graphic Emblem
    im9 = Image.new("RGBA", (420, 420), (0, 0, 0, 0))
    d9 = ImageDraw.Draw(im9)
    d9.ellipse([80, 80, 340, 340], fill=(120, 175, 230, 255), outline=(225, 242, 255, 255), width=6)
    d9.polygon([(210, 115), (275, 290), (145, 290)], fill=(235, 245, 255, 255))
    p9 = src_dir / "09_transparent_png.png"
    im9.save(p9)
    items.append({"id": "09_transparent_png", "path": p9, "style": "frutiger_aero"})

    # 10. Blurry Compressed Photo Composition (JPEG)
    base10 = Image.new("RGB", (480, 384), (72, 95, 118))
    d10 = ImageDraw.Draw(base10)
    d10.rectangle([0, 240, 480, 384], fill=(42, 56, 68))
    d10.ellipse([165, 95, 315, 245], fill=(208, 178, 148))
    degraded10 = base10.filter(ImageFilter.GaussianBlur(radius=1.7))
    p10 = src_dir / "10_photo_blurry.jpg"
    degraded10.save(p10, format="JPEG", quality=68)
    items.append({"id": "10_photo_blurry", "path": p10, "style": "clean_professional"})

    return items


def run_benchmark() -> None:
    tmp_dir = REPO_ROOT / ".tmp_v3_bench"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    src_dir = tmp_dir / "src"
    out_dir = tmp_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    modes = [
        ("technical_repair", "Tech Repair"),
        ("professional_polish", "Prof Polish"),
        ("creative_redesign", "Creative Redesign"),
        ("experimental_art_direction", "Experimental"),
    ]

    records: list[dict[str, Any]] = []
    rows_imgs: list[tuple[str, list[Image.Image]]] = []

    with PhotoCraftClient([src_dir, out_dir], out_dir) as pc:
        items = _build_10_artworks(src_dir, out_dir, pc)
        for item in items:
            aid = item["id"]
            src_p = item["path"]
            style_id = item["style"]

            # Render clean original preview first
            orig_png = out_dir / f"{aid}_orig.png"
            doc_tmp = pc.open_document(src_p)
            pc.export_png(orig_png, index=int(doc_tmp["index"]))
            pc.close_document(index=int(doc_tmp["index"]))
            row_panels: list[Image.Image] = [Image.open(orig_png).convert("RGB").resize((220, 220))]

            mode_stats: dict[str, Any] = {}
            for mode_id, _title in modes:
                out_p = out_dir / f"{aid}_{mode_id}.png"
                res = refine_artwork(
                    pc,
                    src_p,
                    out_p,
                    style_profile=style_id,
                    operating_mode=mode_id,
                    budget="fast",
                    strength=0.92,
                )
                ev = res.selected_evaluation
                mode_stats[mode_id] = {
                    "kept_original": res.kept_original,
                    "candidate": res.selected_candidate.candidate_id,
                    "strategy": res.selected_candidate.strategy,
                    "l1_drift": round(ev.l1_drift, 4),
                    "V": round(ev.V, 4),
                    "P_content": round(ev.P_content, 4),
                    "Q": round(ev.Q, 4),
                    "cnn_clean_before": round(res.initial_qa.clean_score, 4),
                    "cnn_clean_after": round(res.final_qa.clean_score, 4),
                    "score": round(ev.total_score, 4),
                    "latency_s": round(res.latency_s, 3),
                }
                row_panels.append(Image.open(out_p).convert("RGB").resize((220, 220)))

            # CNN Ablation on creative_redesign (use_cnn=True vs use_cnn=False)
            out_nocnn = out_dir / f"{aid}_nocnn.png"
            res_nocnn = refine_artwork(
                pc,
                src_p,
                out_nocnn,
                style_profile=style_id,
                operating_mode="creative_redesign",
                budget="fast",
                strength=0.92,
                use_cnn=False,
            )
            cnn_st = mode_stats["creative_redesign"]
            ablation = {
                "with_cnn_cand": cnn_st["candidate"],
                "no_cnn_cand": res_nocnn.selected_candidate.candidate_id,
                "changed_decision": cnn_st["candidate"] != res_nocnn.selected_candidate.candidate_id,
                "with_cnn_clean_after": cnn_st["cnn_clean_after"],
                "no_cnn_clean_after": round(res_nocnn.final_qa.clean_score, 4),
            }
            records.append({"id": aid, "style": style_id, "modes": mode_stats, "cnn_ablation": ablation})
            rows_imgs.append((aid, row_panels))
            print(
                f"{aid}: redesign={cnn_st['candidate']} (L1={cnn_st['l1_drift']:.3f}, V={cnn_st['V']:.3f}, "
                f"Pc={cnn_st['P_content']:.3f}), exp={mode_stats['experimental_art_direction']['candidate']}"
            )

    # Assemble 10x5 labeled contact sheet
    examples_dir = REPO_ROOT / "examples"
    examples_dir.mkdir(exist_ok=True)
    col_titles = ["Original", "Tech Repair", "Prof Polish", "Creative Redesign", "Experimental"]
    sheet_w = 180 + 5 * 230
    sheet_h = 40 + len(rows_imgs) * 232
    sheet = Image.new("RGB", (sheet_w, sheet_h), (18, 20, 26))
    draw = ImageDraw.Draw(sheet)
    for c_idx, c_title in enumerate(col_titles):
        draw.text((185 + c_idx * 230, 12), c_title, fill=(235, 240, 248))
    for r_idx, (aid, imgs) in enumerate(rows_imgs):
        y = 40 + r_idx * 232
        draw.text((10, y + 95), aid, fill=(215, 222, 232))
        for c_idx, im in enumerate(imgs):
            sheet.paste(im, (180 + c_idx * 230, y))
    sheet_path = examples_dir / "v3_redesign_contact_sheet.png"
    sheet.save(sheet_path, format="PNG")

    summary = {
        "benchmark": "DesignQC V3 10-Artwork Art Direction Evaluation",
        "hardware": "Ryzen 7 5700X / CPU custom CSC434 CNN (im2col)",
        "num_artworks": len(records),
        "creative_redesign_avg_l1": round(
            float(np.mean([r["modes"]["creative_redesign"]["l1_drift"] for r in records])), 4
        ),
        "creative_redesign_avg_V": round(
            float(np.mean([r["modes"]["creative_redesign"]["V"] for r in records])), 4
        ),
        "creative_redesign_avg_Pc": round(
            float(np.mean([r["modes"]["creative_redesign"]["P_content"] for r in records])), 4
        ),
        "technical_repair_avg_l1": round(
            float(np.mean([r["modes"]["technical_repair"]["l1_drift"] for r in records])), 4
        ),
        "cnn_changed_decisions": int(sum(1 for r in records if r["cnn_ablation"]["changed_decision"])),
        "artworks": records,
    }
    eval_path = REPO_ROOT / "models" / "research_evaluation_v3.json"
    eval_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"Saved contact sheet to {sheet_path} and JSON to {eval_path}")


if __name__ == "__main__":
    run_benchmark()
