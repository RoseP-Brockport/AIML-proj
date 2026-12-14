"""CLI demonstration of end-to-end DesignQC CNN-guided artwork refinement."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from PIL import Image, ImageDraw

from designqc.adapters.photocraft import PhotoCraftClient
from designqc.optimization import refine_artwork


def _save_before_after_strip(before_path: Path, after_path: Path, strip_path: Path) -> None:
    with Image.open(before_path) as b_im, Image.open(after_path) as a_im:
        b_rgb = b_im.convert("RGB")
        a_rgb = a_im.convert("RGB").resize(b_rgb.size, Image.Resampling.LANCZOS)
        w, h = b_rgb.size
        canvas = Image.new("RGB", (w * 2 + 12, h + 32), (24, 24, 28))
        canvas.paste(b_rgb, (0, 32))
        canvas.paste(a_rgb, (w + 12, 32))
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 8), "BEFORE (Original)", fill=(220, 220, 220))
        draw.text((w + 20, 8), "AFTER (DesignQC Refined)", fill=(120, 230, 160))
        strip_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(strip_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="DesignQC Studio P0 refinement CLI.")
    parser.add_argument("input", type=Path, help="Input artwork (.psd, .pcraft, .png, .jpg, .jpeg)")
    parser.add_argument("--out", type=Path, required=True, help="Output refined artwork path")
    parser.add_argument("--editable-out", type=Path, default=None, help="Optional editable .pcraft/.psd output")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional JSON manifest output path")
    parser.add_argument("--budget", choices=["fast", "balanced", "quality"], default="balanced")
    parser.add_argument("--strength", type=float, default=0.7)
    parser.add_argument("--style", type=str, default=None, help="Style profile ID (preserve_original, y2k_depthcore, grunge_experimental, clean_professional)")
    parser.add_argument("--tier", choices=["conservative", "balanced", "expressive", "original"], default="balanced")
    parser.add_argument("--optimizer", choices=["search", "ga"], default="search")
    parser.add_argument("--no-effects", action="store_true")
    parser.add_argument("--no-composition", action="store_true")
    parser.add_argument("--comparison", type=Path, default=None, help="Optional before/after PNG strip path")
    args = parser.parse_args()

    src = args.input.resolve()
    out = args.out.resolve()
    write_root = out.parent
    read_roots = [src.parent, write_root]

    with PhotoCraftClient(read_roots, write_root) as pc:
        res = refine_artwork(
            pc,
            src,
            out,
            editable_out_path=args.editable_out.resolve() if args.editable_out else None,
            manifest_out_path=args.manifest.resolve() if args.manifest else None,
            budget=args.budget,
            strength=args.strength,
            style_profile=args.style,
            preferred_tier=args.tier,
            allow_effects=not args.no_effects,
            allow_composition=not args.no_composition,
            optimizer_mode=args.optimizer,
        )

    if args.comparison and out.suffix.lower() in {".png", ".jpg", ".jpeg"} and src.suffix.lower() in {".png", ".jpg", ".jpeg"}:
        _save_before_after_strip(src, out, args.comparison.resolve())

    print(json.dumps(res.to_summary_dict(), indent=2))


if __name__ == "__main__":
    main()
