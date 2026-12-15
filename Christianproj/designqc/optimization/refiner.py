"""End-to-end CNN-guided, style-aware artwork refinement pipeline."""

from __future__ import annotations

import io
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from designqc.adapters.photocraft import PhotoCraftClient, PhotoCraftError
from designqc.analysis.composition import (
    CompositionMetrics,
    compute_composition_metrics,
    infer_layer_roles,
)
from designqc.analysis.regions import RegionMap, build_region_map
from designqc.classifier import AestheticPrediction, detect_artwork_aesthetic
from designqc.classifier.analyzer import TechnicalQualityReport, analyze_artwork_quality
from designqc.classifier.model import DefectClassifierModel
from designqc.effects import apply_depth_and_lighting, apply_opencv_effect_file
from designqc.graphics import generate_element_reuse_layer, generate_procedural_overlay
from designqc.importers import ArtworkDocument, ExportResult, ProcessingMode, export_artwork, import_artwork
from designqc.importers.models import LayerRecord
from designqc.paths import get_bundle_root
from designqc.planning import (
    CreativeDirectionPlan,
    CreativeRefinementPlan,
    IntentPreferences,
    QualityInterpretation,
    ReferenceGuidance,
    build_creative_direction_plan,
    build_refinement_plan,
    extract_reference_guidance,
    interpret_quality_findings,
)
from designqc.profiles import StyleProfile, load_style_profile

from .candidates import CandidateConfig, OperationSpec, generate_candidates
from .evaluator import CandidateEvaluation, HybridWeights, evaluate_candidate
from .ga import run_genetic_search
from .preferences import PreferenceModel

REPO_ROOT = get_bundle_root()
_CLASSIFIER_CANDIDATES = (
    REPO_ROOT / "models" / "defect_cnn_v4_realworld.npz",
    REPO_ROOT / "models" / "defect_cnn_v4.npz",
    REPO_ROOT / "models" / "defect_cnn_v2.npz",
    REPO_ROOT / "models" / "defect_cnn_v1.npz",
)
DEFAULT_CLASSIFIER_PATH = next(
    (ckpt for ckpt in _CLASSIFIER_CANDIDATES if ckpt.is_file()),
    _CLASSIFIER_CANDIDATES[-1],
)


@dataclass
class AlternativePlan:
    """Distinct enhancement alternative (Conservative, Balanced, Expressive)."""

    tier: str
    candidate: CandidateConfig
    evaluation: CandidateEvaluation
    preview_png: bytes | None = None


@dataclass
class RefinementResult:
    """Complete result of a DesignQC refinement run."""

    source_path: Path
    output_path: Path
    editable_path: Path | None
    manifest_path: Path | None
    processing_mode: str
    style_profile_id: str
    initial_qa: TechnicalQualityReport
    final_qa: TechnicalQualityReport
    selected_candidate: CandidateConfig
    selected_evaluation: CandidateEvaluation
    alternatives: list[AlternativePlan] = field(default_factory=list)
    all_evaluations: list[CandidateEvaluation] = field(default_factory=list)
    initial_composition: CompositionMetrics | None = None
    final_composition: CompositionMetrics | None = None
    export_result: ExportResult | None = None
    kept_original: bool = True
    source_intact: bool = True
    latency_s: float = 0.0
    interpretation: QualityInterpretation | None = None
    plan: CreativeRefinementPlan | None = None
    decision_explanations: list[str] = field(default_factory=list)
    operating_mode: str = "professional_polish"
    direction_plan: CreativeDirectionPlan | None = None
    region_summary: dict[str, Any] | None = None
    detected_aesthetic: AestheticPrediction | None = None
    forced_composition_used: bool = False

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "source_path": str(self.source_path),
            "output_path": str(self.output_path),
            "editable_path": str(self.editable_path) if self.editable_path else None,
            "manifest_path": str(self.manifest_path) if self.manifest_path else None,
            "processing_mode": self.processing_mode,
            "operating_mode": self.operating_mode,
            "style_profile": self.style_profile_id,
            "detected_aesthetic": self.detected_aesthetic.to_dict() if self.detected_aesthetic else None,
            "forced_composition_used": self.forced_composition_used,
            "kept_original": self.kept_original,
            "source_intact": self.source_intact,
            "latency_s": round(self.latency_s, 3),
            "decision_explanations": list(self.decision_explanations),
            "interpretation": self.interpretation.to_dict() if self.interpretation else None,
            "plan": self.plan.to_dict() if self.plan else None,
            "direction_plan": self.direction_plan.to_dict() if self.direction_plan else None,
            "region_summary": dict(self.region_summary) if self.region_summary else None,
            "selected_candidate": {
                "candidate_id": self.selected_candidate.candidate_id,
                "label": self.selected_candidate.label,
                "tier": self.selected_candidate.tier,
                "strategy": self.selected_candidate.strategy,
                "rationale": self.selected_candidate.rationale,
                "operations": [
                    {"kind": o.kind, "name": o.name, "params": o.params, "as_layer": o.as_layer}
                    for o in self.selected_candidate.operations
                ],
                "score": round(self.selected_evaluation.total_score, 4),
                "reasons": list(self.selected_evaluation.reasons),
            },
            "alternatives": [
                {
                    "tier": alt.tier,
                    "candidate_id": alt.candidate.candidate_id,
                    "label": alt.candidate.label,
                    "strategy": alt.candidate.strategy,
                    "score": round(alt.evaluation.total_score, 4),
                    "reasons": list(alt.evaluation.reasons),
                    "operations": [
                        {"kind": o.kind, "name": o.name, "params": o.params}
                        for o in alt.candidate.operations
                    ],
                }
                for alt in self.alternatives
            ],
            "initial_composition": self.initial_composition.to_dict() if self.initial_composition else None,
            "final_composition": self.final_composition.to_dict() if self.final_composition else None,
            "initial_qa": self.initial_qa.to_dict(),
            "final_qa": self.final_qa.to_dict(),
            "candidates": [e.to_dict() for e in self.all_evaluations],
        }


def _png_bytes_to_rgb(png_bytes: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(png_bytes)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _pick_filter_target_layer(layers: list[LayerRecord]) -> int | None:
    best_id: int | None = None
    best_area = -1
    for layer in layers:
        if not layer.visible:
            continue
        if layer.kind in {"Pixel", "Smart Object"}:
            area = (layer.bounds[2] * layer.bounds[3]) if layer.bounds else 0
            if area >= best_area:
                best_area = area
                best_id = layer.id
    return best_id


def _resize_region_map(region_map: RegionMap, target_h: int, target_w: int) -> RegionMap:
    """Scale RegionMap masks and bounding boxes to match proxy or document dimensions."""
    orig_h, orig_w = region_map.primary_focal.shape[:2]
    if (orig_h, orig_w) == (target_h, target_w):
        return region_map
    import cv2

    sx = target_w / max(1.0, float(orig_w))
    sy = target_h / max(1.0, float(orig_h))

    def _rs(m: np.ndarray) -> np.ndarray:
        return cv2.resize(m.astype(np.float32), (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    def _sb(b: list[int] | tuple[int, int, int, int]) -> list[int]:
        return [int(round(b[0] * sx)), int(round(b[1] * sy)), max(2, int(round(b[2] * sx))), max(2, int(round(b[3] * sy)))]

    return RegionMap(
        width=target_w,
        height=target_h,
        primary_focal=_rs(region_map.primary_focal),
        secondary_focal=_rs(region_map.secondary_focal),
        foreground=_rs(region_map.foreground),
        background=_rs(region_map.background),
        text_zones=_rs(region_map.text_zones),
        negative_space=_rs(region_map.negative_space),
        primary_box=_sb(region_map.primary_box) if region_map.primary_box else None,
        secondary_boxes=[_sb(b) for b in region_map.secondary_boxes],
        text_boxes=[_sb(b) for b in region_map.text_boxes],
        negative_space_spots=[_sb(b) for b in region_map.negative_space_spots],
        focal_center=region_map.focal_center,
        light_direction=region_map.light_direction,
        bg_depth_score=region_map.bg_depth_score,
        clutter_score=region_map.clutter_score,
        reliability=region_map.reliability,
    )


def _select_top_layer(client: PhotoCraftClient, doc_index: int) -> None:
    """Select the top layer so doc.place / adjustment layers stack above all existing layers."""
    layers = client.list_layers(index=doc_index)
    if layers:
        client.select_layer(int(layers[0]["id"]))


def _apply_operations(
    client: PhotoCraftClient,
    ops: list[OperationSpec],
    *,
    filter_target_layer_id: int | None,
    layer_id_map: dict[int, int] | None,
    scratch_dir: Path,
    doc_index: int,
    step_tag: str,
    region_map: RegionMap | None = None,
) -> None:
    for idx, op in enumerate(ops):
        if op.kind == "adjustment":
            if op.as_layer:
                _select_top_layer(client, doc_index)
            client.apply_adjustment(op.name, op.params, as_layer=op.as_layer)
        elif op.kind == "effect":
            eff_params = dict(op.params)
            target_lid = filter_target_layer_id
            if "layer" in eff_params:
                orig_lid = int(eff_params["layer"])
                mapped_lid = layer_id_map.get(orig_lid, orig_lid) if layer_id_map else orig_lid
                eff_params["layer"] = mapped_lid
                target_lid = mapped_lid
            client.apply_effect(op.name, eff_params, layer_id=target_lid)
        elif op.kind == "transform":
            orig_lid = int(op.params["layer_id"])
            mapped_lid = layer_id_map.get(orig_lid, orig_lid) if layer_id_map else orig_lid
            if op.name == "translate":
                client.translate_layer(
                    int(op.params.get("dx", 0)),
                    int(op.params.get("dy", 0)),
                    layer_id=mapped_lid,
                )
            else:
                client.transform_layer(
                    layer_id=mapped_lid,
                    scale_x=op.params.get("scaleX"),
                    scale_y=op.params.get("scaleY"),
                    dx=op.params.get("dx"),
                    dy=op.params.get("dy"),
                )
        elif op.kind == "opencv_effect":
            snap_png = scratch_dir / f"{step_tag}_{idx}_in.png"
            fx_png = scratch_dir / f"designqc_fx_{step_tag}_{idx}_{op.name}.png"
            client.export_png(snap_png, index=doc_index)
            apply_opencv_effect_file(snap_png, fx_png, op.name, op.params)
            _select_top_layer(client, doc_index)
            client.import_transparent_layer(fx_png, fit=True, index=doc_index)
        elif op.kind in {"lighting", "procedural", "reuse"}:
            snap_png = scratch_dir / f"{step_tag}_{idx}_in.png"
            fx_png = scratch_dir / f"designqc_fx_{step_tag}_{idx}_{op.kind}_{op.name}.png"
            client.export_png(snap_png, index=doc_index)
            with Image.open(snap_png) as im:
                rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
            h, w = rgba.shape[:2]
            rm = _resize_region_map(region_map, h, w) if region_map is not None else build_region_map(rgba[:, :, :3])
            if op.kind == "lighting":
                out_arr = apply_depth_and_lighting(
                    rgba,
                    rm,
                    recipe=op.name,
                    color_mood=str(op.params.get("color_mood", "deep_cobalt")),
                    intensity=float(op.params.get("intensity", 0.85)),
                )
            elif op.kind == "procedural":
                out_arr = generate_procedural_overlay(
                    w,
                    h,
                    rm,
                    op.params.get("additions", ["orbital_rings", "hairline_frame"]),
                    color_mood=str(op.params.get("color_mood", "deep_cobalt")),
                    seed=int(op.params.get("seed", 42)),
                    intensity=float(op.params.get("intensity", 0.85)),
                )
            else:  # "reuse"
                out_arr = generate_element_reuse_layer(
                    rgba[:, :, :3],
                    rm,
                    op.params.get("actions", ["soft_reflection", "scaled_echoes"]),
                    seed=int(op.params.get("seed", 42)),
                    intensity=float(op.params.get("intensity", 0.85)),
                )
            Image.fromarray(out_arr).save(fx_png, format="PNG")
            _select_top_layer(client, doc_index)
            client.import_transparent_layer(fx_png, fit=True, index=doc_index)
        else:
            raise ValueError(f"Unknown operation kind: {op.kind}")


def _read_highres_rgb(client: PhotoCraftClient, doc: ArtworkDocument) -> np.ndarray:
    if doc.format_family in {"png", "jpeg"}:
        with Image.open(doc.working_path) as im:
            return np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
    tmp_dir = client.allocate_temp_dir("hires")
    tmp_png = tmp_dir / "composite.png"
    try:
        client.export_png(tmp_png, index=doc.doc_index)
        with Image.open(tmp_png) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if tmp_dir in client._managed_temp_dirs:
            client._managed_temp_dirs.remove(tmp_dir)


def _mean_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        return 1.0
    return float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))) / 255.0)


def _select_distinct_alternatives(
    evaluations: list[CandidateEvaluation],
    cand_map: dict[str, CandidateConfig],
    preview_map: dict[str, bytes] | None = None,
) -> list[AlternativePlan]:
    """Select up to 3 perceptually and strategically distinct alternatives."""
    valid = [e for e in evaluations if not e.rejected and not e.is_original]
    if not valid:
        return []

    pmap = preview_map or {}
    rgb_cache: dict[str, np.ndarray] = {}
    for cid, raw in pmap.items():
        if raw:
            rgb_cache[cid] = _png_bytes_to_rgb(raw)

    def _is_distinct(ev: CandidateEvaluation, picked: list[AlternativePlan], min_mad: float) -> bool:
        c = cand_map[ev.candidate_id]
        c_rgb = rgb_cache.get(ev.candidate_id)
        for p in picked:
            if p.candidate.candidate_id == ev.candidate_id:
                return False
            if c.strategy == p.candidate.strategy and c.strategy != "polish":
                return False
            p_rgb = rgb_cache.get(p.candidate.candidate_id)
            if c_rgb is not None and p_rgb is not None and _mean_abs_diff(c_rgb, p_rgb) < min_mad:
                return False
        return True

    def _pick_best(pool: list[CandidateEvaluation], picked: list[AlternativePlan], min_mad: float) -> CandidateEvaluation | None:
        unused = [e for e in pool if all(e.candidate_id != p.candidate.candidate_id for p in picked)]
        if not unused:
            return None
        distinct = [e for e in unused if _is_distinct(e, picked, min_mad)]
        if distinct:
            return max(distinct, key=lambda e: e.total_score)
        # Fallback: relax strategy constraint, enforce minimal perceptual distance if possible
        c_rgb_unused = [
            e for e in unused
            if all(
                (rgb_cache.get(e.candidate_id) is None or rgb_cache.get(p.candidate.candidate_id) is None)
                or _mean_abs_diff(rgb_cache[e.candidate_id], rgb_cache[p.candidate.candidate_id]) >= 0.008
                for p in picked
            )
        ]
        if c_rgb_unused:
            return max(c_rgb_unused, key=lambda e: e.total_score)
        return max(unused, key=lambda e: e.total_score)

    chosen: list[AlternativePlan] = []

    # 1. Conservative
    cons_pool = [e for e in valid if e.tier == "conservative"]
    if cons_pool:
        best_c = max(cons_pool, key=lambda e: e.total_score)
        chosen.append(AlternativePlan("conservative", cand_map[best_c.candidate_id], best_c, pmap.get(best_c.candidate_id)))

    # 2. Balanced (prefer perceptual + strategic distinction from Conservative)
    bal_pool = [e for e in valid if e.tier == "balanced"] or valid
    best_b = _pick_best(bal_pool, chosen, min_mad=0.011)
    if best_b is not None:
        chosen.append(AlternativePlan("balanced", cand_map[best_b.candidate_id], best_b, pmap.get(best_b.candidate_id)))

    # 3. Expressive (prefer perceptible distinction from Conservative & Balanced)
    expr_pool = [e for e in valid if e.tier == "expressive"]
    best_e = _pick_best(expr_pool, chosen, min_mad=0.014)
    if best_e is not None:
        chosen.append(AlternativePlan("expressive", cand_map[best_e.candidate_id], best_e, pmap.get(best_e.candidate_id)))

    # Ensure balanced exists if only other tiers matched
    if not any(a.tier == "balanced" for a in chosen):
        best_any = _pick_best(valid, chosen, min_mad=0.008)
        if best_any is not None:
            chosen.append(AlternativePlan("balanced", cand_map[best_any.candidate_id], best_any, pmap.get(best_any.candidate_id)))

    return chosen[:3]


def refine_artwork(
    client: PhotoCraftClient,
    source_path: str | Path,
    out_path: str | Path,
    *,
    classifier: DefectClassifierModel | None = None,
    editable_out_path: str | Path | None = None,
    manifest_out_path: str | Path | None = None,
    budget: str = "balanced",
    strength: float = 0.7,
    style_profile: str | StyleProfile | None = None,
    preferred_tier: str = "balanced",
    allow_effects: bool = True,
    allow_composition: bool = True,
    layer_roles: dict[int, str] | None = None,
    weights: HybridWeights | None = None,
    quality: int = 92,
    allow_transparency_loss: bool = False,
    use_cnn: bool = True,
    approve_high_memory: bool = False,
    optimizer_mode: str = "search",
    ga_seed: int = 42,
    intent: IntentPreferences | None = None,
    reference_artwork_path: str | Path | None = None,
    reference_guidance: ReferenceGuidance | None = None,
    preference_model: PreferenceModel | None = None,
    operating_mode: str = "auto",
    strategy: str | None = None,
    allow_procedural: bool = True,
    allow_reuse: bool = True,
    force_composition: bool = False,
) -> RefinementResult:
    """Run style-aware CNN-guided refinement on PSD, .pcraft, PNG, or JPEG artwork."""
    t0 = time.perf_counter()
    clf = classifier or DefectClassifierModel.load(DEFAULT_CLASSIFIER_PATH, backend="im2col")
    ref_guide = reference_guidance or (extract_reference_guidance(reference_artwork_path) if reference_artwork_path else None)

    work_dir = client.allocate_temp_dir("refine")
    doc = import_artwork(
        client,
        source_path,
        work_dir=work_dir / "staged",
        approve_high_memory=approve_high_memory,
    )
    orig_source_path = doc.source_path
    orig_manifest_src = client.manifest.source_path
    orig_manifest_sha = client.manifest.source_sha256

    orig_full_rgb = _read_highres_rgb(client, doc)
    initial_qa = analyze_artwork_quality(orig_full_rgb, clf, max_patches=36)

    detected_aesthetic: AestheticPrediction | None = None
    profile: StyleProfile | None
    if style_profile == "auto":
        detected_aesthetic = detect_artwork_aesthetic(orig_full_rgb)
        try:
            profile = load_style_profile(detected_aesthetic.predicted_style)
        except FileNotFoundError:
            profile = load_style_profile("clean_professional")
    elif isinstance(style_profile, str):
        profile = load_style_profile(style_profile)
    else:
        profile = style_profile

    if operating_mode == "auto":
        if (profile is not None and profile.id == "preserve_original") or preferred_tier == "original":
            resolved_mode = "technical_repair"
        elif preferred_tier == "conservative":
            resolved_mode = "technical_repair"
        elif preferred_tier == "expressive":
            resolved_mode = "creative_redesign"
        else:
            resolved_mode = "professional_polish"
    else:
        resolved_mode = operating_mode

    eff_weights = weights
    if preference_model is not None:
        base_w = weights or (profile.weights if profile is not None else HybridWeights())
        eff_weights = preference_model.adapt_weights(base_w)

    orig_layers = doc.iter_layers()
    resolved_roles = infer_layer_roles(orig_layers, doc.width, doc.height, layer_roles)
    initial_comp = (
        compute_composition_metrics(orig_layers, doc.width, doc.height, resolved_roles)
        if doc.processing_mode == ProcessingMode.LAYERED
        else None
    )

    region_map = build_region_map(
        orig_full_rgb,
        layers=orig_layers,
        layer_roles=resolved_roles,
        protected_regions=intent.protected_regions if intent else (),
    )

    forced_flat_promoted = False
    if force_composition and doc.processing_mode == ProcessingMode.FLAT:
        from designqc.segmentation import build_extracted_photocraft_doc, extract_layers, extract_with_foreground_box

        ex_dir = work_dir / "forced_extract"
        if region_map.primary_box is not None and region_map.reliability >= 0.25:
            ex_res = extract_with_foreground_box(doc.working_path, ex_dir, fg_box=tuple(region_map.primary_box))
        else:
            ex_res = extract_layers(doc.working_path, ex_dir, allow_complex_background=True)
        if ex_res.objects:
            for obj in ex_res.objects:
                obj.approved = True
            layered_pc = work_dir / "forced_layered.pcraft"
            client.close_document(index=doc.doc_index)
            _l_doc, f_roles = build_extracted_photocraft_doc(client, ex_res, layered_pc)
            client.close_document(index=_l_doc.doc_index)
            doc = import_artwork(
                client,
                layered_pc,
                work_dir=work_dir / "forced_staged",
                approve_high_memory=True,
            )
            client.manifest.source_path = orig_manifest_src
            client.manifest.source_sha256 = orig_manifest_sha
            orig_layers = doc.iter_layers()
            resolved_roles = f_roles
            initial_comp = compute_composition_metrics(orig_layers, doc.width, doc.height, resolved_roles)
            forced_flat_promoted = True

    interpretation = interpret_quality_findings(
        initial_qa,
        doc,
        style_profile=profile,
        intent=intent,
    )
    plan = build_refinement_plan(
        orig_full_rgb,
        initial_qa,
        interpretation,
        doc,
        style_profile=profile,
        intent=intent,
        composition_metrics=initial_comp,
    )
    direction_plan = build_creative_direction_plan(
        region_map,
        initial_qa,
        interpretation,
        doc,
        style_profile=profile,
        operating_mode=resolved_mode,
        requested_strategy=strategy,
        allow_procedural=allow_procedural,
        allow_reuse=allow_reuse,
        composition_metrics=initial_comp,
    )

    max_dim = max(doc.width, doc.height)
    proxy_scale = min(1.0, 512.0 / max(1, max_dim))

    candidates = generate_candidates(
        initial_qa,
        doc,
        budget=budget,
        strength=strength,
        allow_pixel_filters=_pick_filter_target_layer(orig_layers) is not None,
        allow_effects=allow_effects,
        allow_composition=allow_composition,
        style_profile=profile,
        layer_roles=resolved_roles,
        interpretation=interpretation,
        plan=plan,
        intent=intent,
        operating_mode=resolved_mode,
        region_map=region_map,
        direction_plan=direction_plan,
        allow_procedural=allow_procedural,
        allow_reuse=allow_reuse,
        requested_strategy=strategy,
        ga_seed=ga_seed,
        force_composition=force_composition,
    )

    # Open dedicated proxy tab resized to <=512px
    proxy_file = work_dir / f"proxy{doc.extension}"
    shutil.copy2(doc.working_path, proxy_file)
    proxy_open = client.open_document(proxy_file)
    proxy_idx = int(proxy_open["index"])
    client.select_document(proxy_idx)

    if max_dim > 512:
        new_w = max(32, int(round(doc.width * proxy_scale)))
        new_h = max(32, int(round(doc.height * proxy_scale)))
        client.execute("image.imageSize", {"width": new_w, "height": new_h})

    # Render proxy baseline AFTER proxy resize so original vs candidate share identical rasterization
    orig_512_raw = client.render_preview(max_side=512, index=proxy_idx)
    assert isinstance(orig_512_raw, bytes)
    orig_512_rgb = _png_bytes_to_rgb(orig_512_raw)
    orig_512_qa = analyze_artwork_quality(orig_512_rgb, clf, max_patches=24)

    proxy_inspect = client.inspect_document(index=proxy_idx)
    proxy_w = int(proxy_inspect["width"])
    proxy_h = int(proxy_inspect["height"])
    proxy_layers = [
        LayerRecord.from_inspect_dict(item) for item in proxy_inspect.get("layers", [])
    ]
    proxy_filter_layer = _pick_filter_target_layer(proxy_layers)
    base_hist_len = len(proxy_inspect.get("history", []))

    # Map original document layer IDs -> proxy layer IDs by position in layer stack
    layer_id_map: dict[int, int] = {}
    proxy_roles: dict[int, str] = {}
    for orig_l, prox_l in zip(orig_layers, proxy_layers):
        layer_id_map[orig_l.id] = prox_l.id
        if orig_l.id in resolved_roles:
            proxy_roles[prox_l.id] = resolved_roles[orig_l.id]

    proxy_comp_orig = (
        compute_composition_metrics(proxy_layers, proxy_w, proxy_h, proxy_roles)
        if doc.processing_mode == ProcessingMode.LAYERED
        else None
    )
    proxy_region_map = _resize_region_map(region_map, proxy_h, proxy_w)

    evaluations: list[CandidateEvaluation] = []
    eval_by_id: dict[str, CandidateConfig] = {c.candidate_id: c for c in candidates}
    preview_map: dict[str, bytes] = {"orig": orig_512_raw}
    fx_scratch = work_dir / "fx"
    fx_scratch.mkdir(parents=True, exist_ok=True)

    def _eval_one(cand: CandidateConfig) -> CandidateEvaluation:
        if cand.is_original:
            return evaluate_candidate(
                cand.candidate_id,
                cand.label,
                True,
                orig_512_rgb,
                orig_512_rgb,
                orig_512_qa,
                clf,
                tier="original",
                num_operations=0,
                weights=eff_weights,
                style_profile=profile,
                composition_metrics=proxy_comp_orig,
                use_cnn=use_cnn,
                interpretation=interpretation,
                plan=plan,
                operation_names=[],
                reference_guidance=ref_guide,
                operating_mode=resolved_mode,
                region_map=proxy_region_map,
                direction_plan=direction_plan,
                operation_kinds=[],
            )

        scaled_ops = [op.scaled_for_proxy(proxy_scale) for op in cand.operations]
        try:
            _apply_operations(
                client,
                scaled_ops,
                filter_target_layer_id=proxy_filter_layer,
                layer_id_map=layer_id_map,
                scratch_dir=fx_scratch,
                doc_index=proxy_idx,
                step_tag=cand.candidate_id,
                region_map=proxy_region_map,
            )
            cand_raw = client.render_preview(max_side=512, index=proxy_idx)
            assert isinstance(cand_raw, bytes)
            preview_map[cand.candidate_id] = cand_raw
            cand_rgb = _png_bytes_to_rgb(cand_raw)

            cand_comp: CompositionMetrics | None = None
            if doc.processing_mode == ProcessingMode.LAYERED:
                cur_layers = [
                    LayerRecord.from_inspect_dict(item)
                    for item in client.list_layers(index=proxy_idx)
                ]
                cand_comp = compute_composition_metrics(cur_layers, proxy_w, proxy_h, proxy_roles)

            return evaluate_candidate(
                cand.candidate_id,
                cand.label,
                False,
                cand_rgb,
                orig_512_rgb,
                orig_512_qa,
                clf,
                tier=cand.tier,
                num_operations=len(cand.operations),
                weights=eff_weights,
                style_profile=profile,
                composition_metrics=cand_comp,
                orig_composition_metrics=proxy_comp_orig,
                use_cnn=use_cnn,
                interpretation=interpretation,
                plan=plan,
                operation_names=[op.name for op in cand.operations],
                reference_guidance=ref_guide,
                operating_mode=resolved_mode,
                region_map=proxy_region_map,
                direction_plan=direction_plan,
                operation_kinds=[op.kind for op in cand.operations],
                force_composition=force_composition,
            )
        except PhotoCraftError as exc:
            return CandidateEvaluation(
                candidate_id=cand.candidate_id,
                label=cand.label,
                tier=cand.tier,
                is_original=False,
                Q=0.0,
                C=0.0,
                L=0.0,
                P=0.0,
                D=1.0,
                total_score=-1.0,
                rejected=True,
                rejection_reason=f"PhotoCraft error: {exc}",
                qa_report=orig_512_qa,
            )
        finally:
            cur_hist_len = len(client.inspect_document(index=proxy_idx).get("history", []))
            for _ in range(max(0, cur_hist_len - base_hist_len)):
                client.undo()

    try:
        if optimizer_mode == "ga":
            evaluations, ga_cands = run_genetic_search(
                candidates,
                _eval_one,
                population_size=6,
                generations=2,
                max_ops=profile.max_operations if profile else 3,
                seed=ga_seed,
            )
            eval_by_id.update(ga_cands)
        else:
            for cand in candidates:
                evaluations.append(_eval_one(cand))
    finally:
        client.close_document(index=proxy_idx)
        client.select_document(doc.doc_index)

    alternatives = _select_distinct_alternatives(evaluations, eval_by_id, preview_map)

    # Choose best valid overall, strategy match, or mode/tier preference
    valid = [e for e in evaluations if not e.rejected and not e.is_original]
    orig_eval = evaluations[0]
    chosen_eval = orig_eval

    if preferred_tier == "original":
        chosen_eval = orig_eval
    elif strategy:
        strat_matches = [e for e in valid if eval_by_id[e.candidate_id].strategy == strategy]
        if strat_matches:
            if force_composition:
                moved_strat = [
                    e for e in strat_matches
                    if any(op.kind == "transform" for op in eval_by_id[e.candidate_id].operations)
                ]
                strat_matches = moved_strat or strat_matches
            chosen_eval = max(strat_matches, key=lambda e: e.total_score)
        elif valid:
            chosen_eval = max(valid, key=lambda e: e.total_score)
    elif force_composition:
        moved_valid = [
            e for e in valid
            if any(op.kind == "transform" for op in eval_by_id[e.candidate_id].operations)
        ]
        pool = moved_valid or valid
        if pool:
            chosen_eval = max(pool, key=lambda e: e.total_score)
    elif resolved_mode in {"creative_redesign", "experimental_art_direction"} and (profile is None or profile.id != "preserve_original"):
        creative_valid = [
            e for e in valid
            if any(op.kind in {"lighting", "procedural", "reuse"} for op in eval_by_id[e.candidate_id].operations)
        ]
        pool = creative_valid or [e for e in valid if e.tier == "expressive"] or valid
        if pool:
            chosen_eval = max(pool, key=lambda e: e.total_score)
    elif preferred_tier != "balanced":
        tier_match = next((a for a in alternatives if a.tier == preferred_tier), None)
        if tier_match is not None:
            if preferred_tier == "expressive" or tier_match.evaluation.total_score >= orig_eval.total_score - 0.05:
                chosen_eval = tier_match.evaluation
        elif valid:
            chosen_eval = max(valid, key=lambda e: e.total_score)
    elif valid:
        chosen_eval = max(valid, key=lambda e: e.total_score)
        if chosen_eval.total_score < orig_eval.total_score - 0.03:
            chosen_eval = orig_eval

    selected_cand = eval_by_id[chosen_eval.candidate_id]
    kept_original = selected_cand.is_original
    if not kept_original and all(a.candidate.candidate_id != selected_cand.candidate_id for a in alternatives):
        sel_plan = AlternativePlan(
            selected_cand.tier or "expressive",
            selected_cand,
            chosen_eval,
            preview_map.get(selected_cand.candidate_id),
        )
        replaced = False
        for i, alt in enumerate(alternatives):
            if alt.tier == sel_plan.tier:
                alternatives[i] = sel_plan
                replaced = True
                break
        if not replaced:
            alternatives.append(sel_plan)

    if not kept_original:
        full_filter_layer = _pick_filter_target_layer(orig_layers)
        _apply_operations(
            client,
            selected_cand.operations,
            filter_target_layer_id=full_filter_layer,
            layer_id_map=None,
            scratch_dir=fx_scratch,
            doc_index=doc.doc_index,
            step_tag="final",
            region_map=region_map,
        )

    final_comp: CompositionMetrics | None = None
    if doc.processing_mode == ProcessingMode.LAYERED:
        final_layers = [
            LayerRecord.from_inspect_dict(item)
            for item in client.list_layers(index=doc.doc_index)
        ]
        final_comp = compute_composition_metrics(final_layers, doc.width, doc.height, resolved_roles)

    exp_res = export_artwork(
        client,
        doc,
        out_path,
        quality=quality,
        allow_transparency_loss=allow_transparency_loss,
    )

    editable_saved: Path | None = None
    if editable_out_path is not None:
        ed_res = export_artwork(
            client,
            doc,
            editable_out_path,
            quality=quality,
            allow_transparency_loss=allow_transparency_loss,
        )
        editable_saved = ed_res.output_path

    if Path(exp_res.output_path).suffix.lower() in {".png", ".jpg", ".jpeg"}:
        final_qa = analyze_artwork_quality(exp_res.output_path, clf, max_patches=36)
    else:
        final_rgb = _read_highres_rgb(client, doc)
        final_qa = analyze_artwork_quality(final_rgb, clf, max_patches=36)

    client.close_document(index=doc.doc_index)

    manifest_saved: Path | None = None
    if manifest_out_path is not None:
        manifest_saved = client.manifest.save(manifest_out_path)

    source_intact = client.manifest.verify_source_intact()
    elapsed = time.perf_counter() - t0
    explanations = list(direction_plan.rationale) + list(plan.explanations) + list(chosen_eval.reasons)
    if detected_aesthetic is not None:
        explanations.insert(
            0,
            f"Auto-detected aesthetic: {detected_aesthetic.display_name} ({detected_aesthetic.confidence*100:.0f}% conf) — "
            + "; ".join(detected_aesthetic.visual_cues[:2]),
        )
    if forced_flat_promoted:
        explanations.insert(0, "Force Composition Editing promoted flat artwork into editable subject/background layers for layout relocation.")
    reg_summary = {
        "primary_box": region_map.primary_box,
        "text_box_count": len(region_map.text_boxes),
        "quiet_spot_count": len(region_map.negative_space_spots),
        "light_direction": region_map.light_direction,
        "bg_depth_score": round(region_map.bg_depth_score, 3),
        "clutter_score": round(region_map.clutter_score, 3),
        "reliability": round(region_map.reliability, 3),
    }

    return RefinementResult(
        source_path=orig_source_path,
        output_path=exp_res.output_path,
        editable_path=editable_saved,
        manifest_path=manifest_saved,
        processing_mode=doc.processing_mode.value,
        style_profile_id=profile.id if profile else "default",
        initial_qa=initial_qa,
        final_qa=final_qa,
        selected_candidate=selected_cand,
        selected_evaluation=chosen_eval,
        alternatives=alternatives,
        all_evaluations=evaluations,
        initial_composition=initial_comp,
        final_composition=final_comp,
        export_result=exp_res,
        kept_original=kept_original,
        source_intact=source_intact,
        latency_s=elapsed,
        interpretation=interpretation,
        plan=plan,
        decision_explanations=explanations,
        operating_mode=resolved_mode,
        direction_plan=direction_plan,
        region_summary=reg_summary,
        detected_aesthetic=detected_aesthetic,
        forced_composition_used=force_composition and (doc.processing_mode == ProcessingMode.LAYERED or forced_flat_promoted),
    )
