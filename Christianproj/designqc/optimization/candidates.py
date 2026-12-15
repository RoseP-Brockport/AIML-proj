"""CNN-guided, style-aware candidate configuration generator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from designqc.analysis.composition import infer_layer_roles, propose_composition_moves
from designqc.classifier.analyzer import TechnicalQualityReport
from designqc.effects import EFFECTS_REGISTRY
from designqc.importers.models import ArtworkDocument, ProcessingMode
from designqc.planning.director import CREATIVE_STRATEGIES

if TYPE_CHECKING:
    from designqc.analysis.regions import RegionMap
    from designqc.planning import CreativeDirectionPlan, CreativeRefinementPlan, IntentPreferences, QualityInterpretation
    from designqc.profiles import StyleProfile


@dataclass(frozen=True)
class OperationSpec:
    """Single PhotoCraft adjustment, effect, OpenCV effect, transform, lighting, procedural, or reuse op."""

    kind: str   # "adjustment" | "effect" | "opencv_effect" | "transform" | "lighting" | "procedural" | "reuse"
    name: str
    params: dict[str, Any] = field(default_factory=dict)
    as_layer: bool = True

    def scaled_for_proxy(self, scale: float) -> OperationSpec:
        """Scale spatial parameters proportionally for the 512px proxy."""
        if scale >= 0.999 or self.kind in {"lighting", "procedural", "reuse"}:
            return self
        scaled = dict(self.params)
        changed = False
        if "radius" in scaled:
            scaled["radius"] = max(0.3, round(float(scaled["radius"]) * scale, 2))
            changed = True
        if self.kind == "transform":
            for key in ("dx", "dy"):
                if key in scaled:
                    scaled[key] = int(round(float(scaled[key]) * scale))
                    changed = True
        if self.kind == "opencv_effect":
            if "shift_px" in scaled:
                scaled["shift_px"] = max(1, int(round(float(scaled["shift_px"]) * scale)))
                changed = True
            if "cell_size" in scaled:
                scaled["cell_size"] = max(3, int(round(float(scaled["cell_size"]) * scale)))
                changed = True
            if "pitch" in scaled:
                scaled["pitch"] = max(2, int(round(float(scaled["pitch"]) * scale)))
                changed = True
            if "protected_regions" in scaled and isinstance(scaled["protected_regions"], list):
                scaled["protected_regions"] = [
                    [int(round(v * scale)) for v in box] for box in scaled["protected_regions"]
                ]
                changed = True
        if self.kind == "effect" and self.name in {"dropShadow", "outerGlow"}:
            for key in ("distance", "size"):
                if key in scaled:
                    scaled[key] = max(1.0, round(float(scaled[key]) * scale, 1))
                    changed = True
        return OperationSpec(self.kind, self.name, scaled, self.as_layer) if changed else self


@dataclass
class CandidateConfig:
    """Structured candidate refinement pipeline."""

    candidate_id: str
    label: str
    operations: list[OperationSpec] = field(default_factory=list)
    tier: str = "balanced"  # "original" | "conservative" | "balanced" | "expressive"
    is_original: bool = False
    strategy: str = "polish"
    rationale: str = ""

    def signature(self) -> str:
        if self.is_original:
            return "ORIGINAL"
        parts = [
            f"{op.kind}:{op.name}:{sorted(op.params.items())}:{op.as_layer}"
            for op in self.operations
        ]
        return "|".join(parts)


def _budget_limit(budget: str) -> int:
    b = budget.lower()
    if b == "fast":
        return 10
    if b == "quality":
        return 28
    return 20


def _effect_op(effect_id: str, params: dict[str, Any], *, as_layer: bool = True) -> OperationSpec:
    spec = EFFECTS_REGISTRY[effect_id]
    if spec.backend == "opencv":
        return OperationSpec("opencv_effect", effect_id, params, as_layer=True)
    if effect_id == "colorGrading":
        return OperationSpec("adjustment", "colorBalance", params, as_layer=True)
    if effect_id == "duotone":
        return OperationSpec("adjustment", "hueSaturation", params, as_layer=True)
    return OperationSpec("effect", effect_id, params, as_layer=as_layer)


def _build_art_direction_candidates(
    *,
    operating_mode: str,
    s: float,
    direction_plan: CreativeDirectionPlan | None,
    region_map: RegionMap | None,
    doc: ArtworkDocument,
    roles: dict[int, str],
    allowed_fx: set[str],
    allow_procedural: bool,
    allow_reuse: bool,
    allow_composition: bool,
    requested_strategy: str | None,
    has_noise: bool,
    has_jpeg: bool,
    can_filter: bool,
    preserve_faded: bool,
    prot_list: list[list[int]],
    style_id: str,
    ga_seed: int = 42,
    force_composition: bool = False,
) -> list[CandidateConfig]:
    """Build cohesive multi-stage Creative Art Direction candidates from the director plan."""
    if direction_plan is None or operating_mode == "technical_repair" or style_id == "preserve_original":
        return []

    out: list[CandidateConfig] = []
    import numpy as np

    focal_available = region_map is not None and bool(region_map.primary_box) and float(np.mean(region_map.primary_focal)) > 0.02
    primary_spec = CREATIVE_STRATEGIES.get(direction_plan.selected_strategy) or next(iter(CREATIVE_STRATEGIES.values()))
    base_mood = primary_spec.color_mood

    if operating_mode == "professional_polish":
        # Subtle-yet-noticeable foreground/background tonal depth polish without unrequested border lines
        p_ops: list[OperationSpec] = [
            OperationSpec("lighting", "ambient_polish", {"color_mood": base_mood, "intensity": round(min(0.70, 0.35 + 0.22 * s), 2)}),
        ]
        out.append(
            CandidateConfig(
                "polish_depth_frame",
                "Professional Polish: Focal & Background Depth",
                p_ops,
                tier="balanced",
                strategy="polish_depth",
                rationale="Refines foreground/background tonal separation while staying faithful to clean artwork",
            )
        )
        return out

    # Creative Redesign & Experimental Art Direction: build one distinct multi-layer candidate per director strategy
    strat_ids = [sid for sid in direction_plan.candidate_strategies if sid in CREATIVE_STRATEGIES]
    if requested_strategy and requested_strategy in CREATIVE_STRATEGIES:
        if requested_strategy not in strat_ids:
            strat_ids.insert(0, requested_strategy)
        else:
            strat_ids.sort(key=lambda sid: 0 if sid == requested_strategy else 1)
    strategies = [CREATIVE_STRATEGIES[sid] for sid in strat_ids]

    is_exp = operating_mode == "experimental_art_direction"
    light_base = min(1.05, 0.68 + 0.28 * s) if is_exp else min(0.95, 0.58 + 0.26 * s)
    proc_base = min(1.00, 0.65 + 0.25 * s) if is_exp else min(0.92, 0.54 + 0.26 * s)
    reuse_base = min(0.96, 0.62 + 0.24 * s) if is_exp else min(0.86, 0.50 + 0.24 * s)

    for idx, strat in enumerate(strategies):
        ops: list[OperationSpec] = []
        if (has_noise or has_jpeg) and can_filter and "despeckle" in allowed_fx and strat.strategy_id != "retro_digital":
            ops.append(_effect_op("despeckle", {}, as_layer=False))

        ops.append(
            OperationSpec(
                "lighting",
                strat.lighting_recipe,
                {"color_mood": strat.color_mood or base_mood, "intensity": round(light_base, 2)},
            )
        )

        if allow_reuse and focal_available and strat.reuse_actions:
            actions = list(strat.reuse_actions)
            if is_exp and "motion_trail" not in actions:
                actions.append("motion_trail")
            ops.append(
                OperationSpec(
                    "reuse",
                    f"reuse_{strat.strategy_id}",
                    {"actions": actions, "intensity": round(reuse_base, 2), "seed": ga_seed + idx * 7},
                )
            )

        if allow_procedural and strat.procedural_layers:
            additions = list(strat.procedural_layers)
            if doc.has_transparency:
                # Preserve transparent PNG background openness instead of flooding full canvas with aura fill
                additions = [a for a in additions if a not in {"radial_aura", "volumetric_beams"}]
                if not additions:
                    additions = ["orbital_rings", "corner_ticks"]
            if is_exp and "light_streaks" not in additions:
                additions.append("light_streaks")
            ops.append(
                OperationSpec(
                    "procedural",
                    f"proc_{strat.strategy_id}",
                    {
                        "additions": additions,
                        "color_mood": strat.color_mood or base_mood,
                        "intensity": round(proc_base, 2),
                        "seed": ga_seed + idx * 13,
                    },
                )
            )

        # Strategy-aligned finishing pass (keep focal chrome localization crisp without haloing background)
        if strat.strategy_id in {"atmospheric_depth", "high_impact_focal"} and "bloomGlow" in allowed_fx and is_exp:
            ops.append(_effect_op("bloomGlow", {"intensity": round(min(0.36, 0.16 + 0.12 * s), 2), "radius": 9.0, "threshold": 175}))
        elif strat.strategy_id == "experimental_digital" and is_exp and "glitchDisplace" in allowed_fx:
            gd_p: dict[str, Any] = {"blend": round(min(0.60, 0.28 + 0.22 * s), 2), "shift_px": 10, "slices": 7, "barrel": 0.04, "seed": ga_seed + idx, "protect_text": True}
            if prot_list:
                gd_p["protected_regions"] = prot_list
            ops.append(_effect_op("glitchDisplace", gd_p))
        elif strat.strategy_id == "retro_digital" and "scanlineDither" in allowed_fx and is_exp:
            sd_p: dict[str, Any] = {"intensity": round(min(0.45, 0.20 + 0.16 * s), 2), "pitch": 3, "mode": "scanline", "protect_text": True}
            if prot_list:
                sd_p["protected_regions"] = prot_list
            ops.append(_effect_op("scanlineDither", sd_p))

        # Joint Mode A layout transformation (editorial strategy or Force Composition Editing)
        should_move = (allow_composition or force_composition) and doc.processing_mode == ProcessingMode.LAYERED and (
            force_composition or strat.strategy_id == "editorial_redesign"
        )
        if should_move:
            moves = propose_composition_moves(
                doc.iter_layers(),
                doc.width,
                doc.height,
                roles,
                max_shift_ratio=0.24 if force_composition else 0.07,
                max_scale_delta=0.18 if force_composition else 0.06,
                force=force_composition,
            )
            if moves:
                move_pick = moves[idx % len(moves)] if force_composition else moves[0]
                for m in reversed(move_pick):
                    if abs(m.scale_x - 100.0) > 0.5 or abs(m.scale_y - 100.0) > 0.5:
                        ops.insert(0, OperationSpec("transform", "scale", {"layer_id": m.layer_id, "scaleX": m.scale_x, "scaleY": m.scale_y, "dx": m.dx, "dy": m.dy}))
                    else:
                        ops.insert(0, OperationSpec("transform", "translate", {"layer_id": m.layer_id, "dx": m.dx, "dy": m.dy}))

        prefix = "exp" if is_exp else "redesign"
        out.append(
            CandidateConfig(
                f"{prefix}_{strat.strategy_id}",
                f"{strat.display_name}",
                ops,
                tier="expressive",
                strategy=strat.strategy_id,
                rationale=strat.summary,
            )
        )

    # Dramatic whole-style transformative candidates (available in Creative Redesign & Experimental Art Direction)
    dramatic_specs: list[tuple[str, str, str, dict[str, Any]]] = [
        ("synthwaveGrid", "Cyberpunk Neon Horizon", "synthwave_transform", {"intensity": round(min(0.88, 0.56 + 0.22 * s), 2), "protect_text": True}),
        ("blueprintSchematic", "Technical Blueprint Schematic", "blueprint_transform", {"intensity": round(min(0.90, 0.58 + 0.22 * s), 2), "grid_step": 28, "protect_text": True}),
        ("brutalistStamp", "Brutalist Screenprint Stamp", "brutalist_transform", {"intensity": round(min(0.86, 0.54 + 0.22 * s), 2), "accent_rgb": [235, 72, 46], "protect_text": True}),
        ("acidIridescent", "Acid Iridescent Liquid Holo", "iridescent_transform", {"intensity": round(min(0.84, 0.52 + 0.22 * s), 2), "phase": 1.2, "protect_text": True}),
        ("dreamcorePainterly", "Dreamcore Ethereal Painterly", "dreamcore_transform", {"intensity": round(min(0.86, 0.54 + 0.22 * s), 2), "protect_text": True}),
        ("thermalInfrared", "Thermal Infrared Spectrum", "thermal_transform", {"intensity": round(min(0.84, 0.52 + 0.22 * s), 2), "protect_text": True}),
    ]
    # Pick top 2 matching dramatic candidates in creative_redesign, or all 6 in experimental_art_direction
    chosen_dramatic = list(dramatic_specs) if is_exp else (
        [dramatic_specs[1], dramatic_specs[4]] if style_id in {"minimalist", "editorial", "clean_professional", "genx_softclub"}
        else [dramatic_specs[0], dramatic_specs[3]]
    )
    if requested_strategy:
        req_dramatic = [spec for spec in dramatic_specs if spec[2] == requested_strategy]
        if req_dramatic:
            chosen_dramatic = req_dramatic + [spec for spec in chosen_dramatic if spec[2] != requested_strategy]
    dramatic_cands: list[CandidateConfig] = []
    for eff_id, title, strat_tag, eff_p in chosen_dramatic:
        eff_params = dict(eff_p)
        if prot_list:
            eff_params["protected_regions"] = prot_list
        d_ops: list[OperationSpec] = [_effect_op(eff_id, eff_params)]
        if force_composition and doc.processing_mode == ProcessingMode.LAYERED:
            fmoves = propose_composition_moves(doc.iter_layers(), doc.width, doc.height, roles, force=True)
            if fmoves:
                for m in reversed(fmoves[0]):
                    if abs(m.scale_x - 100.0) > 0.5 or abs(m.scale_y - 100.0) > 0.5:
                        d_ops.insert(0, OperationSpec("transform", "scale", {"layer_id": m.layer_id, "scaleX": m.scale_x, "scaleY": m.scale_y, "dx": m.dx, "dy": m.dy}))
                    else:
                        d_ops.insert(0, OperationSpec("transform", "translate", {"layer_id": m.layer_id, "dx": m.dx, "dy": m.dy}))
        cand = CandidateConfig(
            f"{'exp' if is_exp else 'redesign'}_{strat_tag}",
            title,
            d_ops,
            tier="expressive",
            strategy=strat_tag,
            rationale=f"Dramatic style transformation applying {title} while protecting text clarity",
        )
        if requested_strategy and strat_tag == requested_strategy:
            out.insert(0, cand)
        else:
            dramatic_cands.append(cand)
    out.extend(dramatic_cands)

    return out


def generate_candidates(
    report: TechnicalQualityReport,
    doc: ArtworkDocument,
    *,
    budget: str = "balanced",
    strength: float = 0.7,
    allow_pixel_filters: bool = True,
    allow_effects: bool = True,
    allow_composition: bool = True,
    style_profile: StyleProfile | None = None,
    layer_roles: dict[int, str] | None = None,
    interpretation: QualityInterpretation | None = None,
    plan: CreativeRefinementPlan | None = None,
    intent: IntentPreferences | None = None,
    operating_mode: str = "professional_polish",
    region_map: RegionMap | None = None,
    direction_plan: CreativeDirectionPlan | None = None,
    allow_procedural: bool = True,
    allow_reuse: bool = True,
    requested_strategy: str | None = None,
    ga_seed: int = 42,
    force_composition: bool = False,
) -> list[CandidateConfig]:
    """Generate staged, plan-guided candidates across Conservative, Balanced, and Expressive tiers."""
    s = max(0.1, min(1.5, float(strength)))
    if style_profile is not None:
        s = min(s, max(style_profile.max_effect_intensity, 1.15 if style_profile.id != "preserve_original" else 0.55))

    tolerated = (
        set(interpretation.effective_tolerated_defects)
        if interpretation is not None
        else (set(style_profile.tolerated_defects) if style_profile else set())
    )
    abstained = {a["defect_type"] for a in interpretation.abstained_defects} if interpretation is not None else set()
    blocked = dict(plan.blocked_operations) if plan is not None else {}

    allowed_fx = set(style_profile.allowed_effects) if style_profile else set(EFFECTS_REGISTRY.keys())
    max_ops = style_profile.max_operations if style_profile else 3
    color_cfg = style_profile.color_constraints if style_profile else {}
    max_c = int(color_cfg.get("max_contrast_delta", 28))
    max_b = int(color_cfg.get("max_brightness_delta", 20))
    max_v = int(color_cfg.get("max_vibrance_delta", 28))

    if interpretation is not None:
        defect_map = {d.defect_type: d for d in interpretation.actionable_defects}
    else:
        defect_map = {d.defect_type: d for d in report.defects}
    cv = report.cv_metrics

    candidates: list[CandidateConfig] = [
        CandidateConfig("orig", "Original (Unchanged)", [], tier="original", is_original=True, strategy="original", rationale="Baseline source artwork")
    ]

    has_blur = (
        ("blur" in defect_map or (cv.laplacian_sharpness < 110.0 and "blur" not in abstained))
        and ("blur" not in tolerated)
        and ("unsharpMask" not in blocked)
    )
    has_noise = (
        ("noise" in defect_map or (cv.noise_sigma_est > 7.5 and "noise" not in abstained))
        and ("noise" not in tolerated)
    )
    has_jpeg = (
        ("jpeg_artifacts" in defect_map or (cv.jpeg_blockiness > 1.38 and "jpeg_artifacts" not in abstained))
        and ("jpeg_artifacts" not in tolerated)
    )
    has_pixelated = ("pixelated" in defect_map) and ("pixelated" not in tolerated) and ("pixelated" not in abstained)

    preserve_faded = bool(intent and intent.preserve_faded_colors) or ("vibrance_boost" in blocked)
    low_contrast = (not preserve_faded) and (
        cv.contrast_rms < 44.0
        or cv.dynamic_range_p5_p95 < 150.0
        or (plan is not None and plan.low_local_contrast)
    )
    underexposed = (not preserve_faded) and cv.mean_luminance < 82.0
    # Crisp dark graphics on a pure #FFFFFF studio canvas have high contrast_rms (> 35);
    # only treat bright artwork as genuinely washed-out/overexposed when contrast is collapsed.
    overexposed = cv.mean_luminance > 205.0 and cv.highlight_clip_ratio > 0.55 and cv.contrast_rms < 35.0
    dull_color = (not preserve_faded) and cv.saturation_mean < 0.28

    # 1. Conservative Stage: Subtle, safe single-step clarity/tonal nudge
    if preserve_faded:
        tone_cons = OperationSpec("adjustment", "brightnessContrast", {"brightness": 3, "contrast": min(max_c, 6)})
        tone_bal = OperationSpec("adjustment", "brightnessContrast", {"brightness": 5, "contrast": min(max_c, 10)})
        vib_cons = OperationSpec("adjustment", "vibrance", {"vibrance": 4, "saturation": 0})
        vib_bal = OperationSpec("adjustment", "vibrance", {"vibrance": 8, "saturation": 0})
    elif underexposed:
        tone_cons = OperationSpec("adjustment", "brightnessContrast", {"brightness": min(max_b, int(round(10 * s + 4))), "contrast": min(max_c, int(round(7 * s + 4)))})
        tone_bal = OperationSpec("adjustment", "brightnessContrast", {"brightness": min(max_b, int(round(16 * s + 6))), "contrast": min(max_c, int(round(13 * s + 6)))})
        vib_cons = OperationSpec("adjustment", "vibrance", {"vibrance": min(max_v, int(round(12 * s + 4))), "saturation": 0})
        vib_bal = OperationSpec("adjustment", "vibrance", {"vibrance": min(max_v, int(round(20 * s + 6))), "saturation": 0})
    elif overexposed:
        tone_cons = OperationSpec("adjustment", "brightnessContrast", {"brightness": -min(max_b, int(round(10 * s + 4))), "contrast": min(max_c, int(round(6 * s + 3)))})
        tone_bal = OperationSpec("adjustment", "brightnessContrast", {"brightness": -min(max_b, int(round(16 * s + 4))), "contrast": min(max_c, int(round(12 * s + 6)))})
        vib_cons = OperationSpec("adjustment", "vibrance", {"vibrance": min(max_v, int(round(12 * s + 4))), "saturation": 0})
        vib_bal = OperationSpec("adjustment", "vibrance", {"vibrance": min(max_v, int(round(18 * s + 6))), "saturation": 0})
    elif low_contrast:
        c_cons = min(max_c, int(round(11 + 8 * s)) if cv.contrast_rms < 32.0 else int(round(8 + 6 * s)))
        c_bal = min(max_c, int(round(18 + 12 * s)) if cv.contrast_rms < 32.0 else int(round(15 + 10 * s)))
        tone_cons = OperationSpec("adjustment", "brightnessContrast", {"brightness": 2, "contrast": c_cons})
        tone_bal = OperationSpec("adjustment", "brightnessContrast", {"brightness": 4, "contrast": c_bal})
        vib_cons = OperationSpec("adjustment", "vibrance", {"vibrance": min(max_v, int(round((16 if dull_color else 10) * s + 4))), "saturation": 0})
        vib_bal = OperationSpec("adjustment", "vibrance", {"vibrance": min(max_v, int(round((24 if dull_color else 18) * s + 6))), "saturation": 0})
    else:
        tone_cons = OperationSpec("adjustment", "brightnessContrast", {"brightness": 2, "contrast": min(max_c, int(round(7 + 4 * s)))})
        tone_bal = OperationSpec("adjustment", "brightnessContrast", {"brightness": 4, "contrast": min(max_c, int(round(14 + 8 * s)))})
        vib_cons = OperationSpec("adjustment", "vibrance", {"vibrance": min(max_v, int(round((14 if dull_color else 10) * s + 4))), "saturation": 0})
        vib_bal = OperationSpec("adjustment", "vibrance", {"vibrance": min(max_v, int(round((22 if dull_color else 16) * s + 6))), "saturation": 0})

    candidates.append(
        CandidateConfig(
            "cons_tone",
            "Conservative Tonal Separation",
            [tone_cons],
            tier="conservative",
            strategy="tonal_clarity",
            rationale="Gentle global brightness/contrast balance without altering artistic palette",
        )
    )
    if not preserve_faded:
        candidates.append(
            CandidateConfig(
                "cons_vib",
                "Conservative Palette Cohesion",
                [vib_cons],
                tier="conservative",
                strategy="palette_vibrance",
                rationale="Subtle vibrance lift targeting muted tones without oversaturating peaks",
            )
        )

    can_filter = allow_pixel_filters and (doc.processing_mode == ProcessingMode.FLAT or len(doc.layers) >= 1)
    standalone_sharp_blocked = ("unsharpMask" in blocked) or ("unsharpMask_standalone" in blocked)

    if can_filter and has_blur and not has_noise and not has_pixelated and not standalone_sharp_blocked and "unsharpMask" in allowed_fx:
        severe = ("blur" in defect_map and defect_map["blur"].severity == "high") or cv.laplacian_sharpness < 35.0
        amt = int(max(45, min(220, round((135 if severe else 75) * (0.7 + 0.35 * s)))))
        rad = 1.4 if severe else 1.05
        candidates.append(
            CandidateConfig(
                "tech_sharpen",
                f"Targeted Clarity Restoration ({amt}%)",
                [_effect_op("unsharpMask", {"amount": amt, "radius": rad, "threshold": 1 if severe else 2}, as_layer=False)],
                tier="conservative",
                strategy="technical_sharpen",
                rationale="Single targeted sharpening pass addressing measured blur while avoiding halos",
            )
        )

    if can_filter and (has_noise or has_jpeg) and "despeckle" in allowed_fx and "despeckle" not in blocked:
        # Pair cleanup with tonal polish so balanced cleanup noticeably improves clarity instead of 0.0 drift
        cleanup_ops = [_effect_op("despeckle", {}, as_layer=False), tone_cons]
        candidates.append(
            CandidateConfig(
                "tech_cleanup",
                "Technical Noise/Artifact Cleanup + Tone",
                cleanup_ops[:max_ops],
                tier="conservative",
                strategy="cleanup_restore",
                rationale="Noise/JPEG artifact suppression paired with clean tonal restoration",
            )
        )
        if not has_pixelated and "unsharpMask" in allowed_fx and "unsharpMask" not in blocked:
            candidates.append(
                CandidateConfig(
                    "bal_cleanup_restore",
                    "Clean + Gentle Edge Recovery + Tone",
                    [_effect_op("despeckle", {}, as_layer=False), tone_cons, _effect_op("unsharpMask", {"amount": 48, "radius": 0.9, "threshold": 3}, as_layer=False)][:max_ops],
                    tier="balanced",
                    strategy="cleanup_sharpen",
                    rationale="Clean high-frequency artifacts first before cautious edge recovery",
                )
            )

    # 2. Balanced Stage: Tonal Depth + Readability + Palette Harmony (distinct from conservative)
    if can_filter and not has_pixelated and not has_noise and not standalone_sharp_blocked and "unsharpMask" in allowed_fx:
        base_amt = 120 if (has_blur and cv.laplacian_sharpness < 35.0) else 60
        base_rad = 1.35 if (has_blur and cv.laplacian_sharpness < 35.0) else 1.0
        sharp_op = _effect_op(
            "unsharpMask",
            {"amount": int(round(base_amt * (0.7 + 0.35 * s))), "radius": base_rad, "threshold": 2},
            as_layer=False,
        )
        bal_ops = [tone_bal, sharp_op] if preserve_faded else [tone_bal, vib_bal, sharp_op]
        candidates.append(
            CandidateConfig(
                "bal_refine",
                "Balanced Readability & Polish",
                bal_ops[:max_ops],
                tier="balanced",
                strategy="balanced_readability",
                rationale="Improves tonal separation, palette vibrance, and localized edge definition together",
            )
        )
    else:
        bal_tone_ops = [tone_bal, vib_bal] if not preserve_faded else [tone_bal]
        # Add subtle valid PhotoCraft colorBalance coherence step for balanced readability when sharpening is skipped
        if plan is not None and not preserve_faded and "colorGrading" in allowed_fx and len(bal_tone_ops) < max_ops:
            if plan.palette_temperature == "cool":
                bal_cb = {"shadows": [-3, 0, 5], "midtones": [-2, 0, 6], "highlights": [0, 0, 3], "preserveLuminosity": True}
            else:
                bal_cb = {"shadows": [4, 0, -4], "midtones": [5, 1, -4], "highlights": [3, 1, -2], "preserveLuminosity": True}
            bal_tone_ops.append(_effect_op("colorGrading", bal_cb))
        candidates.append(
            CandidateConfig(
                "bal_tone_vib",
                "Balanced Tonal & Color Cohesion",
                bal_tone_ops[:max_ops],
                tier="balanced",
                strategy="balanced_color_tone",
                rationale="Multi-step tonal hierarchy and harmonious color refinement without disturbing edges/grain",
            )
        )

    # 3. Layered Composition Stage (Mode A)
    layers = doc.iter_layers()
    roles = infer_layer_roles(layers, doc.width, doc.height, layer_roles)
    style_id = style_profile.id if style_profile else "default"
    prot_list: list[list[int]] = []
    if intent and intent.protected_regions:
        prot_list.extend(list(r) for r in intent.protected_regions)
    if region_map and region_map.text_boxes:
        for tbox in region_map.text_boxes[:4]:
            if list(tbox) not in prot_list:
                prot_list.append(list(tbox))

    # 3b. Creative Art Direction Multi-Stage Pipelines (placed ahead of filler FX so fast budget always evaluates them)
    if allow_effects:
        candidates.extend(
            _build_art_direction_candidates(
                operating_mode=operating_mode,
                s=s,
                direction_plan=direction_plan,
                region_map=region_map,
                doc=doc,
                roles=roles,
                allowed_fx=allowed_fx,
                allow_procedural=allow_procedural,
                allow_reuse=allow_reuse,
                allow_composition=allow_composition,
                requested_strategy=requested_strategy,
                has_noise=has_noise,
                has_jpeg=has_jpeg,
                can_filter=can_filter and allow_effects,
                preserve_faded=preserve_faded,
                prot_list=prot_list,
                style_id=style_id,
                ga_seed=ga_seed,
                force_composition=force_composition,
            )
        )

    plan_allows_comp = plan.allow_composition_changes if plan is not None else True
    can_move = (
        (allow_composition or force_composition)
        and (plan_allows_comp or force_composition)
        and doc.processing_mode == ProcessingMode.LAYERED
        and ((style_profile.allow_composition_move if style_profile else True) or force_composition)
    )
    if can_move:
        comp_moves = propose_composition_moves(
            layers,
            doc.width,
            doc.height,
            roles,
            max_shift_ratio=(0.24 if force_composition else (style_profile.max_position_shift_ratio if style_profile else 0.08)),
            max_scale_delta=(0.18 if force_composition else (style_profile.max_scale_delta if style_profile else 0.08)),
            force=force_composition,
        )
        for idx, move_group in enumerate(comp_moves[:2]):
            ops: list[OperationSpec] = []
            for m in move_group:
                if abs(m.scale_x - 100.0) > 0.5 or abs(m.scale_y - 100.0) > 0.5:
                    ops.append(OperationSpec("transform", "scale", {"layer_id": m.layer_id, "scaleX": m.scale_x, "scaleY": m.scale_y, "dx": m.dx, "dy": m.dy}))
                else:
                    ops.append(OperationSpec("transform", "translate", {"layer_id": m.layer_id, "dx": m.dx, "dy": m.dy}))
            # Preserve the full joint move_group so coordinated multi-layer transforms never get truncated
            if len(ops) < max_ops:
                ops.append(tone_cons)
            candidates.append(
                CandidateConfig(
                    f"comp_bal_{idx}",
                    f"Joint Layout Alignment + Tone" if len(move_group) > 1 else "Balanced Layout Alignment + Tone",
                    ops,
                    tier="balanced",
                    strategy="composition_move",
                    rationale="Improves multi-layer spatial balance and focal framing without overlap regressions",
                )
            )

    # 4. Expressive Stage: Style-aware & border-safe creative direction
    if allow_effects and operating_mode != "technical_repair" and style_id != "preserve_original":
        cb_preset = color_cfg.get("color_balance_preset")
        strong_tone = tone_cons if preserve_faded else OperationSpec(
            "adjustment",
            "brightnessContrast",
            {
                "brightness": min(max_b, int(tone_cons.params.get("brightness", 0)) + 2),
                "contrast": min(max_c, int(tone_cons.params.get("contrast", 8)) + 8),
            },
        )

        if cb_preset and "colorGrading" in allowed_fx:
            grade_ops = [_effect_op("colorGrading", cb_preset), strong_tone]
            if not preserve_faded:
                grade_ops.append(vib_cons)
            candidates.append(
                CandidateConfig(
                    "expr_grade",
                    "Expressive Color Atmosphere",
                    grade_ops[:max_ops],
                    tier="expressive",
                    strategy="atmosphere_grade",
                    rationale="Establishes deliberate color grading and tonal depth aligned with style profile",
                )
            )

        if "bloomGlow" in allowed_fx:
            ops_y2k: list[OperationSpec] = []
            if cb_preset and "colorGrading" in allowed_fx:
                ops_y2k.append(_effect_op("colorGrading", cb_preset))
            ops_y2k.append(_effect_op("bloomGlow", {"intensity": round(0.30 + 0.25 * s, 2), "radius": 11.0, "threshold": 160}))
            if "chromaticAberration" in allowed_fx:
                ops_y2k.append(_effect_op("chromaticAberration", {"shift_px": 2, "blend": round(0.45 + 0.2 * s, 2)}))
            else:
                ops_y2k.append(strong_tone)
            candidates.append(
                CandidateConfig(
                    "expr_y2k_bloom",
                    "Expressive Atmospheric Bloom",
                    ops_y2k[:max_ops],
                    tier="expressive",
                    strategy="bloom_mood",
                    rationale="Adds luminous highlight bloom and color atmosphere without crushing border legibility",
                )
            )

        # Only emit vignette when borders/light-key/minimalist are not blocked; localize to background
        if "vignette" in allowed_fx and "vignette" not in blocked:
            vig_params: dict[str, Any] = {
                "strength": round(0.22 + 0.16 * s, 2),
                "feather": 0.68,
                "region": "background",
                "protect_text": True,
            }
            if prot_list:
                vig_params["protected_regions"] = prot_list
            v_ops = [strong_tone, _effect_op("vignette", vig_params)]
            if "addNoise" in allowed_fx and "noise" in tolerated:
                v_ops.append(_effect_op("addNoise", {"amount": round(3.0 + 2.8 * s, 1), "distribution": "gaussian", "monochromatic": True, "seed": 42}, as_layer=False))
            candidates.append(
                CandidateConfig(
                    "expr_vignette",
                    "Expressive Background Focus & Mood",
                    v_ops[:max_ops],
                    tier="expressive",
                    strategy="depth_focus",
                    rationale="Directs eye inward toward focal region while sparing subject and crisp text",
                )
            )
        elif "vignette" in blocked:
            expr_tone = tone_cons if preserve_faded else OperationSpec(
                "adjustment",
                "brightnessContrast",
                {
                    "brightness": min(max_b, int(tone_bal.params.get("brightness", 2)) + 3),
                    "contrast": min(max_c, int(tone_bal.params.get("contrast", 10)) + 10),
                },
            )
            safe_ops = [expr_tone]
            if not preserve_faded:
                safe_ops.append(OperationSpec("adjustment", "vibrance", {"vibrance": min(max_v, int(round(22 * s + 8))), "saturation": 8}))
            if "splitToning" in allowed_fx and len(safe_ops) < max_ops:
                st_p: dict[str, Any] = {
                    "shadow_rgb": [24, 42, 78] if (plan and plan.palette_temperature == "cool") else [38, 30, 44],
                    "highlight_rgb": [232, 240, 250] if (plan and plan.palette_temperature == "cool") else [250, 236, 212],
                    "blend": round(0.20 + 0.12 * s, 2),
                    "region": "background",
                    "protect_text": True,
                }
                if prot_list:
                    st_p["protected_regions"] = prot_list
                safe_ops.append(_effect_op("splitToning", st_p))
            elif "colorGrading" in allowed_fx and len(safe_ops) < max_ops:
                cb_safe = cb_preset or (
                    {"shadows": [-4, 0, 6], "midtones": [-3, 1, 5], "highlights": [0, 2, 4], "preserveLuminosity": True}
                    if (plan and plan.palette_temperature == "cool")
                    else {"shadows": [5, 1, -4], "midtones": [6, 2, -5], "highlights": [4, 2, -2], "preserveLuminosity": True}
                )
                safe_ops.append(_effect_op("colorGrading", cb_safe))
            elif "bloomGlow" in allowed_fx and len(safe_ops) < max_ops:
                safe_ops.append(_effect_op("bloomGlow", {"intensity": round(0.22 + 0.14 * s, 2), "radius": 9.0, "threshold": 175}))
            candidates.append(
                CandidateConfig(
                    "expr_focus_safe",
                    "Expressive Border-Safe Hierarchy",
                    safe_ops[:max_ops],
                    tier="expressive",
                    strategy="depth_focus_safe",
                    rationale="Enhances tonal depth and cohesive color mood while protecting outer typography and light canvases",
                )
            )

        # New V2 Milestone 3 localized & style-calibrated procedural effect candidates
        style_id = style_profile.id if style_profile else "default"
        if "splitToning" in allowed_fx and not preserve_faded:
            st_params: dict[str, Any] = {
                "shadow_rgb": [20, 44, 88] if style_id in {"genx_softclub", "frutiger_aero", "y2k_depthcore"} else [34, 28, 36],
                "highlight_rgb": [224, 242, 255] if style_id in {"genx_softclub", "frutiger_aero", "y2k_depthcore"} else [252, 234, 206],
                "balance": 0.5,
                "blend": round(0.22 + 0.14 * s, 2),
                "region": "all",
                "protect_text": True,
            }
            if prot_list:
                st_params["protected_regions"] = prot_list
            candidates.append(
                CandidateConfig(
                    "bal_split_tone",
                    "Balanced Split-Tone Polish",
                    [tone_bal, _effect_op("splitToning", st_params)][:max_ops],
                    tier="balanced",
                    strategy="split_tone",
                    rationale="Adds cohesive shadow/highlight tonal depth while keeping typography unshifted",
                )
            )

        if "gradientMap" in allowed_fx and not preserve_faded:
            gm_params: dict[str, Any] = (
                {"shadow_rgb": [18, 30, 58], "mid_rgb": [105, 152, 198], "highlight_rgb": [232, 244, 252], "blend": round(0.26 + 0.16 * s, 2), "protect_text": True}
                if style_id in {"genx_softclub", "y2k_depthcore", "frutiger_aero"}
                else {"shadow_rgb": [26, 22, 24], "mid_rgb": [132, 118, 108], "highlight_rgb": [244, 236, 222], "blend": round(0.24 + 0.14 * s, 2), "protect_text": True}
            )
            if prot_list:
                gm_params["protected_regions"] = prot_list
            candidates.append(
                CandidateConfig(
                    "expr_grad_map",
                    "Expressive Cohesive Gradient Map",
                    [_effect_op("gradientMap", gm_params), strong_tone][:max_ops],
                    tier="expressive",
                    strategy="gradient_map",
                    rationale="Unifies artwork palette into an intentional three-stop editorial color curve",
                )
            )

        if "rimGlow" in allowed_fx:
            rg_params: dict[str, Any] = {
                "intensity": round(0.26 + 0.20 * s, 2),
                "radius": 9.0,
                "tint_rgb": [155, 225, 255] if style_id in {"frutiger_aero", "y2k_depthcore", "genx_softclub"} else [245, 220, 185],
                "region": "foreground",
            }
            if prot_list:
                rg_params["protected_regions"] = prot_list
            rg_ops = [_effect_op("rimGlow", rg_params), tone_bal]
            candidates.append(
                CandidateConfig(
                    "expr_rim_glow",
                    "Expressive Contour Rim Glow",
                    rg_ops[:max_ops],
                    tier="expressive",
                    strategy="rim_glow",
                    rationale="Accents foreground contour edges with luminous atmospheric depth",
                )
            )

        if "filmGrain" in allowed_fx and (style_id in {"genx_softclub", "grunge_experimental"} or "noise" in tolerated):
            fg_params: dict[str, Any] = {"intensity": round(0.05 + 0.05 * s, 2), "size": 1.2, "monochrome": True, "seed": 42, "protect_text": True}
            if prot_list:
                fg_params["protected_regions"] = prot_list
            candidates.append(
                CandidateConfig(
                    "expr_film_grain",
                    "Expressive Organic Film Grain",
                    [strong_tone, _effect_op("filmGrain", fg_params)][:max_ops],
                    tier="expressive",
                    strategy="film_grain",
                    rationale="Adds subtle midtone organic print/film texture while protecting fine text strokes",
                )
            )

        if "scanlineDither" in allowed_fx and style_id in {"retro_digital", "y2k_depthcore"}:
            sd_params: dict[str, Any] = {
                "intensity": round(0.14 + 0.12 * s, 2),
                "pitch": 3,
                "mode": "bayer" if style_id == "retro_digital" else "scanline",
                "protect_text": True,
            }
            if prot_list:
                sd_params["protected_regions"] = prot_list
            candidates.append(
                CandidateConfig(
                    "expr_scanline",
                    "Expressive Retro Dither / Scanline",
                    [tone_bal, _effect_op("scanlineDither", sd_params)][:max_ops],
                    tier="expressive",
                    strategy="scanline_dither",
                    rationale="Applies subtle CRT/Bayer retro texture while shielding typography legibility",
                )
            )

        # Halftone only when not threatening fine border typography; protect crisp text strokes
        if (
            "halftone" in allowed_fx
            and style_profile
            and style_profile.id in {"grunge_experimental", "retro_digital"}
            and not (plan and plan.border_has_detail)
        ):
            ht_params: dict[str, Any] = {"cell_size": 5, "blend": round(min(0.45, 0.16 + 0.14 * s), 2), "region": "background", "protect_text": True}
            if prot_list:
                ht_params["protected_regions"] = prot_list
            h_ops = [strong_tone, _effect_op("halftone", ht_params)]
            candidates.append(
                CandidateConfig(
                    "expr_halftone",
                    "Expressive Print Texture",
                    h_ops[:max_ops],
                    tier="expressive",
                    strategy="print_texture",
                    rationale="Analog halftone localized to backdrop while preserving foreground legibility",
                )
            )

        # V2.1 Bold & Unique Creative Effects across expressive tiers
        if "chromeSheen" in allowed_fx:
            cs_params: dict[str, Any] = {
                "intensity": round(min(0.88, 0.36 + 0.34 * s), 2),
                "scale": 2.2,
                "tint_rgb": [165, 220, 255] if style_id in {"y2k_depthcore", "frutiger_aero", "genx_softclub"} else [235, 225, 205],
                "protect_text": True,
            }
            if prot_list:
                cs_params["protected_regions"] = prot_list
            c_ops = [_effect_op("chromeSheen", cs_params), strong_tone]
            candidates.append(
                CandidateConfig(
                    "expr_chrome",
                    "Bold Liquid Chrome & Metallic Sheen",
                    c_ops[:max_ops],
                    tier="expressive",
                    strategy="chrome_sheen",
                    rationale="Sculpts liquid metallic specular highlights and dimensional Y2K chrome contrast",
                )
            )

        if "neonHalation" in allowed_fx:
            nh_params: dict[str, Any] = {
                "intensity": round(min(0.92, 0.42 + 0.36 * s), 2),
                "streak_len": 28,
                "threshold": 140,
                "tint_rgb": [135, 215, 255] if style_id in {"frutiger_aero", "y2k_depthcore"} else [255, 118, 95],
                "protect_text": True,
            }
            if prot_list:
                nh_params["protected_regions"] = prot_list
            nh_ops = [_effect_op("neonHalation", nh_params)]
            if "bloomGlow" in allowed_fx:
                nh_ops.append(_effect_op("bloomGlow", {"intensity": round(min(0.65, 0.28 + 0.22 * s), 2), "radius": 12.0, "threshold": 155}))
            candidates.append(
                CandidateConfig(
                    "expr_neon_halation",
                    "Bold Neon Halation & Anamorphic Streaks",
                    nh_ops[:max_ops],
                    tier="expressive",
                    strategy="neon_halation",
                    rationale="Creates unmistakable cinematic highlight streaks and luminous halation glow",
                )
            )

        if (
            "risographOverprint" in allowed_fx
            and not preserve_faded
            and (
                style_id in {"editorial", "grunge_experimental", "retro_digital", "minimalist"}
                or operating_mode in {"creative_redesign", "experimental_art_direction"}
            )
        ):
            riso_params: dict[str, Any] = {
                "blend": round(min(0.82, 0.38 + 0.30 * s), 2),
                "levels": 4,
                "misalign_px": 3,
                "ink_a": [22, 88, 205] if (plan and plan.palette_temperature == "cool") else [28, 38, 95],
                "ink_b": [242, 78, 102],
                "protect_text": True,
            }
            if prot_list:
                riso_params["protected_regions"] = prot_list
            candidates.append(
                CandidateConfig(
                    "expr_risograph",
                    "Bold Risograph Two-Ink Overprint",
                    [_effect_op("risographOverprint", riso_params), strong_tone][:max_ops],
                    tier="expressive",
                    strategy="risograph",
                    rationale="Transforms artwork with quantized two-ink print plates and crisp overprint character",
                )
            )

        if "glitchDisplace" in allowed_fx and style_id in {"retro_digital", "y2k_depthcore", "grunge_experimental"}:
            gd_params: dict[str, Any] = {
                "blend": round(min(0.85, 0.40 + 0.30 * s), 2),
                "shift_px": int(min(28, round(8 + 10 * s))),
                "slices": 9,
                "barrel": 0.06,
                "seed": 42,
                "protect_text": True,
            }
            if prot_list:
                gd_params["protected_regions"] = prot_list
            g_ops = [_effect_op("glitchDisplace", gd_params)]
            if "chromaticAberration" in allowed_fx:
                g_ops.append(_effect_op("chromaticAberration", {"shift_px": 3, "blend": round(min(0.8, 0.45 + 0.25 * s), 2)}))
            candidates.append(
                CandidateConfig(
                    "expr_glitch",
                    "Bold Glitch Slice & RGB Displacement",
                    g_ops[:max_ops],
                    tier="expressive",
                    strategy="glitch_displace",
                    rationale="Applies bold kinetic horizontal slice offsets and subtle optical lens warp",
                )
            )

        if "lightLeakFrost" in allowed_fx:
            ll_params: dict[str, Any] = {
                "intensity": round(min(0.88, 0.36 + 0.34 * s), 2),
                "radial_blur": 0.25,
                "frost_radius": 2.2,
                "leak_color": [140, 210, 255] if style_id in {"genx_softclub", "frutiger_aero"} else [255, 148, 80],
                "protect_text": True,
            }
            if prot_list:
                ll_params["protected_regions"] = prot_list
            candidates.append(
                CandidateConfig(
                    "expr_light_leak",
                    "Bold Light Leak, Radial Trail & Frost",
                    [_effect_op("lightLeakFrost", ll_params), strong_tone][:max_ops],
                    tier="expressive",
                    strategy="light_leak_frost",
                    rationale="Sweeps luminous corner light leak, radial motion depth, and glass frost texture",
                )
            )

        if "scratchPaper" in allowed_fx and style_id in {"grunge_experimental", "editorial", "genx_softclub"}:
            sp_params: dict[str, Any] = {
                "intensity": round(min(0.85, 0.32 + 0.30 * s), 2),
                "scratches": 28,
                "paper_warmth": 0.38 if style_id != "genx_softclub" else 0.10,
                "seed": 77,
                "protect_text": True,
            }
            if prot_list:
                sp_params["protected_regions"] = prot_list
            candidates.append(
                CandidateConfig(
                    "expr_scratch_paper",
                    "Bold Analog Ink & Scratched Paper Stock",
                    [_effect_op("scratchPaper", sp_params), strong_tone][:max_ops],
                    tier="expressive",
                    strategy="scratch_paper",
                    rationale="Layers tactile analog print fibers and weathered film scratches while protecting crisp lettering",
                )
            )

        # Layer-specific styles on transparent/placed subject in Mode A
        subj_ids = [lid for lid, r in roles.items() if r == "subject"]
        if doc.processing_mode == ProcessingMode.LAYERED and subj_ids:
            sid = subj_ids[0]
            if "dropShadow" in allowed_fx:
                candidates.append(
                    CandidateConfig(
                        "expr_shadow",
                        "Subject Depth (Drop Shadow + Tone)",
                        [strong_tone, _effect_op("dropShadow", {"layer": sid, "distance": 10, "size": 14, "opacity": 55})][:max_ops],
                        tier="expressive",
                        strategy="layer_shadow",
                        rationale="Separates foreground subject from background with natural cast shadow",
                    )
                )
            if "outerGlow" in allowed_fx:
                candidates.append(
                    CandidateConfig(
                        "expr_glow",
                        "Subject Atmospheric Glow",
                        [_effect_op("outerGlow", {"layer": sid, "color": "#7fd4ff", "size": 16, "opacity": 60, "spread": 10}), strong_tone][:max_ops],
                        tier="expressive",
                        strategy="layer_glow",
                        rationale="Adds subtle edge rim glow around subject layer for foreground emphasis",
                    )
                )

    seen: set[str] = set()
    deduped: list[CandidateConfig] = []
    for c in candidates:
        sig = c.signature()
        if sig not in seen:
            seen.add(sig)
            deduped.append(c)

    limit = _budget_limit(budget)
    if requested_strategy:
        # Ensure original + explicitly requested strategy candidates are never truncated by fast budgets
        prioritized = [
            c for c in deduped if c.is_original or c.strategy == requested_strategy
        ] + [
            c for c in deduped if not c.is_original and c.strategy != requested_strategy
        ]
        return prioritized[:limit]
    return deduped[:limit]
