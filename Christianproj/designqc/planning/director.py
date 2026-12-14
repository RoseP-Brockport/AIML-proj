"""Creative Art Direction Engine: operating modes, 7 strategies, and spatial direction plans."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

from designqc.analysis.composition import CompositionMetrics
from designqc.analysis.regions import RegionMap
from designqc.classifier.analyzer import TechnicalQualityReport
from designqc.importers.models import ArtworkDocument, ProcessingMode

from .intent import QualityInterpretation

if TYPE_CHECKING:
    from designqc.profiles import StyleProfile


OPERATING_MODES: dict[str, dict[str, Any]] = {
    "technical_repair": {
        "display_name": "Technical Repair",
        "description": "Corrects blur, noise, JPEG blocks, and exposure safely without altering artistic direction.",
        "allow_procedural": False,
        "allow_reuse": False,
        "min_l1_required": 0.0,
        "max_l1_target": 0.08,
        "min_content_preservation": 0.78,
    },
    "professional_polish": {
        "display_name": "Professional Polish",
        "description": "Improves localized lighting, depth, hierarchy, and color cohesion while keeping clean layout structure.",
        "allow_procedural": True,
        "allow_reuse": False,
        "min_l1_required": 0.015,
        "max_l1_target": 0.16,
        "min_content_preservation": 0.65,
    },
    "creative_redesign": {
        "display_name": "Creative Redesign",
        "description": "Substantially elevates visual presentation using depth lighting, focal contrast, procedural graphics, element reuse, and layout optimization.",
        "allow_procedural": True,
        "allow_reuse": True,
        "min_l1_required": 0.055,
        "max_l1_target": 0.42,
        "min_content_preservation": 0.45,
    },
    "experimental_art_direction": {
        "display_name": "Experimental Art Direction",
        "description": "Explores bold material shading, abstract geometry, optical/print textures, multi-layer echoes, and unconventional color moods.",
        "allow_procedural": True,
        "allow_reuse": True,
        "min_l1_required": 0.075,
        "max_l1_target": 0.55,
        "min_content_preservation": 0.36,
    },
}


@dataclass(frozen=True)
class CreativeStrategy:
    """Cohesive non-generative creative transformation strategy."""

    strategy_id: str
    display_name: str
    summary: str
    compatible_styles: tuple[str, ...]
    lighting_recipe: str          # "directional_key" | "focal_spotlight" | "ambient_soft" | "material_chrome" | "clean_editorial"
    procedural_layers: tuple[str, ...]
    reuse_actions: tuple[str, ...]
    color_mood: str               # "deep_cobalt" | "warm_editorial" | "cool_silver" | "aqua_glass" | "riso_print" | "preserve"
    target_l1_range: tuple[float, float]


CREATIVE_STRATEGIES: dict[str, CreativeStrategy] = {
    "atmospheric_depth": CreativeStrategy(
        strategy_id="atmospheric_depth",
        display_name="Atmospheric Depth",
        summary="Darken & deepen backdrop gradient, add directional volumetric light beams, focal aura glow, and atmospheric dust.",
        compatible_styles=("y2k_depthcore", "genx_softclub", "frutiger_aero", "clean_professional", "editorial"),
        lighting_recipe="directional_key",
        procedural_layers=("volumetric_beams", "radial_aura", "atmospheric_particles"),
        reuse_actions=("soft_reflection",),
        color_mood="deep_cobalt",
        target_l1_range=(0.06, 0.35),
    ),
    "high_impact_focal": CreativeStrategy(
        strategy_id="high_impact_focal",
        display_name="High-Impact Focal Point",
        summary="Isolate primary subject, brighten focal zone, deepen background, add contact shadow, hairline frame & echoed secondary elements.",
        compatible_styles=("y2k_depthcore", "clean_professional", "editorial", "frutiger_aero", "grunge_experimental"),
        lighting_recipe="focal_spotlight",
        procedural_layers=("hairline_frame", "corner_ticks", "radial_aura"),
        reuse_actions=("scaled_echoes", "soft_reflection"),
        color_mood="deep_cobalt",
        target_l1_range=(0.06, 0.38),
    ),
    "editorial_redesign": CreativeStrategy(
        strategy_id="editorial_redesign",
        display_name="Editorial Redesign",
        summary="Elevate typography separation, introduce technical blueprint grid/border frame, subtle split-tone depth, and crisp spacing.",
        compatible_styles=("editorial", "minimalist", "clean_professional", "genx_softclub"),
        lighting_recipe="clean_editorial",
        procedural_layers=("hairline_frame", "diagonal_grid", "corner_ticks"),
        reuse_actions=(),
        color_mood="warm_editorial",
        target_l1_range=(0.05, 0.28),
    ),
    "experimental_digital": CreativeStrategy(
        strategy_id="experimental_digital",
        display_name="Experimental Digital Artwork",
        summary="Combine orbital rings, warped grid accents, secondary mirrored/scaled copies, RGB glitch displacement & chrome contrast.",
        compatible_styles=("y2k_depthcore", "retro_digital", "grunge_experimental", "genx_softclub"),
        lighting_recipe="directional_key",
        procedural_layers=("orbital_rings", "diagonal_grid", "atmospheric_particles"),
        reuse_actions=("scaled_echoes", "motion_trail"),
        color_mood="deep_cobalt",
        target_l1_range=(0.08, 0.45),
    ),
    "retro_digital": CreativeStrategy(
        strategy_id="retro_digital",
        display_name="Retro Digital",
        summary="Apply risograph/scanline texture, phosphor light leaks, retro framing ticks, and chromatic accents while shielding typography.",
        compatible_styles=("retro_digital", "y2k_depthcore", "grunge_experimental"),
        lighting_recipe="ambient_soft",
        procedural_layers=("corner_ticks", "scan_texture", "light_streaks"),
        reuse_actions=("motion_trail",),
        color_mood="riso_print",
        target_l1_range=(0.06, 0.40),
    ),
    "minimalist_refinement": CreativeStrategy(
        strategy_id="minimalist_refinement",
        display_name="Minimalist Refinement",
        summary="Preserve open negative space, add subtle rim separation shadow and crisp micro-frame structure without visual clutter.",
        compatible_styles=("minimalist", "editorial", "clean_professional"),
        lighting_recipe="clean_editorial",
        procedural_layers=("hairline_frame",),
        reuse_actions=(),
        color_mood="preserve",
        target_l1_range=(0.03, 0.18),
    ),
    "material_lighting": CreativeStrategy(
        strategy_id="material_lighting",
        display_name="Material & Lighting Transformation",
        summary="Transform focal element into dimensional chrome/specular shaded material with directional rim light, reflection & orbital rings.",
        compatible_styles=("y2k_depthcore", "frutiger_aero", "genx_softclub", "clean_professional"),
        lighting_recipe="material_chrome",
        procedural_layers=("orbital_rings", "volumetric_beams", "hairline_frame"),
        reuse_actions=("scaled_echoes", "soft_reflection"),
        color_mood="deep_cobalt",
        target_l1_range=(0.08, 0.42),
    ),
}


@dataclass
class CreativeDirectionPlan:
    """Art-director brief describing what should change, where, and under which strategy."""

    operating_mode: str
    selected_strategy: str
    candidate_strategies: list[str]
    focal_action: str
    background_action: str
    lighting_action: str
    typography_action: str
    procedural_additions: list[str]
    reuse_suggestions: list[str]
    composition_action: str
    region_summary: dict[str, Any] = field(default_factory=dict)
    rationale: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_creative_direction_plan(
    region_map: RegionMap,
    qa: TechnicalQualityReport,
    interpretation: QualityInterpretation,
    doc: ArtworkDocument,
    *,
    operating_mode: str = "creative_redesign",
    style_profile: StyleProfile | None = None,
    requested_strategy: str | None = None,
    allow_procedural: bool = True,
    allow_reuse: bool = True,
    composition_metrics: CompositionMetrics | None = None,
) -> CreativeDirectionPlan:
    """Synthesize concrete Art Direction Plan from RegionMap, CNN QA, style, and mode."""
    mode = operating_mode if operating_mode in OPERATING_MODES else "creative_redesign"
    mode_cfg = OPERATING_MODES[mode]
    style_id = style_profile.id if style_profile else "clean_professional"

    # Choose ranked compatible strategies fitting artwork geometry & style
    if requested_strategy and requested_strategy in CREATIVE_STRATEGIES:
        primary_strat = requested_strategy
        alt_strats = [
            k for k in CREATIVE_STRATEGIES
            if k != primary_strat and style_id in CREATIVE_STRATEGIES[k].compatible_styles
        ][:3]
    else:
        if style_id == "minimalist":
            ranked = ["minimalist_refinement", "editorial_redesign", "high_impact_focal"]
        elif style_id == "editorial":
            ranked = ["editorial_redesign", "high_impact_focal", "atmospheric_depth"]
        elif style_id in {"y2k_depthcore", "frutiger_aero"}:
            ranked = ["material_lighting", "atmospheric_depth", "high_impact_focal", "experimental_digital"]
        elif style_id == "genx_softclub":
            ranked = ["atmospheric_depth", "material_lighting", "editorial_redesign"]
        elif style_id == "retro_digital":
            ranked = ["retro_digital", "experimental_digital", "high_impact_focal"]
        elif style_id == "grunge_experimental":
            ranked = ["experimental_digital", "retro_digital", "high_impact_focal"]
        else:  # clean_professional / default
            if region_map.bg_depth_score < 0.35:
                ranked = ["atmospheric_depth", "high_impact_focal", "editorial_redesign"]
            else:
                ranked = ["high_impact_focal", "editorial_redesign", "material_lighting"]

        if mode == "experimental_art_direction":
            ranked = ["experimental_digital", "material_lighting", "atmospheric_depth", "retro_digital"]
        elif mode == "technical_repair":
            ranked = ["minimalist_refinement"]

        primary_strat = ranked[0]
        alt_strats = ranked[1:4]

    strat_spec = CREATIVE_STRATEGIES[primary_strat]
    rationale: list[str] = [f"Selected '{strat_spec.display_name}' strategy under {mode_cfg['display_name']} mode."]

    # 1. Focal point & lighting actions
    if region_map.bg_depth_score < 0.38:
        bg_act = "Transform flat backdrop into deep directional tonal gradient with vignette falloff away from center."
        rationale.append(f"Background lacks tonal depth (bg_depth={region_map.bg_depth_score:.2f}); deepening backdrop tones.")
    else:
        bg_act = "Subtly separate backdrop depth so foreground silhouette stands out clearly."

    lx, ly = region_map.light_direction
    light_pos = f"{'upper' if ly < 0 else 'lower'}-{'left' if lx < 0 else 'right'}"
    light_act = f"Apply {strat_spec.lighting_recipe} illumination from {light_pos} angle with contour rim glow."
    focal_act = (
        f"Emphasize primary focal region at {region_map.primary_box} with selective lighting & contact shadow."
        if region_map.primary_box is not None
        else "Establish soft central focal illumination and micro-contrast hierarchy."
    )

    # 2. Typography protection & lift
    if region_map.text_boxes:
        typo_act = f"Shield {len(region_map.text_boxes)} detected text zone(s) from distortion/blur and boost local edge crispness."
        rationale.append("Protected detected typography zones while enhancing foreground legibility.")
    else:
        typo_act = "Preserve high-contrast micro-edges against blur or ink smearing."

    # 3. Procedural graphic additions & element reuse filtered by mode & negative space
    proc_list: list[str] = []
    if allow_procedural and mode_cfg["allow_procedural"]:
        proc_list = list(strat_spec.procedural_layers)
        if region_map.clutter_score > 0.55 and "diagonal_grid" in proc_list:
            proc_list.remove("diagonal_grid")  # Avoid cluttering already busy scenes

    reuse_list: list[str] = []
    if allow_reuse and mode_cfg["allow_reuse"] and (region_map.reliability >= 0.40 or doc.processing_mode == ProcessingMode.LAYERED):
        reuse_list = list(strat_spec.reuse_actions)
        if region_map.negative_space_spots and "scaled_echoes" not in reuse_list and mode in {"creative_redesign", "experimental_art_direction"}:
            reuse_list.append("scaled_echoes")

    # 4. Composition action
    if doc.processing_mode == ProcessingMode.LAYERED:
        if composition_metrics and composition_metrics.composition_score < 0.85:
            comp_act = "Jointly rebalance subject and secondary layers while elevating primary hierarchy."
        else:
            comp_act = "Explore scale emphasis and depth layering while preserving aligned spacing."
    else:
        comp_act = "Introduce framing geometry and subtle spatial accents within quiet negative space."

    return CreativeDirectionPlan(
        operating_mode=mode,
        selected_strategy=primary_strat,
        candidate_strategies=[primary_strat] + alt_strats,
        focal_action=focal_act,
        background_action=bg_act,
        lighting_action=light_act,
        typography_action=typo_act,
        procedural_additions=proc_list,
        reuse_suggestions=reuse_list,
        composition_action=comp_act,
        region_summary=region_map.to_summary_dict(),
        rationale=rationale,
    )
