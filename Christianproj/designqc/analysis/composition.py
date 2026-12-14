"""Mathematical layered composition analysis and bounded transform proposals."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

from designqc.importers.models import LayerRecord

VALID_ROLES: frozenset[str] = frozenset(
    {"background", "subject", "text", "decorative", "locked"}
)


@dataclass(frozen=True)
class CompositionMetrics:
    """Layer-level mathematical composition measurements in [0, 1]."""

    margin_balance: float
    visual_balance: float
    overlap_score: float
    hierarchy_score: float
    alignment_score: float
    negative_space_ratio: float
    composition_score: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class LayerTransformSpec:
    """Bounded geometric adjustment for a movable layer."""

    layer_id: int
    dx: int = 0
    dy: int = 0
    scale_x: float = 100.0
    scale_y: float = 100.0
    reason: str = ""


def infer_layer_roles(
    layers: list[LayerRecord],
    canvas_w: int,
    canvas_h: int,
    explicit_roles: dict[int, str] | None = None,
) -> dict[int, str]:
    """Assign roles (`background`, `subject`, `text`, `decorative`, `locked`)."""
    explicit = explicit_roles or {}
    roles: dict[int, str] = {}
    canvas_area = max(1, canvas_w * canvas_h)

    candidates_for_subject: list[tuple[int, int]] = []
    for idx, layer in enumerate(layers):
        if layer.id in explicit:
            r = explicit[layer.id]
            roles[layer.id] = r if r in VALID_ROLES else "locked"
            continue
        if not layer.visible or layer.kind in {"Adjustment", "Fill", "Group"} or layer.bounds is None:
            roles[layer.id] = "locked"
            continue
        lname = (layer.name or "").lower()
        if lname.startswith("designqc_") or lname.startswith("fx_"):
            # Generated overlay / lighting / procedural frame layers must not count as colliding foreground elements
            roles[layer.id] = "locked"
            continue
        if layer.is_background:
            roles[layer.id] = "background"
            continue
        bx, by, bw, bh = layer.bounds
        area = max(0, bw) * max(0, bh)
        if area >= 0.94 * canvas_area and bw >= 0.96 * canvas_w and bh >= 0.96 * canvas_h and idx < len(layers) - 1:
            roles[layer.id] = "locked"
            continue
        if idx == len(layers) - 1 and area >= 0.88 * canvas_area and bw >= 0.9 * canvas_w:
            roles[layer.id] = "background"
            continue
        if layer.kind.lower() in {"type", "text"}:
            roles[layer.id] = "text"
            continue
        candidates_for_subject.append((area, layer.id))

    if candidates_for_subject:
        candidates_for_subject.sort(reverse=True)
        subj_id = candidates_for_subject[0][1]
        roles[subj_id] = "subject"
        for _, lid in candidates_for_subject[1:]:
            roles[lid] = "decorative"
    return roles


def _box_intersection_area(a: list[int], b: list[int]) -> int:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax0 + aw, bx0 + bw)
    iy1 = min(ay0 + ah, by0 + bh)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0
    return (ix1 - ix0) * (iy1 - iy0)


def compute_composition_metrics(
    layers: list[LayerRecord],
    canvas_w: int,
    canvas_h: int,
    layer_roles: dict[int, str] | None = None,
) -> CompositionMetrics:
    """Evaluate spatial balance, margins, overlap, hierarchy, and alignment for foreground layers."""
    roles = infer_layer_roles(layers, canvas_w, canvas_h, layer_roles)
    fg = [
        l for l in layers
        if l.visible and l.bounds is not None and roles.get(l.id) in {"subject", "text", "decorative"}
    ]
    if not fg:
        return CompositionMetrics(
            margin_balance=0.8,
            visual_balance=0.8,
            overlap_score=1.0,
            hierarchy_score=0.75,
            alignment_score=0.8,
            negative_space_ratio=0.5,
            composition_score=0.8,
        )

    # 1. Foreground bounding box & margin evenness
    min_x = min(l.bounds[0] for l in fg)
    min_y = min(l.bounds[1] for l in fg)
    max_x = max(l.bounds[0] + l.bounds[2] for l in fg)
    max_y = max(l.bounds[1] + l.bounds[3] for l in fg)

    m_left = max(0, min_x)
    m_right = max(0, canvas_w - max_x)
    m_top = max(0, min_y)
    m_bottom = max(0, canvas_h - max_y)
    # Clip penalty if element extends off canvas
    clip_pen = (
        max(0, -min_x) + max(0, max_x - canvas_w) + max(0, -min_y) + max(0, max_y - canvas_h)
    ) / max(1.0, float(canvas_w + canvas_h))

    lr_asym = abs(m_left - m_right) / max(1.0, float(canvas_w))
    tb_asym = abs(m_top - m_bottom) / max(1.0, float(canvas_h))
    margin_balance = float(np.clip(1.0 - 1.5 * (0.55 * lr_asym + 0.45 * tb_asym) - 2.0 * clip_pen, 0.0, 1.0))

    # 2. Area-weighted visual balance (allows rule-of-thirds offsets up to ~18%)
    total_area = 0.0
    cx_sum = 0.0
    cy_sum = 0.0
    for l in fg:
        x, y, w, h = l.bounds
        area = max(1.0, float(w * h)) * max(0.2, l.opacity)
        total_area += area
        cx_sum += area * (x + w * 0.5)
        cy_sum += area * (y + h * 0.5)
    com_x = (cx_sum / total_area) / max(1.0, float(canvas_w))
    com_y = (cy_sum / total_area) / max(1.0, float(canvas_h))
    dist_center = float(np.hypot(com_x - 0.5, com_y - 0.5))
    # Gentle plateau for rule-of-thirds compositions (dist <= 0.16)
    excess_dist = max(0.0, dist_center - 0.14)
    visual_balance = float(np.clip(1.0 - 2.4 * excess_dist, 0.0, 1.0))

    # 3. Overlap among distinct foreground layers
    overlap_ratios: list[float] = []
    for i in range(len(fg)):
        for j in range(i + 1, len(fg)):
            inter = _box_intersection_area(fg[i].bounds, fg[j].bounds)
            if inter > 0:
                a_i = max(1, fg[i].bounds[2] * fg[i].bounds[3])
                a_j = max(1, fg[j].bounds[2] * fg[j].bounds[3])
                overlap_ratios.append(inter / min(a_i, a_j))
    max_ov = max(overlap_ratios) if overlap_ratios else 0.0
    overlap_score = float(np.clip(1.0 - 1.3 * max_ov, 0.0, 1.0))

    # 4. Negative space & visual hierarchy
    canvas_area = max(1.0, float(canvas_w * canvas_h))
    fg_union_est = min(1.0, sum(max(0, l.bounds[2] * l.bounds[3]) for l in fg) / canvas_area)
    neg_space = float(np.clip(1.0 - fg_union_est, 0.0, 1.0))
    neg_score = 1.0 if 0.22 <= neg_space <= 0.72 else float(
        np.clip(1.0 - min(abs(neg_space - 0.22), abs(neg_space - 0.72)) * 2.5, 0.25, 1.0)
    )
    subjects = [l for l in fg if roles.get(l.id) == "subject"]
    others = [l for l in fg if roles.get(l.id) in {"text", "decorative"}]
    if subjects and others:
        s_area = max(l.bounds[2] * l.bounds[3] for l in subjects)
        o_area = max(l.bounds[2] * l.bounds[3] for l in others)
        ratio = s_area / max(1.0, float(o_area))
        hier_rel = 1.0 if ratio >= 1.35 else float(np.clip(ratio / 1.35, 0.3, 1.0))
        hierarchy_score = float(0.55 * hier_rel + 0.45 * neg_score)
    else:
        hierarchy_score = neg_score

    # 5. Alignment along shared center-x or left-x axes
    if len(fg) >= 2:
        cxs = [l.bounds[0] + l.bounds[2] * 0.5 for l in fg]
        lxs = [l.bounds[0] for l in fg]
        spread_cx = (max(cxs) - min(cxs)) / max(1.0, float(canvas_w))
        spread_lx = (max(lxs) - min(lxs)) / max(1.0, float(canvas_w))
        alignment_score = float(np.clip(1.0 - 1.8 * min(spread_cx, spread_lx), 0.2, 1.0))
    else:
        # Single foreground element alignment to canvas center or thirds
        cx = (fg[0].bounds[0] + fg[0].bounds[2] * 0.5) / max(1.0, float(canvas_w))
        thirds_err = min(abs(cx - 0.5), abs(cx - 0.333), abs(cx - 0.667))
        alignment_score = float(np.clip(1.0 - 3.0 * thirds_err, 0.3, 1.0))

    comp_score = float(
        np.clip(
            0.24 * margin_balance
            + 0.24 * visual_balance
            + 0.22 * overlap_score
            + 0.15 * hierarchy_score
            + 0.15 * alignment_score,
            0.0,
            1.0,
        )
    )
    return CompositionMetrics(
        margin_balance=round(margin_balance, 4),
        visual_balance=round(visual_balance, 4),
        overlap_score=round(overlap_score, 4),
        hierarchy_score=round(hierarchy_score, 4),
        alignment_score=round(alignment_score, 4),
        negative_space_ratio=round(neg_space, 4),
        composition_score=round(comp_score, 4),
    )


def simulate_layer_transforms(
    layers: list[LayerRecord],
    moves: list[LayerTransformSpec],
) -> list[LayerRecord]:
    """Return simulated LayerRecords after applying geometric transforms to bounds."""
    move_map = {m.layer_id: m for m in moves}
    out: list[LayerRecord] = []
    for layer in layers:
        m = move_map.get(layer.id)
        if m is None or layer.bounds is None:
            out.append(layer)
            continue
        x, y, w, h = layer.bounds
        new_w = max(1, int(round(w * (m.scale_x / 100.0))))
        new_h = max(1, int(round(h * (m.scale_y / 100.0))))
        # PhotoCraft scales around layer center, then translates
        cx = x + w * 0.5 + m.dx
        cy = y + h * 0.5 + m.dy
        new_x = int(round(cx - new_w * 0.5))
        new_y = int(round(cy - new_h * 0.5))
        out.append(replace(layer, bounds=[new_x, new_y, new_w, new_h]))
    return out


def validate_composition_proposal(
    layers: list[LayerRecord],
    moves: list[LayerTransformSpec],
    canvas_w: int,
    canvas_h: int,
    layer_roles: dict[int, str] | None = None,
    *,
    force: bool = False,
) -> tuple[bool, CompositionMetrics, str]:
    """Simulate and validate that a multi-layer move improves balance without overlap/clipping."""
    if not moves:
        orig = compute_composition_metrics(layers, canvas_w, canvas_h, layer_roles)
        return False, orig, "No transforms proposed"

    roles = infer_layer_roles(layers, canvas_w, canvas_h, layer_roles)
    # Never allow moving locked or background layers
    for m in moves:
        if roles.get(m.layer_id) in {"locked", "background", None}:
            orig = compute_composition_metrics(layers, canvas_w, canvas_h, roles)
            return False, orig, f"Blocked move on protected/locked layer {m.layer_id}"

    orig = compute_composition_metrics(layers, canvas_w, canvas_h, roles)
    sim_layers = simulate_layer_transforms(layers, moves)
    proj = compute_composition_metrics(sim_layers, canvas_w, canvas_h, roles)

    # Check margin clipping guard on moved layers
    orig_map = {l.id: l for l in layers}
    sim_map = {l.id: l for l in sim_layers}
    margin_pad = max(8, int(round(min(canvas_w, canvas_h) * 0.03)))
    for m in moves:
        ol = orig_map.get(m.layer_id)
        sl = sim_map.get(m.layer_id)
        if ol and sl and ol.bounds and sl.bounds:
            ox, oy, ow, oh = ol.bounds
            sx, sy, sw, sh = sl.bounds
            if ox >= margin_pad and sx < margin_pad:
                return False, proj, "Move pushes layer into left canvas margin"
            if oy >= margin_pad and sy < margin_pad:
                return False, proj, "Move pushes layer into top canvas margin"
            if ox + ow <= canvas_w - margin_pad and sx + sw > canvas_w - margin_pad:
                return False, proj, "Move pushes layer into right canvas margin"
            if oy + oh <= canvas_h - margin_pad and sy + sh > canvas_h - margin_pad:
                return False, proj, "Move pushes layer into bottom canvas margin"

    if proj.overlap_score < orig.overlap_score - (0.10 if force else 0.015):
        return False, proj, "Move introduces or worsens foreground overlap"

    overlap_fixed = proj.overlap_score >= orig.overlap_score + 0.04 and proj.composition_score >= orig.composition_score - 0.005
    if not force and proj.composition_score < orig.composition_score + 0.008 and not overlap_fixed:
        return False, proj, "Move does not meaningfully improve spatial composition"
    if force and proj.composition_score < orig.composition_score - 0.14:
        return False, proj, "Forced layout relocation caused excessive balance loss"

    return True, proj, "Validated multi-layer composition improvement"


def propose_composition_moves(
    layers: list[LayerRecord],
    canvas_w: int,
    canvas_h: int,
    layer_roles: dict[int, str] | None = None,
    *,
    max_shift_ratio: float = 0.08,
    max_scale_delta: float = 0.08,
    force: bool = False,
) -> list[list[LayerTransformSpec]]:
    """Generate relationship-aware joint multi-layer composition proposals."""
    if force:
        max_shift_ratio = max(max_shift_ratio, 0.24)
        max_scale_delta = max(max_scale_delta, 0.18)
    if max_shift_ratio <= 0.0 and max_scale_delta <= 0.0:
        return []

    roles = infer_layer_roles(layers, canvas_w, canvas_h, layer_roles)
    movable = [
        l for l in layers
        if l.visible and l.bounds is not None and roles.get(l.id) in {"subject", "text", "decorative"}
    ]
    if not movable:
        return []

    max_dx = int(round(canvas_w * max_shift_ratio))
    max_dy = int(round(canvas_h * max_shift_ratio))
    margin_pad = max(12, int(round(min(canvas_w, canvas_h) * 0.05)))
    raw_proposals: list[list[LayerTransformSpec]] = []

    def _clamp_delta(layer: LayerRecord, dx: int, dy: int) -> tuple[int, int]:
        x, y, w, h = layer.bounds
        dx_c = max(-max_dx, min(max_dx, dx))
        dy_c = max(-max_dy, min(max_dy, dy))
        if x + dx_c < margin_pad and x >= margin_pad:
            dx_c = margin_pad - x
        if x + w + dx_c > canvas_w - margin_pad and x + w <= canvas_w - margin_pad:
            dx_c = (canvas_w - margin_pad) - (x + w)
        if y + dy_c < margin_pad and y >= margin_pad:
            dy_c = margin_pad - y
        if y + h + dy_c > canvas_h - margin_pad and y + h <= canvas_h - margin_pad:
            dy_c = (canvas_h - margin_pad) - (y + h)
        return int(dx_c), int(dy_c)

    def _safe_group_delta(group: list[LayerRecord], dx: int, dy: int) -> tuple[int, int]:
        # Clamp shared shift so EVERY member stays safe within margins
        sdx = max(-max_dx, min(max_dx, dx))
        sdy = max(-max_dy, min(max_dy, dy))
        for l in group:
            x, y, w, h = l.bounds
            if x + sdx < margin_pad and x >= margin_pad:
                sdx = max(sdx, margin_pad - x)
            if x + w + sdx > canvas_w - margin_pad and x + w <= canvas_w - margin_pad:
                sdx = min(sdx, (canvas_w - margin_pad) - (x + w))
            if y + sdy < margin_pad and y >= margin_pad:
                sdy = max(sdy, margin_pad - y)
            if y + h + sdy > canvas_h - margin_pad and y + h <= canvas_h - margin_pad:
                sdy = min(sdy, (canvas_h - margin_pad) - (y + h))
        return int(sdx), int(sdy)

    subjects = [l for l in movable if roles.get(l.id) == "subject"]
    anchor = subjects[0] if subjects else movable[0]
    ax, ay, aw, ah = anchor.bounds
    acx, acy = ax + aw * 0.5, ay + ah * 0.5

    # Proposal 1: Joint group centering (shifts all movable layers together, preserving relationships)
    if max_shift_ratio > 0.0:
        min_x = min(l.bounds[0] for l in movable)
        min_y = min(l.bounds[1] for l in movable)
        max_x = max(l.bounds[0] + l.bounds[2] for l in movable)
        max_y = max(l.bounds[1] + l.bounds[3] for l in movable)
        bbox_cx = (min_x + max_x) * 0.5
        bbox_cy = (min_y + max_y) * 0.5
        gdx, gdy = _safe_group_delta(movable, int(round(canvas_w * 0.5 - bbox_cx)), int(round(canvas_h * 0.5 - bbox_cy)))
        if abs(gdx) >= 4 or abs(gdy) >= 4:
            raw_proposals.append(
                [
                    LayerTransformSpec(layer_id=l.id, dx=gdx, dy=gdy, reason="Jointly center composition while preserving spacing")
                    for l in movable[:4]
                ]
            )

    # Proposal 2: Single anchor centering when safe (only passes validation if no overlap ensues)
    if max_shift_ratio > 0.0:
        cdx, cdy = _clamp_delta(anchor, int(round(canvas_w * 0.5 - acx)), int(round(canvas_h * 0.5 - acy)))
        if abs(cdx) >= 4 or abs(cdy) >= 4:
            raw_proposals.append(
                [LayerTransformSpec(layer_id=anchor.id, dx=cdx, dy=cdy, reason="Balance subject focal framing")]
            )

    # Proposal 3: Joint overlap separation + shared focal X alignment
    others = [l for l in movable if l.id != anchor.id]
    if others and max_shift_ratio > 0.0:
        joint_moves: dict[int, tuple[int, int, str]] = {}
        target_x = canvas_w * 0.5 if abs(acx - canvas_w * 0.5) <= max_dx * 1.3 else acx
        anchor_dx, anchor_dy = _clamp_delta(anchor, int(round(target_x - acx)), 0)

        for l in others:
            lx, ly, lw, lh = l.bounds
            lcx, lcy = lx + lw * 0.5, ly + lh * 0.5
            dx_l, dy_l = _clamp_delta(l, int(round(target_x - lcx)), 0)
            inter = _box_intersection_area(anchor.bounds, l.bounds)
            if inter > 0:
                # Separate vertically in opposite directions jointly
                step_sep = max(12, int(round(max_dy * 0.85)))
                if lcy >= acy:
                    _, dy_l = _clamp_delta(l, dx_l, step_sep)
                    _, ady = _clamp_delta(anchor, anchor_dx, -max(8, step_sep // 2))
                else:
                    _, dy_l = _clamp_delta(l, dx_l, -step_sep)
                    _, ady = _clamp_delta(anchor, anchor_dx, max(8, step_sep // 2))
                anchor_dy = ady if abs(ady) > abs(anchor_dy) else anchor_dy
            if abs(dx_l) >= 4 or abs(dy_l) >= 4:
                joint_moves[l.id] = (dx_l, dy_l, "Align & separate foreground hierarchy")

        if abs(anchor_dx) >= 4 or abs(anchor_dy) >= 4:
            joint_moves[anchor.id] = (anchor_dx, anchor_dy, "Balance primary focal subject")

        if joint_moves:
            raw_proposals.append(
                [
                    LayerTransformSpec(layer_id=lid, dx=vals[0], dy=vals[1], reason=vals[2])
                    for lid, vals in list(joint_moves.items())[:4]
                ]
            )

    # Proposal 4: Bounded focal scale boost for small subject + collision guard
    if max_scale_delta > 0.0:
        area_ratio = (aw * ah) / max(1.0, float(canvas_w * canvas_h))
        if area_ratio < 0.22:
            s_pct = round(100.0 * (1.0 + min(max_scale_delta, 0.10)), 1)
            scale_group = [
                LayerTransformSpec(
                    layer_id=anchor.id,
                    scale_x=s_pct,
                    scale_y=s_pct,
                    reason="Strengthen focal subject hierarchy",
                )
            ]
            # Check if scaling up crowds nearby non-anchor elements and nudge them slightly outward
            grow_h = int(round(ah * (s_pct / 100.0 - 1.0) * 0.5)) + 6
            for l in others[:2]:
                lx, ly, lw, lh = l.bounds
                lcy = ly + lh * 0.5
                expanded = [ax - grow_h, ay - grow_h, aw + 2 * grow_h, ah + 2 * grow_h]
                if _box_intersection_area(expanded, l.bounds) > 0:
                    _, ny = _clamp_delta(l, 0, grow_h if lcy >= acy else -grow_h)
                    if abs(ny) >= 4:
                        scale_group.append(LayerTransformSpec(layer_id=l.id, dx=0, dy=ny, reason="Maintain breathing room around scaled subject"))
            raw_proposals.append(scale_group)

    # Proposal 5 (Forced Mode): Asymmetric rule-of-thirds layout rearrangement & counter-balance
    if force and movable:
        rule_dir = -1.0 if acx >= canvas_w * 0.48 else 1.0
        target_ax = canvas_w * (0.37 if rule_dir < 0 else 0.63)
        target_ay = canvas_h * (0.56 if others else 0.48)
        fdx, fdy = _clamp_delta(anchor, int(round(target_ax - acx)), int(round(target_ay - acy)))
        if abs(fdx) + abs(fdy) < max(18, int(min(canvas_w, canvas_h) * 0.06)):
            step_x = int(round(rule_dir * max(24.0, canvas_w * 0.14)))
            step_y = int(round(max(14.0, canvas_h * 0.08)))
            fdx, fdy = _clamp_delta(anchor, step_x, step_y)
        forced_grp: list[LayerTransformSpec] = [
            LayerTransformSpec(
                layer_id=anchor.id,
                dx=fdx,
                dy=fdy,
                scale_x=round(100.0 * (1.0 + min(max_scale_delta, 0.14)), 1),
                scale_y=round(100.0 * (1.0 + min(max_scale_delta, 0.14)), 1),
                reason="Forced dynamic rule-of-thirds focal relocation & scale emphasis",
            )
        ]
        # Counter-balance secondary text/decorative layers away from hero overlap
        opp_x = int(round(-rule_dir * max(16.0, canvas_w * 0.10)))
        for idx_o, l in enumerate(others[:3]):
            lx, ly, lw, lh = l.bounds
            lcy = ly + lh * 0.5
            opp_y = int(round(-max(14.0, canvas_h * 0.07))) if lcy < acy else int(round(max(12.0, canvas_h * 0.06)))
            odx, ody = _clamp_delta(l, opp_x if idx_o == 0 else -opp_x // 2, opp_y)
            if abs(odx) >= 6 or abs(ody) >= 6:
                forced_grp.append(
                    LayerTransformSpec(
                        layer_id=l.id,
                        dx=odx,
                        dy=ody,
                        reason="Counter-balance typography/secondary layer into asymmetric composition",
                    )
                )
        raw_proposals.insert(0, forced_grp)

    # Filter strictly through joint validation and rank by projected composition score
    validated: list[tuple[float, list[LayerTransformSpec]]] = []
    seen_sigs: set[str] = set()
    for grp in raw_proposals:
        sig = "|".join(f"{m.layer_id}:{m.dx}:{m.dy}:{m.scale_x}:{m.scale_y}" for m in grp)
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        ok, proj, _ = validate_composition_proposal(layers, grp, canvas_w, canvas_h, roles, force=force)
        if ok:
            validated.append((proj.composition_score, grp))

    validated.sort(key=lambda item: item[0], reverse=True)
    return [grp for _, grp in validated]
