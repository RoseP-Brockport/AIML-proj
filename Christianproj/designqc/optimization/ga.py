"""Minimal deterministic genetic algorithm for bounded candidate refinement (P2)."""

from __future__ import annotations

from typing import Callable

import numpy as np

from .candidates import CandidateConfig, OperationSpec
from .evaluator import CandidateEvaluation


def _mutate_op(op: OperationSpec, rng: np.random.Generator) -> OperationSpec:
    p = dict(op.params)
    if op.kind == "adjustment" and op.name == "brightnessContrast":
        if "brightness" in p:
            p["brightness"] = int(np.clip(int(p["brightness"]) + int(rng.integers(-6, 7)), -30, 30))
        if "contrast" in p:
            p["contrast"] = int(np.clip(int(p["contrast"]) + int(rng.integers(-6, 7)), -15, 40))
    elif op.kind == "adjustment" and op.name == "vibrance":
        if "vibrance" in p:
            p["vibrance"] = int(np.clip(int(p["vibrance"]) + int(rng.integers(-8, 9)), -20, 45))
    elif op.kind == "effect" and op.name == "unsharpMask":
        if "amount" in p:
            p["amount"] = int(np.clip(int(p["amount"]) + int(rng.integers(-25, 26)), 15, 240))
        if "radius" in p:
            p["radius"] = round(float(np.clip(float(p["radius"]) + float(rng.uniform(-0.25, 0.25)), 0.5, 2.5)), 2)
    elif op.kind == "opencv_effect" and op.name == "vignette":
        if "strength" in p:
            p["strength"] = round(float(np.clip(float(p["strength"]) + float(rng.uniform(-0.06, 0.06)), 0.10, 0.50)), 2)
    elif op.kind == "opencv_effect" and op.name == "bloomGlow":
        if "intensity" in p:
            p["intensity"] = round(float(np.clip(float(p["intensity"]) + float(rng.uniform(-0.08, 0.08)), 0.15, 0.60)), 2)
    elif op.kind in {"lighting", "procedural", "reuse"}:
        if "intensity" in p:
            p["intensity"] = round(float(np.clip(float(p["intensity"]) + float(rng.uniform(-0.10, 0.12)), 0.30, 1.00)), 2)
    return OperationSpec(op.kind, op.name, p, op.as_layer)


def _crossover_and_mutate(
    parent_a: CandidateConfig,
    parent_b: CandidateConfig,
    rng: np.random.Generator,
    child_idx: int,
    max_ops: int = 3,
) -> CandidateConfig:
    ops_a = list(parent_a.operations)
    ops_b = list(parent_b.operations)
    if ops_a and ops_b:
        cut_a = int(rng.integers(1, len(ops_a) + 1))
        cut_b = int(rng.integers(0, len(ops_b)))
        combined = ops_a[:cut_a] + ops_b[cut_b:]
    else:
        combined = ops_a or ops_b

    # Deduplicate same (kind, name) in one stack and cap at max_ops
    dedup: list[OperationSpec] = []
    seen_names: set[tuple[str, str]] = set()
    for op in combined:
        key = (op.kind, op.name)
        if key in seen_names:
            continue
        seen_names.add(key)
        dedup.append(_mutate_op(op, rng) if rng.random() < 0.75 else op)
        if len(dedup) >= max_ops:
            break

    tier = parent_a.tier if parent_a.tier != "original" else parent_b.tier
    if tier == "original":
        tier = "balanced"
    return CandidateConfig(
        candidate_id=f"ga_{child_idx}",
        label=f"GA Evolved ({parent_a.label.split()[0]})",
        operations=dedup,
        tier=tier,
    )


def run_genetic_search(
    seed_candidates: list[CandidateConfig],
    eval_fn: Callable[[CandidateConfig], CandidateEvaluation],
    *,
    population_size: int = 6,
    generations: int = 2,
    max_ops: int = 3,
    seed: int = 42,
) -> tuple[list[CandidateEvaluation], dict[str, CandidateConfig]]:
    """Run a small, deterministic, elitist genetic algorithm over candidate configs."""
    rng = np.random.default_rng(seed)
    cache: dict[str, CandidateEvaluation] = {}
    cand_map: dict[str, CandidateConfig] = {}

    def _eval_cached(c: CandidateConfig) -> CandidateEvaluation:
        sig = c.signature()
        if sig in cache:
            return cache[sig]
        ev = eval_fn(c)
        cache[sig] = ev
        cand_map[c.candidate_id] = c
        return ev

    # Evaluate initial seed population
    pop_evals: list[tuple[CandidateConfig, CandidateEvaluation]] = []
    for c in seed_candidates:
        ev = _eval_cached(c)
        pop_evals.append((c, ev))

    best_score = max((e.total_score for _, e in pop_evals if not e.rejected), default=-1.0)
    child_counter = 0

    for _gen in range(generations):
        valid = [(c, e) for c, e in pop_evals if not e.rejected and not c.is_original]
        if len(valid) < 2:
            break
        valid.sort(key=lambda pair: pair[1].total_score, reverse=True)
        elites = valid[:2]
        next_pop: list[tuple[CandidateConfig, CandidateEvaluation]] = list(elites)

        while len(next_pop) < population_size:
            # Tournament selection of size 2
            p1 = max(rng.choice(len(valid), size=min(2, len(valid)), replace=False), key=lambda i: valid[int(i)][1].total_score)
            p2 = max(rng.choice(len(valid), size=min(2, len(valid)), replace=False), key=lambda i: valid[int(i)][1].total_score)
            child_counter += 1
            child = _crossover_and_mutate(
                valid[int(p1)][0], valid[int(p2)][0], rng, child_counter, max_ops=max_ops
            )
            ev = _eval_cached(child)
            next_pop.append((child, ev))

        pop_evals = next_pop
        gen_best = max((e.total_score for _, e in pop_evals if not e.rejected), default=-1.0)
        if gen_best <= best_score + 1e-4:
            break
        best_score = gen_best

    all_evals = list(cache.values())
    return all_evals, cand_map
