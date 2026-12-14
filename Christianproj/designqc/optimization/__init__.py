"""Candidate generation, hybrid aesthetic/technical evaluation, and refinement loop."""

from .candidates import CandidateConfig, OperationSpec, generate_candidates
from .evaluator import CandidateEvaluation, HybridWeights, evaluate_candidate
from .ga import run_genetic_search
from .preferences import PreferenceModel
from .refiner import AlternativePlan, RefinementResult, refine_artwork

__all__ = [
    "AlternativePlan",
    "CandidateConfig",
    "CandidateEvaluation",
    "HybridWeights",
    "OperationSpec",
    "PreferenceModel",
    "RefinementResult",
    "evaluate_candidate",
    "generate_candidates",
    "refine_artwork",
    "run_genetic_search",
]
