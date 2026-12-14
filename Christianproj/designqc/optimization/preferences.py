"""Lightweight local pairwise preference learning for HybridWeights calibration."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .evaluator import CandidateEvaluation, HybridWeights


@dataclass
class PreferenceModel:
    """Stores bounded weight offsets learned from local A/B user pairwise choices."""

    delta_wQ: float = 0.0
    delta_wC: float = 0.0
    delta_wL: float = 0.0
    delta_wP: float = 0.0
    delta_wA: float = 0.0
    num_feedback: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)

    def record_pairwise(
        self,
        preferred: CandidateEvaluation,
        other: CandidateEvaluation,
        *,
        lr: float = 0.03,
        max_delta: float = 0.08,
    ) -> None:
        """Update bounded weight deltas toward features higher on ``preferred`` than ``other``."""
        dQ = float(preferred.Q - other.Q)
        dC = float(preferred.C - other.C)
        dL = float(preferred.L - other.L)
        dP = float(preferred.P - other.P)
        dA = float(preferred.A - other.A)

        self.delta_wQ = float(np.clip(self.delta_wQ + lr * dQ, -max_delta, max_delta))
        self.delta_wC = float(np.clip(self.delta_wC + lr * dC, -max_delta, max_delta))
        self.delta_wL = float(np.clip(self.delta_wL + lr * dL, -max_delta, max_delta))
        self.delta_wP = float(np.clip(self.delta_wP + lr * dP, -max_delta, max_delta))
        self.delta_wA = float(np.clip(self.delta_wA + lr * dA, -max_delta, max_delta))
        self.num_feedback += 1
        self.history.append(
            {
                "preferred_id": preferred.candidate_id,
                "other_id": other.candidate_id,
                "deltas": [round(dQ, 3), round(dC, 3), round(dL, 3), round(dP, 3), round(dA, 3)],
            }
        )

    def adapt_weights(self, base: HybridWeights | None = None) -> HybridWeights:
        """Return safely clamped HybridWeights combining ``base`` with learned user deltas."""
        b = base or HybridWeights()
        return HybridWeights(
            wQ=round(float(np.clip(b.wQ + self.delta_wQ, 0.18, 0.50)), 4),
            wC=round(float(np.clip(b.wC + self.delta_wC, 0.12, 0.40)), 4),
            wL=round(float(np.clip(b.wL + self.delta_wL, 0.08, 0.30)), 4),
            wP=round(float(np.clip(b.wP + self.delta_wP, 0.15, 0.42)), 4),
            wD=b.wD,
            wA=round(float(np.clip(getattr(b, "wA", 0.20) + self.delta_wA, 0.10, 0.38)), 4),
        )

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> PreferenceModel:
        p = Path(path)
        if not p.is_file():
            return cls()
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls(
            delta_wQ=float(data.get("delta_wQ", 0.0)),
            delta_wC=float(data.get("delta_wC", 0.0)),
            delta_wL=float(data.get("delta_wL", 0.0)),
            delta_wP=float(data.get("delta_wP", 0.0)),
            delta_wA=float(data.get("delta_wA", 0.0)),
            num_feedback=int(data.get("num_feedback", 0)),
            history=list(data.get("history", [])),
        )
