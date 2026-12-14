"""Structured modification manifest for document safety and reversibility."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in chunks."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class ModificationRecord:
    """Single logged PhotoCraft RPC or engine command."""

    seq: int
    timestamp: str
    method: str
    command: str | None
    params: dict[str, Any]
    ok: bool
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    duration_ms: float = 0.0


@dataclass
class SessionManifest:
    """Audit trail for all operations performed in a DesignQC session."""

    source_path: str | None = None
    source_sha256: str | None = None
    working_copy_path: str | None = None
    photocraft_version: str | None = None
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    records: list[ModificationRecord] = field(default_factory=list)

    def record(
        self,
        method: str,
        params: dict[str, Any],
        ok: bool,
        *,
        command: str | None = None,
        warnings: list[str] | None = None,
        error: str | None = None,
        duration_ms: float = 0.0,
    ) -> ModificationRecord:
        entry = ModificationRecord(
            seq=len(self.records) + 1,
            timestamp=datetime.now(timezone.utc).isoformat(),
            method=method,
            command=command,
            params=params,
            ok=ok,
            warnings=list(warnings or []),
            error=error,
            duration_ms=round(duration_ms, 3),
        )
        self.records.append(entry)
        return entry

    def verify_source_intact(self) -> bool:
        """Return True if the recorded source file still matches its initial SHA-256."""
        if not self.source_path or not self.source_sha256:
            return True
        p = Path(self.source_path)
        return p.exists() and file_sha256(p) == self.source_sha256

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "source_sha256": self.source_sha256,
            "working_copy_path": self.working_copy_path,
            "photocraft_version": self.photocraft_version,
            "created_at": self.created_at,
            "records": [asdict(r) for r in self.records],
        }

    def save(self, out_path: str | Path) -> Path:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target
