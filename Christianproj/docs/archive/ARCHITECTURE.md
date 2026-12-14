# DesignQC Studio — Architecture

DesignQC Studio separates the pure NumPy/C neural network (`engine/`), artwork analysis & optimization (`designqc/`), and graphics execution (`designqc/adapters/photocraft/`).

## Directory Layout

- `engine/` — Preserved CSC434 custom CNN engine (`layers.py`, `losses.py`, `optimizer.py`, `c_bridge.py`). Independent of PhotoCraft.
- `designqc/`
  - `adapters/photocraft/` — Persistent `photocraft-cli.exe serve` JSON-lines session client, path/root enforcement, timeouts, cancellation, command logging, and modification manifests.
  - `importers/` — Universal importer & exporter for layered (`.psd`, `.pcraft`) and flattened (`.png`, `.jpg`, `.jpeg`) artwork with EXIF orientation, ICC, transparency preservation, and Mode A/B/C routing.
  - `classifier/` — *(M2)* Patch extraction, synthetic defect dataset generator, and CNN defect scorer.
  - `analysis/` — *(M2–M4)* Conventional CV quality metrics and composition metrics.
  - `effects/` — *(M4)* Curated procedural effects registry.
  - `optimization/` — *(M3–M4)* Candidate generation, hybrid objective `S = wQ*Q + wC*C + wL*L + wP*P - wD*D`, and search.
  - `profiles/` — *(M4)* Artistic style profile configs.
  - `segmentation/` — *(M6)* Experimental alpha/contour layer extraction.
  - `ui/` — *(M5)* Lightweight PySide6 companion UI.
- `tests/` — Pytest regression and mathematical correctness tests.
- `vendor/photocraft/` — Pinned portable PhotoCraft `v0.24.3` (kept strictly on `D:\`, `portable.txt` active).
