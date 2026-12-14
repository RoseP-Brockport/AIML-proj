# Defect CNN (Standalone)

Extracted from `DesignQC-Project` so the custom CNN engine, defect datasets, training scripts, and quality analyzer can be developed and optimized independently of the PySide6 UI and PhotoCraft runtime.

## Layout

- `engine/` — Pure NumPy + native C neural network framework (`layers.py`, `losses.py`, `optimizer.py`, `serialization.py`, `c_bridge.py`, `native/conv2d.c`). Supports `"naive"`, `"im2col"`, and `"c"` (`conv2d.so` / `.dll` / `.dylib`) convolution backends.
- `defect_cnn/`
  - `model.py` — `build_defect_cnn`, `DefectClassifierModel`, `softmax`.
  - `dataset.py` — 5-class (`clean`, `blur`, `pixelated`, `jpeg_artifacts`, `noise`) source-split patch dataset generators.
  - `metrics.py` — Deterministic CV technical metrics (`compute_cv_metrics`).
  - `analyzer.py` — Patch-based & multi-scale inference (`analyze_artwork_quality`, `render_defect_heatmap`).
- `scripts/`
  - `build_native_conv.py` — Compiles `engine/native/conv2d.c` into `.so` (Linux), `.dylib` (macOS), or `.dll` (Windows).
  - `train_defect_classifier.py` — Trains `models/defect_cnn_v1.npz` from scratch + temperature calibration.
  - `train_defect_classifier_v2.py` — Fine-tunes `models/defect_cnn_v2.npz` on diverse artwork & typography.
  - `evaluate_cnn_ablation.py` — 32x32 vs 64x64 and 5-class vs 8-class ablation study.
  - `benchmark_conv.py` — Benchmarks `naive` vs `im2col` vs `c`.
- `models/` — Pretrained `.npz` checkpoints and JSON evaluation metrics (checkpoint format is 100% compatible with `DesignQC-Project/models/`).
- `data/synthetic_defects/` — Cached 32x32 synthetic patch split (`defect_patches_32.npz`).
- `tests/` — Engine gradient checks, C-backend parity, model tests, and defect QA tests.

## Quick Start

```bash
# Build native C library (Linux/macOS/Windows)
python scripts/build_native_conv.py

# Run pure-NumPy + native C engine & checkpoint tests
pytest tests/test_grad_check.py tests/test_conv_engine.py tests/test_defect_model.py

# Run full suite (requires pillow and opencv-python)
pytest
```

To sync an improved checkpoint back into the full app:
```bash
cp models/defect_cnn_v2.npz ../DesignQC-Project/models/defect_cnn_v2.npz
```
