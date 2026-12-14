# Defect CNN — Project Handoff

**Location:** `/home/Blake/src/AIML-Proj/defect-cnn`  
**Context:** Standalone custom NumPy/C convolutional neural network engine and 5-class artwork defect classifier (`clean`, `blur`, `pixelated`, `jpeg_artifacts`, `noise`), extracted from `DesignQC-Project` so ML model research, dataset curation, and training can proceed independently of UI or external graphics apps.

---

## 1. Repository Layout

| Path | Role |
|---|---|
| `engine/` | Pure NumPy + C neural network framework (zero external ML frameworks) |
| `engine/layers.py` | `Layer`, `Sequential`, `Linear`, `ReLU`, `Conv2D` (`auto`/`naive`/`im2col`/`c`), `MaxPool2D`, `Flatten` |
| `engine/losses.py` | `SoftmaxCrossEntropy` |
| `engine/optimizer.py` | `SGD` (with momentum), `Adam` |
| `engine/serialization.py` | `save_checkpoint`, `load_checkpoint` (`.npz` tensors + `__metadata_json__`) |
| `engine/c_bridge.py` | Cross-platform `ctypes` loader (`conv2d.so` on Linux, `conv2d.dylib` on macOS, `conv2d.dll` on Windows) |
| `engine/native/conv2d.c` | C11 forward/backward `Conv2D` implementation (`f32` and `f64`); compiled to `engine/native/conv2d.so` |
| `defect_cnn/model.py` | `DEFECT_CLASSES`, `CLASS_TO_IDX`, `build_defect_cnn`, `DefectClassifierModel`, `softmax` (NumPy + `engine` only) |
| `defect_cnn/dataset.py` | Zero-leakage source-split synthetic dataset generators (`generate_defect_dataset`, `generate_v2_defect_dataset`, `generate_real_style_validation_set`) |
| `defect_cnn/metrics.py` | Deterministic CV metrics (`compute_cv_metrics`: Laplacian variance, Immerkaer noise, 8×8 JPEG blockiness, RMS contrast, dynamic range, clipping) |
| `defect_cnn/analyzer.py` | Patch selection, optional multi-scale scoring (`analyze_artwork_quality`), and heatmap rendering (`render_defect_heatmap`) |
| `scripts/build_native_conv.py` | Cross-platform builder (`gcc`/`clang`/`cc` on POSIX, MSVC on Windows) |
| `scripts/train_defect_classifier.py` | Trains `models/defect_cnn_v1.npz` from scratch + temperature calibration |
| `scripts/train_defect_classifier_v2.py` | Fine-tunes `models/defect_cnn_v2.npz` from `v1` on diverse/typography data + 4-way benchmark |
| `scripts/evaluate_cnn_ablation.py` | Compares `32x32` 5-class vs `32x32` 8-class vs `64x64` 5-class |
| `scripts/benchmark_conv.py` | Benchmarks `naive` vs `im2col` vs `c` latency, memory, and numerical diff |
| `models/` | Pretrained `.npz` checkpoints (`defect_cnn_v1.npz`, `defect_cnn_v2.npz`) and JSON benchmark/eval reports |
| `data/synthetic_defects/` | Cached `defect_patches_32.npz` (`2,800` train / `600` val / `600` test) + `defect_patches_meta.json` |
| `tests/` | `test_grad_check.py`, `test_conv_engine.py`, `test_defect_model.py`, `test_defect_qa.py` |

---

## 2. Current Model Architecture & Inference Pipeline

- **CNN Architecture (`defect_cnn/model.py`, `44,029` total parameters):**
  - Input: `(N, 3, 32, 32)` RGB normalized to `[0, 1]` (`float32`).
  - `Conv2D(3 -> 16, k=3, pad=1)` → `ReLU` *(16 × 32 × 32; preserves 1px edges & 8×8 JPEG blocks)*
  - `Conv2D(16 -> 24, k=3, pad=1)` → `ReLU` → `MaxPool2D(2, stride=2)` *(24 × 16 × 16)*
  - `Conv2D(24 -> 32, k=3, pad=1)` → `ReLU` → `MaxPool2D(2, stride=2)` → `MaxPool2D(2, stride=2)` *(32 × 4 × 4)*
  - `Flatten` *(512)* → `Linear(512 -> 64)` → `ReLU` → `Linear(64 -> 5)`
- **Calibration:** Post-hoc temperature scaling on validation NLL (`T = 1.3439` in `v1`, `T = 0.9761` in `v2`).
- **Patch Inference (`defect_cnn/analyzer.py`):**
  - Selects up to `36` informative `32×32` patches ranked by `mean(|Laplacian|) + 0.5 * std(gray)` (filtering flat solid regions when textured patches exist).
  - When `multi_scale=True` and `min(H, W) >= 160`, scores an additional `6` patches at half resolution and blends `clean_score = 0.84 * native + 0.16 * half_scale`.

---

## 3. Baseline Benchmarks (Recorded in `models/`)

### 3.1 Defect Classifier `v1` vs `v2` (`models/defect_cnn_v2_metrics.json`)

| Benchmark | `defect_cnn_v1` | `defect_cnn_v2` | Notes |
|---|---|---|---|
| `v2_diverse_test` (600 patches) | `73.17%` | **`84.33%`** | Source-split diverse synthetic artwork |
| `disjoint_real_style_val` (1,500 patches) | `72.60%` | **`86.87%`** | Macro F1 `0.7142 -> 0.8665` |
| `typography_clean_stress` (120 patches) | `47.50%` (`JPEG_FP=47.5%`) | **`90.83%`** (`JPEG_FP=6.7%`) | Crisp anti-aliased text false positives |
| `v1_synthetic_test` (600 patches) | **`86.50%`** | `83.67%` | Original geometric synthetic split |

### 3.2 Patch Size & Class Count Ablation (`models/cnn_ablation_study.json`)
- `32x32_5class_v1`: `86.50%` test acc (`30.65 ms` batch-16 inference)
- `32x32_8class` (+ `oversharpened`, `color_banding`, `weak_contrast`): `58.33%` test acc (`color_banding` F1 `0.1277` because banding spans larger spatial scales than `32×32`)
- `64x64_5class`: `57.58%` test acc (`134.22 ms` batch-16 inference on `735` train samples)

### 3.3 Convolution Backend Benchmark (`models/conv_benchmark.json`)
- Single `32×32` patch: `naive = 2484.50 ms` | `im2col = 1.283 ms` (`1936.5x`, `1175 KB` peak Python mem) | `c = 2.846 ms` (`873.0x`, `373 KB` peak mem, `0.0` drift vs `naive`).
- `Conv2D(backend="auto")` defaults to `"im2col"`.

---

## 4. Current Environment & Test Status

Checked on Linux (`Python 3.14.9`, `gcc`/`clang` installed):
- `engine/native/conv2d.so` is compiled and working.
- **Passing right now (`11/11` in `2.11s`):**
  ```bash
  pytest tests/test_grad_check.py tests/test_conv_engine.py tests/test_defect_model.py
  ```
  Covers finite-difference gradient checks across `naive`/`im2col`/`c`, backend numerical parity, `MaxPool2D` non-divisible gradients, `Adam` + `.npz` roundtrip, and `defect_cnn_v1.npz` / `defect_cnn_v2.npz` inference parity.
- **Blocked by missing Python packages in system Python:**
  - `pytest tests/test_defect_qa.py` fails collection with `ModuleNotFoundError: No module named 'PIL'` (needs `pillow` and `opencv-python` installed in a virtualenv; `scipy` is optional—training scripts fall back to pure-NumPy golden-section search).

---

## 5. Known Gaps & Recommended Next Steps

1. **Create a virtualenv & install dependencies:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -e ".[dev]"
   pytest
   ```
2. **Replace/augment synthetic training data with real datasets** *(biggest leverage)*:
   - **Clean graphic-design masters** (apply controlled degradations split strictly by `source_id`): `cyberagent/crello` (23k+ graphic templates), `PosterCraft/Poster100K`, `creative-graphic-design/POSTAPosterArt`, and `DIV2K` (photos/textures).
   - **Real & benchmark distortion datasets**: `KADID-10k` (25 distortion types × 5 levels), `RealBlur` (`rimchang/RealBlur` for motion/defocus blur), `SIDD` (real sensor noise), and `KonIQ-10k` (authentic in-the-wild test/calibration set).
3. **Model & engine upgrades to explore:**
   - Add data augmentation (flips, 90° rotations, brightness/contrast jitter) and regularization (weight decay, `Dropout`, `BatchNorm2d`, cosine/step LR schedule in `engine/`).
   - Address `32×32` spatial limitations (e.g., global/multi-scale feature fusion or residual blocks) and consider multi-label outputs (`BCEWithLogits`) if training on real images with co-occurring blur + JPEG compression.
   - Measure `v1`/`v2` accuracy on real-world benchmarks before and after each change, then sync improved `.npz` checkpoints back to `../DesignQC-Project/models/` if desired.
