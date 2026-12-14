# DesignQC Studio: A Pure-NumPy/C11 Defect-Aware CNN and Non-Destructive Artwork Refinement Pipeline

**CSC 434 Final Project Report** | **Authors:** [MEMBER_1_NAME], [MEMBER_2_NAME] | **Repository:** `[INSERT_GITHUB_URL]`

---

## Abstract

Automated graphic-design quality assurance (QA) and enhancement must balance accurate defect detection against preserving crisp typography and intentional artistic texture, while keeping edits non-destructive. We present **DesignQC Studio**, a local desktop artwork QA and refinement system pairing a zero-framework, pure-NumPy/C11 convolutional neural network (CNN) engine with a persistent headless PhotoCraft v0.24.3 JSON-lines bridge and a PySide6 studio. Our custom engine provides three mathematically equivalent `Conv2D` backends (`naive`, `im2col` + BLAS GEMM, and C11 `conv2d.c`), achieving 1,936.48× single-patch speedup (`im2col`) and 3.83× lower batch-8 Python memory allocation (`conv2d.dll`), with central finite-difference gradient errors < 1e-6. To resolve synthetic-to-real domain shift and spatial-grid overfitting in early v1–v3 models (44,029 parameters, `Flatten(512) -> Linear(512, 64)`), we introduce `defect_cnn_v4_realworld` (87,237 parameters, 464 `BatchNorm2d` buffers, strided convolutions, and `GlobalAvgMaxPool2D`) trained on source-disjoint KADID-10k (I01–I81), supersampled dark/UI typography, and diverse artwork. On held-out benchmarks, `v4_realworld` reaches **95.73%** accuracy on KADID-10k levels 3–5, **94.33%** on dark/UI typography, and **98.33%** on clean typography stress (0.00% JPEG false positives, down from 47.50% in v1), while calibrated abstention (p ≥ 0.55, margin ≥ 0.10, ratio ≥ 0.15) yields **0/12** false corrective operations on clean posters in 68.58–71.33 ms full QA latency.

---

## 1. Introduction

Graphic designers work across flat raster exports (PNG, JPEG) and layered source documents (PSD, `.pcraft`). Conventional one-click "auto-enhance" tools apply global sharpening or contrast blindly—amplifying sensor noise, exaggerating JPEG ringing, darkening margin typography, or stripping intentional film grain. Conversely, deep-learning image quality assessment (IQA) and generative editors typically rely on heavyweight frameworks (PyTorch/TensorFlow) and destructive pixel synthesis that discards editable layer structure.

DesignQC Studio addresses both limitations through two principles: (1) a **transparent zero-framework neural engine** (`engine/`) implementing forward/backward passes, `BatchNorm2d`, `Adam`, and temperature scaling directly in NumPy and a 327-line C11 convolution kernel at interactive CPU latency (< 72 ms per full artwork QA pass); and (2) **non-destructive intent-preserving refinement** combining calibrated defect probabilities, computer-vision (CV) priors, deterministic heuristics, style profiles, and hybrid grid/genetic-algorithm (GA) search executed via PhotoCraft v0.24.3.

---

## 2. Related Work

**No-Reference IQA & Distortion Datasets.** Classical no-reference metrics estimate sharpness via Laplacian variance and additive noise via high-pass filtering such as Immerkaer's fast noise estimator [10]. Large-scale perceptual databases like **KADID-10k** (81 pristine references across 25 distortions and 5 severity levels) [1] enable supervised generalization to real compression and blur artifacts, provided strict reference-ID splitting prevents content leakage across train and test sets.

**Translation-Invariant CNNs & Acceleration.** Early CNNs such as LeNet-5 [2] flatten spatial maps into large dense layers (`Flatten -> Linear`), concentrating parameters in position-sensitive weights that overfit fixed grids. Replacing dense flattening with global pooling [5], stabilizing features via `BatchNorm2d` [3], regularizing with `Dropout` [4] and He initialization [7], and calibrating probabilities via temperature scaling [9] improve cross-domain reliability. On CPU, `im2col` + BLAS GEMM unrolling [6], [12] trades memory for orders-of-magnitude speedups over nested loops.

**Non-Destructive Artwork Editing.** Rather than opaque pixel-level generation, DesignQC executes reversible adjustment and effect layers through PhotoCraft v0.24.3 [11], OpenCV filters [13], and a PySide6 desktop studio [14].

---

## 3. Contribution

### 3.1 Technical Contributions
1. **Pure-NumPy/C11 Neural Engine (`engine/`):** Implemented `Conv2D` (`naive`, `im2col`, C11 `conv2d.c`), `BatchNorm2d`, `MaxPool2D`, `GlobalAvgMaxPool2D`, `Dropout`, `Linear`, `SoftmaxCrossEntropy`, and `Adam`, verified against central finite-difference gradients (< 1e-6).
2. **Translation-Invariant Defect CNN (`v4` / `v4_realworld`):** Replaced the v1–v3 `Flatten(512)->Linear(512,64)` bottleneck with strided convolutions, `BatchNorm2d`, and `GlobalAvgMaxPool2D`, cutting clean-typography JPEG false positives from 47.50% to 0.00% and clean-poster corrective triggers to 0/12.
3. **Source-Disjoint Multi-Domain Data & Aesthetic Priors:** Integrated KADID-10k (I01–I81 57/12/12 split), 2×-supersampled vector artwork (V2), and 80-source dark/UI typography, plus an 8-class `aesthetic_cnn_v1` proof-of-concept blended 70/30 with CV priors.
4. **PhotoCraft Bridge, Optimizer & Studio UI:** Built a persistent `photocraft-cli.exe serve` JSON-lines bridge, 29 curated effects, bounded search + elitist GA optimization, Force Layout Move (PSD and flat subject extraction), and a PyInstaller Windows `.exe`.

### 3.2 Individual Contribution Breakdown
- **[MEMBER_1_NAME]:** Pure-NumPy/C11 CNN engine (`engine/`), `Conv2D` backend optimization and benchmarking, `defect_cnn_v1` through `defect_cnn_v4_realworld` architectures and trainers, KADID-10k/V2/typography/custom-artwork dataset loaders, cross-repo merge (`defect-cnn` into `designqc`), and repository/metrics audit.
- **[MEMBER_2_NAME]:** PhotoCraft v0.24.3 JSON-lines bridge (`designqc/adapters/photocraft/`), PySide6 Studio UI (`designqc/ui/`), 29-effect registry (`designqc/effects/`), hybrid evaluator, bounded search and GA optimizer (`designqc/optimization/`), V3/V4 art direction and Force Layout Move, and PyInstaller `.exe` packaging (`scripts/build_exe.py`).

### 3.3 Mandatory AI Assistance Disclosure
AI coding/research assistants (Claude, Gemini, and Codex agents) assisted with boilerplate scaffolding, unit-test authoring, plotting script drafts, and structured markdown formatting. All outputs were verified, debugged, and revised by the authors through concrete checks:
- **Numerical & Regression Verification:** Ran central finite-difference gradient checks (< 1e-6 relative error in `float64`) across all layers and executed the **96-test `pytest` suite across 22 files**.
- **Fixing Mixed-Config Scoring (`scripts/evaluate_v2_ablation.py`):** Caught and fixed a bug where Methods C/D scored outputs with `clf_v1` and unstyled weights while A/B/E/F used `clf_v2` and style profiles; unified scoring under one evaluator and withheld stale `research_evaluation_v2.json` scores pending the Windows rerun.
- **Fixing Force Layout Move Flat-Image Export Crash (`designqc/ui/app.py`):** Resolved a crash exporting JPEG/PSD after flat-image promotion to `.pcraft` by routing through `use_editable_result` and filtering stale `layer_id` transforms (verified by `test_force_composition_flat_ui_exports_jpeg_and_psd`).
- **Stale Checkpoint & Hygiene Audit:** Verified runtime `DEFAULT_CLASSIFIER_PATH` resolves to `defect_cnn_v4_realworld.npz`, flagged stale `docs/USAGE.md` L9 documentation, verified `conv2d.dll` PE export/disassembly parity with `conv2d.c`, confirmed 0 leaked `/home/Blake/` paths, and flagged the unignored 852 KB `codebase.txt` dump alongside `kadid10k/` and `vendor/`.

---

## 4. Methods

### 4.1 End-to-End DesignQC Studio Pipeline
Fig. 1 summarizes the seven-stage non-destructive pipeline. Flat PNG/JPEG inputs and layered PSD/`.pcraft` documents are EXIF-normalized and SHA-256 hashed before processing.

![DesignQC Studio end-to-end architecture](figures/fig0_system_architecture.png)
*Fig. 1. End-to-end DesignQC Studio pipeline from multi-scale 32×32 patch extraction and dual NumPy/C11 CNN inference through calibrated gating, hybrid/GA search, PhotoCraft v0.24.3 JSON-lines execution, and PySide6 preview/export.*

### 4.2 Pure-NumPy / C11 CNN Engine (`engine/`)
All layers (`Conv2D`, `BatchNorm2d`, `MaxPool2D`, `GlobalAvgMaxPool2D`, `Dropout`, `Linear`, `ReLU`, `Flatten`) operate on `NCHW` `float32` tensors with He initialization (`sqrt(2 / fan_in)`), `SoftmaxCrossEntropy` loss (`1e-12` eps), and `Adam` (`beta1=0.9`, `beta2=0.999`, `eps=1e-8`) [7], [8]. `Conv2D` provides three mathematically equivalent backends: (1) `naive` nested-loop reference; (2) `im2col` + BLAS GEMM (`@`), used as runtime default [6], [12]; and (3) C11 `conv2d.c` (`conv2d.dll` / `conv2d.so`, 327 LOC) via `ctypes` (`conv2d_forward_f32/f64`, `conv2d_backward_f32/f64`), minimizing Python buffer allocations.

### 4.3 Defect CNN Evolution (`v1` → `v4_realworld`)
Fig. 2 contrasts the v1–v3 and v4 topologies across five training generations:
- **v1 / v2 / v3 (`arch="v1"`, 44,029 params, 0 buffers):** Keeps the 32×32 grid across two `Conv2D` layers (3→16, 16→24), applies three `MaxPool2D(2×2)` stages to `(1, 32, 4, 4)`, and flattens to `512 -> 64 -> 5`. `Linear(512, 64)` alone holds **32,832 weights (74.6% of the model)**, tying predictions to fixed 4×4 quadrants and overfitting crisp vector edges.
- **v4 / v4_realworld (`arch="v4"`, 87,237 params, 464 BN buffers):** Uses five `Conv2D + BatchNorm2d + ReLU` stages with strided downsampling (`3->24->32(s=2)->48->64(s=2)->64`) to `(1, 64, 8, 8)`, applies translation-invariant **`GlobalAvgMaxPool2D`** (`concat(Avg, Max) -> (1, 128)`), `Dropout(0.2)`, and `Linear(128 -> 5)` (**645 weights, 0.7%**).

![Defect CNN v1 vs v4 architecture comparison](figures/fig6_v1_vs_v4_architecture.png)
*Fig. 2. Layer comparison of v1/v2/v3 (44,029 params, spatial-grid `Flatten(512) -> Linear(512, 64)` bottleneck) vs. v4/v4_realworld (87,237 params, 464 `BatchNorm2d` buffers, strided convolutions, and `GlobalAvgMaxPool2D`).*

Training progressed from `v1` (synthetic patches, 2,800/600/600), `v2` (warm-started on 2×-supersampled diverse artwork), `v3` (adding KADID-10k levels `{2,3,4,5}`), `v4` (`arch="v4"`, cosine LR `1.5e-3 -> 7.5e-5`, weight decay `1e-4`, D4 dihedral augmentation), to **`v4_realworld`** (KADID-10k levels `{3,4,5}`, V2 artwork, and 80-source dark/UI typography: 8,760 train / 1,860 val / 1,860 test, 18 epochs, 1,035.42 s, `T = 0.9393`).

### 4.4 Multi-Scale Patch QA, Calibration & Aesthetic Priors
`analyze_artwork_quality` selects up to 36 informative 32×32 patches ranked by `edge_energy + 0.5 * std` (filtering flat fills ≤ 4.0 when textured patches exist). When `min(H, W) >= 160` (`multi_scale=True`), 6 half-resolution 32×32 patches are blended as `0.84 * p_native + 0.16 * p_half`. Logits are temperature-scaled (`p = softmax(z / T)`), and a defect label is accepted **only if** `p_defect >= 0.55` and `p_defect - p_clean >= 0.10` (otherwise abstaining to `clean`). Artwork-level corrective operations (`unsharpMask` for blur, `despeckle` for noise/JPEG) trigger **only when** `affected_ratio >= 0.15`. Style classification uses `aesthetic_cnn_v1` (44,224 params, `T = 1.15`, 8 classes, averaging full resize + 68% center crop) blended `0.70 * CNN + 0.30 * CV_prior`, alongside CV Laplacian sharpness, Immerkaer noise [10], JPEG blockiness, RMS contrast, dynamic range, luminance, saturation, and clipping ratios.

### 4.5 Hybrid Objective, Search / GA & PhotoCraft Bridge
Candidates are ranked by a deterministic engineering objective combining CNN/CV technical quality `Q`, visual impact `V`, readability/harmony `C`, composition `L`, preservation `P`, style alignment `A`, and distortion/op cost `D`:

$$S = w_Q Q + w_{V,\text{eff}} V + w_C C + w_L L + w_{P,\text{eff}} P + w_A A - w_D D$$

with default weights `(0.32, 0.22, 0.22, 0.13, 0.23, 0.20, 0.22)` adapted by operating mode (`technical_repair`, `professional_polish`, `creative_redesign`, `experimental_art_direction`) and guarded by L1-change, preservation, halo, technical-regression, and overlap gates. Bounded grid search over 29 curated effects and an optional elitist GA (`pop=6`, `gen=2`, `max_ops=3`) optimize operation stacks executed non-destructively via `photocraft-cli.exe serve` (v0.24.3) with allowlisted path sandboxing and SHA-256 `SessionManifest` logging.

---

## 5. Results

### 5.1 Convolution Backend Speedup & Memory Tradeoff
As shown in Fig. 3 (`models/conv_benchmark.json`), `im2col` + BLAS cuts single 32×32 latency from 2,484.50 ms (`naive`) to **1.283 ms (1,936.48×)**, batch-8 from 19,190.58 ms to **16.377 ms (1,171.8×)**, and 8-patch QA from 18,977.86 ms to **26.397 ms (718.94×)**. `conv2d.dll` runs at 2.846 ms (872.98×) with **0.0** `max_abs_diff` vs. `naive` (vs. 7.230e-06 for `im2col`) while reducing peak Python memory **3.83×** on batch-8 (2,949.15 KB vs. 11,299.02 KB) and **3.84×** on batch-32 (11,781.15 KB vs. 45,193.02 KB).

![Convolution backend benchmark](figures/fig1_conv_benchmark.png)
*Fig. 3. Convolution backend latency, speedup over naive Python, and batch-32 throughput vs. Python memory (`models/conv_benchmark.json`).*

### 5.2 MNIST Sanity Check & Controlled Defect CNN Progression
On MNIST (12,000 train / 2,000 test, `backend="c"`, `Adam`), our 2-conv CNN reached **95.30%** test accuracy in 3 epochs (~7.7 s/epoch). Table I and Fig. 4 track all five defect classifier checkpoints.

| Benchmark / Metric | v1 | v2 | v3 | v4 | v4_realworld |
|---|---:|---:|---:|---:|---:|
| Arch (`Params` / `BN`) | v1 (44,029 / 0) | v1 (44,029 / 0) | v1 (44,029 / 0) | v4 (87,237 / 464) | v4 (87,237 / 464) |
| Training Domains | V1 Synth | V2 Diverse | KADID(2–5)+V2 | KADID(2–5)+V2 | KADID(3–5)+V2+Typo |
| V1 Synth Test (Acc / F1) | 86.50% / 0.8634 | 83.67% / 0.8366 | 86.33% / 0.8626 | 88.17% / 0.8809 | **89.83% / 0.8978** |
| V2 Diverse Test (Acc / F1) | 73.17% / 0.7233 | 84.33% / 0.8401 | 85.83% / 0.8567 | 86.50% / 0.8641 | **88.17% / 0.8813** |
| Real-Style Val (Acc / F1) | 72.60% / 0.7142 | 86.87% / 0.8665 | 86.47% / 0.8630 | 87.67% / 0.8755 | **91.73% / 0.9171** |
| KADID Lvl 2–5 (Acc / F1) | — | 52.81% / 0.4799 | 84.06% / 0.8422 | **85.73% / 0.8593** | — |
| KADID Lvl 3–5 (Acc / F1) | — | — | — | 91.98% / 0.9206 | **95.73% / 0.9576** |
| Typo/UI Test (Acc / F1) | — | — | — | 79.00% / 0.7825 | **94.33% / 0.9428** |
| Typo Clean Stress (120) | 47.50% | 90.83% | 88.33% | 88.33% | **98.33%** (p=0.9310) |
| Typo Clean JPEG FP | 47.50% | 6.67% | 6.67% | 7.50% | **0.00%** |
| Clean Poster QA (12) | 100.0% (22 flg) | — | 91.7% (20 flg) | 100.0% (16 flg) | **50.0%** (7 flg, **0/12 ops**) |
| Calibrated Temp `T` | 1.3439 | 0.9761 | 1.0369 | 0.7867 | 0.9393 |

![Defect CNN progression across benchmarks](figures/fig2_cnn_progression.png)
*Fig. 4. Controlled accuracy progression (a) and false-positive drop (b) across v1–v4_realworld, cutting clean-typography JPEG FP from 47.50% to 0.00%.*

### 5.3 `v4_realworld` Confusion Matrix & Clean-Poster Visual QA
Fig. 5 details normalized confusion matrices and per-class P/R/F1 for `v4_realworld`. On KADID levels 3–5 (n=960, 192/class), `noise` reaches 1.000 precision (0.9895 F1), `pixelated` 0.9870 F1, `blur` 0.9626 F1, `clean` 0.9275 F1, and `jpeg_artifacts` 0.9215 F1; on `typography_ui_test` (n=300), `clean` achieves 96.67% recall (0.9280 F1) and `blur` 100.0% recall (0.9600 F1).

![v4_realworld confusion matrix and per-class F1](figures/fig3_v4_confusion_and_perclass.png)
*Fig. 5. Normalized confusion matrices on KADID-10k levels 3–5 (a) and Typography/UI test (b), with per-class Precision/Recall/F1 (c).*

Fig. 6 compares v1 vs. `v4_realworld` overlays on Clean Poster #98000 and held-out KADID image `I05_21_04`. Across all 12 clean posters (98000–98011), `v4_realworld` raises mean `clean_score` from 0.4104 (v1, 128 patches, 22 flags) and 0.7401 (v4, 29 patches, 16 flags) to **0.8605** (14 patches, 7 flags across 6/12 posters). Every remaining flag has patch ratio 0.042–0.125 (< 0.15 gate), yielding **0/12 false corrective operations**.

![Visual v1 vs v4_realworld poster comparison](figures/fig5_v1_vs_v4_poster_comparison.png)
*Fig. 6. Localized patch-flag overlays comparing `defect_cnn_v1` vs. `defect_cnn_v4_realworld` on Clean Poster #98000 and held-out KADID test image `I05_21_04`.*

### 5.4 End-to-End Pipeline & Art Direction Benchmarks
- **V1 12-Case Refinement (`research_evaluation_12.json`):** Style-aware CNN optimization (Method E) achieved the highest mean hybrid score **0.6815** at 1.348 s mean latency (vs. Original 0.6731, Fixed Filter 0.6795, Heuristic 0.6727, Unstyled CNN 0.6746). Fixed Filter amplified noise on `05_excessive_noise` (0.6808 → 0.6660), while Heuristic and Unstyled CNN stripped intentional grain on `11_artistic_grain_grunge` (0.6327 and 0.6418 vs. 0.7217 for Method E).
- **V3 10-Artwork Art Direction (`research_evaluation_v3.json`):** `creative_redesign` achieved 0.0753 mean L1 shift (vs. 0.0196 for `technical_repair`), **0.6996** mean `V`, and **0.9267** mean `P_content`, with CNN feedback altering **3/10** selections (`01_y2k_aether`, `02_depthcore_abstract`, `08_album_cover_flat`).
- **Mode C Segmentation (`segmentation_evaluation.json`):** Transparent PNG and flat-background 2-object extraction reached `mask_iou = 1.0` and 99.0 dB background PSNR, while complex textured scenes (`border_std = 73.0 > 28.0`) were safely rejected.
- **V2 10-Case Ablation Note:** `scripts/evaluate_v2_ablation.py` is now unified under one evaluator, but `models/research_evaluation_v2.json` holds the prior mixed-config run awaiting its Windows PhotoCraft rerun and is withheld from comparative ranking.

---

## 6. Validation and Testing

### 6.1 Numerical Gradients, Source-Disjoint Splits & Pipeline Ablations
All trainable layers (`Conv2D` across `naive`/`im2col`/`c`, `BatchNorm2d`, `MaxPool2D`, `GlobalAvgMaxPool2D`, `Dropout`, `Linear`, `SoftmaxCrossEntropy`) pass `float64` central finite-difference gradient checks (< 1e-6 relative error). Datasets enforce strict source-ID separation: KADID-10k (I01–I81, `seed=2026`) splits 57/12/12 references (4,560/960/960 patches); V2 splits 112/24/24 sources (2,800/600/600); Typography/UI splits 56/12/12 sources (1,400/300/300). Fig. 7 shows that expanding v1 to 8 classes dropped accuracy to 58.33% (`color_banding` 0.1277 F1 spans > 32 px), while 64×64 patches slowed inference 4.38× (134.22 ms vs. 30.65 ms) at 57.58% accuracy, validating 32×32 5-class patches.

![Patch/class ablation and 12-case Methods A-E ablation](figures/fig4_ablations.png)
*Fig. 7. Patch-size/class-count ablation (a, `cnn_ablation_study.json`) and 12-case Methods A–E end-to-end scores (b, `research_evaluation_12.json`).*

### 6.2 Controlled Linux vs. Windows Inference Latency
On Windows (Ryzen 7 5700X, `im2col`, bs=96), single-run timings recorded 1.7631 ms/sample (v3), 1.6756–1.6848 ms (v4), and 2.3802 ms (`v4_realworld`). Across 10 warmed-up Linux runs (Table II), `v4`/`v4_realworld` run **faster** than `v1`/`v3` (68.58–71.33 ms vs. 79.03–81.36 ms full 24+6 QA) because strided `Conv2D` shrinks `im2col` maps early and drops the 32,768-weight `512->64` dense layer.

| Model (`im2col`) | Linux `ms/sample` (bs=96) | Linux 24+6 Full QA | Linux 36+6 Full QA | Windows `ms/sample` (bs=96) |
|---|---:|---:|---:|---:|
| `defect_cnn_v1` (44k) | 2.5495 ms | 79.03 ms | 113.62 ms | — |
| `defect_cnn_v3` (44k) | 2.7125 ms | 81.36 ms | 116.72 ms | 1.7631 ms |
| `defect_cnn_v4` (87k) | 1.7419–1.8712 ms | 59.14–61.00 ms | 86.64–102.83 ms | 1.6756–1.6848 ms |
| `defect_cnn_v4_realworld` (87k) | 2.0550–2.1825 ms | 68.58–71.33 ms | 89.45–111.98 ms | 2.3802 ms |

### 6.3 Error Analysis & Software Engineering Test Suite
Evaluating all checkpoints on the full 4-level KADID test split (n=960: 192 clean, 190 lvl 2, 195 lvl 3, 187 lvl 4, 196 lvl 5; `docs/ERROR_ANALYSIS.md`) shows `v4_realworld` reaches 89.58% clean recall (vs. 69.79% for `v4`) and 92.82% / 96.79% / 97.96% recall on levels 3 / 4 / 5 (88.02% overall), trading off level-2 recall (62.63% vs. 72.11%). Of the 71 level-2 errors, 52 (73.2%) abstain to `clean` with high mean wrong-class probability (0.7431 vs. 0.1774 true), concentrated in mild Gaussian blur (ID 1, 12.5%), directional motion blur (ID 3, 18.8% vs. 76.6% at lvl 3–5), and sparse impulse noise (ID 13, 25.0%). On the 12 clean posters, the 14 flagged patches (7 flags) stem from 6 low-edge gradient-quantization `pixelated` flags (edge ≤ 12.7) and 8 high-frequency typography `jpeg_artifacts` flags (edge up to 67.9), all remaining ≤ 0.125 < 0.15.

The codebase passes **96 automated tests across 22 files** (3,258 LOC): Group A (2 files, 12 tests: engine gradients, backends, serialization); Group B (4 files, 31 tests: KADID/typography loaders, calibration, `v4_realworld` defaults); Group C (7 files, 26 tests: PhotoCraft I/O, PSD, segmentation, V1 refinement); Group D (6 files, 18 tests: intent gating, joint composition, 29 effects, API reference/preference models); Group E (3 files, 9 tests: V3/V4 art direction, Force Layout Move, JPEG/PSD export).

---

## 7. Discussion

Replacing `Flatten(512) -> Linear(512, 64)` with strided convolutions, `BatchNorm2d`, and `GlobalAvgMaxPool2D` eliminated positional memorization of synthetic quadrants while matching or beating v1/v3 latency. Training on KADID levels `{3,4,5}` plus supersampled dark/UI typography deliberately moved the clean decision boundary away from flagging crisp vector edges (0.00% typography JPEG FP, 0/12 clean-poster ops) at the cost of under-detecting near-JND level-2 distortions.

**Honest Limitations & Future Work:** (1) `aesthetic_cnn_v1` achieved 100% accuracy on 192 held-out synthetic 8-template patches (640 train) and is blended 70/30 with CV priors—it is a proof-of-concept pending training on real art corpora (WikiArt, AVA). (2) `V`, `C`, `L`, `P_content`, and `A` are deterministic engineering heuristics without human Mean Opinion Score (MOS) calibration. (3) `PreferenceModel` and `ReferenceGuidance` are Python-API/test-only without PySide6 UI wiring. (4) Unified `evaluate_v2_ablation.py` scoring awaits final Windows PhotoCraft execution. Future work will incorporate learned perceptual IQA/MOS calibration, WikiArt/AVA aesthetic training, and PySide6 preference controls.

---

## 8. Conclusion

DesignQC Studio demonstrates that a pure-NumPy/C11 CNN engine achieves 1,936× convolution acceleration and < 1e-6 gradient precision while powering non-destructive artwork QA and enhancement. Transitioning from spatially overfitted v1–v3 MLPs to translation-invariant `defect_cnn_v4_realworld` (87,237 params, `GlobalAvgMaxPool2D`, `BatchNorm2d`) trained on source-disjoint KADID-10k and UI typography yields 95.73% KADID levels 3–5 accuracy, 0.00% clean-typography JPEG false positives, and 0/12 false corrective operations on clean posters at 69–71 ms per artwork, seamlessly integrated with PhotoCraft v0.24.3 and PySide6.

---

## 9. Project Management

- **Codebase & LOC (98 core files, 20,540 LOC):** `engine/` (7 files, 1,219 LOC incl. 327-LOC `conv2d.c`), `designqc/` (50 Python files, 12,523 LOC: `optimization/` 2,924, `ui/` 2,521, `classifier/` 2,071, `effects/` 1,076, `analysis/` 879, `adapters/` 853, `planning/` 773, `segmentation/` 604, `importers/` 354, `graphics/` 340, `profiles/` 84 + 9 JSON configs), `tests/` (22 files, 3,258 LOC, 96 tests), and `scripts/` (19 files, 3,540 LOC).
- **Checkpoint Lineage & Hygiene:** `designqc/optimization/refiner.py` resolves `defect_cnn_v4_realworld.npz` (332.8 KB) with fallback `v4 -> v2 -> v1`. `.gitignore` excludes `kadid10k/`, `vendor/` (457 MB), `data/` (19 MB), `*.so`, `.pytest_tmp/`, and `__pycache__/`; our audit flagged an unignored 852 KB `codebase.txt` dump for removal and a stale `defect_cnn_v2.npz` note in `docs/USAGE.md` L9. `scripts/build_native_conv.py` builds `conv2d.so` (Linux) and `conv2d.dll` (Windows PE, verified exports `conv2d_{forward,backward}_{f32,f64}`), and `scripts/build_exe.py` packages `DesignQC-Studio.exe` via PyInstaller.

---

## References

[1] H. Lin, V. Hosu, and D. Saupe, "KADID-10k: A large-scale artificially distorted image quality database," in *Proc. 11th Int. Conf. Quality of Multimedia Experience (QoMEX)*, IEEE, 2019, pp. 1–3.  
[2] Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner, "Gradient-based learning applied to document recognition," *Proc. IEEE*, vol. 86, no. 11, pp. 2278–2324, Nov. 1998.  
[3] S. Ioffe and C. Szegedy, "Batch normalization: Accelerating deep network training by reducing internal covariate shift," in *Proc. Int. Conf. Machine Learning (ICML)*, 2015, pp. 448–456.  
[4] N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, and R. Salakhutdinov, "Dropout: A simple way to prevent neural networks from overfitting," *J. Mach. Learn. Res.*, vol. 15, no. 1, pp. 1929–1958, 2014.  
[5] M. Lin, Q. Chen, and S. Yan, "Network in network," in *Proc. Int. Conf. Learning Representations (ICLR)*, 2014.  
[6] K. Chellapilla, S. Puri, and P. Simard, "High performance convolutional neural networks for document processing," in *Proc. 10th Int. Workshop Frontiers in Handwriting Recognition (IWFHR)*, 2006.  
[7] K. He, X. Zhang, S. Ren, and J. Sun, "Delving deep into rectifiers: Surpassing human-level performance on ImageNet classification," in *Proc. IEEE Int. Conf. Computer Vision (ICCV)*, 2015, pp. 1026–1034.  
[8] D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," in *Proc. Int. Conf. Learning Representations (ICLR)*, 2015.  
[9] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. Int. Conf. Machine Learning (ICML)*, 2017, pp. 1321–1330.  
[10] J. Immerkaer, "Fast noise variance estimation," *Comput. Vis. Image Underst.*, vol. 64, no. 2, pp. 300–302, Sept. 1996.  
[11] ArtCraft Team and PhotoCraft Contributors, "PhotoCraft v0.24.3," GitHub, 2026. [Online]. Available: https://github.com/storytold/photocraft  
[12] C. R. Harris et al., "Array programming with NumPy," *Nature*, vol. 585, pp. 357–362, Sept. 2020.  
[13] G. Bradski, "The OpenCV library," *Dr. Dobb's J. Software Tools*, vol. 25, no. 11, pp. 120–123, 2000.  
[14] The Qt Company, "Qt for Python (PySide6)," 2025. [Online]. Available: https://doc.qt.io/qtforpython-6/

---

## Appendix

### (1) GitHub Repository Link
- **DesignQC Studio Repository:** `[INSERT_GITHUB_URL]`

### (2) Dataset Links
- **KADID-10k Database (Official):** https://database.mmsp-kn.de/kadid-10k-database.html (81 reference images I01–I81, distortions {1,2,3,10,11,12,13,14,21}; loader in `designqc/classifier/kadid.py`)
- **MNIST Sanity Benchmark:** https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz (`scripts/train_mnist_demo.py`)
- **Synthetic, Typography/UI & Custom Dataset Scripts (In-Repo):** `designqc/classifier/dataset.py`, `designqc/classifier/custom_artwork.py`, `designqc/classifier/aesthetic.py`

### (3) Reference Source Code Links
- **PhotoCraft v0.24.3 (MIT OR Apache-2.0):** https://github.com/storytold/photocraft | https://getartcraft.com/apps/photocraft (bridge: `designqc/adapters/photocraft/client.py`)
- **Upstream Libraries:** NumPy (https://numpy.org), OpenCV (https://opencv.org), SciPy (https://scipy.org), Pillow (https://python-pillow.org), PySide6 (https://doc.qt.io/qtforpython-6/)
- **Core DesignQC Modules (In-Repo):** `engine/layers.py`, `engine/native/conv2d.c`, `engine/c_bridge.py`, `designqc/classifier/model.py`, `designqc/classifier/analyzer.py`, `designqc/optimization/evaluator.py`, `designqc/optimization/refiner.py`, `designqc/optimization/ga.py`, `designqc/effects/registry.py`, `designqc/ui/app.py`
