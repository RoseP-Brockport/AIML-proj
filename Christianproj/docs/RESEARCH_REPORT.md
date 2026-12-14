# DesignQC Studio — Research & Technical Evaluation Report

## 1. Research Question

> *Can a lightweight custom convolutional neural network guide automated graphic design refinement using conventional graphics processing and computational optimization while preserving original artistic intent?*

DesignQC Studio investigates this on a local CPU workstation (`Windows 11`, `AMD Ryzen 7 5700X`, `16 GB RAM`) by coupling the custom CSC434 NumPy/C CNN engine (`engine/`) with PhotoCraft `v0.24.3` headless automation (`photocraft-cli.exe serve`) and mathematical design heuristics.

---

## 2. Convolution Backend Optimization Research

We preserved three mathematically equivalent `Conv2D` implementations (`max_abs_diff <= 3.81e-05` in `float32`, and `< 1e-6` relative finite-difference gradient error in `float64` across all 3 backends) in [engine/layers.py](../engine/layers.py) and [engine/native/conv2d.c](../engine/native/conv2d.c):

| Workload | Naive Python | `im2col` + BLAS GEMM | Native C DLL (`cl /O2`) |
|---|---|---|---|
| Single `32×32` patch (`mean_ms`) | `2484.50 ms` (`1.0×`) | **`1.283 ms` (`1936.5×`)** | `2.846 ms` (`873.0×`) |
| Single `32×32` peak Python mem | `370.69 KB` | `1175.02 KB` | **`373.15 KB`** |
| Batch `8 × 32×32` (`mean_ms`) | `19190.58 ms` (`1.0×`) | **`16.377 ms` (`1171.8×`)** | `21.588 ms` (`889.0×`) |
| Batch `8` peak Python mem | — | `11299.02 KB` | **`2949.15 KB` (`3.8×` lower)** |
| Artwork QA (`8` patches) | `18977.86 ms` (`1.0×`) | **`26.397 ms` (`718.9×`)** | `32.103 ms` (`591.2×`) |
| Batch `32 × 32×32` (`patches/s`) | — | **`502.12 /s`** (`44.1 MB` peak) | `378.62 /s` (`11.5 MB` peak) |

**Key finding**: Multi-threaded NumPy BLAS GEMM over `im2col` delivers the highest throughput (`~1,936×` over naive Python on single patches), while the single-threaded native C DLL reduces peak Python buffer allocation by **`3.1–3.8×`** with `0.0` numerical drift vs. naive accumulation. Normal DesignQC inference uses `"im2col"` (`auto` default), retaining `"naive"` and `"c"` for academic comparison ([models/conv_benchmark.json](../models/conv_benchmark.json)).

![Convolution Benchmark Comparison](figures/conv_benchmark_comparison.png)

---

## 3. Custom CNN Defect Classifier & Ablations

### 3.1 MNIST Sanity Validation
- Custom 2-conv CNN (`backend="c"`, `Adam`, `12,000` train / `2,000` test) reached **`95.30%`** test accuracy in 3 epochs (`~7.7 s/epoch`) ([scripts/train_mnist_demo.py](../scripts/train_mnist_demo.py)).

### 3.2 Synthetic Defect Classifier (`defect_cnn_v1`)
- **Zero-leakage split by source artwork ID**: `2,800` train / `600` val / `600` test (`32×32` RGB patches across 5 classes), validation temperature calibration `T = 1.344` ([models/defect_cnn_v1_metrics.json](../models/defect_cnn_v1_metrics.json)).
- **Held-out test accuracy**: **`86.50%`**.

| Class | Precision | Recall | F1 | False Positive Rate | Support |
|---|---|---|---|---|---|
| `clean` | `0.7265` | `0.7083` | `0.7173` | `0.0667` | 120 |
| `blur` | `0.9084` | `0.9917` | `0.9482` | `0.0250` | 120 |
| `pixelated` | `0.7304` | `0.7000` | `0.7149` | `0.0646` | 120 |
| `jpeg_artifacts` | `0.9487` | `0.9250` | `0.9367` | `0.0125` | 120 |
| `noise` | `1.0000` | `1.0000` | `1.0000` | `0.0000` | 120 |

![CNN Confusion Matrix and F1](figures/cnn_confusion_and_f1.png)

### 3.3 Patch Resolution & Class Count Ablation
From [models/cnn_ablation_study.json](../models/cnn_ablation_study.json):
- **`32×32` 5-class (`v1`)**: `86.50%` test accuracy, `30.65 ms` batch-16 inference.
- **`32×32` 8-class** (adding `oversharpened`, `color_banding`, `weak_contrast`): `58.33%` test accuracy (`35.70 ms`). While `oversharpened` (`0.849` F1) and `weak_contrast` (`0.844` F1) separated cleanly, `color_banding` (`0.128` F1) spanned wider spatial scales than `32×32` patches can reliably capture.
- **`64×64` 5-class** (8 epochs, `735` train patches): `57.58%` test accuracy, `134.22 ms` batch-16 inference (`4.38×` slower than `32×32`).

![CNN Variant Ablation](figures/cnn_variant_ablation.png)

### 3.4 Artistic Intent Edge Cases
When evaluated on stylized synthetic samples, `defect_cnn_v1` predicted `intentional_film_grain -> noise` (`0.9991`), `intentional_pixel_art -> pixelated` (`0.9893`), and `intentional_soft_glow -> blur` (`0.8778`). This confirms that a compact defect CNN detects low-level visual signals only; **style profiles** (e.g., `grunge_experimental` tolerating `noise`/`blur`) are essential to preserve artistic intent.

---

## 4. Methods A–E End-to-End Refinement Ablation

Evaluated on a 12-case held-out suite ([scripts/evaluate_research_extended.py](../scripts/evaluate_research_extended.py), [models/research_evaluation_12.json](../models/research_evaluation_12.json)) covering blurry posters, underexposed/weak-contrast graphics, additive noise, heavy JPEG compression (`q=14`, `q=22`), transparent RGBA badges, clean masters, intentional grain, and a layered `.psd`:

| Method | Mean Hybrid Score `S` | Behavior Summary |
|---|---|---|
| **A. Original** | `0.6731` | Unmodified baseline |
| **B. Fixed Filter** | `0.6795` | Blind `brightnessContrast + unsharpMask` amplified noise on `05_excessive_noise` (`14.88 -> 23.14`, score `0.6808 -> 0.6660`) and degraded `06_jpeg_q14` / `07_jpeg_q22` |
| **C. Heuristic-Only (No CNN)** | `0.6727` | Applied `despeckle` on `11_artistic_grain_grunge`, dropping score `0.7200 -> 0.6327` |
| **D. CNN-Guided (Unstyled)** | `0.6746` | Correctly kept `Original` on `05_excessive_noise` (`0.6808`) and fixed JPEG artifacts (`0.6774`), but stripped intentional grain on `11_artistic_grain_grunge` (`0.6418`) |
| **E. Style-Aware CNN-Guided** | **`0.6815`** | Highest mean score at **`1.348 s`** mean latency; kept `Original` on clean masters (`09`, `10`) and `05_excessive_noise`, fixed blur/JPEG/tone, and respected grain under `grunge_experimental` (`0.7217`) |

![Methods A-E Comparison](figures/ablation_methods_ae.png)

### Honest Limitations & Unsuccessful Cases Observed
1. **Heuristic `Q` vs. Human Preference on Clean Masters**: On `09_clean_master_preserve` and `10_clean_master_pro`, `B_fixed_filter` scored slightly higher numerically (`0.8655` vs. `0.8521`) because edge sharpening inflated Laplacian variance (`798 -> 1679`). `E_style_aware_cnn` properly resisted unnecessary sharpening under `preserve_original` and `clean_professional` (`kept_original = True`).
2. **Independent Layer Move Interference (`12_layered_poster`)**: On `12_layered_poster`, `comp_bal_0` shifted only the subject layer toward center, causing `comp_after` (`0.6098`) to dip below `comp_before` (`0.6596`) due to secondary-badge proximity. Coordinating joint multi-layer moves or stronger overlap rejection is a clear next improvement.
3. **Blind A/B Evaluation Assets**: 12 randomized Left/Right comparison strips were exported to [comparison strips and pairing key](../examples/research_ab_pairs/) for manual blind preference scoring (heuristic scores are engineering proxies, not validated measures of human aesthetics).

---

## 5. Experimental Layer Extraction Evaluation (Mode C)

From [models/segmentation_evaluation.json](../models/segmentation_evaluation.json):
- **Transparent PNG (`2` separated objects)**: `detected_objects = 2`, `mask_iou = 1.0`, `reposition_safe = True`.
- **Flat-background poster (`2` objects)**: `detected_objects = 2`, `mask_iou = 1.0`, `bg_reconstruction_psnr_db = 99.0 dB`, `reposition_safe = True`.
- **Complex textured scene**: `reposition_safe = False`, `background_recoverable = False` (safely rejected with `border_std = 73.0 > 28.0`).

---

## 6. DesignQC Studio V2 Evaluation (M1–M7 Improvements)

### 6.1 `defect_cnn_v2` Real-Style Generalization (CSC434 Engine Preserved)
Warm-started fine-tuning from `defect_cnn_v1.npz` (using CSC434 `Sequential` + `Conv2D` + `Adam`, `160` source-split procedural artworks rendered at `2x` vector supersampling, strict source-ID separation) in [scripts/train_defect_classifier_v2.py](../scripts/train_defect_classifier_v2.py) and [models/defect_cnn_v2_metrics.json](../models/defect_cnn_v2_metrics.json):

| Benchmark | `defect_cnn_v1` | `defect_cnn_v2` | Delta (percentage points) |
|---|---|---|---|
| V1 Synthetic Held-Out Test | `86.50%` | `83.67%` | `-2.83` |
| V2 Diverse Source-Split Test | `73.17%` | **`84.33%`** | **`+11.16`** |
| Disjoint Generated Real-Style Validation (60 sources) | `72.60%` | **`86.87%`** | **`+14.27`** |
| Crisp Typography Clean Accuracy (`120` patches) | `47.50%` (`JPEG_FP=47.5%`) | **`90.83%` (`JPEG_FP=6.7%`)** | **`+43.33`** |

### 6.2 V2 End-to-End Ablation Across 10 Artwork Categories

The existing artifact records six methods across 10 artwork categories. These means describe the historical run with mixed scoring configurations. [V2 evaluation artifact](../models/research_evaluation_v2.json)

| Method | Aggregate field | Recorded mean hybrid score |
|---|---|---:|
| A. Original | `mean_A_orig` | `0.8073` |
| B. Fixed filter | `mean_B_fixed` | `0.8269` |
| C. Heuristic-only | `mean_C_heur` | `0.9027` |
| D. V1 CNN (unstyled) | `mean_D_v1` | `0.8213` |
| E. V2 full search | `mean_E_v2_search` | `0.8928` |
| F. V2 genetic algorithm | `mean_F_v2_ga` | `0.8962` |

**Scoring mismatch.** Methods C and D reported internal scores using `clf_v1` and default weights without a style profile. C used `use_cnn=False`, while D used `use_cnn=True`. A, B, E, and F used `clf_v2` and the case's style profile. A and B were scored on rendered images directly, while E and F also reported internal optimizer scores. Method C's `0.9027` therefore cannot establish a performance ranking across methods.

**Correction and rerun status.** The updated script preserves each method's candidate-selection settings and scores the six outputs with one evaluator. It uses `clf_v2` with `use_cnn=True`, the case's style profile and weights, a fixed `balanced` tier, and the `professional_polish` operating mode. The Windows PhotoCraft rerun is pending, so the saved JSON still contains the historical mixed scores. [V2 evaluation script](../scripts/evaluate_v2_ablation.py)

- **Method E latency and diversity** averaged `1.107 s` per artwork and `0.0283` mean adjacent normalized L1 distance across alternatives.
- **Case-level observations** from the saved run include blocked vignetting on `02_typography` (border luma `40.9 → 35.8`) and suppression of `despeckle` on `05_grunge_grain`. On `10_overlapping_psd`, composition improved from `0.6717` to `0.8315`, with a final overlap score of `1.00` and unchanged border luma of `255.0`. [Before/after showcase](../examples/v2_before_after_showcase.png)

---

## 7. DesignQC Studio V3 — Creative Art Direction & Visual Transformation Evaluation

To test non-generative creative transformation beyond global color/sharpening presets, we evaluated the V3 Art Direction pipeline ([scripts/evaluate_v3_visual_suite.py](../scripts/evaluate_v3_visual_suite.py), [models/research_evaluation_v3.json](../models/research_evaluation_v3.json)) across **10 diverse artworks** (`01_y2k_aether`, `02_depthcore_abstract`, `03_genx_softclub`, `04_grunge_album`, `05_minimalist_poster`, `06_typography_heavy`, `07_layered_design.pcraft`, `08_album_cover_flat`, `09_transparent_png`, `10_photo_blurry.jpg`):

| Metric | Technical Repair (Baseline) | Creative Redesign (V3 Default) | Notes |
|---|---|---|---|
| Mean L1 Visual Change | `0.0196` | **`0.0753`** | Meaningful-Change Gate enforces noticeable structural/lighting shifts |
| Mean Visual Impact (`V`, heuristic) | — | **`0.6996`** | Region-aware foreground/background contrast & dynamic range |
| Mean Content Preservation (`P_content`) | — | **`0.9267`** | Gradient-correlation structure & typography preservation |
| CNN Decision Impact (`use_cnn=True` vs `False`) | — | **`3 / 10` altered selections** | E.g. `01_y2k_aether` CNN clean score `0.6207` vs `0.5025` without CNN |

### Key Honest Observations from Visual Contact-Sheet Audit
1. **Halos Eliminated via Tight Stroke Masking**: Early visual audits revealed background halos when subtracting wide Gaussian blurs (`0.035 * size`) and using blurry dilated typography masks (`txt`). Replacing wide unsharp details with clipped micro-highlights and stroke-level typography masks eliminated halos around crisp lettering.
2. **Transparent Cutout Protection (`09_transparent_png`)**: Full-canvas `radial_aura` / `volumetric_beams` flooded transparent backgrounds opaque light-blue (`L1=0.555`) until guarded under `doc.has_transparency`. With the alpha guard enabled, `creative_redesign` safely preserved `orig` (`V=0.830`, `Pc=1.000`) while `experimental_art_direction` applied alpha-safe `exp_retro_digital`.
3. **Visual Evidence**: Full 10×5 comparison sheet (`Original`, `Tech Repair`, `Prof Polish`, `Creative Redesign`, `Experimental`) saved at [examples/v3_redesign_contact_sheet.png](../examples/v3_redesign_contact_sheet.png).

---

## 8. Defect Classifier Progression (`v1` → `v2` → `v3` → `v4` → `v4_realworld`)

To overcome synthetic-to-real domain shift without leaving the custom NumPy/C engine, we scaled training data to real perceptual distortions from **KADID-10k** (Hanhe Lin, Vlad Hosu, & Dietmar Saupe, *KADID-10k: A Large-scale Artificially Distorted IQA Database*, IEEE QoMEX 2019), supersampled dark/UI typography (`generate_typography_ui_dataset`), and pristine real-world artwork (`generate_custom_artwork_defect_dataset`), and introduced the **`v4` translation-invariant CNN** (`87,237` parameters: five `Conv2D + BatchNorm2d + ReLU` stages with strided downsampling, `GlobalAvgMaxPool2D`, `Dropout(0.2)`, and `Linear(128 -> 5)`), paired with calibrated abstention thresholds (`defect_confidence_threshold=0.55`, `clean_margin=0.10`) in [analyzer.py](../designqc/classifier/analyzer.py).

All KADID-10k splits enforce strict reference-ID source separation (`I01`–`I81` partitioned across `train`/`val`/`test` with zero source leakage). Recorded results from [v1](../models/defect_cnn_v1_metrics.json), [v2](../models/defect_cnn_v2_metrics.json), [v3](../models/defect_cnn_v3_metrics.json), [v4](../models/defect_cnn_v4_metrics.json), and [v4_realworld](../models/defect_cnn_v4_realworld_metrics.json):

| Metric | `v1` | `v2` | `v3` | `v4` | `v4_realworld` |
|---|---|---|---|---|---|
| Architecture & Params | `v1` (`44,029`) | `v1` (`44,029`) | `v1` (`44,029`) | `v4` (`87,237`) | `v4` (`87,237`) |
| Training Domain | Synthetic only | Diverse synthetic | KADID-10k + V2 | KADID-10k + V2 | KADID-10k + UI/Type + Real Artwork |
| `v1_synthetic_test` | `86.50%` | `83.67%` | `86.33%` | `88.17%` | **`89.83%`** |
| `v2_diverse_test` | `73.17%` | `84.33%` | `85.83%` | `86.50%` | **`88.17%`** |
| `disjoint_real_style_val` | `72.60%` | `86.87%` | `86.47%` | `87.67%` | **`91.73%`** |
| `kadid_test` (levels 2–5) | — | `52.81%` | `84.06%` | **`85.73%`** | — |
| `kadid_test_levels_3_to_5` | — | — | — | `91.98%` | **`95.73%`** |
| `typography_ui_test` (dark/UI) | — | — | — | `79.00%` | **`94.33%`** |
| `typography_clean_stress` (120) | `47.50%` | `90.83%` | `88.33%` | `88.33%` | **`98.33%`** |
| `typography_clean_stress` JPEG FP | `47.50%` | `6.67%` | `6.67%` | `7.50%` | **`0.00%`** |
| `qa_clean_poster_fp` (12 posters) | — | — | — | `100.00%` (`16` flags) | **`50.00%`** (`7` flags) |
| Calibrated Temperature `T` | `1.3439` | `0.9761` | `1.0369` | `0.7867` | `0.9393` |

### Key Findings
- **Architectural Speed & Translation Invariance**: Replacing the `512 -> 64` dense flattening bottleneck of `v1`–`v3` with strided convolutions, `BatchNorm2d`, and `GlobalAvgMaxPool2D` in `v4` doubled parameter capacity (`44,029 -> 87,237`) while measuring *faster* per-sample inference than the `v1`/`v3` topology (`1.6756 ms/sample` vs. `1.7631 ms/sample` on `im2col`, batch size `96` in [defect_cnn_v4_metrics.json](../models/defect_cnn_v4_metrics.json)).
- **Real-World Generalization & Clean-Poster Calibration**: Fine-tuning `v4` into `defect_cnn_v4_realworld.npz` with source-disjoint KADID-10k, dark/UI typography, and custom artwork boosted `kadid_test_levels_3_to_5` to **`95.73%`**, dark/UI typography to **`94.33%`**, and clean typography stress accuracy to **`98.33%`** (`0.00%` JPEG false positives), while cutting clean-poster QA false-defect rate in half (**`100% -> 50%`**, raising mean clean score `0.7401 -> 0.8605`).
