# Defect CNN Error Analysis (`defect_cnn_v1` → `v4_realworld`)

> **Provenance**: All metrics, confusion counts, per-patch confidence scores, and latency timings below come directly from the recorded evaluation JSONs in [`models/`](../models/) and read-only inference runs executed against the frozen checkpoints (`defect_cnn_v1.npz`, `defect_cnn_v3.npz`, `defect_cnn_v4.npz`, `defect_cnn_v4_realworld.npz`) on the held-out KADID-10k test split (`defect-cnn/data/kadid_patches_32.npz`) and the 12-poster clean QA benchmark (`source_id = 98000..98011`). No checkpoints or `engine/` / `designqc/` code were modified.

---

## 1. KADID-10k Level 2 vs. Levels 3–5 Failure Modes

### 1.1 Training Regime Shift & Aggregate Level Breakdown
`defect_cnn_v3` and `defect_cnn_v4` trained on KADID-10k distortion levels `{2, 3, 4, 5}`, whereas `defect_cnn_v4_realworld` trained on KADID-10k levels **`{3, 4, 5}`** combined with V2 diverse artwork and the 80-source supersampled Typography/UI dataset. Excluding level-2 KADID distortions from training deliberately shifted the decision boundary away from flagging subtle natural texture variations as defects.

Evaluating all four checkpoints across the full 960-patch KADID-10k test split (`12` held-out reference IDs `[5, 14, 24, 27, 35, 41, 43, 50, 51, 64, 72, 76]`; `192` clean, `190` level 2, `195` level 3, `187` level 4, `196` level 5):

| Model | Overall Test Acc (`n=960`) | Clean Recall (`n=192`) | Lvl 2 Defect Recall (`n=190`) | Lvl 3–5 Defect Recall (`n=578`) | Lvl 3–5 Balanced Acc (`n=960`)* |
|---|---:|---:|---:|---:|---:|
| `defect_cnn_v1` | `44.17%` | `0.00%` | `37.37%` | `61.07%` | — |
| `defect_cnn_v3` | `84.06%` | `67.71%` | `71.58%` | `93.60%` | — |
| `defect_cnn_v4` | `85.73%` | `69.79%` | **`72.11%`** | `95.50%` | `91.98%` (`F1=0.9206`) |
| `defect_cnn_v4_realworld` | **`88.02%`** | **`89.58%`** | `62.63%` | **`95.85%`** | **`95.73%`** (`F1=0.9576`) |

*\*Rightmost column reports `kadid_test_levels_3_to_5` from [`models/defect_cnn_v4_realworld_metrics.json`](../models/defect_cnn_v4_realworld_metrics.json), evaluated on the level 3–5 KADID test cache (`192` patches per class).*

For `defect_cnn_v4_realworld`, per-level accuracy on the full 4-level test set increases sharply with severity:
- `level = 0` (`clean`, `n=192`): **`89.58%`** (`mean p_true = 0.8341`)
- `level = 2` (`n=190`): **`62.63%`** (`mean p_true = 0.6209`, `71` errors)
- `level = 3` (`n=195`): **`92.82%`**
- `level = 4` (`n=187`): **`96.79%`**
- `level = 5` (`n=196`): **`97.96%`**

### 1.2 Which Defect Pairs Confuse `v4_realworld` Most — and Why

#### A. KADID Level 2 (`71 / 190` errors; `37.37%` error rate)
The overwhelming failure mode on mild (level-2) KADID distortions is **under-detection into `clean` (`52 / 71` = `73.2%` of all level-2 errors)**, followed by `blur → jpeg_artifacts` (`12 / 71` = `16.9%`):

| True Class (Lvl 2) | Support | Recall (`v4_rw`) | vs. `v4` Lvl 2 Recall | Error Breakdown (`true → predicted`) | Distortion-ID Breakdown (`v4_rw` Recall: Lvl 2 vs. Lvl 3–5) |
|---|---:|---:|---:|---|---|
| `blur` | `46` | **`41.3%`** (`19`) | `50.0%` | `15 → clean`, `12 → jpeg_artifacts` | ID `1` Gaussian: `12.5%` vs `100.0%`; ID `2` Lens: `100.0%` vs `100.0%`; ID `3` Motion: `18.8%` vs `76.6%` |
| `noise` | `48` | **`62.5%`** (`30`) | `75.0%` | `18 → clean` | ID `11` White: `91.7%` vs `100.0%`; ID `12` Color: `83.3%` vs `100.0%`; ID `13` Impulse: `25.0%` vs `94.4%`; ID `14` Mult.: `50.0%` vs `97.2%` |
| `jpeg_artifacts` | `48` | `70.8%` (`34`) | `79.2%` | `14 → clean` | ID `10` JPEG: `70.8%` (`34/48`) vs `93.8%` (`135/144`) |
| `pixelated` | `48` | `75.0%` (`36`) | `83.3%` | `6 → jpeg_artifacts`, `5 → clean`, `1 → blur` | ID `21` Pixelation: `75.0%` (`36/48`) vs `99.3%` (`143/144`) |

**Root causes on level 2**:
1. **Gaussian (`dist_id=1`) and Motion (`dist_id=3`) blur at level 2**: Gentle smoothing leaves edge gradients nearly intact on natural photos, while directional motion streaks inside a `32×32` crop produce banded gradient transitions that the model confuses with `clean` (`15`) or `jpeg_artifacts` (`12`). By contrast, `dist_id=2` (lens blur) produces uniform circular bokeh attenuation and reaches `100%` recall even at level 2.
2. **Impulse (`dist_id=13`) and Multiplicative (`dist_id=14`) noise at level 2**: Unlike additive Gaussian white noise (`dist_id=11/12`, `83–92%` recall), sparse salt-and-pepper outliers or signal-modulated speckle at level 2 alter only a small fraction of pixels inside a `32×32` patch, closely mimicking natural high-frequency foliage/fabric texture.
3. **High-confidence misclassifications**: On the `71` misclassified level-2 patches, `v4_realworld`'s mean calibrated probability on the *wrong* predicted class is **`0.7431`** (vs. `0.1774` on the true class), showing that `clean`-boundary abstention is confident rather than borderline.

#### B. KADID Levels 3–5 (`41 / 960` errors; `95.73%` accuracy)
From [`models/defect_cnn_v4_realworld_metrics.json`](../models/defect_cnn_v4_realworld_metrics.json) (`kadid_test_levels_3_to_5`, `192`/class):
- **`clean ↔ jpeg_artifacts` (`18 / 41` errors = `43.9%`)**: `11` `clean` patches (`5.7%`) were flagged as `jpeg_artifacts`, and `7` `jpeg_artifacts` patches (`3.6%`) were missed as `clean`. High-frequency natural edges (brickwork, foliage, sharp text) exhibit micro-oscillations similar to 8×8 DCT ringing.
- **`blur → jpeg_artifacts` (`8 / 41` errors = `19.5%`)** and **`blur → clean` (`4` errors)**: Driven almost entirely by `dist_id=3` (motion blur, `76.6%` recall at levels 3–5 vs. `100.0%` for Gaussian and Lens blur).
- **Remaining rare confusions**: `noise → clean` (`4`), `jpeg_artifacts → pixelated` (`3`), `pixelated → jpeg_artifacts` (`2`), `clean → blur` (`2`).

#### C. Cross-Domain Splits (`typography_ui_test`, `disjoint_real_style_val`, `v1_synthetic_test`)
- **`typography_ui_test` (`94.33%`, `n=300`)**: `10 / 17` errors occur on `jpeg_artifacts` (`83.33%` recall: `5 → clean`, `3 → blur`, `2 → pixelated`), because mild JPEG quantization around muted low-contrast UI type blends into anti-aliased subpixel halos.
- **`disjoint_real_style_val` (`91.73%`, `n=1500`)**: Main errors are `jpeg_artifacts → clean` (`24`), `jpeg_artifacts → blur` (`22`), `clean → blur` (`19`, soft radial glow gradients), `pixelated → blur` (`17`), and `clean → jpeg_artifacts` (`16`).
- **`v1_synthetic_test` (`89.83%`, `n=600`)**: `30` legacy un-antialiased V1 `clean` patches are predicted `pixelated`, and `12` `pixelated` → `clean`. This reflects the intentional design shift since `v2`: modern graphic design uses anti-aliased vector rendering, whereas V1's legacy 1× generator drew 1-px aliased stair-step text.

---

## 2. Clean Poster QA False-Positive Breakdown (`v1` vs. `v4_realworld`)

Benchmark setup ([`scripts/train_defect_classifier_v4.py`](../scripts/train_defect_classifier_v4.py) L232–241): `12` crisp 2×-supersampled clean posters (`generate_diverse_source_artwork(source_id=98_000..98_011, size=256)`), evaluated with `analyze_artwork_quality(img, clf, max_patches=24, multi_scale=True)` (`defect_confidence_threshold = 0.55`, `clean_margin = 0.10`).

### 2.1 Progression Across Checkpoints
| Model | Flagged Posters (`/12`) | False-Defect Rate | `defects_flagged_count` (`report.defects`) | Flagged `32×32` Patches | Mean `clean_score` |
|---|---:|---:|---:|---:|---:|
| `defect_cnn_v1` | `12 / 12` | `100.0%` | **`22`** | `128` | `0.4104` |
| `defect_cnn_v3` | `11 / 12` | `91.7%` | `20` | `53` | `0.7108` |
| `defect_cnn_v4` | `12 / 12` | `100.0%` | `16` | `29` | `0.7401` |
| `defect_cnn_v4_realworld` | **`6 / 12`** | **`50.0%`** | **`7`** | **`14`** | **`0.8605`** |

### 2.2 Detailed Breakdown of the Remaining 7 Flags (`v4_realworld`)
All `6` clean posters `98000`, `98001`, `98008`, `98009`, `98010`, and `98011` pass with **`0` defects** (`clean_score = 0.8692–0.9364`). The remaining **`7` `DefectPrediction` flags** (`14` patches across `6` posters) break down as **`4` `jpeg_artifacts` flags (`8` patches)** and **`3` `pixelated` flags (`6` patches)**, with **`0` `blur`** and **`0` `noise`** flags:

| Poster `source_id` | Poster Archetype | `clean_score` | Flagged Class | Patch Count (`ratio`) | `max_raw` / `mean_cal` | Patch `std` / `edge` / `luma` | Triggering Visual Characteristic |
|---|---|---:|---|---|---:|---:|---|
| `98002` | Smooth radial glow + sine wave + text | `0.8498` | `jpeg_artifacts` | `2 / 23` (`0.087`) | `0.7464` / `0.7042` | `std 22.2–26.3`, `edge 5.8–9.5` | Gentle color-wave inflection + text edge near top margin |
| `98003` | Swiss border + circle + dense type | `0.7911` | `jpeg_artifacts` | `3 / 24` (`0.125`) | `0.8225` / `0.7836` | `std 60.2–61.5`, `edge 64.5–67.9` | Dense overlapping crisp typography & circle edge intersections |
| `98004` | Radial glow + sine wave + text | `0.8460` | `pixelated` | `2 / 23` (`0.087`) | `0.9191` / `0.9240` | `std 14.6–19.4`, `edge 2.8–4.2` | Smooth 8-bit gradient quantization steps with very low edge energy |
| `98005` | Rounded-rect UI cards + text | `0.8665` | `jpeg_artifacts` | `1 / 24` (`0.042`) | `0.6927` / `0.7074` | `std 36.0`, `edge 7.9` | Curved rounded-rectangle corner + type stroke boundary |
| `98006` | Layered flat polygons + text | `0.8323` | `pixelated` | `1 / 24` (`0.042`) | `0.8019` / `0.8216` | `std 7.9`, `edge 3.3` | Low-contrast flat polygon boundary with weak edge gradient |
| `98007` | Swiss grid rectangles + dense type | `0.7572` | `pixelated` | `3 / 24` (`0.125`) | `0.8540` / `0.7626` | `std 23.9–45.5`, `edge 4.8–12.7` | Axis-aligned rectangle edges & blocky letter stems |
| `98007` | *(same poster)* | `0.7572` | `jpeg_artifacts` | `2 / 24` (`0.083`) | `0.5982` / `0.6197` | `std 54.7`, `edge 6.4` | Borderline (`p_clean = 0.0551`) near top rectangle + text |

**Why downstream refinement remains protected despite the 7 patch flags**:
1. **Abstention & Ratio Gating**: In [`designqc/classifier/analyzer.py`](../designqc/classifier/analyzer.py) (L274), a CNN defect only emits a corrective `recommended_operation` when `affected_ratio >= 0.15`. All `7` remaining flags on `v4_realworld` stay at `0.042–0.125` (`1–3` patches), so **`0 / 12` clean posters trigger any corrective CNN operation**. By contrast, `v1` flagged up to `18 / 24` patches (`0.750` ratio) on a single clean poster (`98007`) and `13 / 24` (`0.542`) on `98000`.
2. **Two Distinct Root Causes of the 14 Remaining Patches**:
   - **Low-edge flat/gradient quantization (`6` `pixelated` patches)**: Patches with `edge_energy <= 12.7` (`2.8–12.7`) contain discrete 8-bit color banding or straight axis-aligned fills that locally mimic 2×–4× nearest-neighbor upsampling.
   - **Crisp high-frequency typography intersections (`8` `jpeg_artifacts` patches)**: High-contrast `edge_energy >= 64.5` (`98003`) or diagonal/curved vector text strokes (`98002`, `98005`, `98007`) produce subpixel Lanczos ringing around glyphs that mimics mild JPEG DCT blocking.

---

## 3. Inference Latency Breakdown (`v1` vs. `v3` vs. `v4_realworld`)

All timing comparisons below use the default `"im2col"` (+ BLAS GEMM) backend.

### 3.1 Recorded Windows Benchmarks (Ryzen 7 5700X, `288` patches, `batch_size=96`)
From [`models/defect_cnn_v3_metrics.json`](../models/defect_cnn_v3_metrics.json), [`models/defect_cnn_v4_metrics.json`](../models/defect_cnn_v4_metrics.json), and [`models/defect_cnn_v4_realworld_metrics.json`](../models/defect_cnn_v4_realworld_metrics.json):

| Model | Arch | Trainable Params | State Buffers | `ms / sample` (Windows) | `ms / 96-batch` (Windows) |
|---|---|---:|---:|---:|---:|
| `defect_cnn_v3` | `v1` | `44,029` | `0` | `1.7631 ms` | `169.256 ms` |
| `defect_cnn_v4` (`v4_metrics`) | `v4` | `87,237` | `464` | `1.6756 ms` | `160.857 ms` |
| `defect_cnn_v4` (`v4_rw_metrics`) | `v4` | `87,237` | `464` | `1.6848 ms` | `161.745 ms` |
| `defect_cnn_v4_realworld` | `v4` | `87,237` | `464` | `2.3802 ms` | `228.497 ms` |

### 3.2 Measured Linux Host Batch & Full-Image QA Pass Latency
Measured read-only on this Linux workstation (`im2col` backend, averaged over `10` warmed-up `256×256` QA passes via `analyze_artwork_quality`, which includes OpenCV patch selection, `24` or `36` primary `32×32` patches + `6` half-resolution multi-scale patches, and CV technical metrics):

| Model | `ms / sample` (`bs=96`) | `ms / 96-batch` | Full QA Pass (`24 + 6` patches) | Full QA Pass (`36 + 6` patches) |
|---|---:|---:|---:|---:|
| `defect_cnn_v1` | `2.5495 ms` | `244.750 ms` | `79.03 ms` | `113.62 ms` |
| `defect_cnn_v3` | `2.7125 ms` | `260.398 ms` | `81.36 ms` | `116.72 ms` |
| `defect_cnn_v4` | `1.7419–1.8712 ms` | `167.227–179.633 ms` | `59.14–61.00 ms` | `86.64–102.83 ms` |
| `defect_cnn_v4_realworld` | `2.0550–2.1825 ms` | `197.279–209.519 ms` | `68.58–71.33 ms` | `89.45–111.98 ms` |

**Why the `87k`-param V4 architecture matches or beats the `44k`-param V1/V3 architecture in wall-clock latency**:
- `v1`/`v3` keep the full `32×32` (`1,024`-pixel) spatial grid across two consecutive `Conv2D` layers (`3→16` and `16→24`) before its first `MaxPool2D`, making the second `im2col` matrix large (`24 × 144 × 1024` per sample), and finishes with a dense `512→64` `Linear` layer (`32,768` weights).
- `v4`/`v4_realworld` downsamples earlier via `stride=2` `Conv2D` layers (`32×32 → 16×16 → 8×8`) and replaces `Flatten+Linear(512→64)` with `GlobalAvgMaxPool2D` + `Linear(128→5)`. Despite nearly `2×` the parameter count (`87,237` vs. `44,029`) and `5` `BatchNorm2d` layers, total `im2col` GEMM work is smaller, keeping a full multi-scale artwork QA pass around **`69–71 ms`** (`24` patches) to **`89–112 ms`** (`36` patches) — well within interactive UI responsiveness.
