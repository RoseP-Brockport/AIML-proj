# DesignQC Studio — System Blueprint & Full Technical Specifications

**Repository:** `D:\DesignQC-Project`  
**Branch:** `designqc-v2` (commit `8afb28c`; MVP baseline preserved on `designqc-mvp`)  
**Standalone Executable:** `dist\DesignQC-Studio\DesignQC-Studio.exe`  

---

## 1. System Architecture Blueprint

```mermaid
flowchart LR
    A["Artwork Input (.psd .pcraft .png .jpg .jpeg)"] --> B["Universal Importer & Security"]
    B --> C["Analysis & Custom CSC434 CNNs"]
    C --> D["Art Direction & Layout Engine"]
    D --> E["Candidate Pipeline & PhotoCraft Core"]
    E --> F["Hybrid Evaluator & Diversity Selector"]
    F --> G["PySide6 Studio UI & Staged Exporter"]

    subgraph B ["1. Import & Integrity"]
        B1["EXIF/ICC & Alpha Check"]
        B2["Working Copy Isolation (SHA-256 Guard)"]
        B3["Mode A (Layered) / B (Flat) / C (Extracted)"]
    end

    subgraph C ["2. Vision & Neural QA (Pure NumPy/C)"]
        C1["defect_cnn_v4_realworld.npz (5 Defect Classes, fallback v4→v2→v1)"]
        C2["aesthetic_cnn_v1.npz (8 Aesthetics + CV Prior)"]
        C3["RegionMap (Focal, Bg, Text, Quiet Spots)"]
    end

    subgraph D ["3. Creative Planning"]
        D1["Artistic Intent & Abstention Rules"]
        D2["CreativeDirectionPlan (4 Modes, 7+6 Strategies)"]
        D3["Force Composition (Mode A & Flat Promotion)"]
    end

    subgraph E ["4. Execution Engine"]
        E1["PhotoCraft v0.24.3 JSON-Lines Server"]
        E2["Lighting & Depth Compositor + Reuse Layers"]
        E3["29 Curated Effects + 10 Procedural Generators"]
    end

    subgraph F ["5. Scoring & Selection"]
        F1["S = wQ*Q + wV*V + wC*C + wL*L + wP*P + wA*A - wD*D"]
        F2["Meaningful-Change Gate & Collision Guards"]
    end
```

---

## 2. Module & File Inventory

| Layer | Paths | Role & Responsibilities |
|---|---|---|
| **CSC434 CNN Engine** | `engine/` (`layers.py`, `losses.py`, `optimizer.py`, `c_bridge.py`, `serialization.py`, `native/conv2d.dll`) | Pure NumPy + Native C neural framework (zero PyTorch/TensorFlow/external pretrained models); `naive`, `im2col`, and `native` convolution backends |
| **PhotoCraft Bridge** | `designqc/adapters/photocraft/` (`client.py`, `manifest.py`, `commands.py`, `exceptions.py`) | Persistent `photocraft-cli.exe serve` JSON-lines worker, path sandbox enforcement, timeouts, cancellation, command logging, and SHA-256 source-integrity manifests |
| **Universal I/O** | `designqc/importers/` (`importer.py`, `exporter.py`, `models.py`) | Imports `.psd`, `.pcraft`, `.png`, `.jpg`, `.jpeg`; EXIF orientation, ICC & transparency checks, >5 MiB `doc.render` PNG export fallback, Mode A/B/C routing |
| **Neural Classifiers** | `designqc/classifier/` (`model.py`, `analyzer.py`, `dataset.py`, `aesthetic.py`) | Custom 5-class defect classifier (`defect_cnn_v4_realworld.npz`, fallback chain `v4_realworld` → `v4` → `v2` → `v1`) with temperature scaling & multi-scale context, plus 8-class aesthetic CNN (`aesthetic_cnn_v1.npz`) blended with CV priors (`style_profile="auto"`) |
| **Spatial & Layout CV** | `designqc/analysis/` (`regions.py`, `composition.py`, `metrics.py`) | `RegionMap` segmentation (`primary_focal`, `secondary_focal`, `foreground`, `background`, `text_zones`, `negative_space_spots`) with text shielding; relationship-aware `propose_composition_moves(..., force=...)` and `designqc_fx_` locked overlay guards |
| **Creative Director** | `designqc/planning/` (`director.py`, `planner.py`, `intent.py`, `reference.py`) | `CreativeDirectionPlan` across 4 Operating Modes & 7 Strategies, artistic intent abstention rules (`preserve_grain`, `preserve_pixelation`, `preserve_blur`, `preserve_faded_colors`), border safety checks, offline reference artwork guidance |
| **Effects & Lighting** | `designqc/effects/` (`registry.py`, `processors.py`, `lighting.py`, `localized.py`) | 29 curated PhotoCraft/OpenCV effects (including 6 dramatic style-shift processors), `compute_region_masks`, and `apply_depth_and_lighting` (background gradient depth, backlight, cast shadows, analytical chrome shading, rim light, typography lift) |
| **Procedural & Reuse** | `designqc/graphics/` (`procedural.py`, `reuse.py`) | 10 deterministic 2x-supersampled transparent graphic overlay generators + `generate_element_reuse_layer` (`soft_reflection`, `motion_trail`, `scaled_echoes`) |
| **Flat Layer Extraction** | `designqc/segmentation/` | Mode C auto & user-boxed GrabCut + OpenCV `INPAINT_TELEA` extraction + forced flat-to-layered `.pcraft` workspace conversion |
| **Search & Optimizer** | `designqc/optimization/` (`candidates.py`, `evaluator.py`, `ga.py`, `preferences.py`, `refiner.py`) | Strategy-driven multi-stage candidates, Visual Impact `V`, edge-structural `P_content`, Meaningful-Change Gate, GA mutation, `_select_top_layer` ordering, local pairwise preference model, proxy-to-full-res pipeline |
| **Desktop Companion UI** | `designqc/ui/` (`app.py`, `charts.py`, `widgets.py`, `theme.py`) | Neutral dark charcoal PySide6 workspace, 3 progressive tabs (`Quality Report`, `Enhancement Controls`, `Layers / Extraction`), CNN defect bar chart, 0-100 Score Breakdown Card, structured Art Direction cards, centered Split Wipe, and staged export to any local folder |

---

## 3. Custom Neural Networks & Dataset Specs

### 3.1 Technical Defect Classifier (`models/defect_cnn_v4_realworld.npz`, fallback `v4` → `v2` → `v1`)
*Prior checkpoints `defect_cnn_v4.npz`, `defect_cnn_v3.npz`, `defect_cnn_v2.npz`, and `defect_cnn_v1.npz` preserved intact.*
- **Default V4 Architecture (`87,237` trainable params, `464` BatchNorm state buffers)** (`designqc/classifier/model.py`):
  `32x32x3 RGB` -> `Conv2D(3->24, 3x3, s=1, p=1) + BN + ReLU` -> `Conv2D(24->32, 3x3, s=2, p=1) + BN + ReLU` -> `Conv2D(32->48, 3x3, s=1, p=1) + BN + ReLU` -> `Conv2D(48->64, 3x3, s=2, p=1) + BN + ReLU` -> `Conv2D(64->64, 3x3, s=1, p=1) + BN + ReLU` -> `GlobalAvgMaxPool2D(128)` -> `Dropout(0.2)` -> `Linear(128->5)`
- **5 Defect Classes**: `clean`, `blur`, `pixelated`, `jpeg_artifacts`, `noise`
- **Features**: Temperature-calibrated softmax probabilities (`calibrated_prob`, `T = 0.9393`), multi-scale context patch scoring (`analyze_artwork_quality(..., multi_scale=True)`), defect heatmap overlay rendering.
- **Measured Validation** (`models/defect_cnn_v4_realworld_metrics.json`, vs. `defect_cnn_v4.npz` / historical `v2`/`v1`):
  - KADID-10k Levels 3–5 Held-Out Test (`960` patches): **`95.73%`** (`v4`: `91.98%`)
  - Typography / UI Held-Out Test (`300` patches): **`94.33%`** (`v4`: `79.00%`)
  - Disjoint Real-Style Validation (`60` sources, `1,500` patches): **`91.73%`** (`v4`: `87.67%`, `v2`: `86.87%`, `v1`: `72.60%`)
  - Crisp Typography Clean Stress (`120` patches): **`98.33%`** (`JPEG_FP = 0.0%` vs `v1`: `47.5%`, `v2`: `6.7%`)
  - Clean Poster QA False-Defect Rate (`12` posters): **`50.0%`** (`7` flags vs `v4`: `100.0%`, `16` flags)

### 3.2 Aesthetic Auto-Detector (`models/aesthetic_cnn_v1.npz`)
- **Architecture** (`designqc/classifier/aesthetic.py`):
  Global `32x32` + center 68%-crop `32x32` patches -> `Conv2D(3->16, 3x3, pad=1)` -> `ReLU` -> `MaxPool2D(2x2)` -> `Conv2D(16->24, 3x3, pad=1)` -> `ReLU` -> `MaxPool2D(2x2)` -> `Conv2D(24->32, 3x3, pad=1)` -> `ReLU` -> `MaxPool2D(2x2)` -> `Flatten(512)` -> `Linear(512->64)` -> `ReLU` -> `Linear(64->8)`
- **Blend**: `70%` custom CSC434 CNN softmax + `30%` deterministic HSV luminance, saturation, scanline rhythm, and surface noise priors.
- **8 Classes**: `y2k_depthcore`, `frutiger_aero`, `genx_softclub`, `grunge_experimental`, `minimalist`, `editorial`, `retro_digital`, `clean_professional`
- **Measured Validation** (`models/aesthetic_cnn_v1_metrics.json`): **`100.00%`** accuracy on the controlled 8-class synthetic held-out validation split (`192` patches). Trained via `scripts/train_aesthetic_cnn.py`.

---

## 4. Art Direction, Effects, Styles & Optimization Specs

### 4.1 Operating Modes (4)
1. `technical_repair` — Subtle blur/noise/compression correction with strict pixel preservation (`L1` floor `0.4%`)
2. `professional_polish` — Balanced foreground/background tonal depth and readability refinement (`L1` floor `0.7%`)
3. `creative_redesign` *(UI default)* — Region-aware relighting, chrome/rim shading, procedural graphics, element reuse (`L1` floor `3.5%`, `P = 0.20*P_l1 + 0.80*P_content`)
4. `experimental_art_direction` — Unconventional high-impact styling, dramatic whole-style shifts, and creative layering (`L1` floor `4.8%`, `P = 0.12*P_l1 + 0.88*P_content`)

### 4.2 Strategies (7 Art Direction + 6 Style Shifts)
- **Art Direction Plans (`CREATIVE_STRATEGIES`)**:
  `atmospheric_depth`, `high_impact_focal`, `editorial_redesign`, `experimental_digital`, `retro_digital`, `minimalist_refinement`, `material_lighting`
- **Dramatic Style-Shift Presets**:
  `synthwave_transform`, `blueprint_transform`, `brutalist_transform`, `iridescent_transform`, `dreamcore_transform`, `thermal_transform`

### 4.3 Style Profiles (9 + `"auto"` Auto-Detect)
`auto` (CNN+CV detection), `clean_professional`, `editorial`, `frutiger_aero`, `genx_softclub`, `grunge_experimental`, `minimalist`, `preserve_original`, `retro_digital`, `y2k_depthcore`

### 4.4 Curated Effects Registry (`EFFECTS_REGISTRY` — 29 Total)
- **PhotoCraft Native (`8`)**:
  `unsharpMask`, `gaussianBlur`, `despeckle`, `addNoise`, `dropShadow`, `outerGlow`, `colorGrading`, `duotone`
- **OpenCV / Pillow Procedural (`21`)**:
  - Core & Localized: `vignette`, `bloomGlow`, `rimGlow`, `chromaticAberration`, `halftone`, `gradientMap`, `splitToning`, `filmGrain`, `scanlineDither`
  - Bold & Stylistic: `chromeSheen`, `neonHalation`, `risographOverprint`, `glitchDisplace`, `lightLeakFrost`, `scratchPaper`
  - Dramatic Full-Style Transformations: `synthwaveGrid`, `blueprintSchematic`, `brutalistStamp`, `acidIridescent`, `dreamcorePainterly`, `thermalInfrared`

### 4.5 Procedural Overlays & Element Reuse
- **10 Procedural Overlay Generators** (`designqc/graphics/procedural.py`, 2x-supersampled transparent RGBA layers with typography shielding):
  `volumetric_beams`, `radial_aura`, `atmospheric_particles`, `diagonal_grid`, `hairline_frame`, `corner_ticks`, `orbital_rings`, `light_streaks`, `curved_arcs`, `scan_texture`
- **Depth & Lighting Engine** (`designqc/effects/lighting.py`):
  Background gradient rework, directional backlight & focal key glow, offset cast contact shadows, analytical `material_chrome` spherical shading, silhouette rim highlights, and stroke-level typography lift.
- **Element Reuse Actions (`designqc/graphics/reuse.py`)**:
  `soft_reflection`, `motion_trail`, `scaled_echoes` (placed into quiet `negative_space_spots`).

### 4.6 Force Composition Editing
- **Mode A (Layered `.psd` / `.pcraft`)**: Relocates movable layers into dynamic rule-of-thirds offsets (`max_shift_ratio=0.24`, `max_scale_delta=0.18`) with counter-balanced text/secondary spacing and overlap/clipping validation guards.
- **Mode B (Flat `.png` / `.jpg` / `.jpeg`)**: Automatically runs GrabCut/contour extraction around focal subjects + OpenCV `INPAINT_TELEA` backdrop reconstruction, promotes to a temporary layered `.pcraft` workspace inside PhotoCraft, relocates/rescales the extracted subject layer, and preserves the original source file SHA-256 hash untouched.

### 4.7 Hybrid Optimization Objective
$$S = w_Q Q + w_V V + w_C C + w_L L + w_P P + w_A A - w_D D$$
- `Q`: Custom CNN + CV technical quality
- `V`: Regional foreground/background separation & dynamic range visual impact (heuristic)
- `C`: Local contrast readability & color harmony (heuristic)
- `L`: Multi-layer composition balance & spacing (`CompositionMetrics`)
- `P`: Mode-weighted blend of pixel `L1` similarity and edge-gradient/text structure preservation `P_content`
- `A`: Style profile, creative strategy, and optional reference artwork alignment
- `D`: Artifact, clipping, oversaturation, and operation-cost penalties

---

## 5. Desktop Companion UI Workflow (`designqc/ui/`)

- **Palette & Design System (`theme.py`)**: Neutral dark charcoal `#1A1C20` studio aesthetic with subtle `#2D3139` hairlines and single cobalt `#326EE6` primary accent.
- **Header & Primary Bar**: `Open Artwork...` | `Mode` (`Creative Redesign` default) | `Style` (`Auto-Detect Aesthetic (CNN)` default) | `Intensity` slider (`0.10-1.50`) | `Re-Analyze` / `Run Mode` / **`Creative Enhancement`** / `Cancel`.
- **Interactive Viewport (`widgets.py`)**: Side-by-Side or centered `Split Wipe` divider comparison, synchronized scroll & `25%-350%` zoom (`Fit` auto-scaling), defect heatmap overlay toggle, `Protect Area` brush, and `Subject Box` extraction selector.
- **3 Progressive Inspector Tabs**:
  1. **Quality Report**: Plain-English `QualitySummaryStrip` (Clarity Index & Edge Crispness gauges), custom `QPainter` 5-class **Before vs. After CNN Defect Distribution Chart**, heatmap toggle, and technical breakdown.
  2. **Enhancement Controls**: 0-100 `ScoreBreakdownCard` (`Q`, `V`, `Pc`, `C`, `Style/Layout`), structured `ArtDirectionPlanCard` (`Detected Style`, `Focal`, `Lighting`, `Background`, `Typography`, `Layout Move`, `What Changed`), Strategy/Tier/Search selectors, `Procedural Graphics` / `Element Reuse` / `Force Layout Move` toggles, artistic preservation checkboxes (`Keep Film Grain`, `Keep Pixel Art Grid`, `Keep Soft Focus`, `Keep Muted Palette`), and interactive **Fine-Tune Operations** intensity table.
  3. **Layers / Extraction**: Layer role editor (Mode A `.psd`/`.pcraft`) + flat-image layer extractor & layout enhancer (Mode C).
- **Safe External Export (`export_enhanced_to_path`)**: `Save Enhanced Image...` (`.png`, `.jpg`, `.jpeg`, `.psd`, `.pcraft`) and `Save Editable (.pcraft / .psd)...` stage all PhotoCraft outputs inside `work_root/export_stage/` and atomically copy to any destination path on the user's computer with confirmation/error dialogs.

---

## 6. Environment, Packaging & Verification Results

- **Host Hardware**: AMD Ryzen 7 5700X (8 cores / 16 threads), ~15.9 GB RAM (`17,100,324,864` bytes), NVIDIA GeForce GTX 1080 *(CNN runs on CPU)*
- **Software Stack**: Windows, Python `3.14.4`, NumPy `2.5.4`, OpenCV `5.0.0`, Pillow `13.0.0`, PySide6 `6.12.1`, PhotoCraft `v0.24.3` portable (`vendor/photocraft/`), PyInstaller `6.22.3`
- **Automated Test Suite**: **`63/63` pytest tests passing** (`113.42s`) across CNN math/gradients/C-backend parity, PhotoCraft I/O & SHA-256 preservation, Mode A/B/C workflows, 29 effects, V3 Art Direction, UI controls/export, aesthetic CNN auto-detection, Force Composition, and Split Wipe centering.
- **V3 10-Artwork Benchmark (`models/research_evaluation_v3.json`)**:
  - `creative_redesign` mean L1 change: `0.0753` (vs `0.0196` `technical_repair`)
  - `creative_redesign` mean Visual Impact `V` (heuristic): `0.6996`
  - `creative_redesign` mean Content Preservation `P_content`: `0.9267`
  - Active CNN changed creative selection on `3 / 10` artworks (`01_y2k_aether` clean score `0.6207` with CNN vs `0.5025` without CNN)
- **Visual Comparison Sheets**:
  - `examples/v3_redesign_contact_sheet.png` (10 artworks x 5 modes)
  - `examples/v4_dramatic_styles_and_force_comp.png` (Original + Force Layout Move + 6 dramatic style effects)
- **Executable Packaging**: Built via `scripts/build_exe.py` -> `dist\DesignQC-Studio\DesignQC-Studio.exe` (headless launch verified `EXE_ALIVE=True`; bundles portable PhotoCraft, `defect_cnn_v4_realworld.npz`, `defect_cnn_v4.npz` if present, `defect_cnn_v2.npz`, `defect_cnn_v1.npz`, `aesthetic_cnn_v1.npz`, style configs, and `conv2d.dll`).

---

## 7. Known Technical Constraints & Limitations

- Aesthetic impact (`V`), readability/color (`C`), composition (`L`), and style match (`A`) scores are deterministic engineering heuristics rather than trained predictors of human subjective taste.
- `aesthetic_cnn_v1.npz` achieved `100.00%` on the controlled synthetic 8-class held-out dataset; on diverse real-world photography/artwork it relies on the `70% / 30%` blend with CV color/luminance/texture priors.
- **Force Layout Move** on flattened PNG/JPG artwork relies on OpenCV GrabCut segmentation + `INPAINT_TELEA` backdrop reconstruction, which works best on clear foreground subjects over moderate backdrops and cannot synthesize complex occluded background details.
- Single PhotoCraft `doc.render` automation calls are bounded by upstream limits (5 MiB PNG / 67 MP); DesignQC automatically falls back to disk PNG export resizing when needed.
