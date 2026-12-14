# DesignQC Studio — Test Results

## Full V2 Regression Suite (`pytest` on `D:\DesignQC-Project\.venv`)
Command: `D:\DesignQC-Project\.venv\Scripts\pytest.exe` — **55 passed in 68.99s**:
- `tests/test_grad_check.py`: 1/1 **PASSED**
- `tests/test_conv_engine.py`: 7/7 **PASSED**
- `tests/test_milestone1_photocraft.py`: 7/7 **PASSED** (including `>5 MiB` dense PSD render fallback)
- `tests/test_milestone2_qa.py`: 3/3 **PASSED**
- `tests/test_milestone3_refiner.py`: 5/5 **PASSED**
- `tests/test_milestone4_creative.py`: 4/4 **PASSED**
- `tests/test_milestone5_ui_and_eval.py`: 1/1 **PASSED**
- `tests/test_milestone6_segmentation.py`: 3/3 **PASSED**
- `tests/test_p2_extensions.py`: 3/3 **PASSED**
- `tests/test_v2_milestone1_intelligence.py`: 4/4 **PASSED** (abstention, border vignette block, anti-no-op, diversity)
- `tests/test_v2_milestone2_composition.py`: 3/3 **PASSED** (joint centering, overlap separation & adversarial rejection, PSD end-to-end)
- `tests/test_v2_milestone3_effects_profiles.py`: 3/3 **PASSED** (9 profiles, 5 new effects + RGBA/protected masks)
- `tests/test_v2_milestone4_cnn_generalization.py`: 3/3 **PASSED** (`defect_cnn_v2.npz` source separation, disjoint real-style boost, multi-scale QA)
- `tests/test_v2_milestone5_ui_ux.py`: 1/1 **PASSED** (split slider, zoom, protected brush, intent toggles, Modification Inspector)
- `tests/test_v2_milestone6_experimental.py`: 3/3 **PASSED** (reference guidance, pairwise `PreferenceModel`, assisted Mode C GrabCut)
- `tests/test_v21_bold_effects_complex_seg.py`: 4/4 **PASSED** (6 bold unique effects `chromeSheen`/`neonHalation`/`risographOverprint`/`glitchDisplace`/`lightLeakFrost`/`scratchPaper`, bold Expressive tier L1 visibility, auto + boxed complex-background extraction, UI Target Tier + Subject Box)

## V2 CNN Generalization & Ablation Results (`docs/RESEARCH_REPORT.md`)
- **`defect_cnn_v1` vs `defect_cnn_v2` (`models/defect_cnn_v2_metrics.json`)**:
  - Disjoint Real-Style Validation (60 sources): **`72.60%` (`v1`) -> `86.87%` (`v2`)**
  - V2 Diverse Test (source-split): **`73.17%` (`v1`) -> `84.33%` (`v2`)**
  - Clean Typography Stress Test: **`47.50%` (`v1`) -> `90.83%` (`v2`)** (`JPEG_FP` reduced `47.5% -> 6.7%`)
  - V1 Synthetic Test preserved: `83.67%` (`v2`) vs `86.50%` (`v1`)
- **V2 10-Case Diverse Artwork Ablation (`models/research_evaluation_v2.json`)**:
  - `A Original`: `0.8073` | `B Fixed Filter`: `0.8269` | `D V1 CNN`: `0.8213` | **`E V2 Full Search`: `0.8928`** (`1.107 s` mean latency, `mean_alt_diversity_mad = 0.0283`) | **`F V2 GA`: `0.8962`**
- **V2 Before/After Visual Showcase**: [examples/v2_before_after_showcase.png](file:///D:/DesignQC-Project/examples/v2_before_after_showcase.png)

## Full V4 Regression Suite (`pytest` on `D:\DesignQC-Project\.venv`)
Command: `D:\DesignQC-Project\.venv\Scripts\pytest.exe tests -q` — **63 passed**:
- All **60 V1/V2/V3 regression tests** preserved and passing cleanly.
- `tests/test_v4_aesthetic_effects_force_comp.py`: 3/3 **PASSED** (`aesthetic_cnn_v1.npz` 8-class auto-detect, all 6 dramatic style effects preserving RGBA alpha, **Force Composition Editing** on flat & layered artwork, and centered Split Wipe + visual Scorecard UI).
- **Aesthetic CNN Validation (`models/aesthetic_cnn_v1_metrics.json`)**: `100.00%` on synthetic 8-class held-out split (`y2k_depthcore`, `frutiger_aero`, `genx_softclub`, `grunge_experimental`, `minimalist`, `editorial`, `retro_digital`, `clean_professional`) blended with CV cues for real-world robustness.
- **Dramatic Style & Force Layout Showcase**: [examples/v4_dramatic_styles_and_force_comp.png](file:///D:/DesignQC-Project/examples/v4_dramatic_styles_and_force_comp.png)

## V3 10-Artwork Art Direction Benchmark (`models/research_evaluation_v3.json`)
- Command: `D:\DesignQC-Project\.venv\Scripts\python.exe scripts\evaluate_v3_visual_suite.py`
- **`technical_repair` mean L1 drift**: `0.0196` (subtle defect/tone repair)
- **`creative_redesign` mean L1 drift**: **`0.0753`** (`3.8x` stronger visual transformation)
- **`creative_redesign` mean Visual Impact (`V`, heuristic)**: **`0.6996`**
- **`creative_redesign` mean Content Preservation (`P_content`)**: **`0.9267`**
- **CNN Ablation (`use_cnn=True` vs `use_cnn=False`)**: Active custom CSC434 CNN altered strategy/candidate selection on **`3 / 10`** artworks while improving post-refinement `clean_score` on `01_y2k_aether` (`0.6207` vs `0.5025`).
- **Honest edge case observed**: On `09_transparent_png`, after guarding against alpha-flooding aura fills, `creative_redesign` preserved `orig` (`L1=0.000`, `V=0.830`, `Pc=1.000`) while `experimental_art_direction` applied alpha-safe `exp_retro_digital` (`corner_ticks` + texture + streak).
- **10x5 Visual Contact Sheet**: [examples/v3_redesign_contact_sheet.png](file:///D:/DesignQC-Project/examples/v3_redesign_contact_sheet.png)
