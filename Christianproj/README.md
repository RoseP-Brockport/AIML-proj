# DesignQC Studio

DesignQC Studio is a local artwork quality assessment and refinement tool for layered PSD and PhotoCraft documents and flat PNG or JPEG images. It combines CNN-based defect detection with conventional image processing to propose edits, compare alternatives, and export a refined image or editable document.

## Four-stage pipeline

1. [`engine/`](engine/) provides the custom CNN engine, with NumPy implementations for training and inference and an optional native C convolution backend.
2. [`designqc/classifier/`](designqc/classifier/) and [`designqc/analysis/`](designqc/analysis/) detect technical defects and aesthetic styles and measure image quality, layout, and salient regions.
3. [`designqc/planning/`](designqc/planning/) and [`designqc/optimization/`](designqc/optimization/) build candidate edits and rank them with a hybrid objective that combines CNN quality signals, design heuristics, and preservation costs. The optimizer supports bounded search and a genetic algorithm.
4. [`designqc/adapters/photocraft/`](designqc/adapters/photocraft/) executes graphics operations through the PhotoCraft CLI. The [`designqc/ui/`](designqc/ui/) PySide6 studio exposes analysis, editing controls, comparison, and export.

## Repository layout

```text
.
├── README.md
├── requirements.txt
├── pytest.ini
├── data/
├── engine/
│   ├── layers.py
│   ├── c_bridge.py
│   └── native/
│       └── conv2d.c
├── designqc/
│   ├── adapters/
│   │   └── photocraft/
│   ├── analysis/
│   ├── classifier/
│   ├── effects/
│   ├── graphics/
│   ├── importers/
│   ├── optimization/
│   ├── planning/
│   ├── profiles/
│   ├── segmentation/
│   └── ui/
├── docs/
│   ├── USAGE.md
│   ├── RESEARCH_REPORT.md
│   ├── figures/
│   └── archive/
├── examples/
├── models/
├── scripts/
│   ├── build_native_conv.py
│   ├── launch_ui.py
│   └── refine_artwork.py
├── tests/
└── vendor/
    └── photocraft/
```

The [usage guide](docs/USAGE.md) covers the desktop workflow, CLI, and optional packaging. The [research report](docs/RESEARCH_REPORT.md) describes the evaluation methods and case findings. Earlier milestone documents are in [`docs/archive/`](docs/archive/).

## Setup and run

Run commands from the repository root. The engine and standalone CNN tests run on Linux, macOS, and Windows. The full workflow, including the PySide6 desktop studio, the refinement CLI, and integrated graphics tests, uses Windows with portable PhotoCraft `v0.24.3` in [`vendor/photocraft/`](vendor/photocraft/).

**Linux and macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Windows PowerShell**

```powershell
python -m venv .venv
& ./.venv/Scripts/Activate.ps1
python -m pip install -r requirements.txt
```

Run the NumPy-only gradient test on any of the three platforms.

```sh
pytest tests/test_grad_check.py
```

For the full engine suite, use a native convolution library built for your platform. Build it with GCC or Clang on Linux/macOS or with MSVC on Windows. Windows can use the included DLL when it matches your Python architecture.

```sh
python scripts/build_native_conv.py
pytest tests/test_grad_check.py tests/test_conv_engine.py
```

On Windows, launch the studio or run the full regression suite with PhotoCraft in place.

```powershell
python scripts/launch_ui.py
pytest
```

## Benchmarks

These are recorded results from the repository. Convolution timings reflect the benchmark workstation and its BLAS configuration.

### Convolution backends

| Metric | Naive Python | NumPy `im2col` + BLAS | Native C |
| --- | ---: | ---: | ---: |
| Single 32×32 patch, mean ms | 2484.504 | 1.283 | 2.846 |
| Batch of 8 patches, mean ms | 19190.581 | 16.377 | 21.588 |
| Artwork QA with 8 patches, mean ms | 18977.859 | 26.397 | 32.103 |
| Batch of 8 patches, peak Python allocation (KB) | — | 11299.02 | 2949.15 |
| Batch of 32 patches, patches/s | — | 502.12 | 378.62 |

A dash indicates a value absent from the artifact. [Convolution benchmark](models/conv_benchmark.json)

### Defect classifier validation

| Metric | V1 | V2 | V3 | V4 | V4 Real-World |
| --- | ---: | ---: | ---: | ---: | ---: |
| Architecture / params | `v1` (44,029) | `v1` (44,029) | `v1` (44,029) | `v4` (87,237) | `v4` (87,237) |
| Training data | Synthetic only | Diverse synthetic | KADID-10k + V2 | KADID-10k + V2 | KADID + UI/Type + Artwork |
| V1 synthetic held-out accuracy | 86.50% | 83.67% | 86.33% | 88.17% | 89.83% |
| V2 diverse source-split test accuracy | 73.17% | 84.33% | 85.83% | 86.50% | 88.17% |
| Disjoint generated real-style validation | 72.60% | 86.87% | 86.47% | 87.67% | 91.73% |
| KADID-10k held-out test (levels 2–5) | — | 52.81% | 84.06% | 85.73% | — |
| KADID-10k held-out test (levels 3–5) | — | — | — | 91.98% | 95.73% |
| Dark/UI typography test accuracy | — | — | — | 79.00% | 94.33% |
| Clean typography stress (120 patches) | 47.50% | 90.83% | 88.33% | 88.33% | 98.33% |
| JPEG FP rate on clean typography | 47.50% | 6.67% | 6.67% | 7.50% | 0.00% |
| Clean-poster QA false-defect rate (12) | — | — | — | 100.00% (16) | 50.00% (7) |

A dash indicates an evaluation not recorded in that checkpoint's artifact. Using `BatchNorm2d` and a translation-invariant `GlobalAvgMaxPool2D` head, `v4` (`1.6756 ms/sample`) also measured faster per-sample CPU inference than the 44,029-parameter `v1`/`v3` architecture (`1.7631 ms/sample`) in the V4 ablation benchmark. KADID-10k evaluations use strict reference-ID source splitting across `I01`–`I81` with zero leakage (Lin, Hosu, & Saupe, *IEEE QoMEX* 2019).

Metrics artifacts: [V1](models/defect_cnn_v1_metrics.json) · [V2](models/defect_cnn_v2_metrics.json) · [V3](models/defect_cnn_v3_metrics.json) · [V4](models/defect_cnn_v4_metrics.json) · [V4 Real-World](models/defect_cnn_v4_realworld_metrics.json)

### CNN patch and class-count ablation

| Variant | Training patches | Test patches | Test accuracy | Batch-16 inference (ms) |
| --- | ---: | ---: | ---: | ---: |
| 32×32, 5 classes (V1) | 2800 | 600 | 86.50% | 30.65 |
| 32×32, 8 classes | 1512 | 312 | 58.33% | 35.70 |
| 64×64, 5 classes | 735 | 165 | 57.58% | 134.22 |

The variants use different datasets and sample counts, which limits conclusions about patch size or class count in isolation. [CNN ablation study](models/cnn_ablation_study.json)

### End-to-end refinement on 12 held-out cases

| Method | Mean hybrid score |
| --- | ---: |
| A. Original | 0.6731 |
| B. Fixed filter | 0.6795 |
| C. Heuristic-only | 0.6727 |
| D. CNN-guided, without style | 0.6746 |
| E. Style-aware CNN-guided | 0.6815 |

Method E had a recorded mean latency of 1.348 s per artwork. The scores measure the engineering objective. [12-case evaluation](models/research_evaluation_12.json)

### V3 art direction on 10 artworks

| Metric | Recorded result |
| --- | ---: |
| Technical Repair mean normalized L1 change | 0.0196 |
| Creative Redesign mean normalized L1 change | 0.0753 |
| Creative Redesign mean visual impact (`V`) | 0.6996 |
| Creative Redesign mean content preservation (`P_content`) | 0.9267 |
| Candidate selections changed when the CNN was enabled | 3/10 |

[V3 evaluation](models/research_evaluation_v3.json) · [Visual contact sheet](examples/v3_redesign_contact_sheet.png)

## Limitations & Scientific Honesty

- [`aesthetic_cnn_v1.npz`](models/aesthetic_cnn_v1.npz) achieved **100% held-out accuracy** on controlled, eight-class procedural synthetic archetypes used for training and testing. The split contained 640 training patches and 192 held-out patches. At inference, the system blends 70% CNN probabilities with 30% computer-vision priors. Training and evaluating on a real-world art dataset is future work. [Aesthetic CNN metrics](models/aesthetic_cnn_v1_metrics.json)
- Visual impact (`V`), contrast and color (`C`), composition (`L`), and style match (`A`) are deterministic engineering heuristics. They have no learned calibration to subjective human taste.
- `PreferenceModel` and `ReferenceGuidance` are implemented and tested at the Python API level. Desktop users currently have no PySide6 controls for these features. [Preference model](designqc/optimization/preferences.py) · [Reference guidance](designqc/planning/reference.py) · [API tests](tests/test_v2_milestone6_experimental.py)

## Team Contributions

*Before submission, add each team member’s name and summarize their contributions to implementation, experiments, documentation, and review.*

## AI Assistance Disclosure

*Before submission, list any AI tools used, describe the tasks they assisted with, and record how the authors reviewed and verified the resulting work.*
