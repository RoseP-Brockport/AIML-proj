# DesignQC Studio — Verified Report Facts Dump (`Christianproj`)

> **Audit Scope & Provenance**: Read-only ground-truth extraction from `Christianproj/` source files, `.npz` checkpoint metadata, and `.json` benchmark artifacts (no edits to `engine/` or `designqc/`). All numbers, tensor shapes, parameter counts, splits, metrics, LOC counts, and paths below were directly observed in files and inspection outputs.

---

## 1. Repository & Hygiene Audit

### 1.1 Classifier Path Resolution & Hardcoded `defect_cnn_v1` / `defect_cnn_v2` References

**Core Runtime (`designqc/`):**
- `designqc/ui/app.py` (L56, L98): **No hardcoded `v1`/`v2` path.** Imports `DEFAULT_CLASSIFIER_PATH` from `designqc.optimization.refiner` and calls `DefectClassifierModel.load(DEFAULT_CLASSIFIER_PATH, backend="im2col")`.
- `designqc/classifier/analyzer.py`: **No hardcoded checkpoint path.** Accepts `classifier: DefectClassifierModel` as an argument in `analyze_artwork_quality(...)`.
- `designqc/optimization/refiner.py` (L48–L58): Defines ordered fallback list:
  1. `REPO_ROOT / "models" / "defect_cnn_v4_realworld.npz"` *(present -> resolves as `DEFAULT_CLASSIFIER_PATH`)*
  2. `REPO_ROOT / "models" / "defect_cnn_v4.npz"`
  3. `REPO_ROOT / "models" / "defect_cnn_v2.npz"`
  4. `REPO_ROOT / "models" / "defect_cnn_v1.npz"`
  *(Note: `defect_cnn_v3.npz` is not in `_CLASSIFIER_CANDIDATES`.)*
- `designqc/classifier/aesthetic.py` (L39): `DEFAULT_AESTHETIC_CKPT = get_bundle_root() / "models" / "aesthetic_cnn_v1.npz"`.

**All Other `.py`, `.md`, and `.json` References to `defect_cnn_v1` / `defect_cnn_v2`:**

| File | Lines | Purpose / Finding |
|---|---|---|
| `scripts/build_exe.py` | L34–36, L40 | Bundles `defect_cnn_v1.npz`, `defect_cnn_v2.npz`, `defect_cnn_v4_realworld.npz`, `aesthetic_cnn_v1.npz` (and `defect_cnn_v4.npz` if present). |
| `scripts/benchmark_conv.py` | L46 | Loads `models/defect_cnn_v1.npz` as fixed topology reference for convolution backend timing. |
| `scripts/train_defect_classifier.py` | L130, L183 | Output paths for V1 trainer (`models/defect_cnn_v1.npz`, `models/defect_cnn_v1_metrics.json`). |
| `scripts/train_defect_classifier_v2.py` | L1, L128, L137, L177, L196–197, L202 | Warm-starts V2 from `defect_cnn_v1.npz` and compares `v1_baseline` vs `v2_candidate`. |
| `scripts/train_defect_classifier_v3.py` | L142, L144, L146 | Initializes/benchmarks V3 against `defect_cnn_v2.npz` (fallback `defect_cnn_v1.npz`). |
| `scripts/train_defect_classifier_v4.py` | L101–102 | Default `--baseline` lookup order `("v3", "v2", "v1")` when `--baseline` is omitted. |
| `scripts/evaluate_cnn_ablation.py` | L186–187 | Compares `defect_cnn_v1` (`v1_metrics`, `defect_cnn_v1.npz`) against `32x32_8class` and `64x64_5class`. |
| `scripts/evaluate_research.py` | L101 | Historical V1 6-case ablation (`defect_cnn_v1.npz`). |
| `scripts/evaluate_research_extended.py` | L150 | Historical V1 12-case ablation (`defect_cnn_v1.npz`). |
| `scripts/evaluate_v2_ablation.py` | L148–149 | Loads `defect_cnn_v1.npz` (Method D) and `defect_cnn_v2.npz` (Methods E, F, and unified evaluator). |
| `scripts/generate_research_figures.py` | L70 | Reads `models/defect_cnn_v1_metrics.json` for confusion matrix/F1 figure. |
| `tests/test_defect_model.py` | L23–24 | Tests backward-compatible loading of `CKPT_V1` and `CKPT_V2` alongside `v4`. |
| `tests/test_milestone2_qa.py` | L15 | Uses `defect_cnn_v1.npz` for M2 QA regression test. |
| `tests/test_milestone3_refiner.py` | L17 | Uses `defect_cnn_v1.npz` for M3 refiner regression test. |
| `tests/test_p2_extensions.py` | L26 | Uses `defect_cnn_v1.npz` for heatmap/GA/UI role regression test. |
| `tests/test_v2_milestone1_intelligence.py` | L24 | Uses `defect_cnn_v1.npz` for V2 M1 regression test. |
| `tests/test_v2_milestone4_cnn_generalization.py` | L22–23, L144, L160 | Tests `CKPT_V1`, `CKPT_V2`, `defect_cnn_v4.npz`, and asserts `DEFAULT_CLASSIFIER_PATH.name == "defect_cnn_v4_realworld.npz"`. |
| `tests/test_v2_milestone6_experimental.py` | L18 | Uses `defect_cnn_v2.npz` for reference/preference/assisted Mode C test. |
| `tests/test_v3_art_direction.py` | L22 | Uses `models/defect_cnn_v2.npz` for V3 art direction regression test. |
| `docs/USAGE.md` | L9 | **Stale documentation**: still states *"DesignQC uses `defect_cnn_v2.npz` by default"* (actual code default is `defect_cnn_v4_realworld.npz`). |
| `docs/archive/BLUEPRINT_AND_SPECS.md` | L27, L59, L72–73, L168 | Archived V2/V4 spec still lists `defect_cnn_v2.npz` as primary defect classifier. |
| `docs/archive/PROJECT_STATUS.md`, `TASKS.md`, `TEST_RESULTS.md`, `docs/RESEARCH_REPORT.md`, `README.md` | Various | Historical V1–V4 documentation and progression tables. |
| `models/defect_cnn_v1_metrics.json`, `v2`, `v3` | Various | JSON evaluation labels (`"defect_cnn_v1"`, `"defect_cnn_v2"`). |

---

### 1.2 Leftover Absolute Paths (`D:\`, `C:\`, `file:///`, `/home/Blake/`)

Scanned all `.py`, `.md`, and `.json` files in `Christianproj/` (plus checked `vendor/photocraft/PhotoCraftData/` and `codebase.txt`):
- **`/home/Blake/` hits**: **0** across all `.py`, `.md`, `.json`, and `codebase.txt` files.
- **Leftover `D:\`, `C:\`, `file:///` hits**:

| File | Lines | Exact Occurrence & Classification |
|---|---|---|
| `designqc/adapters/photocraft/client.py` | L80 | Docstring only: `"""Locate the pinned PhotoCraft CLI binary without touching user C:\ paths."""` |
| `scripts/build_exe.py` | L1 | Module docstring only: `"""Build a standalone Windows DesignQC-Studio.exe bundle strictly inside D:\DesignQC-Project."""` |
| `scripts/build_native_conv.py` | L16–18 | Windows MSVC `vcvars64.bat` search paths (`C:\Program Files (x86)\Microsoft Visual Studio\...`, guarded by `sys.platform == "win32"`). |
| `scripts/evaluate_v3_visual_suite.py` | L26–27 | `ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 40)` and `arial.ttf` inside `try ... except Exception:` with `ImageFont.load_default()` fallback. |
| `examples/demo_manifest.json` | L2, L4, L14, L55, L815, L829 | Recorded Windows run paths: `"D:\\DesignQC-Project\\examples\\..."` (including `_refine_1796669112331_25040` staged/proxy paths). |
| `examples/demo_report.json` | L2–5 | Recorded Windows run paths: `"D:\\DesignQC-Project\\examples\\..."`. |
| `models/defect_cnn_v1_metrics.json` | L2 | Relative Windows backslash path: `"model_path": "models\\defect_cnn_v1.npz"`. |
| `docs/archive/ARCHITECTURE.md` | L19 | Note referencing `D:\` (`kept strictly on D:\`). |
| `docs/archive/BLUEPRINT_AND_SPECS.md` | L3 | `**Repository:** D:\DesignQC-Project` |
| `docs/archive/TEST_RESULTS.md` | L3–4, L30, L33, L37, L40, L47 | Windows `.venv` commands (`D:\DesignQC-Project\.venv\Scripts\...`) and `file:///D:/DesignQC-Project/examples/...` links. |
| `codebase.txt` *(unignored dump)* | L12517+ | Contains stale `file:///d:/DesignQC-Project/...` and `D:\DesignQC-Project\.venv` paths from an earlier snapshot. |

---

### 1.3 Native C Convolution (`engine/native/conv2d.c` vs `conv2d.dll` & `conv2d.so`)

- **`Christianproj/engine/native/conv2d.c`** (`327` lines, `13,528` bytes): Byte-for-byte **identical** to `defect-cnn/engine/native/conv2d.c` (`diff -u` returned exit code `0`, no differences).
- **`Christianproj/engine/native/conv2d.dll`** (`107,520` bytes, PE32+ x86-64 DLL, PE `TimeDateStamp = 1796667995` -> `2026-12-07T18:26:35Z` / `Mon Dec 7 13:26:35 2026`):
  - **Exports (4 symbols verified in PE Export Table)**: `conv2d_backward_f32`, `conv2d_backward_f64`, `conv2d_forward_f32`, `conv2d_forward_f64`.
  - **ABI & Stride Compatibility (verified via `objdump -d` disassembly)**:
    - `conv2d_forward_f32` (`0x180001ed0`) reads all 15 arguments matching `conv2d.c` and `engine/c_bridge.py` (`X, W, b, Y, N, C_in, H, W_in, C_out, kH, kW, stride, pad, H_out, W_out`), executes `ceil_div_pos(..., stride)` (`idiv %ebp`), and branches on `cmp $0x1, %ebp` (`stride == 1` fast path vs general `oh * stride` loop).
    - `conv2d_backward_f32` (`0x180001000`) reads all 17 arguments matching `conv2d.c`, executes `ceil_div_pos(..., stride)` (`idiv %ebp`), and branches on `cmp $0x1, %ebp`.
    - `conv2d_forward_f64` (`0x1800024e0`) and `conv2d_backward_f64` (`0x180001830`) each contain the 4 `idiv` (`ceil_div_pos(..., stride)`) instructions matching `conv2d.c`.
  - *Caveat*: Windows PE `conv2d.dll` cannot be executed natively on this Linux host; binary compatibility was verified statically from PE headers, export table, and x86-64 disassembly.
- **`Christianproj/engine/native/conv2d.so`** (`23,664` bytes, POSIX shared library built `Dec 13 20:45`): Present in `engine/native/` and **ignored** by `.gitignore` (`*.so`).

---

### 1.4 Large, Temporary, and Git-Ignored Files (GitHub Push Hygiene)

Note: `Christianproj/` currently has **no `.git` directory** in this workspace snapshot. Checking `.gitignore` against directory contents:

**Files / Directories Already Excluded by `.gitignore`:**
- `vendor/` (`457 MB` total — includes `vendor/photocraft/photocraft.exe` `330,543,480` B, `photocraft-cli.exe` `147,324,280` B, and runtime `PhotoCraftData/logs/photocraft.log` `73,752` B)
- `data/` (`19 MB` total — `data/mnist.npz` `11,490,434` B, `data/synthetic_defects/defect_patches_32.npz` `7,604,879` B, `defect_patches_meta.json`)
- `.pytest_tmp/` (`3.1 MB` total, including temp `v4.npz` `328,370` B)
- `.pytest_cache/` (`40 KB`)
- `engine/native/conv2d.so` (`24 KB`, matched by `*.so`)
- `__pycache__/` (`__pycache__/`)

**Large / Unwanted Files NOT Excluded by `.gitignore`:**
- **`codebase.txt`** (`871,803` bytes / `852 KB` at repo root): Full concatenated snapshot of an older repository state containing stale `D:\DesignQC-Project` / `file:///d:/` references. **Should be deleted or added to `.gitignore` before pushing to GitHub.**
- **Tracked binary assets & checkpoints (intentional or review-worthy for repo size)**:
  - `examples/` (`5.6 MB` total): `v3_redesign_contact_sheet.png` (`1,605,359` B), `research_ab_pairs/11_artistic_grain_grunge_blind_ab.png` (`1,285,928` B), `research_ab_pairs/05_excessive_noise_blind_ab.png` (`708,392` B), `v2_before_after_showcase.png` (`488,990` B), `demo_refined.pcraft` (`268,325` B), `v4_dramatic_styles_and_force_comp.png` (`259,021` B), `research_ab_pairs/06_jpeg_q14_blind_ab.png` (`217,781` B).
  - `models/*.npz` (`~1.77 MB` across 6 checkpoints): `defect_cnn_v4_realworld.npz` (`332,812` B), `defect_cnn_v4.npz` (`332,747` B), `defect_cnn_v2.npz` (`294,442` B), `defect_cnn_v1.npz` (`294,395` B), `aesthetic_cnn_v1.npz` (`284,889` B), `defect_cnn_v3.npz` (`166,312` B).
  - `engine/native/conv2d.dll` (`107,520` B).

---

## 2. Exact Model Architectures (Layer-by-Layer)

All CNNs operate on `NCHW` `float32` inputs scaled to `[0.0, 1.0]` with shape `(N, 3, 32, 32)` (shown below for `N = 1`). All `Conv2D` and `Linear` layers use He initialization (`sqrt(2 / fan_in)`) and zero-initialized biases.

### 2.1 `defect_cnn_v1`, `defect_cnn_v2`, `defect_cnn_v3` (`build_defect_cnn(..., arch="v1")`)
Total trainable parameters: **`44,029`** (`0` non-trainable state buffers).

| # | Layer | Hyperparameters | Input Shape | Output Shape | Trainable Params | State Buffers |
|---|---|---|---|---|---:|---:|
| 0 | `Conv2D` | `in=3, out=16, k=3×3, s=1, p=1` | `(1, 3, 32, 32)` | `(1, 16, 32, 32)` | `448` (`432 W + 16 b`) | `0` |
| 1 | `ReLU` | — | `(1, 16, 32, 32)` | `(1, 16, 32, 32)` | `0` | `0` |
| 2 | `Conv2D` | `in=16, out=24, k=3×3, s=1, p=1` | `(1, 16, 32, 32)` | `(1, 24, 32, 32)` | `3,480` (`3,456 W + 24 b`) | `0` |
| 3 | `ReLU` | — | `(1, 24, 32, 32)` | `(1, 24, 32, 32)` | `0` | `0` |
| 4 | `MaxPool2D` | `pool=2×2, s=2` | `(1, 24, 32, 32)` | `(1, 24, 16, 16)` | `0` | `0` |
| 5 | `Conv2D` | `in=24, out=32, k=3×3, s=1, p=1` | `(1, 24, 16, 16)` | `(1, 32, 16, 16)` | `6,944` (`6,912 W + 32 b`) | `0` |
| 6 | `ReLU` | — | `(1, 32, 16, 16)` | `(1, 32, 16, 16)` | `0` | `0` |
| 7 | `MaxPool2D` | `pool=2×2, s=2` | `(1, 32, 16, 16)` | `(1, 32, 8, 8)` | `0` | `0` |
| 8 | `MaxPool2D` | `pool=2×2, s=2` | `(1, 32, 8, 8)` | `(1, 32, 4, 4)` | `0` | `0` |
| 9 | `Flatten` | — | `(1, 32, 4, 4)` | `(1, 512)` | `0` | `0` |
| 10 | `Linear` | `512 -> 64` | `(1, 512)` | `(1, 64)` | `32,832` (`32,768 W + 64 b`) | `0` |
| 11 | `ReLU` | — | `(1, 64)` | `(1, 64)` | `0` | `0` |
| 12 | `Linear` | `64 -> 5` | `(1, 64)` | `(1, 5)` | `325` (`320 W + 5 b`) | `0` |
| **Total** | | | | | **`44,029`** | **`0`** |

### 2.2 `defect_cnn_v4` & `defect_cnn_v4_realworld` (`build_defect_cnn_v4(...)`)
Total trainable parameters: **`87,237`** (`464` non-trainable `BatchNorm2d` `running_mean`/`running_var` state buffers).

| # | Layer | Hyperparameters | Input Shape | Output Shape | Trainable Params | State Buffers |
|---|---|---|---|---|---:|---:|
| 0 | `Conv2D` | `in=3, out=24, k=3×3, s=1, p=1` | `(1, 3, 32, 32)` | `(1, 24, 32, 32)` | `672` (`648 W + 24 b`) | `0` |
| 1 | `BatchNorm2d` | `C=24, eps=1e-5, mom=0.1` | `(1, 24, 32, 32)` | `(1, 24, 32, 32)` | `48` (`24 γ + 24 β`) | `48` (`24 μ + 24 σ²`) |
| 2 | `ReLU` | — | `(1, 24, 32, 32)` | `(1, 24, 32, 32)` | `0` | `0` |
| 3 | `Conv2D` | `in=24, out=32, k=3×3, s=2, p=1` | `(1, 24, 32, 32)` | `(1, 32, 16, 16)` | `6,944` (`6,912 W + 32 b`) | `0` |
| 4 | `BatchNorm2d` | `C=32, eps=1e-5, mom=0.1` | `(1, 32, 16, 16)` | `(1, 32, 16, 16)` | `64` | `64` |
| 5 | `ReLU` | — | `(1, 32, 16, 16)` | `(1, 32, 16, 16)` | `0` | `0` |
| 6 | `Conv2D` | `in=32, out=48, k=3×3, s=1, p=1` | `(1, 32, 16, 16)` | `(1, 48, 16, 16)` | `13,872` (`13,824 W + 48 b`) | `0` |
| 7 | `BatchNorm2d` | `C=48, eps=1e-5, mom=0.1` | `(1, 48, 16, 16)` | `(1, 48, 16, 16)` | `96` | `96` |
| 8 | `ReLU` | — | `(1, 48, 16, 16)` | `(1, 48, 16, 16)` | `0` | `0` |
| 9 | `Conv2D` | `in=48, out=64, k=3×3, s=2, p=1` | `(1, 48, 16, 16)` | `(1, 64, 8, 8)` | `27,712` (`27,648 W + 64 b`) | `0` |
| 10 | `BatchNorm2d` | `C=64, eps=1e-5, mom=0.1` | `(1, 64, 8, 8)` | `(1, 64, 8, 8)` | `128` | `128` |
| 11 | `ReLU` | — | `(1, 64, 8, 8)` | `(1, 64, 8, 8)` | `0` | `0` |
| 12 | `Conv2D` | `in=64, out=64, k=3×3, s=1, p=1` | `(1, 64, 8, 8)` | `(1, 64, 8, 8)` | `36,928` (`36,864 W + 64 b`) | `0` |
| 13 | `BatchNorm2d` | `C=64, eps=1e-5, mom=0.1` | `(1, 64, 8, 8)` | `(1, 64, 8, 8)` | `128` | `128` |
| 14 | `ReLU` | — | `(1, 64, 8, 8)` | `(1, 64, 8, 8)` | `0` | `0` |
| 15 | `GlobalAvgMaxPool2D` | `concat(GlobalAvg, GlobalMax)` | `(1, 64, 8, 8)` | `(1, 128)` | `0` | `0` |
| 16 | `Dropout` | `p=0.2` (training only) | `(1, 128)` | `(1, 128)` | `0` | `0` |
| 17 | `Linear` | `128 -> 5` | `(1, 128)` | `(1, 5)` | `645` (`640 W + 5 b`) | `0` |
| **Total** | | | | | **`87,237`** | **`464`** |

### 2.3 `aesthetic_cnn_v1` (`build_aesthetic_cnn(...)` in `designqc/classifier/aesthetic.py`)
Total trainable parameters: **`44,224`** (`0` state buffers). Note that pooling occurs after every `Conv2D+ReLU` stage (`32 -> 16 -> 8 -> 4`), unlike `defect_cnn_v1` which has two convs before its first `MaxPool2D`.

| # | Layer | Hyperparameters | Input Shape | Output Shape | Trainable Params | State Buffers |
|---|---|---|---|---|---:|---:|
| 0 | `Conv2D` | `in=3, out=16, k=3×3, s=1, p=1` | `(1, 3, 32, 32)` | `(1, 16, 32, 32)` | `448` (`432 W + 16 b`) | `0` |
| 1 | `ReLU` | — | `(1, 16, 32, 32)` | `(1, 16, 32, 32)` | `0` | `0` |
| 2 | `MaxPool2D` | `pool=2×2, s=2` | `(1, 16, 32, 32)` | `(1, 16, 16, 16)` | `0` | `0` |
| 3 | `Conv2D` | `in=16, out=24, k=3×3, s=1, p=1` | `(1, 16, 16, 16)` | `(1, 24, 16, 16)` | `3,480` (`3,456 W + 24 b`) | `0` |
| 4 | `ReLU` | — | `(1, 24, 16, 16)` | `(1, 24, 16, 16)` | `0` | `0` |
| 5 | `MaxPool2D` | `pool=2×2, s=2` | `(1, 24, 16, 16)` | `(1, 24, 8, 8)` | `0` | `0` |
| 6 | `Conv2D` | `in=24, out=32, k=3×3, s=1, p=1` | `(1, 24, 8, 8)` | `(1, 32, 8, 8)` | `6,944` (`6,912 W + 32 b`) | `0` |
| 7 | `ReLU` | — | `(1, 32, 8, 8)` | `(1, 32, 8, 8)` | `0` | `0` |
| 8 | `MaxPool2D` | `pool=2×2, s=2` | `(1, 32, 8, 8)` | `(1, 32, 4, 4)` | `0` | `0` |
| 9 | `Flatten` | — | `(1, 32, 4, 4)` | `(1, 512)` | `0` | `0` |
| 10 | `Linear` | `512 -> 64` | `(1, 512)` | `(1, 64)` | `32,832` (`32,768 W + 64 b`) | `0` |
| 11 | `ReLU` | — | `(1, 64)` | `(1, 64)` | `0` | `0` |
| 12 | `Linear` | `64 -> 8` | `(1, 64)` | `(1, 8)` | `520` (`512 W + 8 b`) | `0` |
| **Total** | | | | | **`44,224`** | **`0`** |

**8 Aesthetic Classes (`AESTHETIC_CLASSES`):** `y2k_depthcore`, `frutiger_aero`, `genx_softclub`, `grunge_experimental`, `minimalist`, `editorial`, `retro_digital`, `clean_professional`. Inference averages `2` thumbnails per image (`32×32` full resize + `32×32` center `68%` crop), temperature `1.15`, blended `0.70 * CNN + 0.30 * CV_prior`.

*(Reference: `scripts/train_mnist_demo.py` also defines `build_mnist_cnn`: `Conv2D(1->8, 3×3, p=1) -> ReLU -> MaxPool2D(2) -> Conv2D(8->16, 3×3, p=1) -> ReLU -> MaxPool2D(2) -> Flatten(784) -> Linear(784->64) -> ReLU -> Linear(64->10)`.)*

---

## 3. Exact Training & Dataset Specifications

### 3.1 Defect Class Order & Loss / Optimizer Primitives
- **5 Defect Classes (`DEFECT_CLASSES`)**: `["clean", "blur", "pixelated", "jpeg_artifacts", "noise"]` (`CLASS_TO_IDX` = `0..4`).
- **Loss (`engine/losses.py`)**: `SoftmaxCrossEntropy` (batch-mean negative log likelihood with `1e-12` epsilon).
- **Optimizer (`engine/optimizer.py`)**: `Adam(beta1=0.9, beta2=0.999, eps=1e-8)`.
- **Temperature Calibration**: Bounded scalar minimization on validation logits over `T ∈ [0.3, 5.0]` (`scipy.optimize.minimize_scalar`, golden-section fallback in `train_utils.py`).

### 3.2 KADID-10k Reference Source Split (`I01`–`I81`, `seed=2026`)
`designqc/classifier/kadid.py` partitions the `81` pristine reference IDs (`1..81`) via `_split_sources(sorted(references), train_ratio=0.70, val_ratio=0.15, rng=np.random.default_rng(2026))`:
- **Train (`57` references, `70.4%`)**: `[2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 20, 23, 26, 29, 30, 31, 32, 33, 34, 36, 38, 39, 40, 42, 44, 45, 46, 47, 48, 49, 52, 53, 56, 57, 58, 59, 60, 61, 62, 63, 65, 66, 67, 68, 69, 70, 71, 73, 75, 78, 79, 80]`
- **Val (`12` references, `14.8%`)**: `[1, 3, 21, 22, 25, 28, 37, 54, 55, 74, 77, 81]`
- **Test (`12` references, `14.8%`)**: `[5, 14, 24, 27, 35, 41, 43, 50, 51, 64, 72, 76]`
- **Distortion ID Mapping (`KADID_DISTORTION_TO_CLASS`)**:
  - `blur`: `1` (Gaussian), `2` (Lens), `3` (Motion)
  - `jpeg_artifacts`: `10` (JPEG compression)
  - `noise`: `11` (White), `12` (Color white), `13` (Impulse), `14` (Multiplicative)
  - `pixelated`: `21` (Pixelation)
- **Sampling Filter**: `patches_per_class_per_source = 16`, `min_edge = 12.0`, `min_std = 14.0` -> `57×16×5 = 4,560` train, `12×16×5 = 960` val (`192`/class), `12×16×5 = 960` test (`192`/class).

### 3.3 Version-by-Version Training Progression (`v1 → v2 → v3 → v4 → v4_realworld`)

| Property | `defect_cnn_v1` | `defect_cnn_v2` | `defect_cnn_v3` | `defect_cnn_v4` | `defect_cnn_v4_realworld` |
|---|---|---|---|---|---|
| **Script** | `train_defect_classifier.py` | `train_defect_classifier_v2.py` | `train_defect_classifier_v3.py` | `train_defect_classifier_v4.py` | `train_defect_classifier_v4.py` |
| **Init / Warm-start** | Scratch (`seed=42`) | From `defect_cnn_v1.npz` | From `defect_cnn_v2.npz` | Scratch (`arch="v4"`, `seed=2026`) | From scratch or `v4` (`v4_realworld.npz` meta omits `init_from`) |
| **Datasets** | V1 synthetic (`160` sources × `5` patches/cls, `seed=42`) | V2 diverse + classic (`160` sources × `5` patches/cls, `source_offset=1000`, `seed=2026`) | KADID (`81` refs, levels `[2,3,4,5]`, `16`/cls) + V2 (`160` sources × `5`/cls) | KADID (`81` refs, levels `[2,3,4,5]` default, `16`/cls) + V2 (`160` sources × `5`/cls) | KADID (`81` refs, **levels `[3,4,5]`**, `16`/cls) + V2 (`160` × `5`) + **Typography/UI (`80` sources × `5`/cls)** (`custom_dir=null`, `v2_train_repeat=1`) |
| **Source Split (tr/va/te)** | `112 / 24 / 24` | `112 / 24 / 24` | KADID `57/12/12` + V2 `112/24/24` | KADID `57/12/12` + V2 `112/24/24` | KADID `57/12/12` + V2 `112/24/24` + Typo `56/12/12` |
| **Patch Split (tr/va/te)** | `2,800 / 600 / 600` | `2,800 / 600 / 600` | `7,360 / 1,560 / 1,560` | `7,360 / 1,560 / 1,560` | `8,760 / 1,860 / 1,860` |
| **Optimizer & Base LR** | `Adam`, `lr=2.5e-3` | `Adam`, `lr=1.1e-3` | `Adam`, `lr=1.0e-3` | `Adam`, `lr=1.5e-3` | `Adam`, `lr=1.8e-3` |
| **LR Schedule** | Constant `2.5e-3` | Step: `5.0e-4` @ ep 7, `2.5e-4` @ ep 10 | Step: `5.0e-4` @ ep 8 (`ceil(0.55*14)`), `2.5e-4` @ ep 12 (`ceil(0.80*14)`) | Cosine annealing `1.5e-3 → 7.5e-5` (`0.05 * lr`) | Cosine annealing `1.8e-3 → 9.0e-5` (`0.05 * lr`) |
| **Regularization** | None | None | None | `Dropout(0.2)`, decoupled weight decay `1e-4` (ndim > 1 params) | `Dropout(0.2)`, decoupled weight decay `1e-4` (ndim > 1 params) |
| **Augmentation** | None | None | None | D4 dihedral (`hflip`, `vflip`, 90° rotations `k∈{0,1,2,3}`) | D4 dihedral (`hflip`, `vflip`, 90° rotations `k∈{0,1,2,3}`) |
| **Epochs / Batch Size** | `16` / `64` | `12` / `96` | `14` / `96` | `16` / `96` | `18` / `96` |
| **Best Val Acc** | `0.8517` (`511/600`, ep 14) | `0.8917` (`535/600`, ep 10) | `0.8564` (`1,336/1,560`, ep 13) | `0.8718` (`1,360/1,560`, ep 15) | `0.9317` (`1,733/1,860`, ep 18) |
| **Train Time (s)** | `268.16 s` | `200.0 s` | `489.11 s` | `657.96 s` | `1,035.42 s` |
| **Calibrated Temp `T`** | `1.3439` | `0.9761` | `1.0369` | `0.7867` | `0.9393` |

*(Note: `aesthetic_cnn_v1` in `scripts/train_aesthetic_cnn.py`: `40` train + `12` held-out artworks/class × `8` classes × `2` crops/artwork = `640` train / `192` test patches; `Adam(lr=2.5e-3)`, `batch_size=32`, `epochs=28`, `temperature=1.15`, `heldout_accuracy=1.0`.)*

---

## 4. All Verified Metrics Tables

### 4.1 Convolution Backend Benchmark (`models/conv_benchmark.json`)

| Scope | Metric | Naive Python | `im2col` + BLAS | Native C (`conv2d.dll`) |
|---|---|---:|---:|---:|
| **Single `32×32` patch** | `mean_ms` | `2484.504` | `1.283` | `2.846` |
| | `min_ms` | `2484.504` | `1.07` | `2.577` |
| | `peak_py_kb` | `370.69` | `1175.02` | `373.15` |
| | `max_abs_diff_vs_naive` | `0.0` | `7.230e-06` | `0.0` |
| | `patches_per_sec` | `0.4` | `779.42` | `351.37` |
| | `speedup_vs_naive` | `1.0×` | `1936.48×` | `872.98×` |
| **Batch `8 × 32×32`** | `mean_ms` | `19190.581` | `16.377` | `21.588` |
| | `min_ms` | `19190.581` | `15.011` | `20.835` |
| | `peak_py_kb` | `null` | `11299.02` | `2949.15` |
| | `max_abs_diff_vs_naive` | `0.0` | `3.807e-05` | `0.0` |
| | `patches_per_sec` | `0.42` | `488.49` | `370.58` |
| | `speedup_vs_naive` | `1.0×` | `1171.8×` | `888.95×` |
| **Artwork QA (`8` patches)** | `mean_ms` | `18977.859` | `26.397` | `32.103` |
| | `min_ms` | `18977.859` | `25.738` | `30.236` |
| | `peak_py_kb` | `null` | `11828.15` | `5042.22` |
| | `clean_score` | `0.5893` | `0.5893` | `0.5893` |
| | `speedup_vs_naive` | `1.0×` | `718.94×` | `591.16×` |
| **Batch `32 × 32×32`** | `mean_ms` | — | `63.73` | `84.518` |
| | `min_ms` | — | `61.342` | `82.352` |
| | `peak_py_kb` | — | `45193.02` | `11781.15` |
| | `max_abs_diff_vs_im2col` | — | `0.0` | `2.204e-05` |
| | `patches_per_sec` | — | `502.12` | `378.62` |

---

### 4.2 5-Version Defect CNN Progression (`defect_cnn_v1` → `v4_realworld`)

#### Summary Table Across All Benchmarks

| Benchmark / Metric | `v1` | `v2` | `v3` | `v4` | `v4_realworld` |
|---|---:|---:|---:|---:|---:|
| `v1_synthetic_test` Acc / Macro-F1 | `0.8650` / `0.8634`* | `0.8367` / `0.8366` | `0.8633` / `0.8626` | `0.8817` / `0.8809` | **`0.8983` / `0.8978`** |
| `v2_diverse_test` Acc / Macro-F1 | `0.7317` / `0.7233` | `0.8433` / `0.8401` | `0.8583` / `0.8567` | `0.8650` / `0.8641` | **`0.8817` / `0.8813`** |
| `disjoint_real_style_val` Acc / Macro-F1 | `0.7260` / `0.7142` | `0.8687` / `0.8665` | `0.8647` / `0.8630` | `0.8767` / `0.8755` | **`0.9173` / `0.9171`** |
| `kadid_test` (levels 2–5) Acc / Macro-F1 | — | `0.5281` / `0.4799` | `0.8406` / `0.8422` | **`0.8573` / `0.8593`** | — |
| `kadid_test_levels_3_to_5` Acc / Macro-F1 | — | — | — | `0.9198` / `0.9206` | **`0.9573` / `0.9576`** |
| `typography_ui_test` Acc / Macro-F1 | — | — | — | `0.7900` / `0.7825` | **`0.9433` / `0.9428`** |
| `typography_clean_stress` (`120` patches) | `0.4750` (`mean_p=0.4650`) | `0.9083` (`mean_p=0.8657`) | `0.8833` (`mean_p=0.8661`) | `0.8833` (`mean_p=0.7960`) | **`0.9833` (`mean_p=0.9310`)** |
| `typography_clean_stress` JPEG FP / Pix FP | `0.4750` / `0.0417` | `0.0667` / `0.0167` | `0.0667` / `0.0417` | `0.0750` / `0.0167` | **`0.0000` / `0.0167`** |
| `qa_clean_poster_fp` (`12` posters) FDR / Flags / Mean Clean | — | — | — | `1.0` (`16`, `0.7401`) | **`0.5` (`7`, `0.8605`)** |
| Inference latency (`288` samples, `bs=96`, `im2col`) | — | — | `1.7631 ms/sample` (`169.256 ms/96`) | `1.6756 ms/sample` (`160.857 ms/96`)† | `2.3802 ms/sample` (`228.497 ms/96`) |

*\*`v1` Macro-F1 `0.8634` is recorded in `defect_cnn_v2_metrics.json` under `v1_baseline.v1_synthetic_test`; `defect_cnn_v1_metrics.json` does not include the `macro_f1` field. †In `defect_cnn_v4_realworld_metrics.json`, baseline `defect_cnn_v4` measured `1.6848 ms/sample` (`161.745 ms/96`).*

#### Per-Class Metrics & Confusion Matrices (Rows = True `[clean, blur, pixelated, jpeg_artifacts, noise]`, Cols = Predicted)

**1. `defect_cnn_v1` on `v1_synthetic_test` (`support = 120`/class, `acc = 0.8650`, `defect_cnn_v1_metrics.json`):**

| Class | Precision | Recall | F1 | FPR | Support |
|---|---:|---:|---:|---:|---:|
| `clean` | `0.7265` | `0.7083` | `0.7173` | `0.0667` | `120` |
| `blur` | `0.9084` | `0.9917` | `0.9482` | `0.0250` | `120` |
| `pixelated` | `0.7304` | `0.7000` | `0.7149` | `0.0646` | `120` |
| `jpeg_artifacts` | `0.9487` | `0.9250` | `0.9367` | `0.0125` | `120` |
| `noise` | `1.0000` | `1.0000` | `1.0000` | `0.0000` | `120` |

Confusion matrix: `[[85, 1, 30, 4, 0], [0, 119, 0, 1, 0], [30, 5, 84, 1, 0], [2, 6, 1, 111, 0], [0, 0, 0, 0, 120]]`.
Artistic edge cases (`defect_cnn_v1_metrics.json`): `intentional_film_grain -> noise` (`raw=0.9999, cal=0.9991`), `intentional_pixel_art -> pixelated` (`raw=0.9977, cal=0.9893`), `intentional_soft_glow -> blur` (`raw=0.9386, cal=0.8778`).

**2. `defect_cnn_v2` (`defect_cnn_v2_metrics.json`):**
- `v2_diverse_test` (`acc=0.8433, macro_f1=0.8401, support=120/cls`):
  - `clean`: P `0.8316`, R `0.6583`, F1 `0.7349`, FPR `0.0333` | `blur`: P `0.7547`, R `1.0`, F1 `0.8602`, FPR `0.0813` | `pixelated`: P `0.8519`, R `0.7667`, F1 `0.8070`, FPR `0.0333` | `jpeg_artifacts`: P `0.8051`, R `0.7917`, F1 `0.7983`, FPR `0.0479` | `noise`: P `1.0`, R `1.0`, F1 `1.0`, FPR `0.0`.
  - CM: `[[79, 6, 14, 21, 0], [0, 120, 0, 0, 0], [13, 13, 92, 2, 0], [3, 20, 2, 95, 0], [0, 0, 0, 0, 120]]`.
- `disjoint_real_style_val` (`acc=0.8687, macro_f1=0.8665, support=300/cls`):
  - `clean`: P `0.8168`, R `0.7133`, F1 `0.7616`, FPR `0.04` | `blur`: P `0.8177`, R `0.9867`, F1 `0.8943`, FPR `0.055` | `pixelated`: P `0.8229`, R `0.79`, F1 `0.8061`, FPR `0.0425` | `jpeg_artifacts`: P `0.892`, R `0.8533`, F1 `0.8722`, FPR `0.0258` | `noise`: P `0.9967`, R `1.0`, F1 `0.9983`, FPR `0.0008`.
  - CM: `[[214, 18, 41, 26, 1], [0, 296, 4, 0, 0], [36, 22, 237, 5, 0], [12, 26, 6, 256, 0], [0, 0, 0, 0, 300]]`.
- `v1_synthetic_test` (`acc=0.8367, macro_f1=0.8366`):
  - `clean`: P `0.693`, R `0.6583`, F1 `0.6752`, FPR `0.0729` | `blur`: P `0.8623`, R `0.9917`, F1 `0.9225`, FPR `0.0396` | `pixelated`: P `0.6744`, R `0.725`, F1 `0.6988`, FPR `0.0875` | `jpeg_artifacts`: P `0.98`, R `0.8167`, F1 `0.8909`, FPR `0.0042` | `noise`: P `1.0`, R `0.9917`, F1 `0.9958`, FPR `0.0`.
  - CM: `[[79, 1, 39, 1, 0], [0, 119, 0, 1, 0], [28, 5, 87, 0, 0], [6, 13, 3, 98, 0], [1, 0, 0, 0, 119]]`.

**3. `defect_cnn_v3` (`defect_cnn_v3_metrics.json`):**
- `kadid_test` (`acc=0.8406, macro_f1=0.8422, support=192/cls`; vs `v2` `acc=0.5281, macro_f1=0.4799`):
  - `clean`: P `0.7182`, R `0.6771`, F1 `0.6971`, FPR `0.0664` | `blur`: P `0.8736`, R `0.8281`, F1 `0.8503`, FPR `0.0299` | `pixelated`: P `0.9570`, R `0.9271`, F1 `0.9418`, FPR `0.0104` | `jpeg_artifacts`: P `0.6933`, R `0.8125`, F1 `0.7482`, FPR `0.0898` | `noise`: P `0.9892`, R `0.9583`, F1 `0.9735`, FPR `0.0026`.
  - CM: `[[130, 15, 5, 40, 2], [9, 159, 0, 24, 0], [7, 2, 178, 5, 0], [27, 6, 3, 156, 0], [8, 0, 0, 0, 184]]`.
- `v2_diverse_test` (`acc=0.8583, macro_f1=0.8567`): CM `[[89, 6, 9, 14, 2], [0, 119, 1, 0, 0], [3, 13, 101, 3, 0], [8, 21, 3, 88, 0], [0, 0, 2, 0, 118]]`.
- `v1_synthetic_test` (`acc=0.8633, macro_f1=0.8626`): CM `[[95, 1, 20, 1, 3], [0, 117, 1, 2, 0], [23, 5, 92, 0, 0], [8, 17, 1, 94, 0], [0, 0, 0, 0, 120]]`.
- `disjoint_real_style_val` (`acc=0.8647, macro_f1=0.8630`): CM `[[218, 18, 25, 38, 1], [1, 292, 4, 3, 0], [19, 22, 255, 3, 1], [23, 36, 6, 235, 0], [1, 0, 2, 0, 297]]`.

**4. `defect_cnn_v4` (`defect_cnn_v4_metrics.json`):**
- `kadid_test` (`acc=0.8573, macro_f1=0.8593, support=192/cls`):
  - `clean`: P `0.7614`, R `0.6979`, F1 `0.7283`, FPR `0.0547` | `blur`: P `0.8927`, R `0.8229`, F1 `0.8564`, FPR `0.0247` | `pixelated`: P `0.9833`, R `0.9219`, F1 `0.9516`, FPR `0.0039` | `jpeg_artifacts`: P `0.7045`, R `0.9062`, F1 `0.7927`, FPR `0.0951` | `noise`: P `1.0`, R `0.9375`, F1 `0.9677`, FPR `0.0`.
  - CM: `[[134, 14, 1, 43, 0], [11, 158, 0, 23, 0], [6, 2, 177, 7, 0], [13, 3, 2, 174, 0], [12, 0, 0, 0, 180]]`.
- `v2_diverse_test` (`acc=0.8650, macro_f1=0.8641`): CM `[[93, 6, 10, 10, 1], [0, 118, 1, 1, 0], [8, 11, 99, 2, 0], [7, 12, 7, 94, 0], [2, 0, 3, 0, 115]]`.
- `v1_synthetic_test` (`acc=0.8817, macro_f1=0.8809`): CM `[[85, 2, 33, 0, 0], [0, 117, 0, 3, 0], [11, 5, 104, 0, 0], [3, 13, 1, 103, 0], [0, 0, 0, 0, 120]]`.
- `disjoint_real_style_val` (`acc=0.8767, macro_f1=0.8755`): CM `[[229, 21, 20, 30, 0], [0, 297, 0, 3, 0], [24, 20, 249, 6, 1], [18, 31, 7, 244, 0], [1, 0, 3, 0, 296]]`.

**5. `defect_cnn_v4_realworld` (`defect_cnn_v4_realworld_metrics.json`, candidate vs baseline `defect_cnn_v4`):**
- `kadid_test_levels_3_to_5` (identical to `kadid_test` here because `levels=[3, 4, 5]`; `acc=0.9573, macro_f1=0.9576, support=192/cls`; vs `v4` `acc=0.9198, macro_f1=0.9206`):
  - `clean`: P `0.9227`, R `0.9323`, F1 `0.9275`, FPR `0.0195` | `blur`: P `0.989`, R `0.9375`, F1 `0.9626`, FPR `0.0026` | `pixelated`: P `0.9845`, R `0.9896`, F1 `0.9870`, FPR `0.0039` | `jpeg_artifacts`: P `0.8966`, R `0.9479`, F1 `0.9215`, FPR `0.0273` | `noise`: P `1.0`, R `0.9792`, F1 `0.9895`, FPR `0.0`.
  - CM: `[[179, 2, 0, 11, 0], [4, 180, 0, 8, 0], [0, 0, 190, 2, 0], [7, 0, 3, 182, 0], [4, 0, 0, 0, 188]]`.
- `typography_ui_test` (`acc=0.9433, macro_f1=0.9428, support=60/cls`; vs `v4` `acc=0.7900, macro_f1=0.7825`):
  - `clean`: P `0.8923`, R `0.9667`, F1 `0.9280`, FPR `0.0292` | `blur`: P `0.9231`, R `1.0`, F1 `0.9600`, FPR `0.0208` | `pixelated`: P `0.9655`, R `0.9333`, F1 `0.9492`, FPR `0.0083` | `jpeg_artifacts`: P `0.9434`, R `0.8333`, F1 `0.8850`, FPR `0.0125` | `noise`: P `1.0`, R `0.9833`, F1 `0.9916`, FPR `0.0`.
  - CM: `[[58, 0, 0, 2, 0], [0, 60, 0, 0, 0], [1, 2, 56, 1, 0], [5, 3, 2, 50, 0], [1, 0, 0, 0, 59]]`.
- `disjoint_real_style_val` (`acc=0.9173, macro_f1=0.9171, support=300/cls`):
  - `clean`: P `0.8862`, R `0.8567`, F1 `0.8712`, FPR `0.0275` | `blur`: P `0.8366`, R `0.99`, F1 `0.9069`, FPR `0.0483` | `pixelated`: P `0.9448`, R `0.9133`, F1 `0.9288`, FPR `0.0133` | `jpeg_artifacts`: P `0.9363`, R `0.8333`, F1 `0.8818`, FPR `0.0142` | `noise`: P `1.0`, R `0.9933`, F1 `0.9967`, FPR `0.0`.
  - CM: `[[257, 19, 8, 16, 0], [0, 297, 3, 0, 0], [8, 17, 274, 1, 0], [24, 22, 4, 250, 0], [1, 0, 1, 0, 298]]`.
- `v2_diverse_test` (`acc=0.8817, macro_f1=0.8813`): CM `[[96, 7, 8, 7, 2], [0, 120, 0, 0, 0], [5, 13, 100, 2, 0], [8, 11, 2, 99, 0], [5, 0, 1, 0, 114]]`.
- `v1_synthetic_test` (`acc=0.8983, macro_f1=0.8978`): CM `[[88, 1, 30, 1, 0], [0, 120, 0, 0, 0], [12, 6, 102, 0, 0], [2, 6, 3, 109, 0], [0, 0, 0, 0, 120]]`.

---

### 4.3 Part 1's Updated `scripts/evaluate_v2_ablation.py` (Methods A–F) & `models/research_evaluation_v2.json`

> **Important Ground-Truth Distinction (Verified in `scripts/evaluate_v2_ablation.py`, `models/research_evaluation_v2.json`, and `docs/RESEARCH_REPORT.md` L106–L120):**
> - `scripts/evaluate_v2_ablation.py` was updated in Part 1 to eliminate the historical scoring mismatch: it runs Methods A–F, saves each method's output image, and re-scores all six rendered outputs with a single `_unified_score(...)` objective (`clf_v2`, `use_cnn=True`, `tier="balanced"`, `operating_mode="professional_polish"`, case's `style_profile`), emitting both unified `*_score` and `*_native_score` fields.
> - **However**, `models/research_evaluation_v2.json` has **not yet been regenerated** on Windows with PhotoCraft (it lacks `*_native_score` keys and reflects the historical run with mixed scoring configurations).

**Historical Saved Numbers in `models/research_evaluation_v2.json` (`10` cases):**
- **Aggregates**: `mean_A_orig = 0.8073`, `mean_B_fixed = 0.8269`, `mean_C_heur = 0.9027`, `mean_D_v1 = 0.8213`, `mean_E_v2_search = 0.8928`, `mean_F_v2_ga = 0.8962`, `mean_alt_diversity_mad = 0.0283`, `mean_E_latency_s = 1.107`.
- **Per-Case Scores (`models/research_evaluation_v2.json`)**:

| Case | Style | A (Orig) | B (Fixed) | C (Heur) | D (V1) | E (V2 Search) | F (V2 GA) | E Selected / Key Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `01_minimalist` | `minimalist` | `0.9371` | `0.9834` | `0.9502` | `0.9317` | `1.0495` | `1.0495` | `cons_tone`, alt MAD `0.0085`, `0.664 s` |
| `02_typography` | `editorial` | `0.8029` | `0.7721` | `0.8865` | `0.8432` | `0.8705` | `0.8895` | `bal_tone_vib`, `vignette_blocked=true`, border luma `40.9→35.8` |
| `03_y2k_blurry` | `y2k_depthcore` | `0.6729` | `0.7562` | `0.8858` | `0.7890` | `0.7779` | `0.7779` | `bal_refine`, lap `29.4→113.5` |
| `04_genx_softclub` | `genx_softclub` | `0.8000` | `0.8208` | `0.9700` | `0.8510` | `0.8944` | `0.8944` | `expr_grad_map`, alt MAD `0.0226` |
| `05_grunge_grain` | `grunge_experimental` | `0.8464` | `0.7612` | `0.9447` | `0.9117` | `0.9113` | `0.9202` | `bal_tone_vib`, `grain_preserved=true` |
| `06_frutiger_aero` | `frutiger_aero` | `0.8486` | `0.8800` | `0.9642` | `0.9446` | `0.9370` | `0.9370` | `bal_split_tone`, alt MAD `0.0245` |
| `07_retro_pixel` | `retro_digital` | `0.8356` | `0.9126` | `0.8515` | `0.7480` | `0.9249` | `0.9249` | `bal_tone_vib`, alt MAD `0.0460` |
| `08_blurry_dull` | `clean_professional` | `0.7297` | `0.7710` | `0.8102` | `0.6887` | `0.7971` | `0.7999` | `bal_refine`, lap `4.4→13.3` |
| `09_jpeg_compressed` | `clean_professional` | `0.8217` | `0.8851` | `0.8883` | `0.7547` | `0.9013` | `0.9013` | `tech_cleanup`, alt MAD `0.0364` |
| `10_overlapping_psd` | `clean_professional` | `0.7777` | `0.7264` | `0.8758` | `0.7508` | `0.8640` | `0.8672` | `comp_bal_0`, comp `0.6717→0.8315`, overlap `1.0` |

---

### 4.4 V1 & V3 End-to-End Benchmark JSONs (and Segmentation / Aesthetic JSONs)

#### V1 6-Case Evaluation (`models/research_evaluation.json`)
- **Aggregates**: `mean_score_A_original = 0.6734`, `mean_score_B_fixed = 0.6730`, `mean_score_C_heuristic = 0.6761`, `mean_score_D_cnn = 0.6761`, `mean_score_E_style_cnn = 0.6779`, `fixed_filter_guard_rejections = 0`.
- **Cases (`A / B / C / D / E`)**:
  - `01_blurry_dull`: `0.5635 / 0.5557 / 0.5738 / 0.5738 / 0.5732` (`sharpen_2`)
  - `02_noisy`: `0.6946 / 0.6809 / 0.6924 / 0.6946 / 0.6946` (`orig` on D/E; fixed filter amplified noise `15.001→22.624`)
  - `03_jpeg_artifacts`: `0.6050 / 0.5968 / 0.6213 / 0.6213 / 0.6217` (`sharpen_2`)
  - `04_clean_original`: `0.7872 / 0.8064 / 0.7889 / 0.7889 / 0.7872` (`orig` kept by E)
  - `05_artistic_grain`: `0.7496 / 0.7589 / 0.7496 / 0.7477 / 0.7531` (`bal_refine` on E; D denoised `denoise_bal`)
  - `06_layered_offcenter`: `0.6406 / 0.6395 / 0.6304 / 0.6304 / 0.6375` (`comp_bal_0` on E: `comp_before=0.6368 → comp_after=0.7850`)

#### V1 12-Case Extended Evaluation (`models/research_evaluation_12.json`)
- **Aggregates**: `mean_score_A_original = 0.6731`, `mean_score_B_fixed = 0.6795`, `mean_score_C_heuristic = 0.6727`, `mean_score_D_cnn = 0.6746`, `mean_score_E_style_cnn = 0.6815`, `mean_latency_E_s = 1.348`.
- **Cases (`A / B / C / D / E`)**:
  - `01_blurry_dull_poster`: `0.5942 / 0.5961 / 0.6078 / 0.6078 / 0.6076`
  - `02_blurry_y2k_cover`: `0.5526 / 0.5562 / 0.5666 / 0.5666 / 0.5666`
  - `03_underexposed_graphic`: `0.6985 / 0.7346 / 0.7080 / 0.7080 / 0.7081`
  - `04_weak_contrast`: `0.6810 / 0.7151 / 0.6884 / 0.6884 / 0.6850`
  - `05_excessive_noise`: `0.6808 / 0.6660 / 0.6741 / 0.6808 / 0.6808`
  - `06_jpeg_q14`: `0.6569 / 0.6518 / 0.6774 / 0.6774 / 0.6808`
  - `07_jpeg_q22`: `0.6482 / 0.6432 / 0.6613 / 0.6613 / 0.6635`
  - `08_transparent_logo`: `0.5388 / 0.5344 / 0.5602 / 0.5602 / 0.5602`
  - `09_clean_master_preserve`: `0.8521 / 0.8655 / 0.8521 / 0.8506 / 0.8521`
  - `10_clean_master_pro`: `0.8063 / 0.8276 / 0.8063 / 0.8063 / 0.8063`
  - `11_artistic_grain_grunge`: `0.7200 / 0.7237 / 0.6327 / 0.6418 / 0.7217`
  - `12_layered_poster`: `0.6472 / 0.6404 / 0.6377 / 0.6458 / 0.6447` (`comp_before=0.6596 → comp_after=0.6098`)

#### V3 10-Artwork Art Direction Evaluation (`models/research_evaluation_v3.json`)
- **Hardware recorded**: `"Ryzen 7 5700X / CPU custom CSC434 CNN (im2col)"`
- **Aggregates (`10` artworks)**:
  - `creative_redesign_avg_l1 = 0.0753` (vs `technical_repair_avg_l1 = 0.0196`)
  - `creative_redesign_avg_V = 0.6996`
  - `creative_redesign_avg_Pc = 0.9267`
  - `cnn_changed_decisions = 3` (`01_y2k_aether`, `02_depthcore_abstract`, `08_album_cover_flat`)
- **Per-Artwork `creative_redesign` & CNN Ablation (`research_evaluation_v3.json`)**:

| ID | Style | Strategy (`creative_redesign`) | L1 | `V` | `P_content` | `Q` | Score | `latency_s` | CNN Changed? (`with -> no`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `01_y2k_aether` | `y2k_depthcore` | `experimental_digital` | `0.0551` | `0.5600` | `0.9397` | `0.7584` | `1.0288` | `4.446` | **Yes** (`0.6207` vs `0.5025`) |
| `02_depthcore_abstract` | `y2k_depthcore` | `atmospheric_depth` | `0.1778` | `0.6337` | `0.9131` | `0.7611` | `1.0606` | `4.038` | **Yes** (`0.3334` vs `0.2999`) |
| `03_genx_softclub` | `genx_softclub` | `atmospheric_depth` | `0.0761` | `0.7024` | `0.9277` | `0.8873` | `1.0960` | `3.963` | No (`0.0986`) |
| `04_grunge_album` | `grunge_experimental` | `retro_digital` | `0.0667` | `0.5775` | `0.9865` | `0.9368` | `1.0204` | `3.966` | No (`0.0964`) |
| `05_minimalist_poster` | `minimalist` | `editorial_redesign` | `0.0366` | `0.7392` | `0.9921` | `0.5091` | `1.0387` | `2.670` | No (`0.2426`) |
| `06_typography_heavy` | `editorial` | `editorial_redesign` | `0.0893` | `0.7403` | `0.9488` | `0.5672` | `1.1044` | `2.843` | No (`0.2518`) |
| `07_layered_design` | `y2k_depthcore` | `high_impact_focal` | `0.0937` | `0.8571` | `0.9363` | `0.6956` | `1.1517` | `3.754` | No (`0.5125`) |
| `08_album_cover_flat` | `editorial` | `atmospheric_depth` | `0.0878` | `0.7106` | `0.9707` | `0.5871` | `1.0908` | `2.933` | **Yes** (`0.3434` vs `0.2755`) |
| `09_transparent_png` | `frutiger_aero` | `original` (`kept_original=true`) | `0.0000` | `0.8300` | `1.0000` | `0.8957` | `1.0958` | `2.746` | No (`0.6101`) |
| `10_photo_blurry` | `clean_professional` | `high_impact_focal` | `0.0701` | `0.6449` | `0.6522` | `0.3693` | `0.9600` | `2.792` | No (`0.0772`) |

#### Segmentation Evaluation (`models/segmentation_evaluation.json`) & Aesthetic CNN (`models/aesthetic_cnn_v1_metrics.json`)
- **Segmentation (`segmentation_evaluation.json`)**:
  - `transparent_png_2obj`: `detected_objects=2`, `mask_iou=1.0`, `reposition_safe=true`
  - `flat_bg_poster_2obj`: `detected_objects=2`, `mask_iou=1.0`, `bg_reconstruction_psnr_db=99.0`, `reposition_safe=true`
  - `complex_textured_rejection`: `reposition_safe=false`, `background_recoverable=false`, `rejection_reason="Complex/textured background (border_std=73.0 > 28.0); repositioning rejected to avoid non-recoverable background artifacts."`
- **Aesthetic CNN (`aesthetic_cnn_v1_metrics.json`)**:
  - `train_samples=640`, `test_samples=192`, `heldout_accuracy=1.0`, `per_class_recall = 1.0` across all 8 classes (`y2k_depthcore`, `frutiger_aero`, `genx_softclub`, `grunge_experimental`, `minimalist`, `editorial`, `retro_digital`, `clean_professional`).

---

### 4.5 Patch Size & Class Count Ablation (`models/cnn_ablation_study.json`)

| Variant | Patch Size | Classes | Train / Test | Train Time (s) | Best Val Acc | Test Acc | Batch-16 Infer (ms) |
|---|---:|---:|---|---:|---:|---:|---:|
| `32x32_5class_v1` | `32` | `5` | `2,800 / 600` | `268.16` | `0.8517` | `0.8650` | `30.65` |
| `32x32_8class` | `32` | `8` | `1,512 / 312` | `95.36` | `0.5536` | `0.5833` | `35.70` |
| `64x64_5class` | `64` | `5` | `735 / 165` | `147.39` | `0.6067` | `0.5758` | `134.22` |

**Per-Class F1 / Precision / Recall (`cnn_ablation_study.json`):**
- **`32x32_8class`**: `clean` (`P=0.3429, R=0.3077, F1=0.3243`), `blur` (`P=0.7826, R=0.4615, F1=0.5806`), `pixelated` (`P=0.2500, R=0.3077, F1=0.2759`), `jpeg_artifacts` (`P=0.4754, R=0.7436, F1=0.5800`), `noise` (`P=0.7500, R=1.0000, F1=0.8571`), `oversharpened` (`P=0.9118, R=0.7949, F1=0.8493`), `color_banding` (`P=0.3750, R=0.0769, F1=0.1277`), `weak_contrast` (`P=0.7451, R=0.9744, F1=0.8444`).
- **`64x64_5class`**: `clean` (`P=0.3529, R=0.1818, F1=0.2400`), `blur` (`P=0.5500, R=1.0000, F1=0.7097`), `pixelated` (`P=0.4737, R=0.5455, F1=0.5070`), `jpeg_artifacts` (`P=0.6667, R=0.1818, F1=0.2857`), `noise` (`P=0.7805, R=0.9697, F1=0.8649`).

---

## 5. Codebase Breakdown (Files, LOC, and Complete Test Inventory)

### 5.1 Directory-Level File Counts & Line Counts (LOC)

| Subsystem | Files | Total LOC | File Breakdown (LOC) |
|---|---:|---:|---|
| `engine/` (`.py` + `.c`) | `7` | `1,219` | `layers.py` (`501`), `native/conv2d.c` (`327`), `c_bridge.py` (`173`), `serialization.py` (`78`), `optimizer.py` (`61`), `__init__.py` (`41`), `losses.py` (`38`) |
| `designqc/classifier/` | `7` | `2,071` | `dataset.py` (`663`), `analyzer.py` (`354`), `kadid.py` (`312`), `aesthetic.py` (`305`), `model.py` (`179`), `custom_artwork.py` (`175`), `__init__.py` (`83`) |
| `designqc/analysis/` | `4` | `879` | `composition.py` (`513`), `regions.py` (`243`), `metrics.py` (`94`), `__init__.py` (`29`) |
| `designqc/ui/` | `5` | `2,521` | `app.py` (`1,391`), `widgets.py` (`431`), `charts.py` (`426`), `theme.py` (`268`), `__init__.py` (`5`) |
| `designqc/optimization/` | `6` | `2,924` | `candidates.py` (`1,003`), `refiner.py` (`913`), `evaluator.py` (`762`), `ga.py` (`137`), `preferences.py` (`88`), `__init__.py` (`21`) |
| `designqc/effects/` | `5` | `1,076` | `registry.py` (`418`), `processors.py` (`384`), `lighting.py` (`172`), `localized.py` (`85`), `__init__.py` (`17`) |
| `designqc/adapters/` | `5` | `853` | `photocraft/client.py` (`706`), `photocraft/manifest.py` (`96`), `photocraft/exceptions.py` (`26`), `photocraft/__init__.py` (`24`), `__init__.py` (`1`) |
| `designqc/planning/` | `5` | `773` | `director.py` (`289`), `planner.py` (`210`), `intent.py` (`169`), `reference.py` (`77`), `__init__.py` (`28`) |
| `designqc/segmentation/` | `2` | `604` | `extractor.py` (`585`), `__init__.py` (`19`) |
| `designqc/importers/` | `4` | `354` | `importer.py` (`152`), `models.py` (`100`), `exporter.py` (`86`), `__init__.py` (`16`) |
| `designqc/graphics/` | `3` | `340` | `procedural.py` (`187`), `reuse.py` (`143`), `__init__.py` (`10`) |
| `designqc/profiles/` (`.py` + `.json`) | `11` | `436` | `loader.py` (`79`), `__init__.py` (`5`), `9` style profile `.json` configs (`352` LOC total) |
| `designqc/` (all `.py`, incl. `paths.py` `41`, `__init__.py` `3`) | `50` | `12,523` | Sum of all Python modules under `designqc/` |
| `tests/` | `22` | `3,258` | `22` `test_*.py` files (`96` test functions total) |
| `scripts/` | `19` | `3,540` | Training (`7`), evaluation/benchmark (`6`), figure gen (`1`), UI/CLI (`2`), build (`2`), shared utils (`1`) |
| **Total Core Python + C** (`engine/` + `designqc/` + `tests/` + `scripts/`) | **`98`** | **`20,540`** | `1,219` (`engine`) + `12,523` (`designqc` `.py`) + `3,258` (`tests`) + `3,540` (`scripts`) |

---

### 5.2 Complete Test Suite Inventory (`22` files, `96` test functions)

#### A. Custom CNN Engine & Numerical Gradient Tests (`2` files, `12` tests)
- `tests/test_grad_check.py` (`76` LOC, `1` test): `test_mlp_gradients`
- `tests/test_conv_engine.py` (`347` LOC, `11` tests): `test_conv2d_backend_numerical_parity`, `test_cnn_finite_difference_gradients`, `test_maxpool_nondivisible_grad_check`, `test_adam_and_checkpoint_roundtrip`, `test_conv2d_strided_padded_gradients`, `test_batchnorm_gradients_and_running_statistics`, `test_batchnorm_single_value_per_channel`, `test_global_pool_gradients`, `test_dropout_training_scaling_and_eval_identity`, `test_dropout_gradients`, `test_checkpoint_roundtrip_with_batchnorm_and_dropout`

#### B. Defect Classifier, Dataset Loaders & Generalization Tests (`4` files, `31` tests)
- `tests/test_defect_model.py` (`218` LOC, `11` tests): `test_linear_weights_and_gradients_are_float32`, `test_defect_classifier_checkpoint_round_trips_custom_classes`, `test_defect_cnn_forward_and_backend_parity`, `test_defect_cnn_pretrained_checkpoints_load_and_infer`, `test_temperature_softmax_smooths_probabilities`, `test_defect_cnn_architecture_parameter_counts`, `test_defect_cnn_rejects_unknown_architecture`, `test_defect_cnn_v4_training_reduces_loss`, `test_defect_cnn_v4_eval_backend_parity`, `test_defect_cnn_v4_predict_batch_is_deterministic_and_preserves_mode`, `test_defect_cnn_v4_checkpoint_round_trip`
- `tests/test_kadid_loader.py` (`185` LOC, `7` tests): `test_kadid_filename_parsing_and_default_mapping`, `test_kadid_requires_three_references_and_all_defect_classes`, `test_kadid_sampling_is_source_disjoint_balanced_and_filtered`, `test_kadid_saved_dataset_roundtrip`, `test_load_numpy_cache_without_image_dependencies`, `test_mix_patch_datasets_keeps_patches_and_labels_together`, `test_mix_patch_datasets_validates_classes_and_shapes`
- `tests/test_realworld_datasets.py` (`218` LOC, `5` tests): `test_typography_ui_balanced_source_splits_and_mixing`, `test_custom_artwork_resizing_splits_and_cache`, `test_custom_artwork_validates_source_directory`, `test_custom_artwork_validates_options`, `test_kadid_prefers_sharp_regions_and_falls_back_on_uniform_inputs`
- `tests/test_v2_milestone4_cnn_generalization.py` (`167` LOC, `8` tests): `test_v2_dataset_strict_source_separation`, `test_v2_checkpoint_preserved_v1_and_improves_real_style_generalization`, `test_v2_cnn_reduces_clean_typography_false_positives_and_supports_multiscale`, `test_analyzer_abstains_on_borderline_defects`, `test_analyzer_reports_confident_defects`, `test_analyzer_rejects_invalid_confidence_cutoffs`, `test_v4_cnn_distinguishes_clean_and_blurred_artwork`, `test_default_classifier_path_loads_v4_realworld`

#### C. V1 End-to-End Pipeline, PhotoCraft, Segmentation & Extensions (`7` files, `26` tests)
- `tests/test_milestone1_photocraft.py` (`255` LOC, `7` tests): `test_path_root_enforcement`, `test_flat_png_import_correct_preview_and_export`, `test_transparent_png_preservation_and_jpeg_warning`, `test_exif_jpeg_orientation_and_quality_export`, `test_layered_and_flattened_psd_mode_detection`, `test_undo_redo_batch_and_cancel`, `test_high_entropy_psd_exceeding_5mib_render_limit`
- `tests/test_milestone2_qa.py` (`76` LOC, `3` tests): `test_synthetic_dataset_zero_source_leakage`, `test_cv_metrics_distinguish_blur_and_noise`, `test_trained_cnn_quality_analyzer_detects_defects`
- `tests/test_milestone3_refiner.py` (`147` LOC, `5` tests): `test_blurry_dull_png_refinement_improves_quality`, `test_clean_artwork_respects_preservation`, `test_jpeg_workflow_refinement`, `test_layered_psd_refinement_preserves_layers`, `test_evaluator_rejects_excessive_degradation`
- `tests/test_milestone4_creative.py` (`153` LOC, `4` tests): `test_style_profiles_and_effects_registry`, `test_opencv_effects_preserve_rgba_transparency`, `test_layered_composition_optimization_and_role_locking`, `test_style_profiles_y2k_grunge_preserve_and_three_alternatives`
- `tests/test_milestone6_segmentation.py` (`102` LOC, `3` tests): `test_transparent_png_layer_extraction_and_reposition`, `test_flat_bg_extraction_and_background_reconstruction`, `test_complex_background_safely_rejected`
- `tests/test_p2_extensions.py` (`90` LOC, `3` tests): `test_defect_heatmap_highlights_defective_regions`, `test_genetic_algorithm_optimizer_refines_artwork`, `test_ui_heatmap_and_layer_roles_offscreen`
- `tests/test_milestone5_ui_and_eval.py` (`55` LOC, `1` test): `test_companion_ui_analyze_and_auto_enhance_offscreen`

#### D. V2 / V2.1 Intelligence, Composition, Effects, Reference/Preference & UI (`5` files, `15` tests)
- `tests/test_v2_milestone1_intelligence.py` (`202` LOC, `4` tests): `test_intent_abstained_lossless_false_positives_and_user_toggles`, `test_planner_blocks_vignette_on_border_typography`, `test_evaluator_rejects_noop_and_explains_scores`, `test_end_to_end_diverse_alternatives_and_intent_preservation`
- `tests/test_v2_milestone2_composition.py` (`116` LOC, `3` tests): `test_joint_move_centers_well_spaced_layers_without_overlap`, `test_adversarial_overlap_rejected_and_existing_overlap_separated`, `test_end_to_end_psd_joint_composition_refinement`
- `tests/test_v2_milestone3_effects_profiles.py` (`125` LOC, `3` tests): `test_all_nine_style_profiles_and_registry_effects_load`, `test_localized_region_masks_and_rgba_effects`, `test_end_to_end_new_profiles_genx_minimalist_retro`
- `tests/test_v2_milestone5_ui_ux.py` (`83` LOC, `1` test): `test_v2_ui_controls_split_zoom_intent_and_ops_inspector`
- `tests/test_v2_milestone6_experimental.py` (`101` LOC, `3` tests): `test_reference_artwork_guidance_scores_matching_temperature_higher`, `test_pairwise_preference_model_adapts_safely_and_persists`, `test_assisted_mode_c_grabcut_and_reference_end_to_end`
- `tests/test_v21_bold_effects_complex_seg.py` (`119` LOC, `4` tests): `test_six_unique_effects_visible_and_rgba_safe`, `test_expressive_tier_produces_bold_noticeable_change`, `test_complex_background_extraction_auto_and_boxed`, `test_ui_tier_default_expressive_and_subject_box_wiring` *(Note: 6 files including V2.1 = `18` tests across V2 + V2.1)*

#### E. V3 & V4 Art Direction, Aesthetics, Force Composition & UI (`3` files, `9` tests)
- `tests/test_v3_art_direction.py` (`175` LOC, `4` tests): `test_fx_overlay_layers_never_trigger_overlap_regression`, `test_region_map_and_creative_plan_and_generators`, `test_meaningful_change_gate_and_content_preservation`, `test_end_to_end_creative_redesign_flat_and_layered_psd`
- `tests/test_v3_ui_controls.py` (`62` LOC, `1` test): `test_v3_ui_studio_controls_chart_and_external_export`
- `tests/test_v4_aesthetic_effects_force_comp.py` (`186` LOC, `4` tests): `test_aesthetic_cnn_autodetect_and_dramatic_effects`, `test_force_composition_layered_and_flat_and_auto_style`, `test_split_wipe_alignment_and_scorecard_ui`, `test_force_composition_flat_ui_exports_jpeg_and_psd`

*(Summary by group: A=`12`, B=`31`, C=`26`, D=`18`, E=`9` -> `12 + 31 + 26 + 18 + 9 = 96` tests across `22` files.)*

---

## 6. Dependencies & External Assets (for Citations & Appendix)

### 6.1 Python Dependencies (`Christianproj/requirements.txt`)
`Christianproj/requirements.txt` specifies unpinned package names:
1. `numpy`
2. `pillow`
3. `opencv-python`
4. `scipy`
5. `PySide6-Essentials`
6. `matplotlib`
7. `pytest`

*(Observed sibling `defect-cnn/.venv` versions on this Linux host, for context only — not pinned in `Christianproj/requirements.txt`: `numpy 2.5.5`, `opencv-python 5.1.0.95`, `pillow 13.0.0`, `scipy 1.18.1`, `pytest 9.2.0`; `PySide6-Essentials` and `matplotlib` are not installed in `defect-cnn/.venv`. `docs/archive/TEST_RESULTS.md` / `codebase.txt` recorded Windows `.venv` running Python `3.14.4`.)*

### 6.2 Bundled Graphics Engine (`vendor/photocraft/`)
- **PhotoCraft `v0.24.3`** (`strings vendor/photocraft/photocraft-cli.exe` -> `PhotoCraft 0.24.3`), portable Windows x64 binaries (`photocraft.exe`, `photocraft-cli.exe`, `portable.txt` active).
- **License**: Dual-licensed `MIT OR Apache-2.0`, Copyright (c) 2026 ArtCraft Team and PhotoCraft contributors (`https://github.com/storytold/photocraft`, `https://getartcraft.com/apps/photocraft`).
- **Key Upstream / Bundled Third-Party Notices (`vendor/photocraft/ATTRIBUTION.md`, `NOTICE`, `OFL-*.txt`)**:
  - `craft-pdf` (`https://github.com/storytold/craft-libs`, rev `c5a1cbfb5f9049f9270955caffb5bee5997aebf7`, `MIT OR Apache-2.0`), vendoring Hayro `0.7.1` / `hayro-interpret 0.7.0` / `hayro-cmap 0.1.0`, Foxit Standard-14 fonts (`BSD-3-Clause`), Adobe CMaps (`BSD-3-Clause`), `CGATS001Compat-v2-micro.icc` (`CC0-1.0`).
  - `libfacedetection` (Shiqi Yu, YuNet weights, `BSD-3-Clause`).
  - `jpeg-encoder 0.6.1` (`(MIT OR Apache-2.0) AND IJG`).
  - `Inter 4.001`, `JetBrains Mono 2.305`, and 38 bundled `OFL-*.txt` SIL Open Font License 1.1 font notices (Noto Sans/Symbols/CJK, Roboto, Lato, Open Sans, Montserrat, Merriweather, Playfair Display, Poppins, Caladea, Carlito, Liberation, Source Sans/Serif, BIZ UDPGothic/UDMincho, Shippori Mincho, etc.).
  - `Lucide` icons (`ISC`), `SCOWL 2020.12.07` English dictionary.

### 6.3 Datasets & Algorithmic References (for IEEE Citations)
- **KADID-10k**: Hanhe Lin, Vlad Hosu, and Dietmar Saupe, *"KADID-10k: A Large-scale Artificially Distorted Image Quality Database,"* 2019 Eleventh International Conference on Quality of Multimedia Experience (QoMEX), pp. 1–3, IEEE, 2019. (Used with `81` reference images `I01`–`I81`, distortions `{1,2,3,10,11,12,13,14,21}`, levels `2–5` for `v3`/`v4` and `3–5` for `v4_realworld`, plus `dmos.csv` metadata provenance.)
- **MNIST**: Yann LeCun, Corinna Cortes, and Christopher J. C. Burges, MNIST handwritten digit database (`data/mnist.npz`, fetched from `https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz` in `scripts/train_mnist_demo.py`; `12,000` train / `2,000` test sanity benchmark).
- **Procedural & Real-World Internal Datasets**:
  - `v1` synthetic defect patches (`data/synthetic_defects/defect_patches_32.npz`, `defect_patches_meta.json`, `designqc/classifier/dataset.py`).
  - `v2` 2×-supersampled diverse artwork dataset (`generate_v2_defect_dataset`), `generate_real_style_validation_set`, and `generate_typography_ui_dataset` (`designqc/classifier/dataset.py`).
  - `custom_artwork` loader (`designqc/classifier/custom_artwork.py`) and `aesthetic_cnn_v1` procedural generator (`designqc/classifier/aesthetic.py`).
- **Cited Classical CV Algorithms in Code**:
  - **Immerkaer Fast Noise Estimation**: John Immerkaer, *"Fast Noise Variance Estimation,"* Computer Vision and Image Understanding, vol. 64, no. 2, pp. 300–302, Sept. 1996 (implemented in `designqc/analysis/metrics.py` `_estimate_noise_immerkaer`).
  - **OpenCV (`opencv-python`)**: Laplacian sharpness, HSV/Lab conversions, GrabCut foreground extraction (`designqc/segmentation/extractor.py`), bilateral/median/stylization processors (`designqc/effects/processors.py`).
  - **Adam Optimizer**: Diederik P. Kingma and Jimmy Ba, *"Adam: A Method for Stochastic Optimization,"* ICLR 2015 (implemented in `engine/optimizer.py`).
  - **Batch Normalization**: Sergey Ioffe and Christian Szegedy, *"Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift,"* ICML 2015 (implemented in `engine/layers.py` `BatchNorm2d`).
