# DesignQC Studio Installation & Usage

## 1. Environment

Run the commands in this guide from the repository root with the virtual environment activated. Follow the [setup instructions](../README.md#setup-and-run) to install [the dependencies](../requirements.txt).

The [NumPy/C CNN engine](../engine/) and its tests run on Linux, macOS, and Windows. The full desktop and command-line refinement workflows use the Windows portable build of PhotoCraft `v0.24.3` in [`vendor/photocraft/`](../vendor/photocraft/). Keep the PhotoCraft binaries and `portable.txt` together.

DesignQC uses [`defect_cnn_v4_realworld.npz`](../models/defect_cnn_v4_realworld.npz) by default (with fallback chain `defect_cnn_v4_realworld.npz` → [`defect_cnn_v4.npz`](../models/defect_cnn_v4.npz) → [`defect_cnn_v2.npz`](../models/defect_cnn_v2.npz) → [`defect_cnn_v1.npz`](../models/defect_cnn_v1.npz)) and keeps [`defect_cnn_v1.npz`](../models/defect_cnn_v1.npz) as the research baseline. The native convolution backend uses the [C implementation](../engine/native/conv2d.c).

## 2. Desktop studio on Windows

Launch from source.

```powershell
python scripts/launch_ui.py
```

1. Drag in a PSD, PhotoCraft document, PNG, or JPEG, or click **Open Artwork…**. The **Quality Report** shows the initial defect analysis.
2. Choose a **Mode**, **Style**, and **Intensity**. Use **Enhancement Controls** to select a tier or search method and preserve intentional grain, pixelation, soft focus, or muted colors. Use **Protect Area** in the preview toolbar to mark regions you want to shield.
3. Click **Run Mode** to apply the selected settings, or click **Creative Enhancement** for a one-click redesign focused on depth, lighting, and graphic layers.
4. Compare the original and enhanced previews side by side or with **Split Wipe**. Review the score breakdown and art direction plan, then adjust individual edits under **Fine-Tune Operations**.
5. Choose **Save Enhanced Image…**, **Save Editable (.pcraft / .psd)…**, or **Open in PhotoCraft**.

### Optional standalone bundle

Install PyInstaller in the repository's activated `.venv` and run the packaging script. The script expects the native Windows convolution DLL in `engine/native/` and copies the portable PhotoCraft runtime into the bundle.

```powershell
python -m pip install pyinstaller
python scripts/build_exe.py
& ./dist/DesignQC-Studio/DesignQC-Studio.exe
```

## 3. Command-line refinement on Windows

The example writes the refined image, editable document, and comparison strip to a separate output directory.

```text
python scripts/refine_artwork.py examples/demo_input.png --out output/demo_refined.png --editable-out output/demo_refined.pcraft --style clean_professional --tier balanced --comparison output/demo_before_after.png
```

Run `python scripts/refine_artwork.py --help` for the full option list.

## 4. Tests and research scripts

Run the NumPy-only gradient test on Linux, macOS, or Windows with `pytest tests/test_grad_check.py`. For native backend parity, use the included DLL on Windows if it matches your Python architecture, or run `python scripts/build_native_conv.py` with MSVC on Windows or GCC/Clang on Linux/macOS. With the native library in place, run `pytest tests/test_grad_check.py tests/test_conv_engine.py`. Run `pytest` on Windows for the full suite with PhotoCraft.

| Task | Command |
| --- | --- |
| MNIST CNN demo with the NumPy backend | `python -m scripts.train_mnist_demo --backend im2col` |
| Train the V1 synthetic defect classifier | `python -m scripts.train_defect_classifier` |
| Benchmark the convolution backends | `python -m scripts.benchmark_conv` |
| Run the 12-case Methods A–E evaluation (Windows with PhotoCraft) | `python scripts/evaluate_research_extended.py` |
| Run the corrected V2 Methods A–F evaluation (Windows with PhotoCraft) | `python scripts/evaluate_v2_ablation.py` |
| Run the V3 visual evaluation (Windows with PhotoCraft) | `python scripts/evaluate_v3_visual_suite.py` |

The V1 defect trainer and convolution benchmark use the native C backend. Use a separate checkout if you want to preserve the committed checkpoints, metrics, and example outputs when rerunning training or evaluation. See the [research report](RESEARCH_REPORT.md) for recorded results and the V2 scoring caveat.
