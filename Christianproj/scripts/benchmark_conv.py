"""Academic convolution optimization benchmark: naive Python vs im2col GEMM vs native C."""

from __future__ import annotations

import json
import time
import tracemalloc
from pathlib import Path

import numpy as np

from designqc.classifier import DefectClassifierModel, analyze_artwork_quality, build_defect_cnn
from designqc.classifier.dataset import _generate_source_artwork

REPO_ROOT = Path(__file__).resolve().parents[1]


def _bench_fn(fn, warmup: int = 1, repeats: int = 3, measure_mem: bool = True) -> dict:
    for _ in range(warmup):
        fn()
    times = []
    out = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)

    peak_bytes = 0
    if measure_mem:
        tracemalloc.start()
        tracemalloc.reset_peak()
        _ = fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    mean_s = float(np.mean(times))
    return {
        "mean_ms": round(mean_s * 1000.0, 3),
        "min_ms": round(float(np.min(times)) * 1000.0, 3),
        "peak_py_kb": round(peak_bytes / 1024.0, 2) if measure_mem else None,
        "_last_out": out,
    }


def main() -> None:
    ckpt = REPO_ROOT / "models" / "defect_cnn_v1.npz"
    if ckpt.is_file():
        clf_ref = DefectClassifierModel.load(ckpt, backend="c")
    else:
        clf_ref = DefectClassifierModel(build_defect_cnn(backend="c"), backend="c")

    rng = np.random.default_rng(123)
    single_patch = rng.standard_normal((1, 3, 32, 32)).astype(np.float32)
    batch_8 = rng.standard_normal((8, 3, 32, 32)).astype(np.float32)
    batch_32 = rng.standard_normal((32, 3, 32, 32)).astype(np.float32)
    sample_art = np.asarray(_generate_source_artwork(1, size=384), dtype=np.uint8)

    results: dict[str, dict] = {
        "single_patch": {},
        "batch_8": {},
        "artwork_qa_8_patches": {},
        "batch_32_fast_backends": {},
    }
    ref_single = None
    ref_batch8 = None
    ref_batch32 = None

    for backend in ("naive", "im2col", "c"):
        clf_ref.set_backend(backend)
        repeats_s = 1 if backend == "naive" else 20
        repeats_b = 1 if backend == "naive" else 15
        repeats_q = 1 if backend == "naive" else 10
        warmup = 0 if backend == "naive" else 2

        s_res = _bench_fn(
            lambda: clf_ref.model.forward(single_patch),
            warmup=warmup,
            repeats=repeats_s,
            measure_mem=True,
        )
        s_out = s_res.pop("_last_out")
        if ref_single is None:
            ref_single = s_out
        s_res["max_abs_diff_vs_naive"] = float(np.max(np.abs(s_out - ref_single)))
        s_res["patches_per_sec"] = round(1000.0 / max(1e-6, s_res["mean_ms"]), 2)
        results["single_patch"][backend] = s_res

        b_res = _bench_fn(
            lambda: clf_ref.model.forward(batch_8),
            warmup=warmup,
            repeats=repeats_b,
            measure_mem=(backend != "naive"),
        )
        b_out = b_res.pop("_last_out")
        if ref_batch8 is None:
            ref_batch8 = b_out
        b_res["max_abs_diff_vs_naive"] = float(np.max(np.abs(b_out - ref_batch8)))
        b_res["patches_per_sec"] = round(8 * 1000.0 / max(1e-6, b_res["mean_ms"]), 2)
        results["batch_8"][backend] = b_res

        q_res = _bench_fn(
            lambda: analyze_artwork_quality(sample_art, clf_ref, max_patches=8),
            warmup=0 if backend == "naive" else 1,
            repeats=repeats_q,
            measure_mem=(backend != "naive"),
        )
        q_out = q_res.pop("_last_out")
        q_res["clean_score"] = q_out.clean_score
        results["artwork_qa_8_patches"][backend] = q_res

    for backend in ("im2col", "c"):
        clf_ref.set_backend(backend)
        b32_res = _bench_fn(lambda: clf_ref.model.forward(batch_32), warmup=2, repeats=15)
        b32_out = b32_res.pop("_last_out")
        if ref_batch32 is None:
            ref_batch32 = b32_out
        b32_res["max_abs_diff_vs_im2col"] = float(np.max(np.abs(b32_out - ref_batch32)))
        b32_res["patches_per_sec"] = round(32 * 1000.0 / max(1e-6, b32_res["mean_ms"]), 2)
        results["batch_32_fast_backends"][backend] = b32_res

    for scope in ("single_patch", "batch_8", "artwork_qa_8_patches"):
        naive_ms = results[scope]["naive"]["mean_ms"]
        for backend in ("naive", "im2col", "c"):
            results[scope][backend]["speedup_vs_naive"] = round(
                naive_ms / max(1e-6, results[scope][backend]["mean_ms"]), 2
            )

    out_path = REPO_ROOT / "models" / "conv_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
