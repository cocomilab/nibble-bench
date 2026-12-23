"""Deterministic correctness & edge-case verification harness for W4A16 kernels.

Produces structured JSON verification telemetry suitable for CI gates and agentic autotuning loops.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
import json
from pathlib import Path
import platform
import sys
from typing import List, Optional
import numpy as np

from .reference import (
    quantize_w4_groupwise,
    w4a16_reference_numpy,
    w4a16_reference_torch,
)


@dataclass(frozen=True)
class TestCaseSpec:
    name: str
    m: int
    n: int
    k: int
    group_size: int
    distribution: str = "normal"  # "normal", "outliers", "zero_rows", "boundary"
    atol: float = 5e-2
    rtol: float = 1e-2


@dataclass
class CaseResult:
    name: str
    m: int
    n: int
    k: int
    group_size: int
    distribution: str
    passed: bool
    max_abs_err: float
    rel_l2_err: float
    has_nan_or_inf: bool
    backend: str


DEFAULT_CASES: List[TestCaseSpec] = [
    TestCaseSpec("decode_m1_unaligned_n", m=1, n=384, k=512, group_size=64),
    TestCaseSpec("decode_m7_g32", m=7, n=512, k=512, group_size=32),
    TestCaseSpec("decode_m13_g128", m=13, n=768, k=1024, group_size=128),
    TestCaseSpec("prefill_m129_unaligned", m=129, n=512, k=512, group_size=64),
    TestCaseSpec("outlier_channels_100x", m=16, n=256, k=512, group_size=64, distribution="outliers", atol=0.25, rtol=2e-2),
    TestCaseSpec("zero_scale_guard", m=8, n=128, k=256, group_size=64, distribution="zero_rows"),
    TestCaseSpec("int4_boundary_extremes", m=5, n=128, k=256, group_size=32, distribution="boundary"),
]


def _generate_inputs(spec: TestCaseSpec, seed: int):
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal((spec.m, spec.k)) / np.sqrt(spec.k)).astype(np.float16)
    w = (rng.standard_normal((spec.n, spec.k)) * 0.5).astype(np.float32)

    if spec.distribution == "outliers":
        # Inject heavy-tailed activation outlier channels typical of LLM linear layers
        outlier_cols = rng.choice(spec.k, size=max(1, spec.k // 64), replace=False)
        x[:, outlier_cols] = (rng.standard_normal((spec.m, len(outlier_cols))) * 8.0).astype(np.float16)
    elif spec.distribution == "zero_rows":
        w[: max(1, spec.n // 8), :] = 0.0
    elif spec.distribution == "boundary":
        w = np.where(w >= 0, 7.0, -8.0).astype(np.float32)

    packed_w, scales = quantize_w4_groupwise(w, group_size=spec.group_size)
    return x, packed_w, scales


def _load_cuda_extension():
    import torch
    from torch.utils.cpp_extension import load

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this PyTorch environment.")
    cu_path = Path(__file__).parent / "cuda_ext" / "w4a16_kernel.cu"
    return load(
        name="nibble_w4a16_ext",
        sources=[str(cu_path)],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=False,
    )


def _run_candidate(
    backend: str,
    x: np.ndarray,
    packed_w: np.ndarray,
    scales: np.ndarray,
    group_size: int,
    cuda_mod=None,
) -> np.ndarray:
    if backend == "numpy_tiled":
        # Simulated tiled FP16-accumulation candidate in NumPy to exercise the harness on CPU
        from .reference import dequantize_w4_groupwise

        w_fp16 = dequantize_w4_groupwise(packed_w, scales, group_size=group_size).astype(np.float16)
        return (x.astype(np.float32) @ w_fp16.astype(np.float32).T).astype(np.float16)

    if backend == "torch_ref":
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        xt = torch.from_numpy(x).to(device)
        wt = torch.from_numpy(packed_w).to(device)
        st = torch.from_numpy(scales).to(device)
        yt = w4a16_reference_torch(xt, wt, st, group_size=group_size)
        return yt.cpu().numpy()

    if backend == "cuda_ext":
        import torch

        xt = torch.from_numpy(x).cuda().contiguous()
        wt = torch.from_numpy(packed_w).cuda().contiguous()
        st = torch.from_numpy(scales).cuda().contiguous()
        yt = cuda_mod.w4a16_gemm_cuda(xt, wt, st, group_size)
        torch.cuda.synchronize()
        return yt.cpu().numpy()

    raise ValueError(f"Unknown backend: {backend}")


def run_verification(
    backend: str = "auto",
    seed: int = 42,
    cases: Optional[List[TestCaseSpec]] = None,
) -> dict:
    cases = cases or DEFAULT_CASES
    resolved_backend = backend
    cuda_mod = None

    if backend == "auto":
        try:
            import torch

            resolved_backend = "torch_ref" if torch.cuda.is_available() else "numpy_tiled"
        except ImportError:
            resolved_backend = "numpy_tiled"
    elif backend == "cuda_ext":
        cuda_mod = _load_cuda_extension()

    results: List[CaseResult] = []
    for idx, spec in enumerate(cases):
        x, packed_w, scales = _generate_inputs(spec, seed=seed + idx)
        ref = w4a16_reference_numpy(x, packed_w, scales, group_size=spec.group_size)
        cand = _run_candidate(resolved_backend, x, packed_w, scales, spec.group_size, cuda_mod=cuda_mod)

        has_bad = bool(np.isnan(cand).any() or np.isinf(cand).any())
        diff = np.abs(cand.astype(np.float32) - ref.astype(np.float32))
        max_abs_err = float(np.max(diff))
        ref_norm = float(np.linalg.norm(ref.astype(np.float32)))
        rel_l2_err = float(np.linalg.norm(diff) / max(ref_norm, 1e-8))
        passed = (not has_bad) and (max_abs_err <= spec.atol) and (rel_l2_err <= spec.rtol)

        results.append(
            CaseResult(
                name=spec.name,
                m=spec.m,
                n=spec.n,
                k=spec.k,
                group_size=spec.group_size,
                distribution=spec.distribution,
                passed=passed,
                max_abs_err=round(max_abs_err, 6),
                rel_l2_err=round(rel_l2_err, 6),
                has_nan_or_inf=has_bad,
                backend=resolved_backend,
            )
        )

    all_passed = all(r.passed for r in results)
    return {
        "suite": "nibble_bench.w4a16_verify",
        "backend": resolved_backend,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "seed": seed,
        "all_passed": all_passed,
        "passed_count": sum(1 for r in results if r.passed),
        "total_count": len(results),
        "cases": [asdict(r) for r in results],
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Verify W4A16 nibble-packed kernels against FP32 reference.")
    parser.add_argument("--backend", choices=["auto", "numpy_tiled", "torch_ref", "cuda_ext"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args(argv)

    report = run_verification(backend=args.backend, seed=args.seed)

    print(
        f"[NibbleBench Verify] backend={report['backend']} "
        f"passed={report['passed_count']}/{report['total_count']}"
    )
    for c in report["cases"]:
        status = "PASS" if c["passed"] else "FAIL"
        print(
            f"  [{status}] {c['name']:24s} shape=({c['m']},{c['n']},{c['k']}) g={c['group_size']:3d} "
            f"max_abs={c['max_abs_err']:.6f} rel_l2={c['rel_l2_err']:.6f}"
        )

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved verification telemetry to {out_path}")

    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
