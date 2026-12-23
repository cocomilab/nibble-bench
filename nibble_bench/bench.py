"""Reproducible latency, effective bandwidth (GB/s), and TFLOPS benchmark runner for W4A16."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
import json
from pathlib import Path
import time
from typing import List, Optional
import numpy as np

from .reference import quantize_w4_groupwise, w4a16_reference_numpy, w4a16_reference_torch
from .verify import _load_cuda_extension


@dataclass(frozen=True)
class BenchShape:
    label: str
    m: int
    n: int
    k: int
    group_size: int = 128


DEFAULT_SHAPES: List[BenchShape] = [
    BenchShape("decode_qkv_m1", m=1, n=3072, k=1024, group_size=128),
    BenchShape("decode_mlp_m8", m=8, n=2048, k=1024, group_size=128),
    BenchShape("prefill_proj_m128", m=128, n=1024, k=1024, group_size=128),
]


@dataclass
class BenchResult:
    label: str
    m: int
    n: int
    k: int
    group_size: int
    backend: str
    median_ms: float
    effective_gbps: float
    tflops: float


def _bytes_moved(m: int, n: int, k: int, group_size: int) -> int:
    x_bytes = m * k * 2
    w_bytes = n * (k // 2)
    scale_bytes = n * (k // group_size) * 2
    y_bytes = m * n * 2
    return x_bytes + w_bytes + scale_bytes + y_bytes


def run_benchmark(
    backend: str = "auto",
    warmup: int = 3,
    iters: int = 10,
    shapes: Optional[List[BenchShape]] = None,
) -> dict:
    shapes = shapes or DEFAULT_SHAPES
    resolved = backend
    cuda_mod = None

    if backend == "auto":
        try:
            import torch

            resolved = "torch_ref" if torch.cuda.is_available() else "numpy_ref"
        except ImportError:
            resolved = "numpy_ref"
    elif backend == "cuda_ext":
        cuda_mod = _load_cuda_extension()

    rng = np.random.default_rng(1234)
    results: List[BenchResult] = []

    for sh in shapes:
        x = (rng.standard_normal((sh.m, sh.k)) * 0.1).astype(np.float16)
        w = (rng.standard_normal((sh.n, sh.k)) * 0.5).astype(np.float32)
        packed_w, scales = quantize_w4_groupwise(w, group_size=sh.group_size)

        latencies_ms: List[float] = []
        if resolved in ("torch_ref", "cuda_ext"):
            import torch

            xt = torch.from_numpy(x).cuda().contiguous()
            wt = torch.from_numpy(packed_w).cuda().contiguous()
            st = torch.from_numpy(scales).cuda().contiguous()

            def _step():
                if resolved == "cuda_ext":
                    return cuda_mod.w4a16_gemm_cuda(xt, wt, st, sh.group_size)
                return w4a16_reference_torch(xt, wt, st, group_size=sh.group_size)

            for _ in range(warmup):
                _step()
            torch.cuda.synchronize()

            for _ in range(iters):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                _step()
                end.record()
                torch.cuda.synchronize()
                latencies_ms.append(float(start.elapsed_time(end)))
        else:
            for _ in range(warmup):
                w4a16_reference_numpy(x, packed_w, scales, group_size=sh.group_size)
            for _ in range(iters):
                t0 = time.perf_counter()
                w4a16_reference_numpy(x, packed_w, scales, group_size=sh.group_size)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        median_ms = float(np.median(latencies_ms))
        sec = max(median_ms / 1000.0, 1e-9)
        gbps = _bytes_moved(sh.m, sh.n, sh.k, sh.group_size) / sec / 1e9
        tflops = (2.0 * sh.m * sh.n * sh.k) / sec / 1e12

        results.append(
            BenchResult(
                label=sh.label,
                m=sh.m,
                n=sh.n,
                k=sh.k,
                group_size=sh.group_size,
                backend=resolved,
                median_ms=round(median_ms, 4),
                effective_gbps=round(gbps, 3),
                tflops=round(tflops, 6),
            )
        )

    return {
        "suite": "nibble_bench.w4a16_bench",
        "backend": resolved,
        "warmup": warmup,
        "iters": iters,
        "results": [asdict(r) for r in results],
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark W4A16 kernels.")
    parser.add_argument("--backend", choices=["auto", "numpy_ref", "torch_ref", "cuda_ext"], default="auto")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args(argv)

    report = run_benchmark(backend=args.backend, warmup=args.warmup, iters=args.iters)
    print(f"[NibbleBench Bench] backend={report['backend']}")
    for r in report["results"]:
        print(
            f"  {r['label']:20s} ({r['m']}x{r['n']}x{r['k']}) "
            f"median={r['median_ms']:8.4f} ms  bw={r['effective_gbps']:8.3f} GB/s  tflops={r['tflops']:.6f}"
        )

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved benchmark telemetry to {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
