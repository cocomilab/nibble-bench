# NibbleBench — Sub-Byte (W4A16) Kernel Verification & Autotuning Harness

Deterministic correctness verification and performance benchmarking harness for **4-bit (nibble-packed) quantized linear kernels** (`W4A16` fused dequantize + GEMM/GEMV) written in **C++ / CUDA** and **PyTorch**.

> Maintained by **[Cocomi Lab](https://cocomilab.dev)** — an independent systems & GPU kernel optimization research lab.

## Why This Harness Exists

Fused sub-byte (`INT4` / `NF4` / `FP4`) inference kernels sit at a sharp intersection of memory-bandwidth pressure, register allocation, shared-memory bank conflicts, and subtle numerical edge cases:

- **Decode-regime GEMV (`M ∈ [1, 16]`)** is strictly HBM-bandwidth bound; naive nibble unpacking stalls on uncoalesced loads and redundant scale broadcasts.
- **Prefill-regime GEMM (`M ≥ 128`)** shifts to Tensor Core / compute-bound regimes where register spilling and shared-memory swizzle mismatches degrade throughput across SM architectures (Ampere `SM86`, Hopper `SM90`).
- **Unaligned shapes & outlier channels** (e.g., `M = 7, 13, 129`, `group_size ∈ {32, 64, 128}`, heavy-tailed activations) frequently expose silent precision bugs in hand-tuned or agent-generated kernels.

`NibbleBench` provides an automated, reproducible testbed so kernel iterations can be verified against an exact reference and benchmarked in seconds.

## Repository Layout

```text
nibble_bench/
├── reference.py            # Exact INT4 nibble packer/unpacker & group-wise W4A16 reference
├── verify.py               # Deterministic correctness & edge-case verification CLI (JSON telemetry)
├── bench.py                # Latency, effective bandwidth (GB/s), and TFLOPS benchmark runner
└── cuda_ext/
    └── w4a16_kernel.cu     # Baseline C++/CUDA W4A16 fused unpack+GEMM PyTorch extension
tests/
└── test_w4a16.py           # Automated regression suite (runs on CPU/NumPy or PyTorch/CUDA)
```

## Quick Start

### 1. Run Verification Suite (works with NumPy only, or PyTorch + CUDA)

```bash
python -m nibble_bench.verify --json-out results/verify.json
```

### 2. Run Benchmark Suite

```bash
# Uses CUDA Events automatically when PyTorch + CUDA is installed; falls back to CPU reference timing otherwise
python -m nibble_bench.bench --json-out results/bench.json
```

### 3. Run Unit Tests

```bash
python -m unittest discover -s tests -v
```

### 4. Build & Test the CUDA Extension (requires PyTorch + CUDA Toolkit `nvcc`)

```bash
python -m nibble_bench.verify --backend cuda_ext --json-out results/verify_cuda.json
python -m nibble_bench.bench --backend cuda_ext --json-out results/bench_cuda.json
```

## Verification Invariants

Every candidate kernel is checked against the FP32-accumulated reference across:
1. **Unaligned token batch sizes**: `M ∈ {1, 3, 7, 13, 64, 129}`
2. **LLM projection geometries**: `N ∈ {256, 1024, 3072, 4096}`, `K ∈ {128, 512, 1024, 4096}`
3. **Group sizes**: `g ∈ {32, 64, 128}`
4. **Adversarial distributions**: high-magnitude outlier channels (`100×` variance spikes), near-zero scale rows, and signed INT4 boundary values (`-8`, `+7`).
5. **Strict error gates**: max absolute error (`max_abs_err`), relative L2 error (`rel_l2_err`), and NaN/Inf absence.

## License

Apache-2.0
