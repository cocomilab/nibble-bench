"""Reference group-wise INT4 (nibble-packed) quantization and W4A16 GEMM implementations.

Packing convention (little-endian nibble pair per uint8):
  - Even K index (2*j):     low nibble  (byte & 0x0F), unsigned offset-8 storing signed [-8, 7]
  - Odd  K index (2*j + 1): high nibble ((byte >> 4) & 0x0F), unsigned offset-8 storing signed [-8, 7]

All reference math accumulates in FP32 to serve as the numerical ground truth for CUDA/PyTorch kernels.
"""

from __future__ import annotations

from typing import Tuple
import numpy as np


INT4_MIN = -8
INT4_MAX = 7
INT4_OFFSET = 8


def pack_int4_nibbles(q_int8: np.ndarray) -> np.ndarray:
    """Pack signed INT4 values (stored in int8, range [-8, 7]) along the last axis into uint8.

    Args:
        q_int8: Array of shape (..., K) with even K and values in [-8, 7].

    Returns:
        Packed uint8 array of shape (..., K // 2).
    """
    if q_int8.shape[-1] % 2 != 0:
        raise ValueError(f"Last dimension K must be even for nibble packing, got {q_int8.shape[-1]}")
    if q_int8.min() < INT4_MIN or q_int8.max() > INT4_MAX:
        raise ValueError(f"Values must be in [{INT4_MIN}, {INT4_MAX}]")

    u = (q_int8.astype(np.int16) + INT4_OFFSET).astype(np.uint8)
    lo = u[..., 0::2] & np.uint8(0x0F)
    hi = (u[..., 1::2] & np.uint8(0x0F)) << np.uint8(4)
    return (lo | hi).astype(np.uint8)


def unpack_int4_nibbles(packed: np.ndarray) -> np.ndarray:
    """Unpack uint8 nibble pairs into signed int8 values in [-8, 7].

    Args:
        packed: uint8 array of shape (..., K // 2).

    Returns:
        int8 array of shape (..., K).
    """
    if packed.dtype != np.uint8:
        raise TypeError(f"Expected uint8 packed weights, got {packed.dtype}")

    lo = (packed & np.uint8(0x0F)).astype(np.int8) - np.int8(INT4_OFFSET)
    hi = ((packed >> np.uint8(4)) & np.uint8(0x0F)).astype(np.int8) - np.int8(INT4_OFFSET)

    out_shape = (*packed.shape[:-1], packed.shape[-1] * 2)
    out = np.empty(out_shape, dtype=np.int8)
    out[..., 0::2] = lo
    out[..., 1::2] = hi
    return out


def quantize_w4_groupwise(
    weight_fp: np.ndarray,
    group_size: int = 128,
    eps: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric group-wise INT4 quantization of a (N, K) weight matrix.

    Args:
        weight_fp: Weight matrix of shape (N, K).
        group_size: Number of K elements sharing one FP16 scale. Must divide K and be even.
        eps: Floor applied to scales to avoid divide-by-zero on all-zero groups.

    Returns:
        packed_w: uint8 array of shape (N, K // 2)
        scales:   float16 array of shape (N, K // group_size)
    """
    if weight_fp.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix (N, K), got shape {weight_fp.shape}")
    n, k = weight_fp.shape
    if group_size <= 0 or group_size % 2 != 0 or k % group_size != 0:
        raise ValueError(f"group_size={group_size} must be positive, even, and divide K={k}")

    w32 = weight_fp.astype(np.float32).reshape(n, k // group_size, group_size)
    max_abs = np.max(np.abs(w32), axis=-1)
    scales_f32 = np.maximum(max_abs / float(INT4_MAX), eps)
    scales_f16 = scales_f32.astype(np.float16)

    # Quantize using the exact FP16 scale that kernels will see at runtime
    q = np.rint(w32 / scales_f16.astype(np.float32)[..., None])
    q = np.clip(q, INT4_MIN, INT4_MAX).astype(np.int8).reshape(n, k)
    packed_w = pack_int4_nibbles(q)
    return packed_w, scales_f16


def dequantize_w4_groupwise(
    packed_w: np.ndarray,
    scales: np.ndarray,
    group_size: int = 128,
) -> np.ndarray:
    """Dequantize packed W4 weights (N, K // 2) and FP16 scales (N, K // group_size) to FP32 (N, K)."""
    q = unpack_int4_nibbles(packed_w).astype(np.float32)
    n, k = q.shape
    num_groups = k // group_size
    if scales.shape != (n, num_groups):
        raise ValueError(f"Expected scales shape {(n, num_groups)}, got {scales.shape}")
    deq = q.reshape(n, num_groups, group_size) * scales.astype(np.float32)[..., None]
    return deq.reshape(n, k)


def w4a16_reference_numpy(
    activations_fp16: np.ndarray,
    packed_w: np.ndarray,
    scales_fp16: np.ndarray,
    group_size: int = 128,
) -> np.ndarray:
    """FP32-accumulated reference for Y = X @ W_deq^T, returning FP16 output (M, N).

    Args:
        activations_fp16: (M, K) float16 input activations.
        packed_w:         (N, K // 2) uint8 nibble-packed weights.
        scales_fp16:      (N, K // group_size) float16 per-group scales.
        group_size:       Quantization group size along K.
    """
    x32 = activations_fp16.astype(np.float32)
    w32 = dequantize_w4_groupwise(packed_w, scales_fp16, group_size=group_size)
    y32 = x32 @ w32.T
    return y32.astype(np.float16)


def w4a16_reference_torch(
    activations_fp16,
    packed_w,
    scales_fp16,
    group_size: int = 128,
):
    """Exact PyTorch reference for Y = X @ W_deq^T (FP32 accumulation, FP16 output)."""
    import torch

    lo = (packed_w & 0x0F).to(torch.int8) - INT4_OFFSET
    hi = ((packed_w >> 4) & 0x0F).to(torch.int8) - INT4_OFFSET
    n, half_k = packed_w.shape
    k = half_k * 2
    q = torch.stack((lo, hi), dim=-1).reshape(n, k).to(torch.float32)
    num_groups = k // group_size
    w_deq = (q.view(n, num_groups, group_size) * scales_fp16.to(torch.float32).unsqueeze(-1)).reshape(n, k)
    y = torch.matmul(activations_fp16.to(torch.float32), w_deq.t())
    return y.to(torch.float16)
