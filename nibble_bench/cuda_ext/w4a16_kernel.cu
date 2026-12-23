// Baseline C++/CUDA W4A16 fused nibble-unpack + GEMM PyTorch extension.
//
// Intentional baseline bottlenecks targeted by NibbleBench autotuning & agent optimization:
//   1. Scalar byte loads instead of vectorized uint32/int4 (128-bit) global memory loads.
//   2. Unswizzled shared-memory staging and no asynchronous cp.async double-buffering.
//   3. No warp-level mma.sync / Tensor Core fragment path for prefill-regime M >= 16.
//   4. Redundant per-iteration group scale indexing along K.

#include <torch/extension.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int TILE_M = 16;
constexpr int TILE_N = 16;
constexpr int TILE_K = 32;  // Must be even; covers 16 packed uint8 bytes per tile

__device__ __forceinline__ float unpack_low_nibble(uint8_t b) {
    return static_cast<float>(static_cast<int>(b & 0x0Fu) - 8);
}

__device__ __forceinline__ float unpack_high_nibble(uint8_t b) {
    return static_cast<float>(static_cast<int>((b >> 4) & 0x0Fu) - 8);
}

__global__ void w4a16_gemm_baseline_kernel(
    const __half* __restrict__ X,         // [M, K]
    const uint8_t* __restrict__ W_packed, // [N, K / 2]
    const __half* __restrict__ Scales,    // [N, K / group_size]
    __half* __restrict__ Y,               // [M, N]
    const int M,
    const int N,
    const int K,
    const int group_size
) {
    __shared__ float sX[TILE_M][TILE_K];
    __shared__ float sW[TILE_N][TILE_K];

    const int row = blockIdx.y * TILE_M + threadIdx.y;
    const int col = blockIdx.x * TILE_N + threadIdx.x;
    const int num_groups = K / group_size;
    const int half_K = K / 2;

    float acc = 0.0f;

    for (int k0 = 0; k0 < K; k0 += TILE_K) {
        // Load activation tile [TILE_M, TILE_K] (2 elements per thread along K)
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int tk = threadIdx.x + s * TILE_N;
            const int gk = k0 + tk;
            if (row < M && gk < K) {
                sX[threadIdx.y][tk] = __half2float(X[row * K + gk]);
            } else {
                sX[threadIdx.y][tk] = 0.0f;
            }
        }

        // Load and unpack weight tile [TILE_N, TILE_K] (1 packed byte -> 2 nibbles per thread)
        const int wn = blockIdx.x * TILE_N + threadIdx.y;
        const int byte_idx = (k0 / 2) + threadIdx.x;
        const int k_even = k0 + 2 * threadIdx.x;

        if (wn < N && byte_idx < half_K) {
            const uint8_t packed = W_packed[wn * half_K + byte_idx];
            const int g_idx = k_even / group_size;
            const float scale = __half2float(Scales[wn * num_groups + g_idx]);
            sW[threadIdx.y][2 * threadIdx.x]     = unpack_low_nibble(packed) * scale;
            sW[threadIdx.y][2 * threadIdx.x + 1] = unpack_high_nibble(packed) * scale;
        } else {
            sW[threadIdx.y][2 * threadIdx.x]     = 0.0f;
            sW[threadIdx.y][2 * threadIdx.x + 1] = 0.0f;
        }

        __syncthreads();

        #pragma unroll
        for (int tk = 0; tk < TILE_K; ++tk) {
            acc = fmaf(sX[threadIdx.y][tk], sW[threadIdx.x][tk], acc);
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        Y[row * N + col] = __float2half(acc);
    }
}

}  // namespace

torch::Tensor w4a16_gemm_cuda(
    torch::Tensor X,
    torch::Tensor W_packed,
    torch::Tensor Scales,
    int64_t group_size
) {
    TORCH_CHECK(X.is_cuda() && W_packed.is_cuda() && Scales.is_cuda(), "All inputs must be CUDA tensors");
    TORCH_CHECK(X.dtype() == torch::kFloat16, "X must be float16");
    TORCH_CHECK(W_packed.dtype() == torch::kUInt8, "W_packed must be uint8");
    TORCH_CHECK(Scales.dtype() == torch::kFloat16, "Scales must be float16");
    TORCH_CHECK(X.is_contiguous() && W_packed.is_contiguous() && Scales.is_contiguous(), "Inputs must be contiguous");

    const int M = static_cast<int>(X.size(0));
    const int K = static_cast<int>(X.size(1));
    const int N = static_cast<int>(W_packed.size(0));
    TORCH_CHECK(W_packed.size(1) * 2 == K, "W_packed K dimension mismatch");
    TORCH_CHECK(group_size > 0 && (group_size % 2 == 0) && (K % group_size == 0), "Invalid group_size");

    auto Y = torch::empty({M, N}, X.options());
    dim3 threads(TILE_N, TILE_M);
    dim3 blocks((N + TILE_N - 1) / TILE_N, (M + TILE_M - 1) / TILE_M);

    w4a16_gemm_baseline_kernel<<<blocks, threads>>>(
        reinterpret_cast<const __half*>(X.data_ptr<at::Half>()),
        W_packed.data_ptr<uint8_t>(),
        reinterpret_cast<const __half*>(Scales.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(Y.data_ptr<at::Half>()),
        M,
        N,
        K,
        static_cast<int>(group_size)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return Y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("w4a16_gemm_cuda", &w4a16_gemm_cuda, "Baseline W4A16 nibble-packed GEMM (CUDA)");
}
