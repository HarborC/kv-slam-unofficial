// Adapted from cuRoPE2D in CroCo (https://github.com/naver/croco), CC BY-NC-SA 4.0.
// Changed for this repository: tokens are (batch, heads, tokens, dim) and may be bfloat16.
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

template <typename scalar_t>
__global__ void rope_2d_bhnd_cuda_kernel(
    torch::PackedTensorAccessor32<scalar_t, 4, torch::RestrictPtrTraits> tokens,
    const int64_t* __restrict__ pos,
    const float base,
    const float fwd) {
    // tokens shape: (B, H, N, D), contiguous
    // pos shape:    (B, N, 2), contiguous int64
    const int H = tokens.size(1);
    const int N = tokens.size(2);
    const int D = tokens.size(3);

    extern __shared__ float shared[];
    float* shared_inv_freq = shared + D;

    const int b = blockIdx.x / N;
    const int n = blockIdx.x % N;
    const int tid = threadIdx.x;

    const int Q = D / 4;
    if (tid < Q) {
        shared_inv_freq[tid] = fwd / powf(base, static_cast<float>(tid) / static_cast<float>(Q));
    }
    __syncthreads();

    const int axis = (tid < D / 2) ? 0 : 1;
    const int m = axis * (D / 2) + (tid % Q);

    const float freq = static_cast<float>(pos[blockIdx.x * 2 + axis]) * shared_inv_freq[tid % Q];
    float s_val, c_val;
    sincosf(freq, &s_val, &c_val);

    const bool is_first_half = ((tid % (D / 2)) < Q);

    for (int h = 0; h < H; ++h) {
        shared[tid] = static_cast<float>(tokens[b][h][n][tid]);
        __syncthreads();

        const float u = shared[m];
        const float v = shared[m + Q];
        const float out = is_first_half ? (u * c_val - v * s_val) : (v * c_val + u * s_val);

        tokens[b][h][n][tid] = static_cast<scalar_t>(out);
        __syncthreads();
    }
}

void rope_2d_bhnd_cuda(
    torch::Tensor tokens,
    const torch::Tensor pos,
    const float base,
    const float fwd) {
    const int B = tokens.size(0);
    const int N = tokens.size(2);
    const int D = tokens.size(3);

    TORCH_CHECK(tokens.is_cuda(), "tokens must be a CUDA tensor");
    TORCH_CHECK(pos.is_cuda(), "pos must be a CUDA tensor");
    TORCH_CHECK(tokens.is_contiguous(), "tokens must be contiguous");
    TORCH_CHECK(pos.is_contiguous(), "pos must be contiguous");
    TORCH_CHECK(pos.scalar_type() == at::kLong, "pos must be int64");
    TORCH_CHECK(pos.size(0) == B && pos.size(1) == N && pos.size(2) == 2, "bad pos shape");
    TORCH_CHECK(D % 4 == 0, "head dim D must be multiple of 4");

    const int n_blocks = B * N;
    const int threads = D;
    const size_t smem = sizeof(float) * (D + D / 4);

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, tokens.scalar_type(), "rope_2d_bhnd_cuda", ([&] {
            rope_2d_bhnd_cuda_kernel<scalar_t><<<n_blocks, threads, smem>>>(
                tokens.packed_accessor32<scalar_t, 4, torch::RestrictPtrTraits>(),
                pos.data_ptr<int64_t>(),
                base,
                fwd);
        }));
}
