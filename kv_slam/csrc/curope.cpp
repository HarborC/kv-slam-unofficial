// Adapted from cuRoPE2D in CroCo (https://github.com/naver/croco), CC BY-NC-SA 4.0.
// Changed for this repository: tokens are (batch, heads, tokens, dim) and may be bfloat16.
#include <torch/extension.h>

void rope_2d_bhnd_cuda(
    torch::Tensor tokens,
    const torch::Tensor pos,
    const float base,
    const float fwd);

void rope_2d_bhnd(
    torch::Tensor tokens,
    const torch::Tensor positions,
    const float base,
    const float fwd) {
    TORCH_CHECK(tokens.dim() == 4, "tokens must have shape (B, H, N, D)");
    TORCH_CHECK(positions.dim() == 3, "positions must have shape (B, N, 2)");
    TORCH_CHECK(tokens.is_cuda(), "rope_2d_bhnd only supports CUDA tensors");
    rope_2d_bhnd_cuda(tokens, positions, base, fwd);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rope_2d_bhnd", &rope_2d_bhnd, "In-place 2D RoPE on (B, H, N, D) CUDA tensors");
}
