// Adapted from MASt3R-SLAM (https://github.com/rmurai0610/MASt3R-SLAM), CC BY-NC-SA 4.0.
// Changed for this repository: many source pointmaps are matched to one target in a batch.
#include <torch/extension.h>
#include <vector>

std::vector<torch::Tensor> iter_proj_cuda(
    torch::Tensor rays_img_with_grad,
    torch::Tensor pts_3d_norm,
    torch::Tensor p_init,
    const int max_iter,
    const float lambda_init,
    const float cost_thresh);

std::vector<torch::Tensor> iter_proj(
    torch::Tensor rays_img_with_grad,
    torch::Tensor pts_3d_norm,
    torch::Tensor p_init,
    const int max_iter,
    const float lambda_init,
    const float cost_thresh) {
  TORCH_CHECK(rays_img_with_grad.is_cuda(), "rays_img_with_grad must be a CUDA tensor");
  TORCH_CHECK(pts_3d_norm.is_cuda(), "pts_3d_norm must be a CUDA tensor");
  TORCH_CHECK(p_init.is_cuda(), "p_init must be a CUDA tensor");
  TORCH_CHECK(rays_img_with_grad.is_contiguous(), "rays_img_with_grad must be contiguous");
  TORCH_CHECK(pts_3d_norm.is_contiguous(), "pts_3d_norm must be contiguous");
  TORCH_CHECK(p_init.is_contiguous(), "p_init must be contiguous");

  return iter_proj_cuda(
      rays_img_with_grad, pts_3d_norm, p_init, max_iter, lambda_init, cost_thresh);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("iter_proj", &iter_proj, "Batched iterative pointmap projection (MASt3R-SLAM)");
}
