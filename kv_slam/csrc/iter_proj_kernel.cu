// Adapted from MASt3R-SLAM (https://github.com/rmurai0610/MASt3R-SLAM), CC BY-NC-SA 4.0.
// Changed for this repository: many source pointmaps are matched to one target in a batch.
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <vector>

#define BLOCK_SIZE 256

__forceinline__ __device__ void clamp_val(float& x, const float lo, const float hi) {
  x = fminf(fmaxf(x, lo), hi);
}

__global__ void iter_proj_kernel(
    const torch::PackedTensorAccessor32<float, 4, torch::RestrictPtrTraits> rays_img,
    const torch::PackedTensorAccessor32<float, 3, torch::RestrictPtrTraits> pts_3d_norm,
    const torch::PackedTensorAccessor32<float, 3, torch::RestrictPtrTraits> p_init,
    torch::PackedTensorAccessor32<float, 3, torch::RestrictPtrTraits> p_new,
    torch::PackedTensorAccessor32<bool, 2, torch::RestrictPtrTraits> converged,
    const int num_pts,
    const int max_iter,
    const float lambda_init,
    const float cost_thresh) {
  const int n = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (n >= num_pts) {
    return;
  }
  const int b = static_cast<int>(blockIdx.y);
  const int b_ray = (rays_img.size(0) == 1) ? 0 : b;

  const int h = rays_img.size(1);
  const int w = rays_img.size(2);

  const float px = pts_3d_norm[b][n][0];
  const float py = pts_3d_norm[b][n][1];
  const float pz = pts_3d_norm[b][n][2];

  float u = p_init[b][n][0];
  float v = p_init[b][n][1];
  clamp_val(u, 1.0f, static_cast<float>(w - 2));
  clamp_val(v, 1.0f, static_cast<float>(h - 2));

  if (!isfinite(px) || !isfinite(py) || !isfinite(pz) || pz <= 0.0f) {
    p_new[b][n][0] = u;
    p_new[b][n][1] = v;
    converged[b][n] = false;
    return;
  }

  float r[3];
  float gx[3];
  float gy[3];
  float err[3];

  float lambda = lambda_init;
  bool is_conv = false;

  for (int iter = 0; iter < max_iter; ++iter) {
    int u11 = static_cast<int>(floorf(u));
    int v11 = static_cast<int>(floorf(v));
    float du = u - static_cast<float>(u11);
    float dv = v - static_cast<float>(v11);

    float w11 = du * dv;
    float w12 = (1.0f - du) * dv;
    float w21 = du * (1.0f - dv);
    float w22 = (1.0f - du) * (1.0f - dv);

    const float* r11 = &rays_img[b_ray][v11 + 1][u11 + 1][0];
    const float* r12 = &rays_img[b_ray][v11 + 1][u11][0];
    const float* r21 = &rays_img[b_ray][v11][u11 + 1][0];
    const float* r22 = &rays_img[b_ray][v11][u11][0];

    #pragma unroll
    for (int j = 0; j < 3; ++j) {
      r[j] = w11 * r11[j] + w12 * r12[j] + w21 * r21[j] + w22 * r22[j];
    }
    #pragma unroll
    for (int j = 3; j < 6; ++j) {
      gx[j - 3] = w11 * r11[j] + w12 * r12[j] + w21 * r21[j] + w22 * r22[j];
    }
    #pragma unroll
    for (int j = 6; j < 9; ++j) {
      gy[j - 6] = w11 * r11[j] + w12 * r12[j] + w21 * r21[j] + w22 * r22[j];
    }

    float r_norm = sqrtf(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    if (r_norm < 1e-8f) {
      is_conv = false;
      break;
    }
    float r_norm_inv = 1.0f / r_norm;
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
      r[j] *= r_norm_inv;
    }

    err[0] = r[0] - px;
    err[1] = r[1] - py;
    err[2] = r[2] - pz;
    float cost = err[0] * err[0] + err[1] * err[1] + err[2] * err[2];

    float A00 = gx[0] * gx[0] + gx[1] * gx[1] + gx[2] * gx[2] + lambda;
    float A01 = gx[0] * gy[0] + gx[1] * gy[1] + gx[2] * gy[2];
    float A11 = gy[0] * gy[0] + gy[1] * gy[1] + gy[2] * gy[2] + lambda;
    float b0 = -(err[0] * gx[0] + err[1] * gx[1] + err[2] * gx[2]);
    float b1 = -(err[0] * gy[0] + err[1] * gy[1] + err[2] * gy[2]);

    float det = A00 * A11 - A01 * A01;
    if (fabsf(det) < 1e-12f || !isfinite(det)) {
      lambda *= 10.0f;
      is_conv = cost < cost_thresh;
      continue;
    }
    float det_inv = 1.0f / det;
    float delta_u = det_inv * (A11 * b0 - A01 * b1);
    float delta_v = det_inv * (-A01 * b0 + A00 * b1);

    float u_new = u + delta_u;
    float v_new = v + delta_v;
    clamp_val(u_new, 1.0f, static_cast<float>(w - 2));
    clamp_val(v_new, 1.0f, static_cast<float>(h - 2));

    u11 = static_cast<int>(floorf(u_new));
    v11 = static_cast<int>(floorf(v_new));
    du = u_new - static_cast<float>(u11);
    dv = v_new - static_cast<float>(v11);

    w11 = du * dv;
    w12 = (1.0f - du) * dv;
    w21 = du * (1.0f - dv);
    w22 = (1.0f - du) * (1.0f - dv);

    r11 = &rays_img[b_ray][v11 + 1][u11 + 1][0];
    r12 = &rays_img[b_ray][v11 + 1][u11][0];
    r21 = &rays_img[b_ray][v11][u11 + 1][0];
    r22 = &rays_img[b_ray][v11][u11][0];

    #pragma unroll
    for (int j = 0; j < 3; ++j) {
      r[j] = w11 * r11[j] + w12 * r12[j] + w21 * r21[j] + w22 * r22[j];
    }
    r_norm = sqrtf(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    if (r_norm < 1e-8f) {
      lambda *= 10.0f;
      is_conv = cost < cost_thresh;
      continue;
    }
    r_norm_inv = 1.0f / r_norm;
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
      r[j] *= r_norm_inv;
    }

    err[0] = r[0] - px;
    err[1] = r[1] - py;
    err[2] = r[2] - pz;
    float new_cost = err[0] * err[0] + err[1] * err[1] + err[2] * err[2];

    if (new_cost < cost) {
      u = u_new;
      v = v_new;
      lambda *= 0.1f;
      is_conv = new_cost < cost_thresh;
    } else {
      lambda *= 10.0f;
      is_conv = cost < cost_thresh;
    }
  }

  p_new[b][n][0] = u;
  p_new[b][n][1] = v;
  converged[b][n] = is_conv;
}

std::vector<torch::Tensor> iter_proj_cuda(
    torch::Tensor rays_img_with_grad,
    torch::Tensor pts_3d_norm,
    torch::Tensor p_init,
    const int max_iter,
    const float lambda_init,
    const float cost_thresh) {
  const int batch_size = static_cast<int>(p_init.size(0));
  const int num_pts = static_cast<int>(p_init.size(1));

  const dim3 blocks((num_pts + BLOCK_SIZE - 1) / BLOCK_SIZE, batch_size);
  const dim3 threads(BLOCK_SIZE);

  auto opts = p_init.options();
  torch::Tensor p_new = torch::empty({batch_size, num_pts, 2}, opts);
  torch::Tensor converged = torch::zeros({batch_size, num_pts}, opts.dtype(torch::kBool));

  iter_proj_kernel<<<blocks, threads>>>(
      rays_img_with_grad.packed_accessor32<float, 4, torch::RestrictPtrTraits>(),
      pts_3d_norm.packed_accessor32<float, 3, torch::RestrictPtrTraits>(),
      p_init.packed_accessor32<float, 3, torch::RestrictPtrTraits>(),
      p_new.packed_accessor32<float, 3, torch::RestrictPtrTraits>(),
      converged.packed_accessor32<bool, 2, torch::RestrictPtrTraits>(),
      num_pts,
      max_iter,
      lambda_init,
      cost_thresh);

  return {p_new, converged};
}
