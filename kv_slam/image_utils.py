import math
from typing import Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def compute_target_size(
    orig_h: int,
    orig_w: int,
    pixel_budget: int = 308 * 308,
    patch_size: int = 14,
) -> Tuple[int, int]:
    """Compute (target_h, target_w) preserving aspect ratio, multiples of patch_size, within pixel_budget."""
    if orig_h <= 0 or orig_w <= 0:
        raise ValueError(f"Invalid image dimensions: {orig_h}x{orig_w}")

    scale = math.sqrt(pixel_budget / float(orig_w * orig_h))
    w_target = orig_w * scale
    h_target = orig_h * scale

    k = max(1, round(w_target / patch_size))
    m = max(1, round(h_target / patch_size))

    while (k * patch_size) * (m * patch_size) > pixel_budget:
        if k == 1 and m == 1:
            break
        if k > 1 and (m == 1 or (k / m > w_target / h_target)):
            k -= 1
        elif m > 1:
            m -= 1
        else:
            break

    return m * patch_size, k * patch_size


def resize_rgb_for_pi3x(
    rgb_uint8: np.ndarray,
    pixel_budget: int = 308 * 308,
    patch_size: int = 14,
) -> np.ndarray:
    """Resize HxWx3 RGB uint8 image to aspect-preserving patch-aligned resolution."""
    orig_h, orig_w = rgb_uint8.shape[:2]
    target_h, target_w = compute_target_size(orig_h, orig_w, pixel_budget, patch_size)
    if target_h == orig_h and target_w == orig_w:
        return rgb_uint8
    return cv2.resize(rgb_uint8, (target_w, target_h), interpolation=cv2.INTER_LINEAR)


def rgb_uint8_to_tensor(rgb_uint8: np.ndarray, device: torch.device | str) -> torch.Tensor:
    """Convert HxWx3 uint8 numpy RGB image to (1, 1, 3, H, W) float32 tensor in [0, 1]."""
    img = torch.from_numpy(np.ascontiguousarray(rgb_uint8)).to(device=device, non_blocking=True)
    img = img.permute(2, 0, 1).float().div_(255.0)
    return img.unsqueeze(0).unsqueeze(0)


def scharr_img_gradient(img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact Scharr gradient from MASt3R-SLAM (mast3r_slam/image.py).
    Args:
        img: (B, C, H, W) float tensor
    Returns:
        gx, gy: each (B, C, H, W)
    """
    device = img.device
    dtype = img.dtype
    c = img.shape[1]

    gx_kernel = (1.0 / 32.0) * torch.tensor(
        [[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]],
        device=device,
        dtype=dtype,
    ).view(1, 1, 3, 3).repeat(c, 1, 1, 1)

    gy_kernel = (1.0 / 32.0) * torch.tensor(
        [[-3.0, -10.0, -3.0], [0.0, 0.0, 0.0], [3.0, 10.0, 3.0]],
        device=device,
        dtype=dtype,
    ).view(1, 1, 3, 3).repeat(c, 1, 1, 1)

    padded = F.pad(img, (1, 1, 1, 1), mode="reflect")
    gx = F.conv2d(padded, gx_kernel, groups=c)
    gy = F.conv2d(padded, gy_kernel, groups=c)
    return gx, gy
