"""CUDA kernels against their PyTorch versions. Skipped without a GPU or the built extensions."""

import pytest
import torch
import torch.nn.functional as F

from kv_slam import matching
from kv_slam.matching import PointmapMatcher, _iter_proj_pytorch_fallback, precompute_target_rays_and_grad
from kv_slam.pi3.models.layers import pos_embed

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
H, W = 266, 350


def wavy_surface() -> torch.Tensor:
    v, u = torch.meshgrid(torch.arange(H).float(), torch.arange(W).float(), indexing="ij")
    z = 2.0 + 0.3 * torch.sin(u / 30.0) * torch.cos(v / 30.0)
    return torch.stack(((u - W / 2) * z / 280.0, (v - H / 2) * z / 280.0, z), dim=-1).cuda()


def shifted_views(surface: torch.Tensor, n: int) -> torch.Tensor:
    views = surface.expand(n, H, W, 3).clone()
    views[..., 0] += torch.linspace(-0.08, 0.08, n, device=surface.device).view(n, 1, 1)
    return views


def test_matcher_finds_overlapping_views():
    surface = wavy_surface()
    result = PointmapMatcher().match_sources_to_target(
        surface, shifted_views(surface, 16), torch.ones(16, H, W, device="cuda")
    )
    assert result.joint_coverage > 0.85 and result.best_pair > 0.85
    assert result.a_conf.shape == (16, H * W)


@pytest.mark.skipif(not matching.HAS_CUDA_ITER_PROJ, reason="extension not built")
def test_iter_proj_matches_pytorch():
    surface = wavy_surface()
    rays = precompute_target_rays_and_grad(surface)
    points = F.normalize(shifted_views(surface, 2).reshape(2, -1, 3), dim=-1)
    p_init = PointmapMatcher()._get_identity_p_init(2, H, W, points.device)
    args = (rays, points, p_init, 10, 1e-8, 1e-6)
    p_cuda, ok_cuda = matching._iter_proj_cuda.iter_proj(*args)
    p_torch, ok_torch = _iter_proj_pytorch_fallback(*args)
    assert (ok_cuda == ok_torch).float().mean() > 0.999
    both = ok_cuda & ok_torch
    assert (p_cuda[both] - p_torch[both]).abs().max() < 0.05


@pytest.mark.skipif(pos_embed._curope_ext is None, reason="extension not built")
def test_rope_matches_pytorch(monkeypatch):
    rope = pos_embed.RoPE2D(freq=100.0)
    tokens = torch.randn(2, 4, 50, 64, device="cuda")
    positions = torch.randint(0, 40, (2, 50, 2), device="cuda")
    with torch.no_grad():
        out_cuda = rope(tokens.clone(), positions)
        monkeypatch.setattr(pos_embed, "_curope_ext", None)
        out_torch = rope(tokens, positions)
    torch.testing.assert_close(out_cuda, out_torch, atol=1e-4, rtol=1e-4)
