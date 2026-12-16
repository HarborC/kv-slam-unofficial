"""Frozen Pi3X with a KV cache over its global-attention layers (Sec. 3.1 and 3.2).

The Pi3X decoder alternates frame-wise (even) and global (odd) attention blocks. A mapping
inference runs all selected keyframes jointly and stores the keys and values of every
global block. Tracking then decodes one frame whose queries attend to those stored keys
and values plus its own, so the cost does not grow with the length of the video.

The network itself is the unmodified Pi3X model; only its layers are called from here.
The prediction heads follow Pi3X.forward_head.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .pi3 import Pi3X

LayerKV = Tuple[torch.Tensor, torch.Tensor]  # keys and values, each (1, heads, N * tokens, dim)


@dataclass
class KVCacheState:
    """Keys/values of the active keyframes and the geometry predicted with them (frame G)."""

    kv: Dict[int, LayerKV]  # decoder layer index -> (keys, values)
    metric: torch.Tensor  # (1,) metric scale predicted by this inference
    norm_scale: float  # median point norm that poses and pointmaps were divided by
    keyframe_ids: List[int]
    local_poses: torch.Tensor  # (N, 4, 4) T_{G C_i}
    local_pointmaps: torch.Tensor  # (N, H, W, 3) camera-frame pointmaps
    local_confs: torch.Tensor  # (N, H, W) confidence in [0, 1]
    H: int
    W: int


def median_point_norm(points: torch.Tensor, conf: torch.Tensor, tau_conf: float) -> float:
    """Median distance to the camera over confident points (DUSt3R/MASt3R normalisation)."""
    norms = torch.linalg.norm(points, dim=-1)
    finite = torch.isfinite(norms) & (norms > 1e-4) & (points[..., 2] > 1e-4)
    valid = finite & (conf >= tau_conf)
    if valid.sum() < 32:
        valid = finite
    if valid.sum() == 0:
        return 1.0
    vals = norms[valid]
    if vals.numel() > 65536:
        vals = vals[:: vals.numel() // 65536]
    scale = float(vals.median().item())
    return scale if 1e-4 < scale < 1e6 else 1.0


def _cast_linears_bf16(model: Pi3X) -> None:
    """Store the transformer weights in bfloat16 so that autocast need not convert them."""
    for part in (
        model.encoder.blocks,
        model.decoder,
        model.point_decoder,
        model.camera_decoder,
        model.conf_decoder,
    ):
        for name, layer in part.named_modules():
            if isinstance(layer, torch.nn.Linear) and name != "linear_out":
                layer.to(torch.bfloat16)


def _global_attention_block(
    block, x: torch.Tensor, pos: torch.Tensor, past: Optional[LayerKV]
) -> Tuple[torch.Tensor, LayerKV]:
    """One Pi3X transformer block whose attention also reads the cached keys/values `past`."""
    attn = block.attn
    B, N, C = x.shape
    qkv = attn.qkv(block.norm1(x)).reshape(B, N, 3, attn.num_heads, C // attn.num_heads)
    q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # each (B, heads, N, dim)
    q = attn.rope(attn.q_norm(q).to(v.dtype), pos)
    k = attn.rope(attn.k_norm(k).to(v.dtype), pos)

    keys = k if past is None else torch.cat((past[0], k), dim=2)
    values = v if past is None else torch.cat((past[1], v), dim=2)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        out = F.scaled_dot_product_attention(q, keys, values)

    x = x + block.ls1(attn.proj(out.transpose(1, 2).reshape(B, N, C)))
    x = x + block.ls2(block.mlp(block.norm2(x)))
    return x, (k, v)


class Pi3XKVModel:
    """Encoder, cached multi-view decoder and single-frame tracker built on Pi3X."""

    def __init__(
        self,
        model_id: str = "yyfz233/Pi3X",
        device: str = "cuda:0",
        use_bf16_weights: bool = True,
        use_metric: bool = True,
        normalize_scene_scale: bool = True,
        tau_conf: float = 0.10,
    ):
        self.device = torch.device(device)
        self.use_metric = use_metric
        self.normalize_scene_scale = normalize_scene_scale
        self.tau_conf = tau_conf

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        model = Pi3X.from_pretrained(model_id).eval()
        model.disable_multimodal(free_cuda_cache=False)
        model = model.to(self.device)
        if use_bf16_weights:
            _cast_linears_bf16(model)
        model.requires_grad_(False)
        self.model = model

    # ------------------------------------------------------------------ network

    def _decode(
        self,
        tokens: torch.Tensor,
        H: int,
        W: int,
        cache: Optional[Dict[int, LayerKV]] = None,
        store_cache: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[int, LayerKV]]:
        """Run the 36 alternating decoder blocks on encoder tokens (B, N, patches, C)."""
        m = self.model
        B, N, P, C = tokens.shape
        registers = m.register_token.repeat(B, N, 1, 1).reshape(B * N, -1, C)
        x = torch.cat((registers, tokens.reshape(B * N, P, C)), dim=1)
        T = x.shape[1]  # tokens per frame

        # Register tokens sit at position 0, patches start at 1.
        pos_patch = m.position_getter(B * N, H // m.patch_size, W // m.patch_size, x.device) + 1
        pos_reg = torch.zeros(B * N, m.patch_start_idx, 2, device=x.device, dtype=pos_patch.dtype)
        pos_frame = torch.cat((pos_reg, pos_patch), dim=1)
        pos_global = pos_frame.reshape(B, N * T, 2)

        new_cache: Dict[int, LayerKV] = {}
        last = len(m.decoder) - 1
        for i, block in enumerate(m.decoder):
            if i % 2 == 0:
                x = block(x.reshape(B * N, T, C), xpos=pos_frame)
            else:
                x, kv = _global_attention_block(block, x.reshape(B, N * T, C), pos_global, cache[i] if cache else None)
                if store_cache:
                    new_cache[i] = kv
            if i == last - 1:
                penultimate = x.reshape(B * N, T, C)

        hidden = torch.cat((penultimate, x.reshape(B * N, T, C)), dim=-1)
        return hidden, pos_frame, new_cache

    def _predict(
        self,
        hidden: torch.Tensor,
        pos: torch.Tensor,
        N: int,
        H: int,
        W: int,
        metric: Optional[torch.Tensor] = None,
        need_conf: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """Pose, pointmap, confidence and metric-scale heads for one scene of N views.

        `metric` reuses the scale of a cache instead of predicting a new one. The confidence
        head is skipped while tracking, where it is not needed.
        """
        m = self.model
        first = m.patch_start_idx
        ph, pw = H // m.patch_size, W // m.patch_size

        ret_point = m.point_decoder(hidden, xpos=pos)
        ret_camera = m.camera_decoder(hidden, xpos=pos)
        ret_conf = m.conf_decoder(hidden, xpos=pos) if need_conf else None
        ret_metric = None
        if self.use_metric and metric is None:
            pos_all = pos.reshape(1, -1, 2)
            ret_metric = m.metric_decoder(
                m.metric_token, hidden.reshape(1, pos_all.shape[1], -1), xpos=pos_all[:, :1], ypos=pos_all
            )

        with torch.amp.autocast("cuda", enabled=False):
            xy, z = m.point_head(ret_point[:, first:].float(), patch_h=ph, patch_w=pw)
            xy = xy.permute(0, 2, 3, 1)
            z = torch.exp(z.permute(0, 2, 3, 1).clamp(max=15.0))
            points = torch.cat((xy * z, z), dim=-1)  # (N, H, W, 3)
            poses = m.camera_head(ret_camera[:, first:].float(), ph, pw).reshape(N, 4, 4)

            if not self.use_metric:
                metric = torch.ones(1, device=self.device)
            elif metric is None:
                metric = m.metric_head(ret_metric.float()).reshape(1).exp()
            points = points * metric
            poses[:, :3, 3] *= metric

            conf = None
            if need_conf:
                logits = m.conf_head(ret_conf[:, first:].float(), patch_h=ph, patch_w=pw)[0]
                conf = torch.sigmoid(logits[:, 0])
        return poses, points, conf, metric

    def _normalize(
        self, poses: torch.Tensor, points: torch.Tensor, conf: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, float]:
        if not self.normalize_scene_scale:
            return poses, points, 1.0
        scale = median_point_norm(points, conf, self.tau_conf)
        poses[:, :3, 3] /= scale
        return poses, points / scale, scale

    # --------------------------------------------------------------- operations

    @torch.inference_mode()
    def encode_frame(self, img: torch.Tensor) -> torch.Tensor:
        """DINOv2 tokens (1, 1, patches, 1024) of an image (1, 1, 3, H, W) in [0, 1]."""
        m = self.model
        x = ((img - m.image_mean) / m.image_std).flatten(0, 1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tokens = m.encoder(x, is_training=True)["x_norm_patchtokens"]
        return tokens[None].to(torch.bfloat16)

    def _cat_tokens(self, tokens_list: List[torch.Tensor]) -> torch.Tensor:
        return torch.cat([t.to(self.device, non_blocking=True) for t in tokens_list], dim=1)

    @torch.inference_mode()
    def build_cache(self, tokens_list: List[torch.Tensor], H: int, W: int, keyframe_ids: List[int]) -> KVCacheState:
        """Joint inference over keyframes that also stores the global-attention keys/values."""
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hidden, pos, kv = self._decode(self._cat_tokens(tokens_list), H, W, store_cache=True)
            poses, points, conf, metric = self._predict(hidden, pos, len(tokens_list), H, W)
        poses, points, scale = self._normalize(poses, points, conf)
        return KVCacheState(
            kv=kv,
            metric=metric,
            norm_scale=scale,
            keyframe_ids=list(keyframe_ids),
            local_poses=poses,
            local_pointmaps=points,
            local_confs=conf,
            H=H,
            W=W,
        )

    @torch.inference_mode()
    def track(
        self, tokens: torch.Tensor, cache: KVCacheState, need_conf: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Pose (4, 4), pointmap (H, W, 3) and confidence (H, W) of one frame in frame G (Eq. 2)."""
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hidden, pos, _ = self._decode(self._cat_tokens([tokens]), cache.H, cache.W, cache=cache.kv)
            poses, points, conf, _ = self._predict(
                hidden, pos, 1, cache.H, cache.W, metric=cache.metric, need_conf=need_conf
            )
        pose, points = poses[0], points[0]
        if cache.norm_scale != 1.0:
            pose[:3, 3] /= cache.norm_scale
            points = points / cache.norm_scale
        return pose, points, conf[0] if need_conf else None

    @torch.inference_mode()
    def infer_pair(
        self, tokens_i: torch.Tensor, tokens_j: torch.Tensor, H: int, W: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Two-view inference used to verify loop candidates (Sec. 3.6)."""
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hidden, pos, _ = self._decode(self._cat_tokens([tokens_i, tokens_j]), H, W)
            poses, points, conf, _ = self._predict(hidden, pos, 2, H, W)
        poses, points, _ = self._normalize(poses, points, conf)
        return poses, points, conf
