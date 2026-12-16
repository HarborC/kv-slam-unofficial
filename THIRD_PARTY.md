# Third-party code and models

## Code in this repository

| Files | Source | License |
|---|---|---|
| `kv_slam/pi3/` | [Pi3](https://github.com/yyfz/Pi3) | BSD-3-Clause, [text](third_party_licenses/Pi3-BSD-3-Clause.txt) |
| `kv_slam/pi3/models/dinov2/` | [DINOv2](https://github.com/facebookresearch/dinov2), through Pi3 | Apache-2.0, [text](third_party_licenses/DINOv2-Apache-2.0.txt) |
| `kv_slam/pi3/models/layers/pos_embed.py`, `kv_slam/csrc/curope*` | [CroCo](https://github.com/naver/croco), Copyright (c) 2022-present Naver Corporation | CC BY-NC-SA 4.0 |
| `kv_slam/pi3/models/layers/prope.py` | [PRoPE](https://github.com/liruilong940607/prope), through Pi3 | MIT, text in the file |
| `kv_slam/csrc/iter_proj*`, the matcher in `kv_slam/matching.py`, `scharr_img_gradient` in `kv_slam/image_utils.py` | [MASt3R-SLAM](https://github.com/rmurai0610/MASt3R-SLAM) | CC BY-NC-SA 4.0 |
| cached attention in `kv_slam/pi3x_kv.py` | follows the `kv` branch of [Pi3_w_KV](https://github.com/Marwan99/Pi3_w_KV) | BSD-2-Clause, [text](third_party_licenses/Pi3_w_KV-BSD-2-Clause.txt) |

Changes to the Pi3 files:

- Only the files needed for Pi3X were kept.
- `models/layers/pos_embed.py`: RoPE uses the CUDA kernel of this repository when it is built, and the PyTorch version
  has a table of fixed size.
- `models/dinov2/layers/attention.py`: without xFormers, attention uses `scaled_dot_product_attention`.

## Downloaded at run time, not part of this repository

| Model | Source | License |
|---|---|---|
| Pi3X weights | [yyfz233/Pi3X](https://huggingface.co/yyfz233/Pi3X) | CC BY-NC 4.0 |
| DINOv2-SALAD, code and weights | [serizba/salad](https://github.com/serizba/salad) by `torch.hub` | GPL-3.0 |
| DINOv2, code | [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) by `torch.hub` | Apache-2.0 |
