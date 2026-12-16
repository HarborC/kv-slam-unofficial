from dataclasses import dataclass, fields
from pathlib import Path

import yaml


@dataclass
class KVSLAMConfig:
    """System parameters. Section numbers refer to the KV-SLAM paper (arXiv:2612.00050)."""

    # Model and input
    model_id: str = "yyfz233/Pi3X"
    device: str = "cuda:0"
    pixel_budget: int = 308 * 308  # images are resized to at most this many pixels
    patch_size: int = 14
    use_bf16_weights: bool = True
    use_metric: bool = True  # apply the Pi3X metric head
    normalize_scene_scale: bool = True  # divide each inference by its median point norm (see README)

    # Initialisation (Suppl. A)
    init_keyframes: int = 6

    # Pointmap matching (MASt3R-SLAM defaults, Sec. 3.2)
    match_max_iter: int = 10
    match_lambda_init: float = 1e-8
    match_convergence_thresh: float = 1e-6
    match_dist_thresh: float = 0.1

    # Geometric support test (Sec. 3.2, Suppl. B.2)
    tau_conf: float = 0.10
    tau_strong: float = 0.42
    tau_cov: float = 0.80
    tau_pair: float = 0.25

    # Historical support view selection (Sec. 3.3, Suppl. B.2)
    use_support_selection: bool = True  # False: fixed window of recent keyframes
    k_budget: int = 16  # maximum views per mapping inference, including the current frame
    n_pool: int = 32
    r_sp: float = 5.0  # spatial search radius, world units
    min_cand_coverage: float = 0.03
    tau_sel: float = 0.95

    # Map reuse (Sec. 3.4)
    enable_map_reuse: bool = True

    # Pointmap fusion (Sec. 3.5, Suppl. B.2)
    fusion_depth_rel_thresh: float = 0.20
    fusion_ray_angle_deg: float = 5.0

    # Local-to-world alignment (Sec. 3.2)
    collinear_ratio_thresh: float = 0.08

    # Loop closure (Sec. 3.6, Suppl. B.2)
    enable_loop_closure: bool = True
    salad_top_k: int = 3
    salad_img_size: int = 322
    tau_ret: float = 1.0  # L2 distance between SALAD descriptors
    tau_loop: float = 0.10

    # Global Sim(3) pose graph (Sec. 3.6, Suppl. B.2)
    n_opt: int = 32  # optimise every n_opt keyframes
    huber_k: float = 1.345
    prior_pose_sigma: float = 1e-4
    prior_beta_sigma: float = 0.05
    mapping_rot_sigma: float = 0.02
    mapping_trans_sigma: float = 0.05
    mapping_scale_sigma: float = 0.02
    loop_rot_sigma: float = 0.02
    loop_trans_sigma: float = 0.05
    loop_scale_sigma: float = 0.02
    lm_max_iterations: int = 100
    lm_rel_err_tol: float = 1e-5
    lm_abs_err_tol: float = 1e-5

    # Memory
    keep_tokens_on_gpu: bool = False  # False: move inactive keyframes to CPU memory

    @classmethod
    def from_yaml(cls, path: str | Path) -> "KVSLAMConfig":
        with open(path, "r") as f:
            data = yaml.safe_load(f) or {}
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown configuration keys in {path}: {sorted(unknown)}")
        return cls(**data)
