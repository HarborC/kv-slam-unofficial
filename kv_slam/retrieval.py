from contextlib import contextmanager
from pathlib import Path
from typing import List, Optional, Set, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F


@contextmanager
def _prefer_cached_hub_repos():
    """Let torch.hub.load use repositories that are already cached without contacting GitHub.

    SALAD loads DINOv2 through torch.hub itself, so the function is replaced for both calls.
    """
    original = torch.hub.load

    def load(repo, model, *args, **kwargs):
        if kwargs.get("source", "github") == "github":
            local = Path(torch.hub.get_dir()) / (repo.split(":")[0].replace("/", "_") + "_main")
            if local.is_dir():
                kwargs.pop("trust_repo", None)
                kwargs["source"] = "local"
                repo = str(local)
        return original(repo, model, *args, **kwargs)

    torch.hub.load = load
    try:
        yield
    finally:
        torch.hub.load = original


class SALADRetriever:
    """Loop-candidate retrieval with DINOv2-SALAD descriptors (Sec. 3.6).

    The SALAD code and weights are downloaded by torch.hub from github.com/serizba/salad.
    """

    def __init__(
        self,
        device: str = "cuda:0",
        img_size: int = 322,
        tau_ret: float = 1.0,
        top_k: int = 3,
        min_kf_gap: int = 16,
    ):
        self.device = torch.device(device)
        self.img_size = img_size
        self.tau_ret = tau_ret
        self.top_k = top_k
        self.min_kf_gap = min_kf_gap

        with _prefer_cached_hub_repos():
            model = torch.hub.load("serizba/salad", "dinov2_salad", trust_repo=True)
        self.model = model.eval().to(self.device).requires_grad_(False)

        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        self.reset()

    def reset(self) -> None:
        """Forget all keyframes, so that one loaded model can serve several sequences."""
        self.descriptors: Optional[torch.Tensor] = None  # (N, D), L2-normalised
        self.kf_ids: List[int] = []
        self.accepted_loops: List[Tuple[int, int]] = []  # (query keyframe, loop keyframe)

    @torch.inference_mode()
    def extract_descriptor(self, rgb_uint8: np.ndarray) -> torch.Tensor:
        """L2-normalised global descriptor (1, D) of an (H, W, 3) uint8 RGB image."""
        resized = cv2.resize(rgb_uint8, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        img = torch.from_numpy(np.ascontiguousarray(resized)).to(device=self.device, non_blocking=True)
        img = img.permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
        img = (img - self.mean) / self.std
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            desc = self.model(img)
        return F.normalize(desc.float(), p=2, dim=-1)

    def add_keyframe(self, kf_id: int, desc: torch.Tensor) -> None:
        self.kf_ids.append(kf_id)
        self.descriptors = desc if self.descriptors is None else torch.cat([self.descriptors, desc], dim=0)

    def record_accepted_loop(self, query_kf_id: int, loop_kf_id: int) -> None:
        self.accepted_loops.append((query_kf_id, loop_kf_id))

    @torch.inference_mode()
    def query_candidates(
        self, query_kf_id: int, query_desc: torch.Tensor, connected_kfs: Set[int]
    ) -> List[Tuple[int, float]]:
        """Up to top_k keyframes with descriptor distance below tau_ret, closest first.

        Skipped are keyframes already connected to the query in the graph, keyframes fewer than
        k apart from it, and pairs within k keyframes of a loop that was accepted before.
        """
        if self.descriptors is None:
            return []
        dots = (self.descriptors @ query_desc.squeeze(0)).clamp(-1.0, 1.0)
        dists = torch.sqrt((2.0 - 2.0 * dots).clamp(min=0.0)).tolist()

        candidates: List[Tuple[int, float]] = []
        for dist, cand_id in sorted(zip(dists, self.kf_ids)):
            if dist >= self.tau_ret or len(candidates) >= self.top_k:
                break
            if abs(query_kf_id - cand_id) < self.min_kf_gap or cand_id in connected_kfs:
                continue
            if any(
                abs(query_kf_id - q) < self.min_kf_gap and abs(cand_id - c) < self.min_kf_gap
                for q, c in self.accepted_loops
            ):
                continue
            # Keep the candidates apart, so that they are not consecutive views of one place.
            if any(abs(cand_id - c) < self.min_kf_gap // 2 for c, _ in candidates):
                continue
            candidates.append((cand_id, dist))
        return candidates
