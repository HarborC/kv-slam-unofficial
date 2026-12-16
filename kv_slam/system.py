"""KV-SLAM front end, local mapping and loop closure (arXiv:2612.00050).

Per frame: track against the KV cache of the active keyframes and test the geometric support.
If the support is insufficient, select historical support views; reuse the map if they cover
the frame, otherwise insert a keyframe with a new mapping inference and look for loops.
"""

import math
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .config import KVSLAMConfig
from .factor_graph import Sim3FactorGraph
from .geometry import (
    Sim3Pose,
    compute_depth_scale_ratio,
    estimate_local_to_world_sim3,
    fuse_pointmap_in_place,
    transform_pointmaps_sim3_batch,
)
from .image_utils import resize_rgb_for_pi3x, rgb_uint8_to_tensor
from .keyframe import GlobalKeyframeMap, Keyframe
from .matching import MatchBatchResult, PointmapMatcher, precompute_target_rays_and_grad
from .pi3x_kv import KVCacheState, Pi3XKVModel
from .retrieval import SALADRetriever


@dataclass
class CacheSnapshot:
    """Poses of one mapping inference, kept to re-align tracked frames after optimisation."""

    keyframe_ids: List[int]
    local_poses: np.ndarray  # (M, 4, 4) T_{G C_i}
    gammas: List[float]  # stored depth / inferred depth per keyframe


@dataclass
class FrameRecord:
    frame_idx: int
    timestamp: float
    online_pose: Sim3Pose
    anchor_kf_id: int  # best supporting keyframe
    anchor_online_pose: Sim3Pose
    cache_id: int = -1
    local_pose: Optional[np.ndarray] = None  # (4, 4) pose in the local frame of cache_id
    kf_id: Optional[int] = None  # set if the frame became a keyframe


@dataclass
class TimingStats:
    """Counters, and time per stage in seconds."""

    num_frames: int = 0
    num_keyframes: int = 0
    num_map_reuses: int = 0
    num_loop_closures: int = 0
    total_s: float = 0.0
    preprocess_s: float = 0.0
    tracking_s: float = 0.0
    geo_support_s: float = 0.0
    view_selection_s: float = 0.0
    map_reuse_s: float = 0.0
    local_mapping_s: float = 0.0
    lc_retrieval_s: float = 0.0
    lc_geo_check_s: float = 0.0
    pgo_s: float = 0.0

    @contextmanager
    def measure(self, stage: str):
        start = perf_counter()
        try:
            yield
        finally:
            setattr(self, stage, getattr(self, stage) + perf_counter() - start)

    @property
    def fps(self) -> float:
        return self.num_frames / max(self.total_s, 1e-9)

    def as_dict(self) -> Dict[str, float]:
        return {"fps": self.fps, **asdict(self)}


def _to_numpy64(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy().astype(np.float64)


class KVSLAMSystem:
    """Uncalibrated monocular SLAM on a frozen Pi3X with a bounded KV cache."""

    def __init__(
        self,
        cfg: KVSLAMConfig,
        model: Optional[Pi3XKVModel] = None,
        retriever: Optional[SALADRetriever] = None,
    ):
        """`model` and `retriever` can be passed in to share them between sequences."""
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.model = model or self.load_model(cfg)
        self.retriever: Optional[SALADRetriever] = None
        if cfg.enable_loop_closure:
            self.retriever = retriever or self.load_retriever(cfg)
            self.retriever.reset()
        self.matcher = PointmapMatcher(
            max_iter=cfg.match_max_iter,
            lambda_init=cfg.match_lambda_init,
            convergence_thresh=cfg.match_convergence_thresh,
            dist_thresh=cfg.match_dist_thresh,
            tau_conf=cfg.tau_conf,
        )
        self.global_map = GlobalKeyframeMap(self.device, keep_tokens_on_gpu=cfg.keep_tokens_on_gpu)
        self.factor_graph = Sim3FactorGraph(cfg)

        self.initialized = False
        self.init_kfs: List[Keyframe] = []
        self.active_ids: List[int] = []
        self.active_cache: Optional[KVCacheState] = None
        self.T_WG = Sim3Pose.identity()  # local frame of the active cache -> world
        self.kfs_since_opt = 0

        self.frame_records: List[FrameRecord] = []
        self.cache_snapshots: List[CacheSnapshot] = []
        self.stats = TimingStats()

    @staticmethod
    def load_model(cfg: KVSLAMConfig) -> Pi3XKVModel:
        return Pi3XKVModel(
            model_id=cfg.model_id,
            device=cfg.device,
            use_bf16_weights=cfg.use_bf16_weights,
            use_metric=cfg.use_metric,
            normalize_scene_scale=cfg.normalize_scene_scale,
            tau_conf=cfg.tau_conf,
        )

    @staticmethod
    def load_retriever(cfg: KVSLAMConfig) -> SALADRetriever:
        return SALADRetriever(
            device=cfg.device,
            img_size=cfg.salad_img_size,
            tau_ret=cfg.tau_ret,
            top_k=cfg.salad_top_k,
            min_kf_gap=cfg.k_budget,
        )

    # ------------------------------------------------------------------ public

    def process_frame(self, rgb_uint8: np.ndarray, timestamp: float) -> Sim3Pose:
        """Process one (H, W, 3) uint8 RGB frame and return its current camera-to-world pose."""
        with self.stats.measure("total_s"):
            pose = self._process_frame(rgb_uint8, timestamp)
        self.stats.num_frames += 1
        return pose

    def finalize(self) -> None:
        """Run a last pose-graph optimisation if constraints were added since the previous one."""
        with self.stats.measure("total_s"):
            if self.initialized and self.factor_graph.has_pending_updates():
                self._optimize_pose_graph()

    def get_keyframes(self) -> List[Keyframe]:
        return self.global_map.keyframes if self.initialized else self.init_kfs

    def get_trajectory(self, final: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Timestamps (N,) and camera-to-world poses (N, 4, 4) of all frames.

        With `final`, tracked frames are re-attached to the optimised keyframes of the cache
        they were tracked against; otherwise the poses are the ones returned online.
        """
        records = self.frame_records
        timestamps = np.array([r.timestamp for r in records], dtype=np.float64)
        if not final:
            return timestamps, np.stack([r.online_pose.to_se3_matrix() for r in records])

        kfs = self.get_keyframes()
        cache_to_world = {
            cid: self._align_to_world(snap.local_poses, [kfs[i].pose for i in snap.keyframe_ids], snap.gammas)
            for cid, snap in enumerate(self.cache_snapshots)
            if len(snap.keyframe_ids) >= 2
        }
        poses = []
        for r in records:
            if r.kf_id is not None:
                pose = kfs[r.kf_id].pose
            elif r.cache_id in cache_to_world and r.local_pose is not None:
                pose = cache_to_world[r.cache_id].compose_se3(r.local_pose)
            else:
                relative = r.anchor_online_pose.inv().compose(r.online_pose)
                pose = kfs[r.anchor_kf_id].pose.compose(relative)
            poses.append(pose.to_se3_matrix())
        return timestamps, np.stack(poses)

    def get_keyframe_trajectory(self) -> Tuple[np.ndarray, np.ndarray]:
        """Timestamps (K,) and camera-to-world poses (K, 4, 4) of the keyframes."""
        kfs = self.get_keyframes()
        timestamps = np.array([kf.timestamp for kf in kfs], dtype=np.float64)
        return timestamps, np.stack([kf.pose.to_se3_matrix() for kf in kfs])

    def extract_pointcloud(self, conf_thresh: Optional[float] = None, stride: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """World points (N, 3) and uint8 colours (N, 3) of the fused keyframe pointmaps."""
        thresh = self.cfg.tau_conf if conf_thresh is None else conf_thresh
        points, colors = [], []
        for kf in self.get_keyframes():
            P = _to_numpy64(kf.pointmap[::stride, ::stride])
            w = kf.conf[::stride, ::stride].cpu().numpy()
            valid = np.isfinite(P).all(axis=-1) & (P[..., 2] > 1e-4) & np.isfinite(w) & (w >= thresh)
            world = kf.pose.s * (P[valid] @ kf.pose.R.T) + kf.pose.t[None, :]
            points.append(world.astype(np.float32))
            colors.append(kf.rgb_uint8[::stride, ::stride][valid])
        return np.concatenate(points, axis=0), np.concatenate(colors, axis=0)

    # ----------------------------------------------------------------- helpers

    def _add_cache_snapshot(self, kf_ids: List[int], local_poses: np.ndarray, gammas: List[float]) -> None:
        self.cache_snapshots.append(CacheSnapshot(list(kf_ids), local_poses.copy(), list(gammas)))

    def _record_frame(
        self,
        frame_idx: int,
        timestamp: float,
        pose: Sim3Pose,
        anchor: Keyframe,
        local_pose: Optional[np.ndarray],
        kf_id: Optional[int] = None,
    ) -> None:
        self.frame_records.append(
            FrameRecord(
                frame_idx=frame_idx,
                timestamp=timestamp,
                online_pose=pose.copy(),
                anchor_kf_id=anchor.kf_id,
                anchor_online_pose=anchor.pose.copy(),
                cache_id=len(self.cache_snapshots) - 1,
                local_pose=None if local_pose is None else local_pose.copy(),
                kf_id=kf_id,
            )
        )

    @staticmethod
    def _new_keyframe(
        kf_id: int,
        frame_idx: int,
        timestamp: float,
        pose: Sim3Pose,
        pointmap: torch.Tensor,
        conf: torch.Tensor,
        tokens: torch.Tensor,
        rgb: np.ndarray,
    ) -> Keyframe:
        return Keyframe(
            kf_id=kf_id,
            frame_idx=frame_idx,
            timestamp=timestamp,
            pose=pose.copy(),
            pointmap=pointmap.clone(),
            weight_acc=conf.clone(),
            obs_count=torch.ones_like(conf, dtype=torch.int32),
            conf=conf.clone(),
            enc_tokens=tokens.clone(),
            rgb_uint8=rgb.copy(),
        )

    def _depth_scale_ratios(self, kf_ids: List[int], pointmaps: torch.Tensor, confs: torch.Tensor) -> List[float]:
        """gamma_wi: stored depth over the depth of a new inference, for each of its keyframes."""
        ratios = []
        for i, kid in enumerate(kf_ids):
            kf = self.global_map[kid]
            ratios.append(
                compute_depth_scale_ratio(
                    kf.pointmap.to(self.device),
                    kf.conf.to(self.device),
                    pointmaps[i],
                    confs[i],
                    tau_conf=self.cfg.tau_conf,
                )
            )
        return ratios

    def _align_to_world(self, local_poses: np.ndarray, global_poses: List[Sim3Pose], gammas: List[float]) -> Sim3Pose:
        ref_scale = float(np.median([p.s * g for p, g in zip(global_poses, gammas)]))
        return estimate_local_to_world_sim3(local_poses, global_poses, ref_scale, self.cfg.collinear_ratio_thresh)

    def _is_insufficient(self, coverage: float, best_pair: float) -> bool:
        """Eq. 4."""
        cfg = self.cfg
        return best_pair < cfg.tau_strong and (coverage < cfg.tau_cov or best_pair < cfg.tau_pair)

    def _match_cache_to_frame(
        self,
        cache: KVCacheState,
        T_GC: torch.Tensor,
        pointmap: torch.Tensor,
        num_views: Optional[int] = None,
        rays_with_grad: Optional[torch.Tensor] = None,
    ) -> MatchBatchResult:
        """Match the (first `num_views`) cached pointmaps to the pointmap of a tracked frame."""
        poses = cache.local_poses[:num_views]
        points = cache.local_pointmaps[:num_views]
        confs = cache.local_confs[:num_views]
        # T_{C_t C_i} = T_{G C_t}^{-1} T_{G C_i}
        R_rel = torch.einsum("ji,mjk->mik", T_GC[:3, :3], poses[:, :3, :3])
        t_rel = torch.einsum("ji,mj->mi", T_GC[:3, :3], poses[:, :3, 3] - T_GC[:3, 3])
        points_in_t = torch.einsum("mhwj,mij->mhwi", points, R_rel) + t_rel[:, None, None, :]
        return self.matcher.match_sources_to_target(pointmap, points_in_t, confs, rays_with_grad=rays_with_grad)

    def _optimize_pose_graph(self) -> None:
        with self.stats.measure("pgo_s"):
            for kid, pose in self.factor_graph.optimize().items():
                self.global_map[kid].pose = pose
            cache = self.active_cache
            gammas = self._depth_scale_ratios(self.active_ids, cache.local_pointmaps, cache.local_confs)
            self.T_WG = self._align_to_world(
                _to_numpy64(cache.local_poses), [self.global_map[i].pose for i in self.active_ids], gammas
            )
            self.kfs_since_opt = 0

    # ---------------------------------------------------------- initialisation

    def _initialize(self, frame_idx: int, timestamp: float, rgb: np.ndarray, tokens: torch.Tensor) -> Sim3Pose:
        """Collect the first keyframes, rebuilding the cache from all of them each time (Suppl. A)."""
        H, W = rgb.shape[:2]
        stats = self.stats

        if not self.init_kfs:
            with stats.measure("local_mapping_s"):
                # Pi3X needs at least two views, so the first frame is duplicated.
                cache = self.model.build_cache([tokens, tokens], H, W, [0, 0])
                T_GC = _to_numpy64(cache.local_poses[0])
                kf = self._new_keyframe(
                    0, frame_idx, timestamp, Sim3Pose.identity(),
                    cache.local_pointmaps[0], cache.local_confs[0], tokens, rgb,
                )  # fmt: skip
                self.init_kfs.append(kf)
                self.active_cache = cache
                self.active_ids = [0]
                self.T_WG = Sim3Pose.from_se3(T_GC).inv()
                self._add_cache_snapshot([0], T_GC[None], [1.0])
                self._record_frame(frame_idx, timestamp, kf.pose, kf, T_GC, kf_id=0)
            stats.num_keyframes = 1
            return kf.pose

        with stats.measure("tracking_s"):
            T_GC, pointmap, conf = self.model.track(tokens, self.active_cache, need_conf=True)
        T_GC_np = _to_numpy64(T_GC)
        pose = self.T_WG.compose_se3(T_GC_np)

        with stats.measure("geo_support_s"):
            match = self._match_cache_to_frame(self.active_cache, T_GC, pointmap, num_views=len(self.init_kfs))
        if not self._is_insufficient(match.joint_coverage, match.best_pair):
            self._record_frame(frame_idx, timestamp, pose, self.init_kfs[match.best_idx], T_GC_np)
            return pose

        with stats.measure("local_mapping_s"):
            new_id = len(self.init_kfs)
            self.init_kfs.append(self._new_keyframe(new_id, frame_idx, timestamp, pose, pointmap, conf, tokens, rgb))
            # The frame was tracked in the previous cache, so it is recorded before the new one.
            self._record_frame(frame_idx, timestamp, pose, self.init_kfs[new_id], T_GC_np, kf_id=new_id)
            ids = list(range(new_id + 1))
            cache = self.model.build_cache([kf.enc_tokens for kf in self.init_kfs], H, W, ids)
            local_poses = _to_numpy64(cache.local_poses)
            self.active_cache = cache
            self.active_ids = ids
            self.T_WG = Sim3Pose.from_se3(local_poses[0]).inv()
            self._add_cache_snapshot(ids, local_poses, [1.0] * len(ids))
            for i, kf in enumerate(self.init_kfs):
                kf.pose = self.T_WG.compose_se3(local_poses[i])
                kf.pointmap = cache.local_pointmaps[i].clone()
                kf.weight_acc = cache.local_confs[i].clone()
                kf.conf = cache.local_confs[i].clone()
                kf.obs_count = torch.ones_like(kf.conf, dtype=torch.int32)
            record = self.frame_records[-1]
            record.online_pose = self.init_kfs[new_id].pose.copy()
            record.anchor_online_pose = self.init_kfs[new_id].pose.copy()
        stats.num_keyframes = len(self.init_kfs)

        if len(self.init_kfs) >= self.cfg.init_keyframes:
            self._commit_initial_keyframes(local_poses)
        return self.frame_records[-1].online_pose

    def _commit_initial_keyframes(self, local_poses: np.ndarray) -> None:
        for kf in self.init_kfs:
            self.global_map.add_keyframe(kf)
            if self.retriever is not None:
                with self.stats.measure("lc_retrieval_s"):
                    self.retriever.add_keyframe(kf.kf_id, self.retriever.extract_descriptor(kf.rgb_uint8))
        for i in range(len(self.init_kfs) - 1):
            self.global_map.add_edge(i, i + 1)
        self.factor_graph.add_initial_keyframes(
            kf_ids=self.active_ids,
            initial_poses=[kf.pose for kf in self.init_kfs],
            local_poses=local_poses,
        )
        self.initialized = True
        self.kfs_since_opt = 0

    # ---------------------------------------------------------------- per frame

    def _process_frame(self, rgb_uint8: np.ndarray, timestamp: float) -> Sim3Pose:
        cfg, stats = self.cfg, self.stats
        frame_idx = stats.num_frames

        with stats.measure("preprocess_s"):
            rgb = resize_rgb_for_pi3x(rgb_uint8, cfg.pixel_budget, cfg.patch_size)
            img = rgb_uint8_to_tensor(rgb, self.device)
        with stats.measure("tracking_s"):
            tokens = self.model.encode_frame(img)

        if not self.initialized:
            return self._initialize(frame_idx, timestamp, rgb, tokens)

        # Local KV tracking (Sec. 3.2)
        with stats.measure("tracking_s"):
            T_GC, pointmap, _ = self.model.track(tokens, self.active_cache)
        T_GC_np = _to_numpy64(T_GC)
        if not (np.isfinite(T_GC_np).all() and torch.isfinite(pointmap).any()):
            prev = self.frame_records[-1]
            self._record_frame(frame_idx, timestamp, prev.online_pose, self.global_map[prev.anchor_kf_id], None)
            return prev.online_pose
        pose = self.T_WG.compose_se3(T_GC_np)

        # Geometric support test (Sec. 3.2)
        with stats.measure("geo_support_s"):
            rays_with_grad = precompute_target_rays_and_grad(pointmap)
            match = self._match_cache_to_frame(self.active_cache, T_GC, pointmap, rays_with_grad=rays_with_grad)
        if not self._is_insufficient(match.joint_coverage, match.best_pair):
            anchor = self.global_map[self.active_ids[match.best_idx]]
            self._record_frame(frame_idx, timestamp, pose, anchor, T_GC_np)
            return pose

        with stats.measure("view_selection_s"):
            support_ids, coverage, best_pair = self._select_support_views(pose, pointmap, rays_with_grad, match)

        if (
            cfg.enable_map_reuse
            and coverage >= cfg.tau_cov
            and best_pair >= cfg.tau_pair
            and set(support_ids) != set(self.active_ids)
        ):
            with stats.measure("map_reuse_s"):
                reused_pose = self._try_map_reuse(frame_idx, timestamp, rgb, tokens, support_ids)
            if reused_pose is not None:
                return reused_pose

        with stats.measure("local_mapping_s"):
            kf = self._insert_keyframe(frame_idx, timestamp, rgb, tokens, support_ids)
        loop_closed = self.retriever is not None and self._close_loop(kf, rgb.shape[0], rgb.shape[1])
        if loop_closed or (cfg.n_opt > 0 and self.kfs_since_opt >= cfg.n_opt):
            self._optimize_pose_graph()
        self.global_map.offload_inactive(set(self.active_ids))
        return kf.pose

    def _select_support_views(
        self,
        pose: Sim3Pose,
        pointmap: torch.Tensor,
        rays_with_grad: torch.Tensor,
        active_match: MatchBatchResult,
    ) -> Tuple[List[int], float, float]:
        """Historical support view selection (Sec. 3.3, Suppl. B.2).

        Returns the selected keyframes in ascending order, with their joint coverage and best
        pairwise support of the current frame.
        """
        cfg = self.cfg
        max_views = max(1, cfg.k_budget - 1)
        min_views = max(1, math.ceil(cfg.k_budget / 2) - 1)

        if cfg.use_support_selection:
            pool_ids = self.global_map.build_candidate_pool(
                active_ids=self.active_ids,
                query_center=pose.t,
                k_budget=cfg.k_budget,
                r_sp=cfg.r_sp,
                n_pool=cfg.n_pool,
            )
        else:
            pool_ids = sorted(self.global_map.recent_keyframe_ids(max_views))

        # The active keyframes are matched already; match the rest of the pool in one batch.
        p, q, a = active_match.p_matched, active_match.q_reached, active_match.a_conf
        extra_ids = [i for i in pool_ids if i not in self.active_ids]
        if extra_ids:
            pose_inv = pose.inv()
            kfs = [self.global_map[i] for i in extra_ids]
            points = torch.stack([kf.pointmap.to(self.device, non_blocking=True) for kf in kfs])
            confs = torch.stack([kf.conf.to(self.device, non_blocking=True) for kf in kfs])
            points = transform_pointmaps_sim3_batch(points, [pose_inv.compose(kf.pose) for kf in kfs])
            extra = self.matcher.match_sources_to_target(pointmap, points, confs, rays_with_grad=rays_with_grad)
            p = torch.cat((p, extra.p_matched))
            q = torch.cat((q, extra.q_reached))
            a = torch.cat((a, extra.a_conf))
        row = {kid: i for i, kid in enumerate(self.active_ids + extra_ids)}
        rows = [row[kid] for kid in pool_ids]
        p, q, a = p[rows], q[rows], a[rows]  # ordered like pool_ids

        def joint_support(selected: List[int]) -> Tuple[float, float]:
            covered = (a[selected].amax(dim=0) > 0.0).float().sum().item()
            return covered / a.shape[1], torch.minimum(p[selected], q[selected]).max().item()

        if not cfg.use_support_selection:
            return pool_ids, *joint_support(list(range(len(pool_ids))))

        # Greedy maximisation of the summed per-pixel best confidence over qualified views
        qualified = torch.nonzero(q >= cfg.min_cand_coverage).squeeze(-1).tolist()
        selected: List[int] = []
        if qualified:
            total = float(a[qualified].amax(dim=0).sum().item())
            best = torch.zeros(a.shape[1], device=self.device)
            remaining = list(qualified)
            while remaining and len(selected) < max_views:
                gains = (a[remaining] - best).clamp_(min=0.0).sum(dim=1)
                top = int(torch.argmax(gains).item())
                if float(gains[top].item()) <= 1e-8:
                    break
                chosen = remaining.pop(top)
                selected.append(chosen)
                best = torch.maximum(best, a[chosen])
                enough = total > 0.0 and float(best.sum().item()) >= cfg.tau_sel * total
                if len(selected) >= min_views and enough:
                    break

        coverage, best_pair = joint_support(selected) if selected else (0.0, 0.0)
        support_ids = [pool_ids[i] for i in selected]
        # Fill up with recent keyframes; these do not count towards the support.
        for kid in self.global_map.recent_keyframe_ids(len(self.global_map)):
            if len(support_ids) >= min_views:
                break
            if kid not in support_ids:
                support_ids.append(kid)
        return sorted(support_ids), coverage, best_pair

    def _try_map_reuse(
        self,
        frame_idx: int,
        timestamp: float,
        rgb: np.ndarray,
        tokens: torch.Tensor,
        support_ids: List[int],
    ) -> Optional[Sim3Pose]:
        """Switch to a cache of existing keyframes if the frame is supported by it (Sec. 3.4)."""
        kfs = [self.global_map[i] for i in support_ids]
        cache = self.model.build_cache([kf.enc_tokens for kf in kfs], *rgb.shape[:2], support_ids)
        local_poses = _to_numpy64(cache.local_poses)
        gammas = self._depth_scale_ratios(support_ids, cache.local_pointmaps, cache.local_confs)
        T_WG = self._align_to_world(local_poses, [kf.pose for kf in kfs], gammas)

        T_GC, pointmap, _ = self.model.track(tokens, cache)
        match = self._match_cache_to_frame(cache, T_GC, pointmap)
        if match.joint_coverage < self.cfg.tau_cov or match.best_pair < self.cfg.tau_pair:
            return None

        self.active_cache = cache
        self.active_ids = support_ids
        self.T_WG = T_WG
        self._add_cache_snapshot(support_ids, local_poses, gammas)
        T_GC_np = _to_numpy64(T_GC)
        pose = T_WG.compose_se3(T_GC_np)
        self._record_frame(frame_idx, timestamp, pose, kfs[match.best_idx], T_GC_np)
        self.global_map.offload_inactive(set(self.active_ids))
        self.stats.num_map_reuses += 1
        return pose

    def _insert_keyframe(
        self,
        frame_idx: int,
        timestamp: float,
        rgb: np.ndarray,
        tokens: torch.Tensor,
        support_ids: List[int],
    ) -> Keyframe:
        """Mapping inference on the support views plus the current frame (Sec. 3.5)."""
        cfg = self.cfg
        new_id = len(self.global_map)
        support = [self.global_map[i] for i in support_ids]
        for kf in support:
            kf.ensure_on_device(self.device)

        ids = support_ids + [new_id]
        cache = self.model.build_cache([kf.enc_tokens for kf in support] + [tokens], *rgb.shape[:2], ids)
        local_poses = _to_numpy64(cache.local_poses)

        # Scale ratios and alignment use the stored pointmaps as they were before fusion.
        gammas = self._depth_scale_ratios(support_ids, cache.local_pointmaps, cache.local_confs)
        T_WG = self._align_to_world(local_poses[:-1], [kf.pose for kf in support], gammas)
        for i, kf in enumerate(support):
            fuse_pointmap_in_place(
                kf.pointmap,
                kf.weight_acc,
                kf.obs_count,
                kf.conf,
                cache.local_pointmaps[i],
                cache.local_confs[i],
                scale_s=gammas[i],
                depth_rel_thresh=cfg.fusion_depth_rel_thresh,
                ray_angle_deg=cfg.fusion_ray_angle_deg,
            )

        pose = T_WG.compose_se3(local_poses[-1])
        # The new pointmap has gamma = 1, so Eq. 6 is satisfied by the median of s_i * gamma_wi.
        scale = float(np.median([kf.pose.s * g for kf, g in zip(support, gammas)]))
        if np.isfinite(scale) and scale > 1e-6:
            pose.s = scale
        new_kf = self._new_keyframe(
            new_id, frame_idx, timestamp, pose,
            cache.local_pointmaps[-1], cache.local_confs[-1], tokens, rgb,
        )  # fmt: skip
        self.global_map.add_keyframe(new_kf)
        for kid in support_ids:
            self.global_map.add_edge(kid, new_id)

        self.active_cache = cache
        self.active_ids = ids
        self.T_WG = T_WG
        self._add_cache_snapshot(ids, local_poses, gammas + [1.0])
        self._record_frame(frame_idx, timestamp, pose, new_kf, local_poses[-1], kf_id=new_id)
        self.factor_graph.add_mapping_inference(
            new_kf_id=new_id,
            new_kf_init_pose=pose,
            support_kf_ids=support_ids,
            local_poses_support=local_poses[:-1],
            local_pose_new=local_poses[-1],
            gammas_support=gammas,
        )
        self.kfs_since_opt += 1
        self.stats.num_keyframes = len(self.global_map)
        return new_kf

    def _one_way_support(
        self, source: torch.Tensor, conf: torch.Tensor, target: torch.Tensor, T_target_source: Sim3Pose
    ) -> float:
        """Pairwise support min(p, q) of a target pointmap by one source pointmap."""
        moved = transform_pointmaps_sim3_batch(source[None], [T_target_source])
        return self.matcher.match_sources_to_target(target, moved, conf[None]).best_pair

    def _close_loop(self, kf: Keyframe, H: int, W: int) -> bool:
        """Retrieve loop candidates and add an edge for the first one that is verified (Sec. 3.6)."""
        cfg = self.cfg
        with self.stats.measure("lc_retrieval_s"):
            desc = self.retriever.extract_descriptor(kf.rgb_uint8)
            candidates = self.retriever.query_candidates(kf.kf_id, desc, self.global_map.get_connected(kf.kf_id))
            self.retriever.add_keyframe(kf.kf_id, desc)

        with self.stats.measure("lc_geo_check_s"):
            for cand_id, _ in candidates:
                cand = self.global_map[cand_id]
                poses, points, confs = self.model.infer_pair(cand.enc_tokens, kf.enc_tokens, H, W)
                T_0, T_1 = _to_numpy64(poses[0]), _to_numpy64(poses[1])
                T_10 = Sim3Pose.from_se3(T_1).inv().compose_se3(T_0)
                support = min(
                    self._one_way_support(points[0], confs[0], points[1], T_10),
                    self._one_way_support(points[1], confs[1], points[0], T_10.inv()),
                )
                if support < cfg.tau_loop:
                    continue

                gamma_cand, gamma_new = self._depth_scale_ratios([cand_id, kf.kf_id], points, confs)
                self.factor_graph.add_loop_closure(
                    kf_i=cand_id,
                    kf_j=kf.kf_id,
                    T_GC_i=T_0,
                    T_GC_j=T_1,
                    gamma_i=gamma_cand,
                    gamma_j=gamma_new,
                )
                self.global_map.add_edge(cand_id, kf.kf_id)
                self.retriever.record_accepted_loop(kf.kf_id, cand_id)
                self.stats.num_loop_closures += 1
                return True
        return False
