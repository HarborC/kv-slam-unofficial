import copy
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
from evo.core import metrics, sync
from evo.core.geometry import GeometryException
from evo.core.trajectory import PoseTrajectory3D
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .geometry import umeyama_alignment


def save_trajectory_tum(
    path: str | Path,
    timestamps: np.ndarray,
    poses_se3: np.ndarray,
) -> None:
    """Save trajectory in TUM format: timestamp tx ty tz qx qy qz qw."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for ts, T in zip(timestamps, poses_se3):
            t = T[:3, 3]
            q = Rotation.from_matrix(T[:3, :3]).as_quat()  # qx, qy, qz, qw
            f.write(f"{ts:.9f} {t[0]:.9f} {t[1]:.9f} {t[2]:.9f} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n")


def save_ply(path: str | Path, points: np.ndarray, colors_uint8: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    cols = np.asarray(colors_uint8, dtype=np.uint8).reshape(-1, 3)
    vertex = np.empty(
        len(pts),
        dtype=[
            ("x", "f4"),
            ("y", "f4"),
            ("z", "f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ],
    )
    vertex["x"], vertex["y"], vertex["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    vertex["red"], vertex["green"], vertex["blue"] = cols[:, 0], cols[:, 1], cols[:, 2]
    PlyData([PlyElement.describe(vertex, "vertex")], text=False).write(str(path))


def evaluate_ate_sim3(
    est_timestamps: np.ndarray,
    est_poses_se3: np.ndarray,
    gt_timestamps: np.ndarray,
    gt_poses_se3: np.ndarray,
    max_diff: float = 0.02,
) -> Dict[str, Any]:
    """Compute Sim(3)-aligned Absolute Trajectory Error (ATE RMSE in metres) via evo."""
    traj_ref = PoseTrajectory3D(
        poses_se3=np.asarray(gt_poses_se3, dtype=np.float64),
        timestamps=np.asarray(gt_timestamps, dtype=np.float64),
    )
    traj_est = PoseTrajectory3D(
        poses_se3=np.asarray(est_poses_se3, dtype=np.float64),
        timestamps=np.asarray(est_timestamps, dtype=np.float64),
    )

    traj_ref_sync, traj_est_sync = sync.associate_trajectories(traj_ref, traj_est, max_diff=max_diff)
    traj_est_aligned = copy.deepcopy(traj_est_sync)
    try:
        R, t, s = traj_est_aligned.align(traj_ref_sync, correct_scale=True)
    except GeometryException:
        # The alignment is not defined, e.g. for a static camera or fewer than three poses.
        nan = float("nan")
        return {
            "ate_rmse": nan,
            "ate_mean": nan,
            "ate_median": nan,
            "ate_max": nan,
            "sim3_scale": nan,
            "num_matched": len(traj_est_sync.timestamps),
            "R": None,
            "t": None,
        }
    ape = metrics.APE(metrics.PoseRelation.translation_part)
    ape.process_data((traj_ref_sync, traj_est_aligned))
    stats = ape.get_all_statistics()
    return {
        "ate_rmse": float(stats["rmse"]),
        "ate_mean": float(stats["mean"]),
        "ate_median": float(stats["median"]),
        "ate_max": float(stats["max"]),
        "sim3_scale": float(s),
        "num_matched": int(len(traj_est_aligned.timestamps)),
        "R": R,
        "t": t,
    }


def _voxel_downsample(pts: np.ndarray, voxel_size: float) -> np.ndarray:
    if voxel_size <= 0 or len(pts) == 0:
        return pts
    coords = np.floor(pts / voxel_size).astype(np.int64)
    _, unique_idx = np.unique(coords, axis=0, return_index=True)
    return pts[unique_idx]


def build_7scenes_gt_cloud(
    seq_dir: str | Path,
    voxel_size: float = 0.02,
    frame_stride: int = 1,
    fx: float = 585.0,
    fy: float = 585.0,
    cx: float = 320.0,
    cy: float = 240.0,
    max_depth: float = 5.0,
) -> np.ndarray:
    """Backproject 7-Scenes depth images with dataset poses to build reference cloud (Sec. 4.2)."""
    seq_dir = Path(seq_dir)
    if (seq_dir / "seq-01").is_dir():
        seq_dir = seq_dir / "seq-01"
    depth_paths = sorted(seq_dir.glob("*.depth.png"))[::frame_stride]
    pose_paths = sorted(seq_dir.glob("*.pose.txt"))[::frame_stride]

    all_pts = []
    u_grid, v_grid = None, None
    for dp, pp in zip(depth_paths, pose_paths):
        T = np.loadtxt(str(pp), dtype=np.float64)
        if not np.isfinite(T).all() or np.abs(T[:3, 3]).max() > 1e4:
            continue
        depth_mm = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED)
        if depth_mm is None:
            continue
        depth = depth_mm.astype(np.float32) * 1e-3
        # 65535 is invalid in 7-Scenes
        valid = (depth > 0.1) & (depth < max_depth) & (depth_mm != 65535)
        if not valid.any():
            continue
        h, w = depth.shape
        if u_grid is None or u_grid.shape != (h, w):
            u_grid, v_grid = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        z = depth[valid]
        x = (u_grid[valid] - cx) * z / fx
        y = (v_grid[valid] - cy) * z / fy
        pts_cam = np.stack([x, y, z], axis=-1).astype(np.float64)
        pts_w = ((pts_cam @ T[:3, :3].T) + T[:3, 3][None, :]).astype(np.float32)
        all_pts.append(_voxel_downsample(pts_w, voxel_size))
        if len(all_pts) >= 40:
            all_pts = [_voxel_downsample(np.concatenate(all_pts, axis=0), voxel_size)]

    if not all_pts:
        return np.zeros((0, 3), dtype=np.float32)
    merged = np.concatenate(all_pts, axis=0)
    return _voxel_downsample(merged, voxel_size)


def evaluate_dense_reconstruction_7scenes(
    pred_points: np.ndarray,
    gt_points: np.ndarray,
    init_R: Optional[np.ndarray] = None,
    init_t: Optional[np.ndarray] = None,
    init_s: float = 1.0,
    max_dist: float = 0.5,
    icp_iters: int = 30,
    voxel_size: float = 0.02,
) -> Dict[str, float]:
    """Accuracy, completion and Chamfer distance in cm, RMSE with a 0.5 m threshold (Sec. 4.2).

    The reconstruction is placed with the Sim(3) of the keyframe trajectory (init_*) and refined
    with ICP, because the RGB-depth extrinsics of 7-Scenes are unknown. The first ten ICP
    iterations also refine the scale.
    """
    pts_est = _voxel_downsample(np.asarray(pred_points, dtype=np.float64), voxel_size)
    pts_gt = _voxel_downsample(np.asarray(gt_points, dtype=np.float64), voxel_size)

    if init_R is not None and init_t is not None:
        pts_est = init_s * (pts_est @ init_R.T) + init_t[None, :]

    gt_tree = cKDTree(pts_gt)
    cur_est = pts_est.copy()
    for it in range(icp_iters):
        dists, nn_idx = gt_tree.query(cur_est, workers=-1)
        thresh = 0.5 if it < 5 else 0.15
        inliers = dists < thresh
        if inliers.sum() < 50:
            break
        res = umeyama_alignment(cur_est[inliers], pts_gt[nn_idx[inliers]], with_scale=(it < 10))
        if res is None:
            break
        R_inc, t_inc, s_inc = res
        cur_est = s_inc * (cur_est @ R_inc.T) + t_inc[None, :]
        if np.linalg.norm(t_inc) < 1e-5 and np.linalg.norm(R_inc - np.eye(3)) < 1e-5 and abs(s_inc - 1.0) < 1e-5:
            break

    # Nearest-neighbour RMSE with 0.5 m threshold
    acc_dists, _ = gt_tree.query(cur_est, workers=-1)
    est_tree = cKDTree(cur_est)
    comp_dists, _ = est_tree.query(pts_gt, workers=-1)

    acc_valid = acc_dists[acc_dists < max_dist]
    comp_valid = comp_dists[comp_dists < max_dist]

    acc_cm = float(np.sqrt(np.mean(acc_valid**2)) * 100.0) if acc_valid.size > 0 else float("nan")
    comp_cm = float(np.sqrt(np.mean(comp_valid**2)) * 100.0) if comp_valid.size > 0 else float("nan")
    chamfer_cm = 0.5 * (acc_cm + comp_cm)

    return {
        "acc_cm": acc_cm,
        "comp_cm": comp_cm,
        "chamfer_cm": chamfer_cm,
        "acc_inlier_frac": float(acc_valid.size / max(1, acc_dists.size)),
        "comp_inlier_frac": float(comp_valid.size / max(1, comp_dists.size)),
    }
