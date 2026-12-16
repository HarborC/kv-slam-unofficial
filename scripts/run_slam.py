"""Run KV-SLAM on one sequence, on a benchmark (TUM, 7-Scenes, KITTI, EuRoC) or on a folder of images."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from tqdm import tqdm

from kv_slam.config import KVSLAMConfig
from kv_slam.datasets import (
    EuRoCSequence,
    ImageFolderSequence,
    KITTISequence,
    Scenes7Sequence,
    TUMSequence,
    list_7scenes_sequences,
    list_euroc_sequences,
    list_kitti_sequences,
    list_tum_sequences,
)
from kv_slam.evaluation import (
    build_7scenes_gt_cloud,
    evaluate_ate_sim3,
    evaluate_dense_reconstruction_7scenes,
    save_ply,
    save_trajectory_tum,
)
from kv_slam.pi3x_kv import Pi3XKVModel
from kv_slam.retrieval import SALADRetriever
from kv_slam.system import KVSLAMSystem

LOADERS = {
    "tum": TUMSequence,
    "7scenes": Scenes7Sequence,
    "kitti": KITTISequence,
    "euroc": EuRoCSequence,
    "images": ImageFolderSequence,
}
LISTERS = {
    "tum": list_tum_sequences,
    "7scenes": list_7scenes_sequences,
    "kitti": list_kitti_sequences,
    "euroc": list_euroc_sequences,
}


def find_sequences(dataset: str, data_dir: Path, names: Optional[List[str]]) -> List[Path]:
    """`data_dir` is either the root of a dataset or one of its sequences."""
    is_sequence = (
        dataset == "images"
        or any((data_dir / d).is_dir() for d in ("rgb", "image_2", "image_0", "seq-01", "mav0"))
        or any(data_dir.glob("*.color.png"))
    )
    if is_sequence:
        return [data_dir]
    if names and dataset != "7scenes":
        root = data_dir / "sequences" if (data_dir / "sequences").is_dir() else data_dir
        paths = [root / name for name in names]
    elif names:
        paths = [data_dir / name for name in names]
    else:
        paths = LISTERS[dataset](data_dir)
    missing = [str(p) for p in paths if not p.is_dir()]
    if missing or not paths:
        raise FileNotFoundError(f"No {dataset} sequences at {missing or data_dir}")
    return paths


def run_sequence(
    args: argparse.Namespace,
    seq_path: Path,
    cfg: KVSLAMConfig,
    model: Pi3XKVModel,
    retriever: Optional[SALADRetriever],
) -> Dict[str, Any]:
    seq = LOADERS[args.dataset](seq_path, stride=args.stride)
    n_frames = len(seq) if args.max_frames <= 0 else min(len(seq), args.max_frames)
    slam = KVSLAMSystem(cfg, model=model, retriever=retriever)

    bar = tqdm(range(n_frames), desc=f"{args.dataset}/{seq.name}")
    for i in bar:
        rgb, timestamp = seq.get_frame(i)
        slam.process_frame(rgb, timestamp)
        if (i + 1) % 50 == 0:
            s = slam.stats
            bar.set_postfix(fps=f"{s.fps:.1f}", kfs=s.num_keyframes, reuse=s.num_map_reuses, loops=s.num_loop_closures)
    slam.finalize()

    out = Path(args.out_dir) / seq.name
    timestamps, poses = slam.get_trajectory()
    _, poses_online = slam.get_trajectory(final=False)
    kf_timestamps, kf_poses = slam.get_keyframe_trajectory()
    save_trajectory_tum(out / "traj_final.txt", timestamps, poses)
    save_trajectory_tum(out / "traj_online.txt", timestamps, poses_online)
    save_trajectory_tum(out / "traj_keyframes.txt", kf_timestamps, kf_poses)

    result: Dict[str, Any] = {"dataset": args.dataset, "sequence": seq.name, **slam.stats.as_dict()}
    kf_fit = None
    if hasattr(seq, "load_gt"):
        gt_timestamps, gt_poses = seq.load_gt()
        max_diff = 0.02 if args.dataset in ("tum", "euroc") else 0.01
        fit = evaluate_ate_sim3(timestamps, poses, gt_timestamps, gt_poses, max_diff)
        online_fit = evaluate_ate_sim3(timestamps, poses_online, gt_timestamps, gt_poses, max_diff)
        kf_fit = evaluate_ate_sim3(kf_timestamps, kf_poses, gt_timestamps, gt_poses, max_diff)
        result.update(
            ate_rmse_m=fit["ate_rmse"],
            ate_online_rmse_m=online_fit["ate_rmse"],
            ate_kf_rmse_m=kf_fit["ate_rmse"],
            sim3_scale=fit["sim3_scale"],
            num_matched=fit["num_matched"],
        )

    eval_recon = args.eval_recon and kf_fit is not None and kf_fit["R"] is not None
    if args.save_pcd or eval_recon:
        points, colors = slam.extract_pointcloud()
        if args.save_pcd:
            save_ply(out / "reconstruction.ply", points, colors)
        if eval_recon:
            result.update(
                evaluate_dense_reconstruction_7scenes(
                    pred_points=points,
                    gt_points=build_7scenes_gt_cloud(seq_path, frame_stride=2),
                    init_R=kf_fit["R"],
                    init_t=kf_fit["t"],
                    init_s=kf_fit["sim3_scale"],
                )
            )

    with open(out / "metrics.json", "w") as f:
        json.dump(result, f, indent=2)
    return result


def print_summary(results: List[Dict[str, Any]]) -> Dict[str, float]:
    columns = [
        ("ate_rmse_m", "ATE[m]", "8.4f"),
        ("ate_kf_rmse_m", "KF ATE", "8.4f"),
        ("fps", "FPS", "7.2f"),
        ("num_keyframes", "KFs", "5d"),
        ("num_map_reuses", "Reuse", "6d"),
        ("num_loop_closures", "Loops", "6d"),
        ("acc_cm", "Acc[cm]", "8.2f"),
        ("comp_cm", "Comp[cm]", "8.2f"),
        ("chamfer_cm", "Cham[cm]", "8.2f"),
    ]
    columns = [c for c in columns if any(c[0] in r for r in results)]

    def width(spec: str) -> int:
        return max(8, int(spec.split(".")[0].rstrip("d")))

    print("\n" + f"{'Sequence':<32}" + "".join(f"{title:>{width(spec) + 1}}" for _, title, spec in columns))
    for r in results:
        cells = [f"{r[key]:{spec}}" if key in r else "-" for key, _, spec in columns]
        print(f"{r['sequence']:<32}" + "".join(f"{c:>{width(s) + 1}}" for c, (_, _, s) in zip(cells, columns)))
    averages = {f"avg_{key}": float(np.mean([r[key] for r in results if key in r])) for key, _, _ in columns}
    print("Average: " + ", ".join(f"{title} {averages[f'avg_{key}']:.4g}" for key, title, _ in columns))
    return averages


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=sorted(LOADERS))
    parser.add_argument("--data_dir", required=True, help="dataset root, or the directory of one sequence")
    parser.add_argument("--out_dir", required=True, help="output directory for trajectories and metrics")
    parser.add_argument("--config", default=None, help="YAML file; defaults are those of KVSLAMConfig")
    parser.add_argument("--weights", default=None, help="Pi3X weights: local directory or Hugging Face id")
    parser.add_argument("--sequences", nargs="*", default=None, help="names of the sequences to run")
    parser.add_argument("--device", default=None)
    parser.add_argument("--stride", type=int, default=1, help="use every n-th frame")
    parser.add_argument("--max_frames", type=int, default=-1)
    parser.add_argument("--no_loop_closure", action="store_true")
    parser.add_argument("--no_map_reuse", action="store_true")
    parser.add_argument("--fixed_window", action="store_true", help="recent keyframes as support views")
    parser.add_argument("--save_pcd", action="store_true", help="write the fused map as a PLY file")
    parser.add_argument("--eval_recon", action="store_true", help="evaluate the map (7-Scenes only)")
    args = parser.parse_args()
    if args.eval_recon and args.dataset != "7scenes":
        parser.error("--eval_recon is only implemented for 7scenes")
    return args


def main() -> None:
    args = parse_args()
    cfg = KVSLAMConfig.from_yaml(args.config) if args.config else KVSLAMConfig()
    if args.weights is not None:
        cfg.model_id = args.weights
    if args.device is not None:
        cfg.device = args.device
    if args.no_loop_closure:
        cfg.enable_loop_closure = False
    if args.no_map_reuse:
        cfg.enable_map_reuse = False
    if args.fixed_window:
        cfg.use_support_selection = False

    seq_paths = find_sequences(args.dataset, Path(args.data_dir), args.sequences)
    model = KVSLAMSystem.load_model(cfg)
    retriever = KVSLAMSystem.load_retriever(cfg) if cfg.enable_loop_closure else None

    results = []
    for seq_path in seq_paths:
        results.append(run_sequence(args, seq_path, cfg, model, retriever))
        torch.cuda.empty_cache()

    averages = print_summary(results)
    with open(Path(args.out_dir) / "summary.json", "w") as f:
        json.dump({"dataset": args.dataset, **averages, "sequences": results}, f, indent=2)


if __name__ == "__main__":
    main()
