from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

TUM_FR1_SCENES = [
    "rgbd_dataset_freiburg1_360",
    "rgbd_dataset_freiburg1_desk",
    "rgbd_dataset_freiburg1_desk2",
    "rgbd_dataset_freiburg1_floor",
    "rgbd_dataset_freiburg1_plant",
    "rgbd_dataset_freiburg1_room",
    "rgbd_dataset_freiburg1_rpy",
    "rgbd_dataset_freiburg1_teddy",
    "rgbd_dataset_freiburg1_xyz",
]


def list_tum_sequences(root_dir: str | Path) -> List[Path]:
    root = Path(root_dir)
    seqs = []
    for name in TUM_FR1_SCENES:
        p = root / name
        if p.is_dir():
            seqs.append(p)
    if not seqs:
        seqs = sorted([p for p in root.iterdir() if p.is_dir() and (p / "rgb").is_dir()])
    return seqs


class TUMSequence:
    """TUM RGB-D sequence loader (uncalibrated monocular RGB + GT trajectory)."""

    def __init__(self, scene_dir: str | Path, stride: int = 1):
        self.scene_dir = Path(scene_dir)
        self.name = self.scene_dir.name
        self.stride = max(1, int(stride))

        rgb_txt = self.scene_dir / "rgb.txt"
        self.rgb_paths: List[Path] = []
        self.timestamps: List[float] = []

        if rgb_txt.exists():
            with open(rgb_txt, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    parts = line.split()
                    if len(parts) >= 2:
                        self.timestamps.append(float(parts[0]))
                        self.rgb_paths.append(self.scene_dir / parts[1])
        else:
            for p in sorted((self.scene_dir / "rgb").glob("*.png")):
                self.rgb_paths.append(p)
                self.timestamps.append(float(p.stem))

        if self.stride > 1:
            self.rgb_paths = self.rgb_paths[:: self.stride]
            self.timestamps = self.timestamps[:: self.stride]

    def __len__(self) -> int:
        return len(self.rgb_paths)

    def get_frame(self, idx: int) -> Tuple[np.ndarray, float]:
        bgr = cv2.imread(str(self.rgb_paths[idx]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read image: {self.rgb_paths[idx]}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return rgb, self.timestamps[idx]

    def load_gt(self) -> Tuple[np.ndarray, np.ndarray]:
        """Load raw groundtruth.txt as (timestamps [N], poses_se3 [N, 4, 4])."""
        gt_file = self.scene_dir / "groundtruth.txt"
        ts_list = []
        poses = []
        with open(gt_file, "r") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                vals = [float(x) for x in line.split()]
                if len(vals) < 8:
                    continue
                ts_list.append(vals[0])
                T = np.eye(4, dtype=np.float64)
                T[:3, :3] = Rotation.from_quat(vals[4:8]).as_matrix()  # qx, qy, qz, qw
                T[:3, 3] = vals[1:4]
                poses.append(T)
        return np.asarray(ts_list, dtype=np.float64), np.stack(poses, axis=0)
