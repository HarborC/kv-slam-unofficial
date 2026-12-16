from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

KITTI_SEQS = [f"{i:02d}" for i in range(11)]


def list_kitti_sequences(root_dir: str | Path) -> List[Path]:
    root = Path(root_dir)
    seq_root = root / "sequences" if (root / "sequences").is_dir() else root
    return [seq_root / s for s in KITTI_SEQS if (seq_root / s).is_dir()]


class KITTISequence:
    """KITTI Odometry sequence loader (left color image_2 + GT poses)."""

    def __init__(self, seq_dir: str | Path, camera: str = "image_2", stride: int = 1):
        self.seq_dir = Path(seq_dir)
        self.name = f"kitti_{self.seq_dir.name}"
        self.seq_id = self.seq_dir.name
        self.stride = max(1, int(stride))

        img_dir = self.seq_dir / camera
        if not img_dir.is_dir():
            img_dir = self.seq_dir / "image_0"
        self.rgb_paths = sorted(img_dir.glob("*.png"))

        times_file = self.seq_dir / "times.txt"
        if times_file.exists():
            ts = np.loadtxt(str(times_file), dtype=np.float64)
            self.timestamps = [float(t) for t in ts[: len(self.rgb_paths)]]
        else:
            self.timestamps = [float(i) * 0.1 for i in range(len(self.rgb_paths))]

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
        poses_file = self.seq_dir.parent.parent / "poses" / f"{self.seq_id}.txt"
        raw = np.loadtxt(str(poses_file), dtype=np.float64).reshape(-1, 3, 4)
        N = raw.shape[0]
        poses = np.repeat(np.eye(4, dtype=np.float64)[None], N, axis=0)
        poses[:, :3, :4] = raw
        if self.stride > 1:
            poses = poses[:: self.stride]
        ts = np.asarray(self.timestamps[: len(poses)], dtype=np.float64)
        return ts, poses[: len(ts)]
