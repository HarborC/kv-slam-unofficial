from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

SCENES7_NAMES = ["chess", "fire", "heads", "office", "pumpkin", "redkitchen", "stairs"]


def list_7scenes_sequences(root_dir: str | Path) -> List[Path]:
    root = Path(root_dir)
    seqs = []
    for name in SCENES7_NAMES:
        p = root / name / "seq-01"
        if p.is_dir():
            seqs.append(p)
        elif (root / name).is_dir():
            seqs.append(root / name)
    return seqs


class Scenes7Sequence:
    """7-Scenes sequence (seq-01 of a scene if the scene directory is given)."""

    def __init__(self, seq_dir: str | Path, stride: int = 1):
        p = Path(seq_dir)
        if (p / "seq-01").is_dir():
            self.seq_dir = p / "seq-01"
            self.name = p.name
        else:
            self.seq_dir = p
            self.name = p.parent.name if p.name.startswith("seq-") else p.name
        self.stride = max(1, int(stride))

        self.rgb_paths = sorted(self.seq_dir.glob("*.color.png"))
        self.pose_paths = sorted(self.seq_dir.glob("*.pose.txt"))

        if self.stride > 1:
            self.rgb_paths = self.rgb_paths[:: self.stride]
            self.pose_paths = self.pose_paths[:: self.stride]

        self.timestamps = [float(i) * (1.0 / 30.0) for i in range(len(self.rgb_paths))]

    def __len__(self) -> int:
        return len(self.rgb_paths)

    def get_frame(self, idx: int) -> Tuple[np.ndarray, float]:
        bgr = cv2.imread(str(self.rgb_paths[idx]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read image: {self.rgb_paths[idx]}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return rgb, self.timestamps[idx]

    def load_gt(self) -> Tuple[np.ndarray, np.ndarray]:
        poses = []
        valid_ts = []
        for ts, p in zip(self.timestamps, self.pose_paths):
            mat = np.loadtxt(str(p), dtype=np.float64)
            if np.isfinite(mat).all() and np.abs(mat[:3, 3]).max() < 1e4:
                poses.append(mat)
                valid_ts.append(ts)
        return np.asarray(valid_ts, dtype=np.float64), np.stack(poses, axis=0)
