import csv
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

EUROC_SEQS = [
    "V1_01_easy",
    "V1_02_medium",
    "V1_03_difficult",
    "V2_01_easy",
    "V2_02_medium",
    "V2_03_difficult",
    "MH_01_easy",
    "MH_02_easy",
    "MH_03_medium",
    "MH_04_difficult",
    "MH_05_difficult",
]


def list_euroc_sequences(root_dir: str | Path) -> List[Path]:
    root = Path(root_dir)
    seqs = []
    for name in EUROC_SEQS:
        p = root / name
        if p.is_dir():
            seqs.append(p)
    return seqs


class EuRoCSequence:
    """EuRoC MAV sequence. cam0 images are undistorted as in Sec. 4; SLAM never sees the intrinsics."""

    def __init__(self, seq_dir: str | Path, undistort: bool = True, stride: int = 1):
        self.seq_dir = Path(seq_dir)
        self.name = self.seq_dir.name
        self.stride = max(1, int(stride))
        self.undistort = undistort

        mav0 = self.seq_dir / "mav0" if (self.seq_dir / "mav0").is_dir() else self.seq_dir
        self.mav0 = mav0
        cam0 = mav0 / "cam0"

        self.rgb_paths: List[Path] = []
        self.timestamps: List[float] = []
        data_csv = cam0 / "data.csv"
        with open(data_csv, "r") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row or row[0].startswith("#"):
                    continue
                ts_ns = int(row[0].strip())
                fname = row[1].strip()
                self.timestamps.append(ts_ns * 1e-9)
                self.rgb_paths.append(cam0 / "data" / fname)

        if self.stride > 1:
            self.rgb_paths = self.rgb_paths[:: self.stride]
            self.timestamps = self.timestamps[:: self.stride]

        self.map1: Optional[np.ndarray] = None
        self.map2: Optional[np.ndarray] = None
        self.T_BS: np.ndarray = np.eye(4, dtype=np.float64)
        sensor_yaml = cam0 / "sensor.yaml"
        if sensor_yaml.exists():
            with open(sensor_yaml, "r") as f:
                s = yaml.safe_load(f)
            if "T_BS" in s and "data" in s["T_BS"]:
                self.T_BS = np.array(s["T_BS"]["data"], dtype=np.float64).reshape(4, 4)
            if undistort:
                fx, fy, cx, cy = s["intrinsics"]
                K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
                D = np.array(s["distortion_coefficients"], dtype=np.float64)
                w, h = s["resolution"]
                new_K, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), 0, (w, h))
                self.map1, self.map2 = cv2.initUndistortRectifyMap(K, D, np.eye(3), new_K, (w, h), cv2.CV_16SC2)

    def __len__(self) -> int:
        return len(self.rgb_paths)

    def get_frame(self, idx: int) -> Tuple[np.ndarray, float]:
        img = cv2.imread(str(self.rgb_paths[idx]), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Failed to read image: {self.rgb_paths[idx]}")
        if self.map1 is not None and self.map2 is not None:
            img = cv2.remap(img, self.map1, self.map2, cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return rgb, self.timestamps[idx]

    def load_gt(self) -> Tuple[np.ndarray, np.ndarray]:
        gt_csv = self.mav0 / "state_groundtruth_estimate0" / "data.csv"
        ts_list = []
        poses = []
        with open(gt_csv, "r") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row or row[0].startswith("#"):
                    continue
                ts_ns = int(row[0].strip())
                px, py, pz = float(row[1]), float(row[2]), float(row[3])
                qw, qx, qy, qz = float(row[4]), float(row[5]), float(row[6]), float(row[7])
                T = np.eye(4, dtype=np.float64)
                T[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
                T[:3, 3] = [px, py, pz]
                # Ground truth is the body pose; T_WC = T_WB T_BS
                T = T @ self.T_BS
                ts_list.append(ts_ns * 1e-9)
                poses.append(T)
        return np.asarray(ts_list, dtype=np.float64), np.stack(poses, axis=0)
