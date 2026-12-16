from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


class ImageFolderSequence:
    """Any folder of video frames in file-name order, without ground truth."""

    def __init__(self, seq_dir: str | Path, stride: int = 1, fps: float = 30.0):
        self.seq_dir = Path(seq_dir)
        self.name = self.seq_dir.name
        paths = sorted(p for p in self.seq_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        if not paths:
            raise FileNotFoundError(f"No images in {self.seq_dir}")
        self.rgb_paths: List[Path] = paths[:: max(1, int(stride))]
        self.timestamps = [i * max(1, int(stride)) / fps for i in range(len(self.rgb_paths))]

    def __len__(self) -> int:
        return len(self.rgb_paths)

    def get_frame(self, idx: int) -> Tuple[np.ndarray, float]:
        bgr = cv2.imread(str(self.rgb_paths[idx]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read image: {self.rgb_paths[idx]}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), self.timestamps[idx]
