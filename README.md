# KV-SLAM (unofficial)

An independent PyTorch implementation of

> **KV-SLAM: Real-Time SLAM via Flexible KV Caching**
> Shuyuan Zhang, Yuzhou Cheng, Marwan Taher, Andrew J. Davison
> [arXiv:2612.00050](https://arxiv.org/abs/2612.00050) · [project page](https://booksource1.github.io/kv-slam/)

The method is the work of these authors. This code was written from the paper and is not affiliated with them. It matches
the reported trajectory accuracy on the keyframes, but not the reconstruction accuracy, see [Results](#results). As of
December 2026, the official code has not been released; once it is, please prefer it.

KV-SLAM estimates camera poses and a dense map from a monocular video without camera calibration. It uses the frozen
feed-forward model [Pi3X](https://github.com/yyfz/Pi3) and keeps the cost per frame bounded with a KV cache:

1. **Tracking.** The keys and values of a few keyframes are cached, and each new frame is decoded against them.
2. **Support test.** The cached pointmaps are matched to the new frame. If they cover it well, only its pose is kept.
3. **View selection.** Otherwise, support views are chosen greedily among active, recent and nearby keyframes.
4. **Map reuse.** If these views cover the frame, the cache is rebuilt from them and no keyframe is added.
5. **Mapping.** If not, the frame becomes a keyframe. A joint inference fills the new cache, and its pointmaps are fused
   into the map.
6. **Global optimization.** Loops are retrieved with SALAD and verified with a two-view inference. A Sim(3) pose graph in
   GTSAM estimates one scale per inference.

## Installation

Requirements: Linux, Python 3.10 or newer, an NVIDIA GPU with bfloat16 support, and the CUDA toolkit (`nvcc`) of the same
version as PyTorch to build the two kernels.

```bash
git clone https://github.com/HarborC/kv-slam-unofficial.git
cd kv-slam-unofficial
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e .
python setup_cuda.py build_ext --inplace
```

Without the kernels the code falls back to slower PyTorch versions. The weights of Pi3X (Hugging Face) and SALAD
(`torch.hub`) are downloaded on first use.

## Usage

Run it on a folder of video frames, sorted by file name:

```bash
python scripts/run_slam.py --dataset images --data_dir path/to/frames --out_dir results/my_video --save_pcd
```

Run a benchmark, or selected sequences of it:

```bash
python scripts/run_slam.py --dataset tum --data_dir data/TUM_RGBD --out_dir results/tum
python scripts/run_slam.py --dataset 7scenes --data_dir data/7-scenes --out_dir results/7scenes --eval_recon
python scripts/run_slam.py --dataset euroc --data_dir data/EuRoC --out_dir results/euroc
python scripts/run_slam.py --dataset kitti --data_dir data/KITTI_odometry/dataset --out_dir results/kitti --sequences 04 07
```

| Dataset | Expected layout |
|---|---|
| [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) | `rgbd_dataset_freiburg1_*/{rgb,rgb.txt,groundtruth.txt}` |
| [7-Scenes](https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/) | `<scene>/seq-01/frame-*.{color.png,depth.png,pose.txt}`, see `scripts/download_7scenes.sh` |
| [EuRoC](https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets) | `<sequence>/mav0/{cam0,state_groundtruth_estimate0}` |
| [KITTI odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) | `sequences/<id>/{image_2,times.txt}` and `poses/<id>.txt` |

Each sequence gets a directory with

| File | Content |
|---|---|
| `traj_final.txt` | all frames after the last optimization, TUM format |
| `traj_online.txt` | the poses that were available when each frame was processed |
| `traj_keyframes.txt` | keyframes only |
| `metrics.json` | trajectory error (Sim(3)-aligned), counters and time per stage |
| `reconstruction.ply` | the fused map, with `--save_pcd` |

The system can also be called directly:

```python
from kv_slam.config import KVSLAMConfig
from kv_slam.system import KVSLAMSystem

slam = KVSLAMSystem(KVSLAMConfig())
for timestamp, rgb in video:  # uint8 RGB images of one size
    pose = slam.process_frame(rgb, timestamp)
slam.finalize()
timestamps, poses = slam.get_trajectory()  # camera-to-world
points, colors = slam.extract_pointcloud()
```

Parameters are described in `kv_slam/config.py`; `--config` reads them from a YAML file such as `configs/default.yaml`.
`--fixed_window`, `--no_map_reuse` and `--no_loop_closure` switch off parts of the system.

## Results

Measured with this repository and the default parameters, one run per sequence, with the same settings for all of them.
The paper's numbers are those of its tables. ATE is the RMSE after Sim(3) alignment.

| Dataset | ATE [m], paper | ATE [m], keyframes | ATE [m], all frames | Keyframes, paper | Keyframes, this code |
|---|---:|---:|---:|---:|---:|
| TUM RGB-D (freiburg1) | 0.030 | 0.031 | 0.044 | 232 | 199 |
| 7-Scenes (seq-01) | 0.045 | 0.046 | 0.075 | 87 | 81 |

The paper does not state whether its ATE covers all frames or only the keyframes, so both are listed. On the keyframes,
this code matches the reported averages. The error over all frames is higher, and so is the reconstruction error.

**TUM RGB-D**, ATE in m

| | 360 | desk | desk2 | floor | plant | room | rpy | teddy | xyz | Avg. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Paper | 0.047 | 0.019 | 0.033 | 0.041 | 0.021 | 0.043 | 0.024 | 0.032 | 0.012 | 0.030 |
| This code, keyframes | 0.057 | 0.020 | 0.036 | 0.046 | 0.020 | 0.042 | 0.024 | 0.029 | 0.009 | 0.031 |
| This code, all frames | 0.072 | 0.032 | 0.040 | 0.066 | 0.027 | 0.060 | 0.027 | 0.048 | 0.028 | 0.044 |

**7-Scenes**, ATE in m

| | chess | fire | heads | office | pumpkin | redkitchen | stairs | Avg. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Paper | 0.038 | 0.036 | 0.021 | 0.059 | 0.093 | 0.033 | 0.035 | 0.045 |
| This code, keyframes | 0.036 | 0.035 | 0.019 | 0.068 | 0.099 | 0.035 | 0.030 | 0.046 |
| This code, all frames | 0.063 | 0.046 | 0.024 | 0.119 | 0.138 | 0.037 | 0.097 | 0.075 |

**7-Scenes**, reconstruction error in cm

| | | chess | fire | heads | office | pumpkin | redkitchen | stairs | Avg. |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Accuracy | Paper | 5.45 | 1.53 | 1.94 | 3.43 | 10.47 | 2.61 | 6.06 | 4.50 |
| | This code | 8.58 | 3.40 | 3.20 | 5.09 | 8.05 | 5.73 | 12.89 | 6.71 |
| Completion | Paper | 3.88 | 2.52 | 2.25 | 4.24 | 3.87 | 4.69 | 4.95 | 3.77 |
| | This code | 11.44 | 7.33 | 5.79 | 7.68 | 6.99 | 10.35 | 9.16 | 8.39 |
| Chamfer | Paper | 4.66 | 2.02 | 2.10 | 3.84 | 7.17 | 3.65 | 5.50 | 4.13 |
| | This code | 10.01 | 5.37 | 4.50 | 6.38 | 7.52 | 8.04 | 11.03 | 7.55 |

**Speed.** The paper reports 29.5 FPS on TUM and 34.9 FPS on 7-Scenes with an RTX 4090. The runs above reached 15 and
16 FPS on an H100 that other jobs were using at the same time, so the two are not directly comparable.

EuRoC and KITTI are supported, but have not been benchmarked with this code. Oxford Spires is not supported.

## Differences from the paper

Thresholds and noise parameters are those of the paper. The following choices are not, or the paper leaves them open:

- **Scene scale.** Poses and pointmaps of each inference are divided by the median distance of its confident points, so
  that the fixed matching threshold of 0.1 also works outdoors. Set `normalize_scene_scale: false` to turn this off.
- **Local-to-world alignment.** The paper aligns the camera centres with Umeyama's method and uses pointmap
  correspondences if the centres are nearly collinear. Here the rotation comes from the camera orientations and the
  scale is checked against the depth ratios; the Umeyama solution is used when the centres are well spread and it agrees.
- **Loop candidates.** The three retrieved keyframes must be at least eight keyframes apart from each other.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests cover the geometry, the Jacobians of the pose graph, a synthetic loop closure, and the CUDA kernels against
their PyTorch versions. They need no dataset or weights.

## License

[CC BY-NC-SA 4.0](LICENSE), because parts of the code derive from MASt3R-SLAM and CroCo. The sources and their licenses
are listed in [THIRD_PARTY.md](THIRD_PARTY.md). The Pi3X weights are for non-commercial use only.

## Acknowledgements

This implementation builds on [Pi3](https://github.com/yyfz/Pi3), [KV-Tracker](https://github.com/Marwan99/kv_tracker),
[MASt3R-SLAM](https://github.com/rmurai0610/MASt3R-SLAM), [SALAD](https://github.com/serizba/salad),
[DINOv2](https://github.com/facebookresearch/dinov2), [CroCo](https://github.com/naver/croco),
[GTSAM](https://github.com/borglab/gtsam) and [evo](https://github.com/MichaelGrupp/evo).

If you use the method, please cite the original paper:

```bibtex
@article{zhang2026kv,
  title   = {KV-SLAM: Real-Time SLAM via Flexible KV Caching},
  author  = {Zhang, Shuyuan and Cheng, Yuzhou and Taher, Marwan and Davison, Andrew J},
  journal = {arXiv preprint arXiv:2612.00050},
  year    = {2026}
}
```
