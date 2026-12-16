"""Build the two CUDA kernels in place: python setup_cuda.py build_ext --inplace"""

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


def extension(name: str, source: str) -> CUDAExtension:
    return CUDAExtension(
        name=f"kv_slam.{name}",
        sources=[f"kv_slam/csrc/{source}.cpp", f"kv_slam/csrc/{source}_kernel.cu"],
        extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3"]},
    )


setup(
    name="kv_slam_cuda_ext",
    packages=[],
    ext_modules=[extension("_iter_proj_cuda", "iter_proj"), extension("_curope_cuda", "curope")],
    cmdclass={"build_ext": BuildExtension},
)
