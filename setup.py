import os
import subprocess
from datetime import datetime
from pathlib import Path

from setuptools import setup, find_packages

import tests.kernelkit as kk

exec(open("deep_select/__version__.py").read())

# ============================================================
# Source files
# [GX938-PORT] v3_fp32 and v3_cluster instantiation files REMOVED.
# Only the v3 (bf16 normal) instantiations remain.
# The CUDA_SOURCES list below is used for the CUDA/nvcc build path.
# The HIP_SOURCES list below is used for the HIP/hipcc build path.
# ============================================================

# [GX938-PORT] Original CUDA/wave32 instantiations (40 files) — COMMENTED OUT.
# Replaced by BF16_NORMAL_GX938_SOURCES (24 files) for the gx938/wave64 build.
# These are kept for reference and for the CUDA build path.
BF16_NORMAL_SOURCES = [
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si0_rv0_maxtopk_512_numthreads_256_occupancy_2_b_4096_b2_4096_tma_4.cu",   # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si0_rv0_maxtopk_512_numthreads_512_occupancy_1_b_8192_b2_4096_tma_5.cu",   # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si0_rv0_maxtopk_1024_numthreads_256_occupancy_2_b_4096_b2_4096_tma_3.cu",  # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si0_rv0_maxtopk_1024_numthreads_512_occupancy_1_b_8192_b2_4096_tma_5.cu",  # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si0_rv0_maxtopk_4096_numthreads_512_occupancy_1_b_8192_b2_4096_tma_3.cu",  # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si0_rv1_maxtopk_512_numthreads_256_occupancy_2_b_4096_b2_4096_tma_4.cu",   # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si0_rv1_maxtopk_512_numthreads_512_occupancy_1_b_8192_b2_4096_tma_5.cu",   # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si0_rv1_maxtopk_1024_numthreads_256_occupancy_2_b_4096_b2_4096_tma_3.cu",  # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si0_rv1_maxtopk_1024_numthreads_512_occupancy_1_b_8192_b2_4096_tma_5.cu",  # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si0_rv1_maxtopk_4096_numthreads_512_occupancy_1_b_8192_b2_4096_tma_3.cu",  # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si1_rv0_maxtopk_512_numthreads_256_occupancy_2_b_4096_b2_4096_tma_4.cu",   # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si1_rv0_maxtopk_512_numthreads_512_occupancy_1_b_8192_b2_4096_tma_5.cu",   # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si1_rv0_maxtopk_1024_numthreads_256_occupancy_2_b_4096_b2_4096_tma_3.cu",  # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si1_rv0_maxtopk_1024_numthreads_512_occupancy_1_b_8192_b2_4096_tma_5.cu",  # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si1_rv0_maxtopk_4096_numthreads_512_occupancy_1_b_8192_b2_4096_tma_3.cu",  # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si1_rv1_maxtopk_512_numthreads_256_occupancy_2_b_4096_b2_4096_tma_4.cu",   # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si1_rv1_maxtopk_512_numthreads_512_occupancy_1_b_8192_b2_4096_tma_5.cu",   # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si1_rv1_maxtopk_1024_numthreads_256_occupancy_2_b_4096_b2_4096_tma_3.cu",  # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si1_rv1_maxtopk_1024_numthreads_512_occupancy_1_b_8192_b2_4096_tma_5.cu",  # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si1_rv1_maxtopk_4096_numthreads_512_occupancy_1_b_8192_b2_4096_tma_3.cu",  # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si0_rv0_maxtopk_512_numthreads_256_occupancy_2_b_4096_b2_4096_tma_4.cu",   # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si0_rv0_maxtopk_512_numthreads_512_occupancy_1_b_8192_b2_4096_tma_5.cu",   # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si0_rv0_maxtopk_1024_numthreads_256_occupancy_2_b_4096_b2_4096_tma_3.cu",  # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si0_rv0_maxtopk_1024_numthreads_512_occupancy_1_b_8192_b2_4096_tma_5.cu",  # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si0_rv0_maxtopk_4096_numthreads_512_occupancy_1_b_8192_b2_4096_tma_3.cu",  # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si0_rv1_maxtopk_512_numthreads_256_occupancy_2_b_4096_b2_4096_tma_4.cu",   # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si0_rv1_maxtopk_512_numthreads_512_occupancy_1_b_8192_b2_4096_tma_5.cu",   # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si0_rv1_maxtopk_1024_numthreads_256_occupancy_2_b_4096_b2_4096_tma_3.cu",  # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si0_rv1_maxtopk_1024_numthreads_512_occupancy_1_b_8192_b2_4096_tma_5.cu",  # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si0_rv1_maxtopk_4096_numthreads_512_occupancy_1_b_8192_b2_4096_tma_3.cu",  # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si1_rv0_maxtopk_512_numthreads_256_occupancy_2_b_4096_b2_4096_tma_4.cu",   # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si1_rv0_maxtopk_512_numthreads_512_occupancy_1_b_8192_b2_4096_tma_5.cu",   # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si1_rv0_maxtopk_1024_numthreads_256_occupancy_2_b_4096_b2_4096_tma_3.cu",  # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si1_rv0_maxtopk_1024_numthreads_512_occupancy_1_b_8192_b2_4096_tma_5.cu",  # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si1_rv0_maxtopk_4096_numthreads_512_occupancy_1_b_8192_b2_4096_tma_3.cu",  # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si1_rv1_maxtopk_512_numthreads_256_occupancy_2_b_4096_b2_4096_tma_4.cu",   # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si1_rv1_maxtopk_512_numthreads_512_occupancy_1_b_8192_b2_4096_tma_5.cu",   # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si1_rv1_maxtopk_1024_numthreads_256_occupancy_2_b_4096_b2_4096_tma_3.cu",  # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si1_rv1_maxtopk_1024_numthreads_512_occupancy_1_b_8192_b2_4096_tma_5.cu",  # ORIGINAL
# "csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si1_rv1_maxtopk_4096_numthreads_512_occupancy_1_b_8192_b2_4096_tma_3.cu",  # ORIGINAL
]

# [GX938-PORT] gx938/wave64 instantiations — 24 files.
# b = NUM_THREADS × 8 (wave64-forced); reconstruct_threshold = MAX_TOPK; depth = 2; occ = 1.
# topk=4096 uses 256t (512t would overflow 64KB LDS at this threshold).
BF16_NORMAL_GX938_SOURCES = [
"csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si0_rv0_maxtopk_512_numthreads_256_occupancy_8_b_2048_b2_2048_tma_2.cu",
"csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si0_rv1_maxtopk_512_numthreads_256_occupancy_8_b_2048_b2_2048_tma_2.cu",
"csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si1_rv0_maxtopk_512_numthreads_256_occupancy_8_b_2048_b2_2048_tma_2.cu",
"csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si1_rv1_maxtopk_512_numthreads_256_occupancy_8_b_2048_b2_2048_tma_2.cu",
"csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si0_rv0_maxtopk_512_numthreads_256_occupancy_8_b_2048_b2_2048_tma_2.cu",
"csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si0_rv1_maxtopk_512_numthreads_256_occupancy_8_b_2048_b2_2048_tma_2.cu",
"csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si1_rv0_maxtopk_512_numthreads_256_occupancy_8_b_2048_b2_2048_tma_2.cu",
"csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si1_rv1_maxtopk_512_numthreads_256_occupancy_8_b_2048_b2_2048_tma_2.cu",
"csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si0_rv0_maxtopk_1024_numthreads_256_occupancy_6_b_2048_b2_1024_tma_2.cu",
"csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si0_rv1_maxtopk_1024_numthreads_256_occupancy_6_b_2048_b2_1024_tma_2.cu",
"csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si1_rv0_maxtopk_1024_numthreads_256_occupancy_6_b_2048_b2_1024_tma_2.cu",
"csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si1_rv1_maxtopk_1024_numthreads_256_occupancy_6_b_2048_b2_1024_tma_2.cu",
"csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si0_rv0_maxtopk_1024_numthreads_256_occupancy_6_b_2048_b2_1024_tma_2.cu",
"csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si0_rv1_maxtopk_1024_numthreads_256_occupancy_6_b_2048_b2_1024_tma_2.cu",
"csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si1_rv0_maxtopk_1024_numthreads_256_occupancy_6_b_2048_b2_1024_tma_2.cu",
"csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si1_rv1_maxtopk_1024_numthreads_256_occupancy_6_b_2048_b2_1024_tma_2.cu",
"csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si0_rv0_maxtopk_2048_numthreads_256_occupancy_4_b_2048_b2_2048_tma_2.cu",
"csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si0_rv1_maxtopk_2048_numthreads_256_occupancy_4_b_2048_b2_2048_tma_2.cu",
"csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si1_rv0_maxtopk_2048_numthreads_256_occupancy_4_b_2048_b2_2048_tma_2.cu",
"csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si1_rv1_maxtopk_2048_numthreads_256_occupancy_4_b_2048_b2_2048_tma_2.cu",
"csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si0_rv0_maxtopk_2048_numthreads_256_occupancy_4_b_2048_b2_2048_tma_2.cu",
"csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si0_rv1_maxtopk_2048_numthreads_256_occupancy_4_b_2048_b2_2048_tma_2.cu",
"csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si1_rv0_maxtopk_2048_numthreads_256_occupancy_4_b_2048_b2_2048_tma_2.cu",
"csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si1_rv1_maxtopk_2048_numthreads_256_occupancy_4_b_2048_b2_2048_tma_2.cu",
"csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si0_rv0_maxtopk_4096_numthreads_256_occupancy_2_b_2048_b2_4096_tma_2.cu",
"csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si0_rv1_maxtopk_4096_numthreads_256_occupancy_2_b_2048_b2_4096_tma_2.cu",
"csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si1_rv0_maxtopk_4096_numthreads_256_occupancy_2_b_2048_b2_4096_tma_2.cu",
"csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si1_rv1_maxtopk_4096_numthreads_256_occupancy_2_b_2048_b2_4096_tma_2.cu",
"csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si0_rv0_maxtopk_4096_numthreads_256_occupancy_2_b_2048_b2_4096_tma_2.cu",
"csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si0_rv1_maxtopk_4096_numthreads_256_occupancy_2_b_2048_b2_4096_tma_2.cu",
"csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si1_rv0_maxtopk_4096_numthreads_256_occupancy_2_b_2048_b2_4096_tma_2.cu",
"csrc/cuda_kernels/v3/instantiations/value_bf16_outidx_i64_sv0_si1_rv1_maxtopk_4096_numthreads_256_occupancy_2_b_2048_b2_4096_tma_2.cu",
]

# [GX938-PORT] v3_fp32 sources — REMOVED from build (commented out for reference).
# v3_cluster sources — REMOVED from build (commented out for reference).
# "csrc/cuda_kernels/v3_fp32/instantiations/..."
# "csrc/cuda_kernels/v3_cluster/instantiations/..."

CUDA_SOURCES = ["csrc/api.cpp"] + BF16_NORMAL_SOURCES
_build_max_topk = os.environ.get("DEEP_SELECT_BUILD_MAX_TOPK", "4096")
if _build_max_topk not in {"1024", "2048", "4096"}:
    raise ValueError("DEEP_SELECT_BUILD_MAX_TOPK must be 1024, 2048 or 4096")
if _build_max_topk == "2048":
    # [GX938-PORT] Dev-loop fast build: only the K=2048 occupancy=4 tier is
    # compiled (8 files instead of 40), and api.cpp is told (via
    # DEEP_SELECT_BUILD_ONLY_2048) to route every topk<=2048 call straight
    # to that one kernel instead of dispatching by tier. Cuts rebuild time
    # drastically when iterating on scan_segs/reconstruct changes that only
    # need to be verified against the 2048 tier.
    _hip_instantiations = [
        source for source in BF16_NORMAL_GX938_SOURCES
        if "maxtopk_2048_numthreads_256_occupancy_4" in source
    ]
else:
    _hip_instantiations = [
        source for source in BF16_NORMAL_GX938_SOURCES
        if _build_max_topk == "4096" or "maxtopk_4096_" not in source
    ]
HIP_SOURCES = ["csrc/api.cpp", "csrc/cuda_kernels/v3/split_topk.cu", "csrc/cuda_kernels/v3/bitmap_sort.cu", "csrc/cuda_kernels/v3/small_ordered_merge.cu", "csrc/cuda_kernels/v3/large_index_sort.cu", "csrc/cuda_kernels/v3/large_value_sort.cu", "csrc/cuda_kernels/v3/fused_output_sort.cu", "csrc/cuda_kernels/v3/streaming_topk.cu"] + _hip_instantiations
_subset_define = (
    ["-DDEEP_SELECT_BUILD_MAX_TOPK_1024"] if _build_max_topk == "1024" else
    ["-DDEEP_SELECT_BUILD_ONLY_2048"] if _build_max_topk == "2048" else
    []
)


# ============================================================
# CUDA build  (original, kept intact)
# ============================================================

def build_on_cuda_platform():
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME

    assert CUDA_HOME is not None, "PyTorch must be compiled with CUDA support"

    def append_nvcc_threads(nvcc_extra_args):
        nvcc_threads = os.getenv("NVCC_THREADS") or "16"
        return nvcc_extra_args + ["--threads", nvcc_threads]

    nvcc_version = subprocess.check_output(
        [os.path.join(CUDA_HOME, "bin", "nvcc"), "--version"],
        stderr=subprocess.STDOUT,
    ).decode("utf-8")
    nvcc_version_number = nvcc_version.split("release ")[1].split(",")[0].strip()
    major, minor = map(int, nvcc_version_number.split("."))
    print(f"Compiling using NVCC {major}.{minor}")
    if major < 12 or (major == 12 and minor <= 8):
        raise RuntimeError("sm100 compilation requires NVCC 12.9 or higher.")

    cc_flag = [
        "-gencode", "arch=compute_100a,code=sm_100a",
        "-gencode", "arch=compute_103a,code=sm_103a",
    ]

    this_dir = os.path.dirname(os.path.abspath(__file__))

    ext_modules = [CUDAExtension(
        name="deep_select.deep_select_cuda",
        sources=CUDA_SOURCES,
        extra_compile_args={
            "cxx": ["-O3", "-std=c++20", "-DNDEBUG", "-Wno-deprecated-declarations", "-DKERUTILS_IS_BUILD_ON_CUDA"],
            "nvcc": append_nvcc_threads([
                "-O3",
                "-std=c++20",
                "-Wno-deprecated-declarations",
                "-U__CUDA_NO_HALF_OPERATORS__",
                "-U__CUDA_NO_HALF_CONVERSIONS__",
                "-U__CUDA_NO_HALF2_OPERATORS__",
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                "--expt-relaxed-constexpr",
                "--expt-extended-lambda",
                "--use_fast_math",
                "--ftz=false",
                "--ptxas-options=-v,--register-usage-level=10,--warn-on-spills,--warn-on-double-precision-use",
                "-lineinfo",
                "--source-in-ptx",
            ] + cc_flag)
        },
        include_dirs=[
            Path(this_dir) / "csrc",
            # [GX938-PORT] cutlass include path REMOVED (cutlass not used in this port).
            # Path(this_dir) / "csrc" / "3rdparty" / "cutlass" / "include",  # ORIGINAL
            # [GX938-PORT] kerutils include path REMOVED (kerutils replaced by plain_utils.cuh).
            # Path(this_dir) / "csrc" / "3rdparty" / "kerutils" / "include",  # ORIGINAL
            Path(CUDA_HOME) / "targets" / "x86_64-linux" / "include" / "cccl",
            Path(CUDA_HOME) / "targets" / "sbsa-linux" / "include" / "cccl",
        ],
        extra_link_args=[
            f'-L{Path(CUDA_HOME) / "targets" / "x86_64-linux" / "lib" / "stubs"}',
            f'-L{Path(CUDA_HOME) / "targets" / "sbsa-linux" / "lib" / "stubs"}',
            "-lcuda",
        ],
    )]

    class SpillCheckBuildExtension(BuildExtension):
        STACK_BASELINE = 8

        def run(self):
            super().run()
            for ext in self.extensions:
                so_path = self.get_ext_fullpath(ext.name)
                spills = kk.check_kernel_reg_spill_in_artifact(
                    so_path,
                    stack_baseline=self.STACK_BASELINE,
                    suppress_checking_env_var="DEEP_SELECT_DISABLE_REG_SPILL_CHECK",
                )
                if spills:
                    raise RuntimeError("Register spilling detected. Build failed!")

    return (ext_modules, SpillCheckBuildExtension)


# ============================================================
# HIP build  [GX938-PORT] — new function for Hygon HCU gx938
# ============================================================

def build_on_hip_platform():
    """
    Build using PyTorch ROCm / HIP extension.
    Target: Hygon HCU gx938 (gfx938).

    [GX938-PORT] Key differences from CUDA build:
      - Uses CUDAExtension (HIPExtension was removed in PyTorch 2.x ROCm builds;
        CUDAExtension handles both CUDA and ROCm transparently)
      - Device-side compile args go under "nvcc" key, NOT "hipcc"
        (BuildExtension always reads "nvcc" for device args, regardless of CUDA/ROCm)
      - CUDA_HOME points to the ROCm installation on ROCm-enabled PyTorch builds
      - Arch flag: --offload-arch=gfx938  (replace compute_100a/103a)
      - No cutlass include path (cutlass deleted from this port)
      - No kerutils include path (replaced by plain_utils.cuh)
      - --ftz=false equivalent: -fno-flush-denormals-to-zero
      - SpillCheck: kernelkit may not support ROCm artifacts; disabled by default.
        Set env DEEP_SELECT_ENABLE_SPILL_CHECK=1 to attempt it.
    """
    # [GX938-PORT] this_dir must be defined before the BUILD_ASM block below uses it
    # (was defined further down, after the block that needed it — NameError when
    # DEEP_SELECT_BUILD_ASM=1 was actually set).
    this_dir = os.path.dirname(os.path.abspath(__file__))

    # [GX938-PORT] CMake 等价物:BUILD_ASM 开关 + -save-temps。
    # 默认关闭,设 DEEP_SELECT_BUILD_ASM=1 时开启,生成的 .s 汇编文件落在 build/asm/ 下。
    # Use clang's native `-save-temps=<dir>` form rather than the HIP_SAVE_TEMPS_DIR
    # env var — this DTK's hipcc is a compiled binary (not the upstream Perl wrapper),
    # and there is no confirmation it honours that env var.
    build_asm = os.environ.get("DEEP_SELECT_BUILD_ASM", "0") in ("1", "true", "yes")
    hip_asm_flags = []
    if build_asm:
        asm_dir = Path(this_dir) / "build" / "asm"
        asm_dir.mkdir(parents=True, exist_ok=True)
        hip_asm_flags = [f"-save-temps={asm_dir}"]
        print(f"[GX938-PORT] HIP assembly files will be generated in {asm_dir}")

    # [GX938-PORT] HIPExtension removed in PyTorch 2.x; use CUDAExtension for both CUDA and ROCm.
    # ORIGINAL: from torch.utils.cpp_extension import BuildExtension, HIPExtension, ROCM_HOME
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME

    # DTK dcc crashes in cross-block register-copy coalescing for the 4096
    # tier when global-copy joining is enabled.  Keep the normal optimization
    # level and disable only that backend pass for the affected full build.
    default_hip_opt_level = "3"
    hip_opt_level = os.environ.get("DEEP_SELECT_HIP_OPT_LEVEL", default_hip_opt_level)
    if hip_opt_level not in {"0", "1", "2", "3"}:
        raise ValueError("DEEP_SELECT_HIP_OPT_LEVEL must be 0, 1, 2 or 3")

    hip_join_globalcopies = os.environ.get(
        "DEEP_SELECT_HIP_JOIN_GLOBALCOPIES",
        "0" if _build_max_topk == "4096" else "1",
    )
    if hip_join_globalcopies not in {"0", "1"}:
        raise ValueError("DEEP_SELECT_HIP_JOIN_GLOBALCOPIES must be 0 or 1")
    # Narrow register coalescing to local copies when debugging the 4096
    # instantiation.  This leaves the rest of the selected -O level intact.
    hip_coalescing_flags = (
        ["-mllvm=-join-globalcopies=false"]
        if hip_join_globalcopies == "0" else []
    )

    # [GX938-PORT] Toolchain root detection.
    # This machine runs DTK (Hygon HCU Toolkit), whose root is /opt/dtk — NOT /opt/rocm.
    # CUDA_HOME is None on ROCm-enabled PyTorch when the ROCm env vars are not exported,
    # so the previous fallback to a hard-coded "/opt/rocm" pointed at a non-existent path.
    # Probe in order: PyTorch's CUDA_HOME → explicit env vars → /opt/dtk → /opt/rocm.
    # ORIGINAL: rocm_home = CUDA_HOME or os.environ.get("ROCM_PATH", "/opt/rocm")
    rocm_home = (
        CUDA_HOME
        or os.environ.get("ROCM_PATH")
        or os.environ.get("DTK_PATH")
        or ("/opt/dtk" if os.path.isdir("/opt/dtk") else "/opt/rocm")
    )
    print(f"Compiling for gx938 (gfx938) using toolkit at: {rocm_home}")

    # [GX938-PORT] Fail fast with a clear message rather than a wall of
    # "hip/hip_runtime.h: No such file or directory" errors from every .cu file.
    _hip_inc = Path(rocm_home) / "include" / "hip"
    if not _hip_inc.is_dir():
        raise RuntimeError(
            f"[GX938-PORT] HIP headers not found under {rocm_home}/include/hip.\n"
            f"Set ROCM_PATH or DTK_PATH to your toolkit root "
            f"(hipcc lives at <root>/llvm/bin on DTK), then retry."
        )

    # [GX938-PORT] wavefront-size=64 is the default for gfx938; state it explicitly.
    hip_offload_arch = os.environ.get("DS_HIP_ARCH", "gfx938")

    ext_modules = [CUDAExtension(   # [GX938-PORT] HIPExtension → CUDAExtension (PyTorch 2.x ROCm)
        name="deep_select.deep_select_cuda",
        sources=HIP_SOURCES,
        libraries=["dl"],
        extra_compile_args={
            "cxx": [
                "-O3", "-std=c++20", "-DNDEBUG",
                "-Wno-deprecated-declarations",
            ] + _subset_define,
            # [GX938-PORT] "hipcc" → "nvcc": PyTorch BuildExtension reads device-side args
            # from "nvcc" key for both CUDA and ROCm builds. The "hipcc" key is silently ignored.
            # ORIGINAL key name: "hipcc"
            "nvcc": [
                f"-O{hip_opt_level}",
                "-std=c++20",
                "-Wno-deprecated-declarations",
                # [GX938-PORT] Target architecture
                f"--offload-arch={hip_offload_arch}",
                # [GX938-PORT] bf16 half-operator flags (HIP equivalents of -U__CUDA_NO_* flags)
                "-D__HIP_NO_HALF_OPERATORS__=0",
                "-D__HIP_NO_HALF_CONVERSIONS__=0",
                "-D__HIP_NO_BFLOAT16_CONVERSIONS__=0",
                # [GX938-PORT] Fast math; keep denormals (FTZ=false) for FP-simulation of integer add.
                # Original CUDA: --use_fast_math --ftz=false
                # On HIP: -ffast-math enables FTZ; override with -fno-flush-denormals-to-zero.
                "-ffast-math",
                "-fno-gpu-flush-denormals-to-zero",   # [GX938-PORT] --ftz=false equivalent
                # [GX938-PORT] Line info for profiling (hipcc equivalent of -lineinfo)
                "-g",
                # [GX938-PORT] wavefront size explicit (default 64 on gfx9, but be explicit)
                "-mwavefrontsize64",
                # [EXPERIMENT] test whether disabling TBAA-based optimizations
                # fixes the K=2048 miscompile seen at -O3. Not confirmed safe --
                # remove if it doesn't fix correctness, don't ship blindly.
                "-fno-strict-aliasing",
            ] + hip_coalescing_flags + hip_asm_flags,
        },
        include_dirs=[
            Path(this_dir) / "csrc",
            # [GX938-PORT] cutlass include REMOVED (not used in this port)
            # Path(this_dir) / "csrc" / "3rdparty" / "cutlass" / "include",  # ORIGINAL
            # [GX938-PORT] kerutils include REMOVED (replaced by plain_utils.cuh)
            # Path(this_dir) / "csrc" / "3rdparty" / "kerutils" / "include",  # ORIGINAL
            Path(rocm_home) / "include",
        ],
    )]

    class HIPBuildExtension(BuildExtension):
        def run(self):
            super().run()
            if build_asm:
                # [GX938-PORT] This DTK's `-save-temps=<dir>` does not honour an
                # arbitrary output directory — it falls back to `-save-temps=obj`
                # and drops the .s files flat next to each .o under
                # build/temp.*/. Collect them into build/asm/ after the fact so
                # the promised layout holds.
                import glob
                import shutil
                temp_dir = self.build_temp
                moved = 0
                for s_path in glob.glob(os.path.join(temp_dir, "*.s")):
                    shutil.copy2(s_path, asm_dir / os.path.basename(s_path))
                    moved += 1
                print(f"[GX938-PORT] Collected {moved} .s file(s) into {asm_dir}")
            if os.environ.get("DEEP_SELECT_ENABLE_SPILL_CHECK"):
                # [GX938-PORT] Spill check via kernelkit may not support ROCm artifacts.
                # Enable only if explicitly requested.
                for ext in self.extensions:
                    so_path = self.get_ext_fullpath(ext.name)
                    spills = kk.check_kernel_reg_spill_in_artifact(
                        so_path,
                        stack_baseline=8,
                        suppress_checking_env_var="DEEP_SELECT_DISABLE_REG_SPILL_CHECK",
                    )
                    if spills:
                        raise RuntimeError("Register spilling detected. Build failed!")

    return (ext_modules, HIPBuildExtension)


# ============================================================
# Platform dispatch
# ============================================================

build_target_platform = kk.get_current_platform()
overrided_platform = os.environ.get('DEEP_SELECT_BUILD_TARGET_PLATFORM', None)
if overrided_platform is not None:
    overrided_platform_dict = {
        'CUDA': kk.Platform.CUDA,
        # [GX938-PORT] HIP target added
        'HIP': 'HIP',
    }
    if overrided_platform not in overrided_platform_dict:
        raise ValueError(f"Invalid `DEEP_SELECT_BUILD_TARGET_PLATFORM`: {overrided_platform}. Available values are {list(overrided_platform_dict.keys())}")
    build_target_platform = overrided_platform_dict[overrided_platform]
print(f"Build target: {build_target_platform}")

if build_target_platform == kk.Platform.CUDA:
    ext_modules, build_ext = build_on_cuda_platform()
elif build_target_platform == 'HIP':
    # [GX938-PORT] HIP / gx938 build path
    ext_modules, build_ext = build_on_hip_platform()
else:
    raise RuntimeError(
        f"Unsupported platform: {build_target_platform}.\n"
        "(Use DEEP_SELECT_BUILD_TARGET_PLATFORM=HIP for gx938, or CUDA for NVIDIA.)"
    )

try:
    cmd = ['git', 'rev-parse', '--short', 'HEAD']
    git_rev = subprocess.check_output(cmd, stderr=subprocess.DEVNULL).decode('ascii').rstrip()
except Exception:
    git_rev = "unknown"

datetime_rev = datetime.now().strftime("%Y%m%d.%H%M%S")

setup(
    name="deep_select",
    version=f"{__version__}+{git_rev}.{datetime_rev}",
    packages=find_packages(include=['deep_select']),
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
)
