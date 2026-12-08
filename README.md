# DeepSelect-das

DeepSelect-das adapts [DeepSelect](https://github.com/deepseek-ai/DeepSelect) TopK kernels to Hygon HCU. Its native DTK/HIP backend targets `gfx936` and `gfx938` and uses the upstream `deep_select.topk` Python API. It covers the lightning indexer in DeepSeek Sparse Attention (DSA) and FP32 scores used in sampling.

DeepSelect-das 是 DeepSelect 的海光 HCU 适配版，面向 DSA 索引器和采样场景，支持 `gfx936` 和 `gfx938`，沿用上游的 Python 接口。

## HCU support

| Workload | Input dtype | Supported output modes |
| --- | --- | --- |
| DSA lightning indexer | `torch.bfloat16` | Unordered selection or ascending index order |
| Sampler | `torch.float32` | Unordered selection, ascending index order, or descending score order |

Both workloads support `1 <= topk <= 4096`, INT32 or INT64 indices, and indices-only output with `return_value=False`. Use `end` for per-row exclusive bounds. The API supports caller-provided index buffers and per-row output index offsets. Input rows must have a contiguous last dimension and a row stride aligned to 32 bytes. Output row strides are also aligned to 32 bytes, so output tensors may be non-contiguous. Query these constraints with `deep_select.get_stride_requirement()`.

The [HCU implementation](csrc/hcu_kernels/topk_select_hcu.cu) uses wave64 radix selection and LDS staging. For long rows, the kernel partitions selection across workgroups and merges candidates in the same kernel. Dispatch selects the schedule based on the dtype, `topk`, and input shape.

<details>
<summary>HCU kernel implementation details</summary>

| CUDA optimization | HCU implementation |
| --- | --- |
| Permuted tile traversal and a running cutoff | Visit the tail early and permute full tiles to establish the cutoff. Keep candidates in LDS and compact them in place. Small initial windows stay in column order. |
| TMA prefetch, circular buffers and shared-memory swizzle | Load aligned 128-bit vectors through a subset of the workgroup, prefetch ahead in registers, and publish to rotating XOR-swizzled LDS slots. Masked loads handle unaligned tails. This software pipeline uses wave/workgroup synchronization. |
| Packed BF16 comparisons and FP32 bitwise ranking | Use ordered score bits, two-lane BF16 comparisons and wave64 ballots, shuffles and population counts. Preserve original column order at a tied cutoff and preserve signed zero in returned values. |
| Streaming histogram and radix reconstruction | Accumulate the high digit while appending survivors, then refine 8 bits per pass. Wave64 scans the 256 bins. BF16 takes up to two score digits and FP32 up to four, with early exit for exact bucket counts. Refine column bits only at a split score. Short dense large-K rows can use direct radix selection. |
| Parallel long-row cluster with staged score/index publication | Split rows among workgroups. Publish compact score and column planes separately in device memory. The last score publisher selects the pivot. The last completion of both the pivot and the columns emits the row. Device-scope atomics and fences replace DSM and cluster barriers without spinning or launching a second selection kernel. |
| Local-memory reuse and output ordering | Reuse dynamic LDS across selection and the requested epilogue. Restore index order from contiguous runs within tiles. FP32 value ordering uses hipCUB block radix sort with retained column tie breaks. Vector stores handle indices, optional values and fill. |
| Shape and occupancy specialization | Dispatch on score/index type, K tier, number of rows and device CU count. Short rows bypass selection. Workgroup size and buffering depth target wave64. |

CUDA PTX instructions, TMA transaction barriers and cache eviction policies are
architecture-specific. HCU uses HIP atomics, wave intrinsics and compiler
non-temporal load/store hints. The two architectures have different cache
behavior and instruction costs. For a split row the scratch payload is
`parts * K * (sizeof(score) + 4)` bytes plus one 24-byte state per row.

</details>

## Build and install on HCU

Use Linux with the DTK HIP toolchain, hipCUB headers, and HIP-enabled PyTorch. Build and install the wheel in environments with matching DTK and PyTorch versions.

```bash
git clone --recurse-submodules https://github.com/HYGON-AI/DeepSelect-das.git
cd DeepSelect-das
DEEP_SELECT_BUILD_TARGET_PLATFORM=HCU python setup.py bdist_wheel
```

The default HCU build includes both `gfx936` and `gfx938`. Install the generated `.whl` from `dist/` with `python -m pip install`. Run the examples and tests outside the source checkout so Python imports the installed extension.

## Quick start

This example returns the selected DSA indices in ascending index order. HIP-enabled PyTorch uses `device="cuda"` for HCU tensors.

```python
import torch

import deep_select

scores = torch.randn((4, 4096), dtype=torch.bfloat16, device="cuda")
_, indices = deep_select.topk(
    scores,
    512,
    sorted_index=True,
    indices_type=torch.int32,
    return_value=False,
)
assert indices.shape == (4, 512)
```

For FP32 sampling, use `sorted=True` for descending score order and leave `sorted_index=False`. For variable-length rows, pass an INT32 device tensor as `end`. Rows with fewer than `topk` valid entries are padded using `idx_oob_fill_value` and `value_oob_fill_value`. The [Python interface](deep_select/interface.py) documents the full signature, alignment, and NaN handling.

## Validate on HCU

From the repository root, run these tests against the installed wheel. The suite covers ragged rows, cutoff ties, index dtypes, output ordering, and long-row selection.

```bash
repo_dir="$PWD"
(cd /tmp && python -m pytest -q --import-mode=importlib "$repo_dir/tests/test_hcu.py")
```

## Upstream Attribution

| Item | Upstream baseline |
| --- | --- |
| Project | [DeepSeek DeepSelect](https://github.com/deepseek-ai/DeepSelect) |
| Branch | `main` |
| Commit | [`e90f113014a2b8ad49082ecc4829c4511b1e9c13`](https://github.com/deepseek-ai/DeepSelect/commit/e90f113014a2b8ad49082ecc4829c4511b1e9c13) |
| License | [MIT](LICENSE) |

Modified by Hygon Information Technology Co., Ltd. The HCU adaptation adds the HIP TopK kernels, backend dispatch, stream and device support, and HCU wheel builds. The original DeepSeek copyright and license are in [LICENSE](LICENSE).

The upstream algorithm notes are available in [English](docs/DeepSelect-deep-dive.md) and [中文](docs/DeepSelect-deep-dive.zh.md). The [upstream README](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/README.md) includes release history and general usage.

| Upstream benchmark | CUDA | Ascend |
| --- | --- | --- |
| BF16 lightning indexer | [CUDA results](assets/perf_bf16_cuda.png) | [Ascend results](assets/perf_bf16_ascend.png) |
| FP32 sampler | [CUDA results](assets/perf_fp32_cuda.png) | [Ascend results](assets/perf_fp32_ascend.png) |

These results were measured on the platforms listed above.

## Third-Party Notices

- The CUDA backend uses the [NVIDIA CUTLASS submodule](https://github.com/NVIDIA/cutlass/tree/ae6bccf341fb4410241f696ba06873023d5ce4ed) pinned by this checkout. See the [CUTLASS license](https://github.com/NVIDIA/cutlass/blob/ae6bccf341fb4410241f696ba06873023d5ce4ed/LICENSE.txt).
- The source tree includes [Kerutils](csrc/3rdparty/kerutils/README.md) for low-level and tensor helpers.
- The HCU backend uses hipCUB headers from the HIP toolchain. PyTorch, hipCUB, and other external dependencies are distributed under their respective terms.

## Citation

```bibtex
@misc{deepselect2026,
    title={DeepSelect: High-Performance TopK Kernels for DeepSeek Sparse Attention and Sampling},
    author={Yi Qian and Shengyu Liu and Yichen Li},
    year={2026},
    publisher={GitHub},
    howpublished={\url{https://github.com/deepseek-ai/DeepSelect}},
}
```
