# DeepSelect

DeepSelect is a HIP implementation of BF16 TopK for `gfx938`, based on the DeepSeek DeepSelect kernel used for sparse attention indexing. This port uses wave64, keeps candidates in registers during segmented scans of long rows, and automatically selects streaming kernels for supported short-row cases.

## Supported Cases

### Lightning Indexer Scenario

- Input dtype and shape are `torch.bfloat16` and `(batch_size, vocab_size)`.
- The input width must satisfy `vocab_size < 2**23`.
- The default build supports `1 <= topk <= 4096`. The ordinary scan path dispatches to kernel tiers at 512, 1024, 2048, and 4096.
- Output indices can be `torch.int32` or `torch.int64`. The default is `torch.int64`.

Leave `sorted=False` for BF16. Enable `sorted_index` when the indices need to be returned in ascending order. Set `return_value=False` to skip writing the values and return `(None, indices)`.

## Performance

The benchmark reports kernel latency and effective memory bandwidth. It also reports the speedup over `torch.topk` for cases where it can run both implementations. See [the benchmark script](tests/test.py).

```bash
PYTHONPATH=. python3 tests/test.py --dtype bf16 --perf-only
```

Historical measurements and experiment configurations are available in the [BF16 benchmark log](tests/smoke/hytopk_bf16_perf_baseline.log) and the [tuning notes](docs/tuning-summary.md).

## Installation

Build in a DTK environment with a compatible HIP build of PyTorch, Triton, and setuptools. Set `DTK_PATH` to your toolkit installation directory. The build targets `gfx938` by default and places the extension in `deep_select/`.

```bash
git clone --branch master --single-branch https://github.com/HYGON-AI/DeepSelect-das.git
cd DeepSelect-das

export DTK_PATH=/opt/dtk
export ROCM_HOME="$DTK_PATH"
export PATH="$DTK_PATH/llvm/bin:$PATH"

DEEP_SELECT_BUILD_TARGET_PLATFORM=HIP \
  python3 setup.py build_ext --inplace --build-temp build/hcu
```

For a smaller development build, set `DEEP_SELECT_BUILD_MAX_TOPK=2048` to compile only the 2048 tier for the ordinary scan path. Calls that reach this path with `topk <= 2048` use that tier. Use a separate `--build-temp` directory when switching configurations.

After updating the sources, rebuild the extension with a fresh `--build-temp` directory before starting a new Python process. This avoids reusing stale objects after changes to shared kernel headers. The HIP build includes the streaming kernels and uses the rocPRIM headers from DTK for index ordering.

## Usage

HIP builds of PyTorch expose the device through `torch.cuda`, so the examples use `device="cuda"`.

Partitioning is disabled by default. To enable it for eligible shapes, set both variables before running your program.

```bash
export DEEP_SELECT_SPLIT_MODE=global_histogram
export DEEP_SELECT_SPLIT_PARTS=inf
```

The operator selects an applicable path based on the input dimensions and options, falling back to the ordinary scan when needed. Short-row paths are enabled by default. The same environment settings apply to benchmark and test commands.

```python
import torch
import deep_select

batch_size, vocab_size, topk = 4, 204800, 1024
scores = torch.randn(batch_size, vocab_size, dtype=torch.bfloat16, device="cuda")

values, indices = deep_select.topk(
    scores,
    topk,
    sorted_index=True,
    indices_type=torch.int32,
    return_value=True,
)
```

`values` and `indices` both have shape `(batch_size, topk)`. `values` has the same dtype as the input. The last dimension of each input and output tensor must be contiguous, and the row strides must satisfy the byte alignments from `deep_select.get_stride_requirement()`. The current requirements are 1024 bytes (512 BF16 elements) for input and 32 bytes for output. For an unaligned input width, allocate storage with an aligned row stride and slice it to the desired width.

DeepSelect allocates aligned output buffers, which may have padding between rows. Pass `output_idx` to use your own buffer with the same shape, dtype, and alignment requirements. The full signature is in the [Python interface](deep_select/interface.py).

### Path selection

`DEEP_SELECT_SHORT_ROW_POLICY=auto` is the default. It selects streaming for supported combinations of input dimensions and options, while retaining the existing short-row and ordinary scan paths for other cases. Streaming does not require partitioning to be enabled, and callers do not need to select a kernel explicitly.

For full-length rows, the streaming path requires `begin=None`, `sorted=False`, and supported input dimensions and alignment. On 72-CU devices, the default policy also supports per-row bounds for the index-only cases described below.

For diagnostics, set `DEEP_SELECT_SHORT_ROW_POLICY=legacy` to disable streaming and send variable-length requests to the ordinary scan. For full-length rows, `streaming` requests streaming wherever its eligibility checks pass. With an `end` tensor, `streaming` follows the same shape rules as `auto`. Leave the policy unset or use `auto` for normal operation.

### Variable-length rows

Pass `end` as a contiguous `torch.int32` tensor of shape `(batch_size,)` on the same device as `scores`. Row `r` selects from `scores[r, :end[r]]`, with `0 <= end[r] <= vocab_size`. Omit `end` or pass `end=None` for full-length rows.

```python
import torch
import deep_select

scores = torch.randn(4, 16384, dtype=torch.bfloat16, device="cuda")
end = torch.tensor([16384, 16377, 512, 128], dtype=torch.int32, device=scores.device)

_, indices = deep_select.topk(
    scores,
    512,
    end=end,
    sorted_index=True,
    indices_type=torch.int32,
    return_value=False,
    idx_oob_fill_value=-1,
)
```

When a row has at most `topk` valid elements, DeepSelect copies them in column order and fills the remaining slots. In this example the last row starts with indices 0 through 127, followed by 384 copies of `-1`. The default index and value fills are `2147483647` and `-inf`. The optional `output_idx_offset` applies only to valid indices. Leave `begin` and `hint` set to `None`.

The host selects a path using the physical shape and call options. Each kernel reads the current bounds on the device. For HIP Graph replay, update the captured `end` tensor in place before replaying the graph. Benchmark `end=None` and a supplied `end` tensor separately, even when every bound equals the physical width.

#### Dispatch with per-row bounds

On 72-CU devices, the default short-row policy considers specialized kernels when `return_value=False`, `sorted=False`, and `begin=None`. The input must start at a 16-byte aligned address and meet the row stride requirements above. The eligible range is 1–256 rows and 2,048–65,536 physical columns, with `vocab_size > topk`. The [dispatcher](csrc/cuda_kernels/v3/topk_dispatch.h) checks the exact shape and options.

| Requested K | Eligible paths with `end` | Index order |
|---|---|---|
| 1 | Direct maximum | Either setting |
| 512 | Cached dense, dense, streaming or four partitions | Either setting |
| Other K | Cached dense, dense or streaming for selected shapes | `sorted_index=False` |

The ordinary scan handles all remaining variable-length requests, including calls that return values. For example, with K=512 and 16,384 columns, the default policy selects dense for 192 rows and streaming for 48 rows. For 16 rows it selects streaming by default and four partitions when enabled as described below.

For K=512, four partitions require 1–32 rows and 12,289–32,768 columns. With at most 16 rows the upper bound increases to 65,536 columns. Set `DEEP_SELECT_SPLIT_MODE` to `global_histogram` or `global_both` and leave `DEEP_SELECT_SPLIT_PARTS` unset or set it to `auto`, `inf` or `4`. Each partition selects candidates from the valid prefix, then a second kernel merges the candidates. Partitioning is off by default.

### Ordering by logical column

Set `sorted_index=True` to return selected logical indices in ascending order. With the default four-tier build and `return_value=False`, the ordinary scan fuses ordering into the selection kernel when K exactly matches a tier. This applies to both full-length and variable-length rows.

| Exact K | Ordering inside the ordinary scan |
|---|---|
| 512 | Bitonic network in registers with cross-wave exchanges |
| 1024, 2048, 4096 | rocPRIM block radix sort on the bits needed for the valid column range |

Both methods reuse the scan's shared memory and add the row offset after sorting. Other K values and calls with `return_value=True` use the general output path in the ordinary scan. Specialized short-row and partitioned paths keep their own ordering logic. Leave `sorted_index=False` when the order of selected indices does not matter.

### NaN handling

The kernel checks for NaNs in rows whose valid length exceeds `topk`. With the default `abort_when_nan_found=True`, a detected NaN triggers a device-side `trap()`. With `abort_when_nan_found=False`, the kernel writes `0x3F3F3F3F` to the first output index of the affected row.

## Testing

Run these checks from the repository root with the default four-tier build.

```bash
PYTHONPATH=. python3 tests/smoke/test_small_correctness.py --stage smoke
PYTHONPATH=. python3 tests/smoke/test_small_correctness.py --stage boundaries
PYTHONPATH=. python3 tests/smoke/test_small_correctness.py --stage variable
PYTHONPATH=. python3 tests/test.py --dtype bf16
```

### Trigger HCU tests with the `ready hcu` label

On a PR targeting `master`, open **Labels** in the sidebar and select `ready hcu` to build the wheel and run tests on a single HCU. After pushing new commits, remove and reapply the label to test the latest revision.

## Citation

This port builds on the upstream algorithm and implementation and retains the MIT license. See [DeepSeek DeepSelect](https://github.com/deepseek-ai/DeepSelect) and the [MIT License](LICENSE).
