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

For full-length rows, the streaming path requires `begin=None`, `sorted=False`, and supported input dimensions and alignment. The default policy also supports per-row bounds for the index-only cases described below.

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

The default short-row policy considers specialized kernels when `return_value=False`, `sorted=False`, and `begin=None`. The input must start at a 16-byte aligned address and meet the row stride requirements above. The standard short-row range is 1–256 rows and 2,048–65,536 physical columns, with `vocab_size > topk`. The automatic variable-length Top512 path described below also supports larger batches and widths. Selected partitioned requests for K = 1024, 2048 or 4096 can use up to 262,144 physical columns. The [dispatcher](csrc/cuda_kernels/v3/topk_dispatch.h) checks the exact shape and options.

| Requested K | Eligible paths with `end` | Index order |
|---|---|---|
| 1 | Direct maximum | Either setting |
| 512 | Cached dense, dense, streaming or partitioned selection | Either setting |
| 1024, 2048, 4096 | Partitioned selection for eligible shapes, plus the existing unordered paths | Either setting for partitioned selection |
| Other K | Cached dense, dense or streaming for selected shapes | `sorted_index=False` |

The ordinary scan handles all remaining variable-length requests, including calls that return values. For example, on 72 CUs with K=512 and 16,384 columns, the default policy selects dense for 192 rows and streaming for 48 rows. For 16 rows it selects streaming by default and eight partitions with the automatic settings below.

The dispatcher reads the input device's CU count (C) and uses it with the batch size and physical row width to select the path and partition count. All tensors must reside on the same device. No additional Python arguments are required.

Variable-length Top512 supports automatic partitioning with `DEEP_SELECT_SPLIT_MODE=global_histogram` or `global_both` and `DEEP_SELECT_SPLIT_PARTS=auto` (including unset) or `inf`. Partitioning is off unless a split mode is enabled.

For aligned, index-only calls with `end`, no `begin`, no sorting and 16,384–262,144 physical columns, automatic mode uses the following rules. Let M be the number of rows, N the physical row width and C the device CU count.

| First matching condition | Execution |
|---|---|
| M ≤ floor(3C/32) and N > 65,536 | 32 partitions |
| M ≤ floor(3C/16) and N > 32,768 | 16 partitions |
| M ≤ floor(C/4) | 8 partitions |
| Larger M | One block per row |

Each graph replay reads the current exclusive end of every row on the GPU. Rows of length at most 512 use direct index output with the requested padding. For multiple partitions, small prefixes use fewer active blocks. With one block per row, physical widths up to 20,480 use a local radix selection. Wider inputs cache prefixes up to 17,408 elements. For longer prefixes, a stratified sample proposes a cutoff. A full scan verifies the number of larger and equal scores. The kernel refines the candidates or falls back to the full selector if they do not cover the required rank or exceed capacity. Sampling cannot change which scores qualify. Indices at tied scores may vary.

Other eligible variable-length Top512 calls use the existing scheduling rules for 12,289–65,536 columns, at most `min(C, 64) // 2` rows (also up to `(C // 8) * 4` rows at widths of 49,152 or more). The scan schedules 4, 6 or 8 partitions per row. For valid prefixes of at most 16,384 elements, up to four partitions contribute candidates. The GPU reads the current lengths on every graph replay. Explicit `4` keeps four partitions and limits rows to `min(C, 64) // 4` above 32,768 columns. Other explicit counts skip the variable-length split path. Partitioning is off by default. Streaming remains available without partitioning. On gfx938 devices with at least eight CUs and a CU count that is not a multiple of eight, Top512 falls back to the ordinary scan for widths of 15,360 or more when the batch exceeds the largest multiple of eight below C.

For larger K, the same automatic settings enable the following additional partitioned paths. They accept at most `C // 2` rows. The dispatcher may further reduce the row limit for long inputs. Unordered requests at smaller widths retain their previous paths. See [cu_policy.h](csrc/cuda_kernels/v3/cu_policy.h) for exact limits.

| K | First eligible width with ordered indices | First eligible width with unordered indices | Scheduled partitions |
|---|---:|---:|---|
| 1024 | 16,384 | 32,769 | 4, 6 or 8 |
| 2048 | 16,384 | 32,769 | 2, 4 or 6 |
| 4096 | 24,576 | 65,537 | 2, 3 or 4 |

Only nonempty partitions contribute to the merge. The final partial partition can supply fewer than K indices. Both passes use the same partition boundaries. No device-to-host copy of `end` is needed.

For full-length, index-only calls, the automatic short-row policy selects the ordinary ordered kernel for K = 512 with 14,336–16,384 columns when a cached launch would exceed one block per CU. With `global_histogram` and `inf`, K = 1024, 2048 and 4096 now use separate partition limits based on the row width, batch size, CU count and reduction method. Explicit partition counts keep their existing meaning.

For full-length Top512 index-only calls with `inf` and fused reduction, automatic partitioning is capped at 8 parts for 65,536 columns and 16 parts for 131,072 columns with ordered indices. Explicit partition counts are unaffected.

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
