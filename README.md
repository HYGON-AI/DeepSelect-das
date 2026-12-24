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

After updating the sources, rebuild the extension with a fresh `--build-temp` directory before starting a new Python process. This avoids reusing stale objects after changes to shared kernel headers. The streaming kernels are included in the HIP build and require no additional dependencies or API changes.

## Usage

HIP builds of PyTorch expose the device through `torch.cuda`, so the examples use `device="cuda"`.

Partitioning is disabled by default. To enable it, set these environment variables before running your program:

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

Streaming requires full-length rows (`begin=None` and `end=None`), `sorted=False`, and supported input dimensions and alignment. Passing an `end` tensor, including one containing only full-length bounds, falls back to the existing variable-length scan. The alignment requirements described above still apply.

For diagnostics, set the policy before running your program:

```bash
export DEEP_SELECT_SHORT_ROW_POLICY=legacy
```

`legacy` disables streaming and uses the previous dispatch rules. `streaming` requests streaming wherever its eligibility checks pass; it does not bypass those checks and is not recommended as a performance setting for all shapes. Leave the policy unset or use `auto` for normal operation. The policy does not change the API, BF16 input dtype, index dtype, or index-ordering semantics.

### Variable-length rows

`end` is a contiguous `torch.int32` device tensor of shape `(batch_size,)` that sets the exclusive upper bound for each row. Each bound must be between `0` and `vocab_size`, inclusive. Rows with fewer than `topk` valid elements are padded with `value_oob_fill_value` (default `-inf`) and `idx_oob_fill_value` (default `2147483647`).

For full-length rows, omit `end` or pass `end=None`. An `end` tensor whose entries all equal `vocab_size` describes the same valid range, but providing any `end` tensor disables the current optimized short-row and split paths. These paths also depend on the input dimensions and configuration. For variable-length rows, pass the actual per-row bounds as shown below. Benchmark reports should distinguish calls with `end=None` from calls with an `end` tensor.

```python
batch_size, vocab_size, topk = 2, 131072, 1024
scores = torch.randn(batch_size, vocab_size, dtype=torch.bfloat16, device="cuda")
end = torch.tensor([vocab_size, 128], dtype=torch.int32, device=scores.device)

values, indices = deep_select.topk(scores, topk, end=end, idx_oob_fill_value=-1)
```

`output_idx_offset` optionally adds a per-row offset to valid indices. Padding keeps the original fill value. Leave `begin` and `hint` set to `None`.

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
