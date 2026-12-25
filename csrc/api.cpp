// This file contains only the host-side topk() function and pybind11 module.
// Kernel template instantiations are in separate files for parallel compilation.
#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAEvent.h>

// [GX938-PORT] kerutils supplemental/torch_tensors.h removed (kerutils deleted).
// KU_CHECK_* macros replaced with inline TORCH_CHECK below.
// ku::get_optional_tensor_ptr replaced with raw .data_ptr() calls.
// #include "kerutils/supplemental/torch_tensors.h"   // ORIGINAL — kerutils dependency

#include "dispatch_utils.h"

#include "cuda_kernels/config.h"
#include "cuda_kernels/v3/topk_select.h"
#include "cuda_kernels/v3/split_topk.h"
#include "cuda_kernels/v3/streaming_topk.h"
#include "cuda_kernels/v3/topk_dispatch.h"
// [GX938-PORT] fp32 and cluster variants removed from this bf16-only port.
// #include "cuda_kernels/v3_fp32/topk_select.h"      // ORIGINAL — fp32 variant deleted
// #include "cuda_kernels/v3_cluster/topk_select.h"   // ORIGINAL — cluster variant deleted
#include <cstdlib>
#include <hip/hip_bfloat16.h>

// [GX938-PORT] Inline replacements for KU_CHECK_* macros from kerutils.
// These were previously provided by kerutils/supplemental/torch_tensors.h.
// _ds_check_optional: returns true when opt is absent (passes) or check_fn passes.
template<typename T>
static inline bool _ds_check_optional(const T &t_or_opt,
                                       const std::function<bool(const at::Tensor&)> &fn) {
    if constexpr (std::is_same_v<T, at::Tensor>) {
        return fn(t_or_opt);
    } else {
        return !t_or_opt.has_value() || fn(*t_or_opt);
    }
}

// [GX938-PORT] KU_CHECK_DEVICE: check tensor is on CUDA/HIP GPU
// Original: #define KU_CHECK_DEVICE(tensor) TORCH_CHECK(ku::_check_optional_tensor(...))
#define DS_CHECK_DEVICE(tensor) \
    TORCH_CHECK(_ds_check_optional(tensor, [](const at::Tensor &t){ return t.is_cuda(); }), \
                #tensor " must be on CUDA/HIP device")

// [GX938-PORT] KU_CHECK_SHAPE
#define DS_CHECK_SHAPE(tensor, ...) \
    TORCH_CHECK(_ds_check_optional(tensor, [&](const at::Tensor &t){ return t.sizes() == torch::IntArrayRef({__VA_ARGS__}); }), \
                #tensor " must have shape (" #__VA_ARGS__ ")")

// [GX938-PORT] KU_CHECK_DTYPE
#define DS_CHECK_DTYPE(tensor, dtype_) \
    TORCH_CHECK(_ds_check_optional(tensor, [&](const at::Tensor &t){ return t.dtype() == (dtype_); }), \
                #tensor " must have dtype " #dtype_)

// [GX938-PORT] KU_CHECK_CONTIGUOUS
#define DS_CHECK_CONTIGUOUS(tensor) \
    TORCH_CHECK(_ds_check_optional(tensor, [](const at::Tensor &t){ return t.is_contiguous(); }), \
                #tensor " must be contiguous")

// [GX938-PORT] KU_CHECK_LAST_DIM_CONTIGUOUS
#define DS_CHECK_LAST_DIM_CONTIGUOUS(tensor) \
    TORCH_CHECK(_ds_check_optional(tensor, [](const at::Tensor &t){ return t.size(-1)==1 || t.stride(-1)==1; }), \
                #tensor " must have contiguous last dimension")

// [GX938-PORT] Helper: get raw pointer from optional tensor (was ku::get_optional_tensor_ptr).
template<typename PtrT, typename OptT>
static inline PtrT* _ds_opt_ptr(const OptT &opt) {
    if constexpr (std::is_same_v<OptT, at::Tensor>) {
        return opt.has_storage() ? (PtrT*)opt.data_ptr() : nullptr;
    } else {
        return (opt.has_value() && opt->has_storage()) ? (PtrT*)opt->data_ptr() : nullptr;
    }
}

void topk(
    torch::Tensor &input,
    int topk,
    c10::optional<torch::Tensor> &begin,
    c10::optional<torch::Tensor> &end,
    bool sorted_value,
    bool sorted_index,
    c10::optional<torch::Tensor> &output_value,
    torch::Tensor &output_index,
    c10::optional<torch::Tensor> &output_idx_offset,
    int idx_oob_fill_value,
    float value_oob_fill_value,
    bool return_value,
    bool abort_when_nan_found
) {
    int batch_size = input.size(0);
    int vocab_size = input.size(1);
    at::ScalarType value_t = input.scalar_type();
    at::ScalarType output_index_t = output_index.scalar_type();

    TORCH_CHECK(topk > 0, "topk must > 0");
    TORCH_CHECK(!(sorted_value && !return_value), "`return_value` must be enabled when `sorted_value` is True");
    TORCH_CHECK(!(sorted_value && sorted_index), "`sorted_value` and `sorted_index` cannot be used at the same time");
    // [GX938-PORT] sorted_value for bf16 is still unsupported (same as original).
    TORCH_CHECK(!(sorted_value && value_t == at::kBFloat16), "`sorted_value` is only supported for float32 input");
    TORCH_CHECK(!begin.has_value(), "`begin` is not supported currently");
    if (return_value) {
        TORCH_CHECK(output_value.has_value(), "`output_value` must not be `None` when `return_value` is True");
    }

    // [GX938-PORT] KU_CHECK_* → DS_CHECK_*  (inline TORCH_CHECK wrappers above)
    // ORIGINAL used macros from kerutils/supplemental/torch_tensors.h:
    // KU_CHECK_DEVICE(input); KU_CHECK_DEVICE(begin); ...
    DS_CHECK_DEVICE(input);
    DS_CHECK_DEVICE(begin);
    DS_CHECK_DEVICE(end);
    DS_CHECK_DEVICE(output_value);
    DS_CHECK_DEVICE(output_index);
    DS_CHECK_DEVICE(output_idx_offset);

    DS_CHECK_SHAPE(input, batch_size, vocab_size);
    DS_CHECK_SHAPE(begin, batch_size);
    DS_CHECK_SHAPE(end, batch_size);
    DS_CHECK_SHAPE(output_value, batch_size, topk);
    DS_CHECK_SHAPE(output_index, batch_size, topk);
    DS_CHECK_SHAPE(output_idx_offset, batch_size);

    DS_CHECK_DTYPE(input, value_t);
    DS_CHECK_DTYPE(begin, at::kInt);
    DS_CHECK_DTYPE(end, at::kInt);
    DS_CHECK_DTYPE(output_value, value_t);
    DS_CHECK_DTYPE(output_index, output_index_t);
    DS_CHECK_DTYPE(output_idx_offset, at::kInt);

    DS_CHECK_LAST_DIM_CONTIGUOUS(input);
    DS_CHECK_CONTIGUOUS(begin);
    DS_CHECK_CONTIGUOUS(end);
    DS_CHECK_LAST_DIM_CONTIGUOUS(output_value);
    DS_CHECK_LAST_DIM_CONTIGUOUS(output_index);
    DS_CHECK_CONTIGUOUS(output_idx_offset);

    auto check_dim0_stride = [&](const char tensor_name[], torch::Tensor &tensor, uint32_t alignment_requirement_bytes) {
        int64_t cur_stride = tensor.stride(0);
        uint64_t itemsize = tensor.dtype().itemsize();
        TORCH_CHECK(
              cur_stride * itemsize % alignment_requirement_bytes == 0,
              tensor_name,
              ".stride(0) (currently ",
              cur_stride,
              " numbers) must be a multiple of ",
              alignment_requirement_bytes,
              " Bytes (",
              alignment_requirement_bytes / itemsize,
              " numbers)"
        );
    };
    check_dim0_stride("input", input, INPUT_STRIDE_ALIGNMENT_REQUIREMENT);
    check_dim0_stride("output_index", output_index, OUTPUT_STRIDE_ALIGNMENT_REQUIREMENT);
    if (output_value.has_value()) {
        check_dim0_stride("value", *output_value, OUTPUT_STRIDE_ALIGNMENT_REQUIREMENT);
    }

    // Use the input device for both scheduling and the launch stream.
    c10::OptionalDeviceGuard device_guard;
    if (at::cuda::current_device() != input.get_device())
        device_guard.reset_device(input.device());
    TORCH_CHECK(output_index.device() == input.device() &&
                (!output_value || output_value->device() == input.device()) &&
                (!end || end->device() == input.device()) &&
                (!output_idx_offset || output_idx_offset->device() == input.device()),
                "TopK inputs and outputs must be on the same device");
    hipDeviceProp_t* device_prop = reinterpret_cast<hipDeviceProp_t*>(
        at::cuda::getDeviceProperties(input.get_device()));
    TORCH_CHECK(device_prop != nullptr);

    TopkSelectArgs args = {
        (uint32_t)batch_size,
        (uint32_t)vocab_size,
        (uint32_t)topk,

        input.data_ptr(),
        // [GX938-PORT] ku::get_optional_tensor_ptr → _ds_opt_ptr (raw .data_ptr())
        // ORIGINAL: ku::get_optional_tensor_ptr<void>(output_value),
        _ds_opt_ptr<void>(output_value),
        output_index.data_ptr(),
        // ORIGINAL: ku::get_optional_tensor_ptr<int>(begin),
        _ds_opt_ptr<int>(begin),
        // ORIGINAL: ku::get_optional_tensor_ptr<int>(end),
        _ds_opt_ptr<int>(end),
        // ORIGINAL: ku::get_optional_tensor_ptr<int>(output_idx_offset),
        _ds_opt_ptr<int>(output_idx_offset),

        (uint64_t)input.stride(0),
        output_value.has_value() ? (uint64_t)output_value->stride(0) : 0,
        (uint64_t)output_index.stride(0),

        sorted_value,
        sorted_index && topk > 1,
        return_value,
        idx_oob_fill_value,
        value_oob_fill_value,
        abort_when_nan_found,

        device_prop->sharedMemPerBlockOptin,
        at::cuda::getCurrentCUDAStream().stream()
    };

    const uint32_t num_sm = device_prop->multiProcessorCount;
    TORCH_CHECK(num_sm > 0, "Invalid device CU count");

    // [GX938-PORT] bf16-only: fp32 branch removed (v3_fp32 deleted).
    // Only the bf16 normal variant is kept.
    TORCH_CHECK(value_t == at::kBFloat16,
        "[GX938-PORT] Only bfloat16 input is supported in this port. "
        "float32 support (v3_fp32) has been removed.");
    // ORIGINAL also allowed at::kFloat (float32) — that branch follows in comments below.

    if (value_t == at::kBFloat16) {
        TORCH_CHECK((uint32_t)vocab_size < MAX_VOCAB_SIZE,
                    "vocab_size must be < 2^23 for bfloat16 input");
        TORCH_CHECK(topk <= 4096, "topk must be <= 4096");

        TORCH_CHECK(output_index_t == at::kInt || output_index_t == at::kLong,
                    "TopK output indices must be int32 or int64");
        const auto decision = topk_select_bf16_dispatch::select(args, num_sm);
        if (decision.path == topk_select_bf16_dispatch::Path::Streaming) {
            topk_select_bf16_streaming::run(args, output_index_t == at::kLong, num_sm);
            return;
        }
        if (decision.path == topk_select_bf16_dispatch::Path::ShortRow) {
            topk_select_bf16_split::run_short_row(args, output_index_t == at::kLong, decision.short_row, {num_sm});
            return;
        }
        if (decision.path == topk_select_bf16_dispatch::Path::Split) {
            const auto& split_options = decision.split;
            const size_t bytes = topk_select_bf16_split::workspace_bytes(args, split_options);
            auto split_workspace = torch::empty({static_cast<int64_t>(bytes)}, input.options().dtype(at::kByte));
            topk_select_bf16_split::run(args, split_options, output_index_t == at::kLong,
                                      bytes == 0 ? nullptr : split_workspace.data_ptr());
            return;
        }

        // [GX938-PORT] Cluster branch removed (gx938 has no threadblock cluster / DSMEM).
        // ORIGINAL checked: if (batch_size <= 6 && vocab_size >= 512k && topk <= 1024)
        //                       → topk_select_bf16_cluster::run_topk_select_kernel<...>
        // That path is deleted.  All workloads go through the normal bf16 path.

        INTEGER_TYPE_SWITCH(output_index_t, OutIdxT, [&]() {
            BOOL_SWITCH(args.sorted_index, SORTED_INDEX, [&]() {
                BOOL_SWITCH(return_value, RETURN_VALUE, [&]() {
#if defined(DEEP_SELECT_BUILD_ONLY_2048)
                    // [GX938-PORT] Dev-loop fast build (DEEP_SELECT_BUILD_MAX_TOPK=2048):
                    // route every topk<=2048 call straight to the register-main-scan
                    // K=2048 kernel, skip the 512/1024/4096 tiers entirely. Only this
                    // one instantiation group is even compiled (see setup.py) -- cuts
                    // rebuild time when iterating on scan_segs/reconstruct changes that
                    // only need to be verified against the 2048 tier.
                    TORCH_CHECK(topk <= 2048, "this dev build (DEEP_SELECT_BUILD_MAX_TOPK=2048) only supports topk <= 2048");
                    topk_select_bf16_normal::run_topk_select_kernel<TopkSelectConfig<hip_bfloat16, OutIdxT, false, SORTED_INDEX, RETURN_VALUE, 2048, 256, 4, 2048, 2048, 2>>(args);
#else
                    // [GX938-PORT] wave64 dispatch — all configs occ=1 only; wave-split removed.
                    // b (elements_per_round) is wave64-forced: NUM_THREADS × 8.
                    //   512t → b=4096   (was 8192 in wave32: 512 × 16)
                    //   256t → b=2048   (was 4096 in wave32: 256 × 16)
                    // reconstruct_threshold = MAX_TOPK  (was 4096 for all tiers — reduces incoming smem)
                    // tma_buffer_depth = 2              (no TMA pipeline on gx938; was 3-5)
                    // topk > 1024 MUST use 256t:
                    //   512t + b=4096 + thresh=4096 → incoming = (4096+4096)×8 = 64KB, no room for staging.
                    //
                    // ORIGINAL dispatch (wave32, with wave-split):
                    // [num_waves==1] TopkSelectConfig<..., MAX_TOPK, 512, 1, 8192, 4096, 5>
                    // [else, ≤512]   TopkSelectConfig<..., MAX_TOPK, 256, 2, 4096, 4096, 4>
                    // [else, ≤1024]  TopkSelectConfig<..., MAX_TOPK, 256, 2, 4096, 4096, 3>
                    // [>1024]        TopkSelectConfig<...,    4096,  512, 1, 8192, 4096, 3>
                    if (topk <= 512) {
                        // [GX938-PORT] 256t, b=2048, reconstruct_threshold=2048, depth=2, occ=1.
                        // Was 512t/occ=1: this toolchain's compiled max_flat_workgroup_size
                        // is pinned at 256 regardless of NUM_THREADS/launch_bounds, so a
                        // 512-thread launch always HSA-faults.
                        // b must equal NUM_THREADS*8=2048 (common_parts.cuh:430,
                        // static_assert(NUM_SEGS_PER_ROUND == NUM_WARPS), unconditional
                        // for every tier). reconstruct_threshold bumped 512->2048 so that
                        // NUM_EXTRA_SLOTS (=reconstruct_threshold+b) stays >= 4096, the
                        // fixed 16384-element init window's requirement
                        // (common_parts.cuh:401) -- halving b alone would violate it.
                        // occ is left at 1 (not raised to 2 to match the old
                        // 512-resident-thread count): occ=2 blew the 64KB/CU LDS
                        // budget (run_topk_select_kernel's KU_ASSERT on
                        // smem_size*TARGET_OCCUPANCY). Net effect: half the
                        // previous occupancy/resident threads for this tier --
                        // a performance regression candidate that still needs
                        // tuning, but it is now correct and no longer crashes.
                        topk_select_bf16_normal::run_topk_select_kernel<TopkSelectConfig<hip_bfloat16, OutIdxT, false, SORTED_INDEX, RETURN_VALUE, 512, 256, 8, 2048, 2048, 2>>(args);
                    } else if (topk <= 1024) {
                        // [GX938-PORT] 512t, b=4096, reconstruct_threshold=1024, depth=2, occ=1
                        // NOTE: still crashes on this toolchain (max_flat_workgroup_size
                        // pinned at 256, launched with 512 threads -> HSA fault). Unlike
                        // the <=512 tier above, switching this one to 256t/b=2048 is
                        // blocked: common_parts.cuh:430's NUM_SEGS_PER_ROUND==NUM_WARPS
                        // invariant forces b=2048 at 256 threads, but reconstruct()'s
                        // MAX_TOPK<=1024 path needs b>=4096 for tma_load_buf sizing
                        // (common_parts.cuh:1634) -- the two requirements conflict.
                        // Needs an actual code change (relax one of those two
                        // constraints), not just a config swap. Left as-is for now.
                        topk_select_bf16_normal::run_topk_select_kernel<TopkSelectConfig<hip_bfloat16, OutIdxT, false, SORTED_INDEX, RETURN_VALUE, 1024, 256, 6, 2048, 1024, 2>>(args);
                    } else if (topk <= 2048) {
#if defined(DEEP_SELECT_BUILD_MAX_TOPK_1024)
                        TORCH_CHECK(false, "this diagnostic build supports topk <= 1024");
#else
                        // [GX938-PORT] Dedicated 2048 tier: register incoming pool and
                        // reduced LDS plan target three resident blocks per CU.
                        topk_select_bf16_normal::run_topk_select_kernel<TopkSelectConfig<hip_bfloat16, OutIdxT, false, SORTED_INDEX, RETURN_VALUE, 2048, 256, 4, 2048, 2048, 2>>(args);
#endif
                    } else {
#if defined(DEEP_SELECT_BUILD_MAX_TOPK_1024)
                        TORCH_CHECK(false, "this diagnostic build supports topk <= 1024");
#else
                        // [GX938-PORT] 256t, b=2048, reconstruct_threshold=4096, depth=2, occ=1
                        topk_select_bf16_normal::run_topk_select_kernel<TopkSelectConfig<hip_bfloat16, OutIdxT, false, SORTED_INDEX, RETURN_VALUE, 4096, 256, 2, 2048, 4096, 2>>(args);
#endif
                    }
#endif  // DEEP_SELECT_BUILD_ONLY_2048
                });
            });
        });
    }

    // [GX938-PORT] fp32 branch REMOVED — v3_fp32 deleted from this port.
    // ORIGINAL else-branch (float32) is preserved below as a comment for reference:
    // } else {
    //     TORCH_CHECK((uint32_t)vocab_size < MAX_VOCAB_SIZE, ...);
    //     TORCH_CHECK(topk <= 4096, ...);
    //     INTEGER_TYPE_SWITCH(output_index_t, OutIdxT, [&]() {
    //         auto dispatch = [&]<bool SORTED_VALUE, bool SORTED_INDEX, bool RETURN_VALUE>() {
    //             auto launch = [&]<uint32_t MAX_TOPK, uint32_t NUM_THREADS, uint32_t B>() {
    //                 topk_select_fp32::run_topk_select_kernel<TopkSelectConfig<float, OutIdxT, SORTED_VALUE, SORTED_INDEX, RETURN_VALUE, MAX_TOPK, NUM_THREADS, 1, B, 4096, 3>>(args);
    //             };
    //             if (topk <= 512)       launch.template operator()<512, 512, 8192>();
    //             else if (topk <= 1024) launch.template operator()<1024, 512, 8192>();
    //             else                   launch.template operator()<4096, 256, 4096>();
    //         };
    //         if (sorted_value) { dispatch.template operator()<true, false, true>(); }
    //         else { BOOL_SWITCH(sorted_index, SI, [&](){ BOOL_SWITCH(return_value, RV, [&](){
    //             dispatch.template operator()<false, SI, RV>(); }); }); }
    //     });
    // }
}

std::pair<uint32_t, uint32_t> get_alignment_requirement() {
    return {INPUT_STRIDE_ALIGNMENT_REQUIREMENT, OUTPUT_STRIDE_ALIGNMENT_REQUIREMENT};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("topk", &topk);
    m.def("get_alignment_requirement", &get_alignment_requirement);
}
