/*
TopK select kernel bf16 common variant.

Usage caveats:
  - vocab_size must be < 2^23.
  - Do NOT assume that the kernel will select a prefix index on ties.
*/

#pragma once

#include "topk_select.h"

// [GX938-PORT] Third-party includes removed / replaced:
// #include <cutlass/kernel_launch.h>       // ORIGINAL — CUDA/CUTLASS
// #include <cute/arch/copy_sm90_tma.hpp>   // ORIGINAL — SM90 TMA (gx938 has no TMA)
// #include <kerutils/kerutils.cuh>          // ORIGINAL — kerutils utilities
// Replaced by:
#include "cuda_kernels/plain_utils.cuh"

#include "structs.h"
#include "cuda_kernels/utils.cuh"
#include "cuda_kernels/common_parts.cuh"

#include <rocprim/block/block_radix_sort.hpp>

namespace topk_select_bf16_normal {


template<typename Config>
class TopkSelectKernelBF16Normal : public topk_select_common::TopkSelectKernelBF16Base<Config> {
    using BF16Base = topk_select_common::TopkSelectKernelBF16Base<Config>;
public:
    using ValueT = typename BF16Base::ValueT;
    using OutIdxT = typename BF16Base::OutIdxT;
    // [GX938-PORT] TmaParams removed — TMA replaced with plain global loads in common_parts.cuh.
    // using TmaParams = typename BF16Base::TmaParams;  // ORIGINAL
    using SharedMemoryPlanBase = typename BF16Base::SharedMemoryPlanBase;
    using EpilogueT = typename BF16Base::EpilogueT;
    using BF16Base::NUM_THREADS;
    using BF16Base::MAX_TOPK;
    using BF16Base::NUM_ELEMS_PER_SEG;
    using BF16Base::NUM_ELEMS_PER_ROUND;
    using BF16Base::NUM_SEGS_IN_INIT_WINDOW;
    using BF16Base::NUM_INIT_ROUNDS_MAX;
    using BF16Base::NUM_TAIL_ELEMS;
    using BF16Base::NUM_TAIL_SEGS;
    using BF16Base::NUM_SEGS_PER_ROUND;

    static_assert(Config::target_occupancy >= 1 && Config::target_occupancy <= 8);
    static_assert(MAX_TOPK == 512 || MAX_TOPK == 1024 || MAX_TOPK == 2048 || MAX_TOPK == 4096);
    static constexpr bool HAS_PARTIAL_ROUNDS = NUM_SEGS_PER_ROUND > NUM_TAIL_SEGS;
    struct SharedMemoryPlan : SharedMemoryPlanBase {};

    template<bool SortExact = false>
    static __device__ __forceinline__
    void topk_select_kernel_devfunc(const TopkSelectArgs &args) {
        // [GX938-PORT] TmaParams removed from devfunc signature; TMA is replaced with
        // plain global memory loads inside scan_segs / the staging loop.
        // ORIGINAL signature: (const TopkSelectArgs &args, const TmaParams &tma_params)

        uint32_t batch_idx = blockIdx.x;
        uint32_t end_vocab_idx = args.end_ptr == nullptr ? args.vocab_size : __ldg(args.end_ptr + batch_idx);

        // [GX938-PORT] CUTE_ALIGNAS(1024) → __align__(1024) via the CUTE_ALIGNAS alias
        // in plain_utils.cuh — no change to source text needed.
        extern __shared__ CUTE_ALIGNAS(1024) char wksp_buf[];
        SharedMemoryPlan &smem = *reinterpret_cast<SharedMemoryPlan*>(wksp_buf);

        // [GX938-PORT] warp_idx and lane_idx: wave32 → wave64
        // ORIGINAL (wave32):
        // uint32_t warp_idx = cutlass::canonical_warp_idx_sync();
        // uint32_t lane_idx = threadIdx.x % 32;
        //
        // gx938 wavefront size = 64.  All intra-warp operations (prefix sums,
        // __shfl_*, __reduce_*_sync) now span 64 lanes.
        //
        // [GX938-PORT] VGPR → SGPR conversion for warp_idx:
        // threadIdx.x / 64u is uniform across all lanes of a wavefront (every lane gets the
        // same quotient), but the compiler still places it in a VGPR unless we promote it.
        // __builtin_amdgcn_readfirstlane(int) broadcasts lane-0's value as an SGPR; because
        // all lanes share the same warp_idx value, this is semantically correct and allows
        // the compiler to use SGPR arithmetic for everything that depends on warp_idx.
        // The intrinsic takes int, so we cast in → cast back to uint32_t.
        // ORIGINAL (before SGPR promotion):
        // uint32_t warp_idx = threadIdx.x / 64u;
        uint32_t warp_idx = (uint32_t)__builtin_amdgcn_readfirstlane((int)(threadIdx.x / 64u));  // [GX938-PORT] VGPR→SGPR
        uint32_t lane_idx = threadIdx.x % 64u;  // [GX938-PORT] was % 32u (wave32)

        if (end_vocab_idx <= args.topk) {
            // Shortcut: fewer elements than topk — just copy them all.
            // [GX938-PORT] surviving_topk_pairs removed from smem; pass nullptr for the smem
            // value/index buffers — the !sorted_value path (all bf16 uses) does not dereference them.
            // ORIGINAL: (ValueT*)smem.surviving_topk_pairs[0], (uint32_t*)(smem.surviving_topk_pairs[1])
            EpilogueT::template topk_select_epilogue<true>(
                nullptr,    // [GX938-PORT] was (ValueT*)smem.surviving_topk_pairs[0]
                nullptr,    // [GX938-PORT] was (uint32_t*)(smem.surviving_topk_pairs[1])
                args,
                batch_idx, end_vocab_idx, warp_idx,
                *reinterpret_cast<typename EpilogueT::BlockRadixSortTempStorageT*>(smem.incoming_topk_pairs)
            );
            return;
        }

        bool have_nan = false;

        // [GX938-PORT] Per-thread register survivor arrays (replaces smem.surviving_topk_pairs).
        // SURV_PER_THREAD = MAX_TOPK / NUM_THREADS.
        topk_select_common::RegSurvStorage<BF16Base::SURV_PER_THREAD> reg_surv;
        // Initialize to PLACEHOLDER_PAIR (0 = minimum priority, appropriate fill).
        #pragma unroll
        for (uint32_t i = 0; i < BF16Base::SURV_PER_THREAD; ++i)
            reg_surv.set(i, BF16Base::PLACEHOLDER_PAIR);

        BF16Base::init_shared_memory(smem, warp_idx);

        uint32_t num_input_segs = ku::ceil_div(end_vocab_idx, (uint32_t)NUM_ELEMS_PER_SEG);
        // The register-seeded scan visits the row linearly. Its first MAX_TOPK
        // values are always real when end_vocab_idx > topk, and no init-window
        // LDS allocation or permuted-tail special case is needed.
        uint32_t num_perm_segs = 0u;
        uint32_t num_perm_elems = num_perm_segs * NUM_ELEMS_PER_SEG;
        uint32_t num_tail_elems_padded = num_perm_segs != 0 ? (uint32_t)NUM_TAIL_ELEMS : num_input_segs * NUM_ELEMS_PER_SEG;
        uint32_t num_rounds = ku::ceil_div(num_tail_elems_padded + num_perm_elems, (uint32_t)NUM_ELEMS_PER_ROUND);
        uint32_t num_init_rounds = min(num_rounds, 1u);

        // [GX938-PORT] scan_segs no longer takes tma_params; it performs plain
        // global memory loads instead.  row_base is the pointer to this batch row.
        // See common_parts.cuh for the new implementation.
        // [GX938-PORT] Compute row_base from args (was implicit via TmaParams+batch_idx)
        const ValueT* row_base = (const ValueT*)args.input
            + (uint64_t)batch_idx * args.stride_input_batch;

        BF16Base::template scan_segs<false>(
            smem,       // [GX938-PORT] was: tma_params, smem
            row_base,   // [GX938-PORT] new parameter — batch row pointer
            batch_idx, end_vocab_idx, args.topk,
            warp_idx, lane_idx,
            num_perm_segs,
            0,
            num_perm_segs,
            num_tail_elems_padded,
            end_vocab_idx - num_perm_elems,
            have_nan,
            reg_surv,   // [GX938-PORT] per-thread register survivor arrays
            [&](uint32_t m) {
                if constexpr (HAS_PARTIAL_ROUNDS) {
                    return (num_init_rounds + m) * NUM_SEGS_PER_ROUND + warp_idx < NUM_TAIL_SEGS + num_perm_segs;
                } else {
                    return true;
                }
            }
        );

        // The current HIP compiler provides the block-wide OR reduction.
        have_nan = __syncthreads_or(have_nan) != 0;
        if (have_nan) {
            BF16Base::take_action_when_have_nan(args, batch_idx);
            return;
        }

        if constexpr (SortExact && MAX_TOPK == 512) {
            static_assert(MAX_TOPK == 512 && NUM_THREADS == 256 &&
                          Config::sorted_index && !Config::sorted_value && !Config::return_value);
            static_assert(sizeof(SharedMemoryPlan) >= 512 * sizeof(uint32_t));
            const int64_t offset = args.output_idx_offset ? args.output_idx_offset[batch_idx] : 0;
            auto* out = static_cast<OutIdxT*>(args.output_index)
                      + uint64_t(batch_idx) * args.stride_output_index_batch;
            uint32_t x = uint32_t(reg_surv.get(0));
            uint32_t y = uint32_t(reg_surv.get(1));
            // All waves must finish the scan before reusing its shared storage.
            __syncthreads();
            topk_select_common::sort_index_pair_512(x, y, reinterpret_cast<uint32_t*>(&smem));
            out[2 * threadIdx.x] = OutIdxT(offset + x);
            out[2 * threadIdx.x + 1] = OutIdxT(offset + y);
        } else if constexpr (SortExact) {
            static_assert(NUM_THREADS == 256 && Config::sorted_index &&
                          !Config::sorted_value && !Config::return_value);
            constexpr unsigned items = MAX_TOPK / NUM_THREADS;
            static_assert(sizeof(SharedMemoryPlan) >= MAX_TOPK * sizeof(uint32_t));
            uint32_t keys[items];
            #pragma unroll
            for (unsigned i = 0; i < items; ++i)
                keys[i] = uint32_t(reg_surv.get(i));

            // Sort logical columns before applying the signed row offset.
            __syncthreads();
            using Sort = rocprim::block_radix_sort<uint32_t, NUM_THREADS, items,
                                                    rocprim::empty_type, 1, 1, 4>;
            using Storage = typename Sort::storage_type;
            static_assert(sizeof(Storage) <= sizeof(SharedMemoryPlan));
            static_assert(alignof(Storage) <= alignof(SharedMemoryPlan));
            auto& storage = *reinterpret_cast<Storage*>(&smem);
            Sort{}.sort_to_striped(keys, storage, 0, 32u - __clz(end_vocab_idx - 1));
            const int64_t offset = args.output_idx_offset ? args.output_idx_offset[batch_idx] : 0;
            auto* out = static_cast<OutIdxT*>(args.output_index)
                      + uint64_t(batch_idx) * args.stride_output_index_batch;
            #pragma unroll
            for (unsigned i = 0; i < items; ++i)
                out[threadIdx.x + i * NUM_THREADS] = OutIdxT(offset + keys[i]);
        } else {
            BF16Base::template stage_output_and_epilogue<Config::sorted_index>(
                smem, *reinterpret_cast<typename EpilogueT::BlockRadixSortTempStorageT*>(smem.incoming_topk_pairs),
                args, batch_idx, end_vocab_idx, warp_idx, lane_idx, reg_surv);
        }
    }
};

// [GX938-PORT] __grid_constant__: CUDA 11.7+ feature, remove it for HIP compatibility.
// __grid_constant__ is a read-only optimisation for kernel parameters passed by value;
// removing it is correct (safe but slightly less optimal).
// TmaParams argument removed — TMA is gone.
// ORIGINAL:
// template<typename Kernel>
// __launch_bounds__(Kernel::NUM_THREADS, Kernel::TARGET_OCCUPANCY, 1)
// __global__ void topk_kernel(__grid_constant__ const TopkSelectArgs args, __grid_constant__ const typename Kernel::TmaParams tma_params) {
//     Kernel::topk_select_kernel_devfunc(args, tma_params);
// }
template<typename Kernel>
// [GX938-PORT] __launch_bounds__(threads, occ, 1) → (threads, occ): the 3rd arg is
// CUDA's maxBlocksPerCluster (SM90 thread-block cluster), unsupported on HIP/gx938.
// ORIGINAL: __launch_bounds__(Kernel::NUM_THREADS, Kernel::TARGET_OCCUPANCY, 1)
// __launch_bounds__(Kernel::NUM_THREADS, Kernel::TARGET_OCCUPANCY)
__global__ void topk_kernel(const TopkSelectArgs args) {
    // [GX938-PORT] No tma_params; plain load path inside devfunc.
    Kernel::topk_select_kernel_devfunc(args);
}

// Keep the generic kernel for partial K and value outputs.
template<typename Kernel>
__global__ void ordered_index_kernel(const TopkSelectArgs args) {
    Kernel::template topk_select_kernel_devfunc<true>(args);
}

template<typename Config>
void run_topk_select_kernel(const TopkSelectArgs &args) {
    KU_ASSERT(args.sorted_value == Config::sorted_value, "Dispatch failure");
    KU_ASSERT(args.sorted_index == Config::sorted_index, "Dispatch failure");
    KU_ASSERT(args.return_value == Config::return_value, "Dispatch failure");
    // [GX938-PORT] cute::is_same_v → std::is_same_v
    // static_assert(cute::is_same_v<typename Config::ValueT, nv_bfloat16>);  // ORIGINAL
    static_assert(std::is_same_v<typename Config::ValueT, nv_bfloat16>);
    KU_ASSERT(args.vocab_size < MAX_VOCAB_SIZE, "`vocab_size` is too big");

    using Kernel = TopkSelectKernelBF16Normal<Config>;
    KU_ASSERT(args.topk <= Kernel::MAX_TOPK, "topk is too large.");
    static_assert(INPUT_STRIDE_ALIGNMENT_REQUIREMENT % 16 == 0);

    auto kernel = topk_kernel<Kernel>;
    if constexpr (Kernel::NUM_THREADS == 256 &&
                  Config::sorted_index && !Config::sorted_value && !Config::return_value) {
        if (args.topk == Kernel::MAX_TOPK && !args.begin_ptr)
            kernel = ordered_index_kernel<Kernel>;
    }
    constexpr size_t smem_size = sizeof(typename Kernel::SharedMemoryPlan);
    // Target-specific bound for gfx938.
    // The kernel also declares a static shared ds_nan_flag.
    static_assert(
        smem_size + sizeof(uint32_t) <= 64u * 1024u,
        "gfx938 shared-memory plan exceeds 64 KiB"
    );
    KU_ASSERT(smem_size * Kernel::TARGET_OCCUPANCY <= args.shared_memory_size_per_sm);

    // [GX938-PORT] hipFuncSetAttribute → hipFuncSetAttribute; KU_CUDA_CHECK → KU_HIP_CHECK
    // ORIGINAL:
    // KU_CUDA_CHECK(hipFuncSetAttribute(kernel, hipFuncAttributeMaxDynamicSharedMemorySize, smem_size));
    KU_HIP_CHECK(hipFuncSetAttribute(
        reinterpret_cast<const void*>(kernel),
        hipFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem_size)));

    // [GX938-PORT] TMA setup removed — no TmaParams, no make_topk_tensor_map.
    // ORIGINAL:
    // KU_ASSERT(args.stride_input_batch % 8 == 0, "stride_input_batch must be 16B-aligned");
    // typename Kernel::TmaParams tma_params = {Kernel::make_topk_tensor_map(args)};
    KU_ASSERT(args.stride_input_batch % 8 == 0, "stride_input_batch must be 16B-aligned");

    // [GX938-PORT] ku::launch_kernel now calls hipLaunchKernelGGL via plain_utils.cuh.
    // Only args (no tma_params) is passed to the kernel.
    ku::launch_kernel(ku::KernelLaunchConfig {
        dim3(args.batch_size),
        dim3(Kernel::NUM_THREADS),
        smem_size,
        args.stream
    // [GX938-PORT] cluster / use_pdl removed from KernelLaunchConfig.
    }, kernel, args);   // ORIGINAL also passed: , tma_params
}

}   // topk_select_bf16_normal
