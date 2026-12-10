#pragma once

// [GX938-PORT] All third-party includes (cub/cutlass/cute/kerutils) replaced by plain HIP.
#include "plain_utils.cuh"
// [GX938-PORT] transac_bar_t (SM90 mbarrier) removed — gx938 has no mbarrier.
// All barrier synchronisation replaced with __syncthreads().

#include "structs.h"
#include "utils.cuh"
#include "cuda_kernels/config.h"
#include "cuda_kernels/bit_utils.cuh"
#include "cuda_kernels/intrinsic.h"

namespace topk_select_common {

// Block barrier with the required LDS drain before the barrier.  The normal
// __syncthreads() lowering also emits an unconditional post-barrier
// lgkmcnt(0); this form keeps the ordering fence while avoiding that redundant
// wait for the sorting path.
__device__ __forceinline__
void sort_block_barrier() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile(
        "s_waitcnt lgkmcnt(0)\n\t"
        "s_barrier\n\t"
        :
        :
        : "memory"
    );
    __builtin_amdgcn_sched_barrier(0);
}

// [EXPERIMENT] reg_surv storage, templated on SURV_PER_THREAD. Generic case
// (N != 8) keeps the plain array -- unchanged for K=512/1024/4096. The N=8
// specialization (K=2048's SURV_PER_THREAD) replaces the array with 8 named
// scalar fields, to test whether that helps SROA promote reg_surv to
// registers when its address still has to cross the scan_segs /
// reg_surv_scatter / stage_output_and_epilogue function boundaries. get()/
// set() keep call sites looking like indexed access (needed for
// load_pair_words' reg_surv[2*m], where m is a genuine runtime index) via a
// switch, not a reinterpret into an array.
template<uint32_t N>
struct RegSurvStorage {
    uint64_t data[N];
    __device__ __forceinline__ uint64_t get(uint32_t slot) const { return data[slot]; }
    __device__ __forceinline__ void set(uint32_t slot, uint64_t val) { data[slot] = val; }
};

template<>
struct RegSurvStorage<2>{
    uint64_t v0, v1;
    __device__ __forceinline__ uint64_t get(uint32_t slot) const{
        switch (slot){
            case 0: return v0; case 1: return v1;
        }
        return 0;
    }
    __device__ __forceinline__ void set(uint32_t slot, uint64_t val){
        switch (slot){
            case 0: v0 = val; break; case 1: v1=val; break;
        }
    }
};

template<>
struct RegSurvStorage<4>{
    uint64_t v0, v1, v2, v3;
    __device__ __forceinline__ uint64_t get(uint32_t slot) const{
        switch (slot){
            case 0: return v0; case 1: return v1; case 2: return v2; case 3: return v3;
        }
        return 0;
    }
    __device__ __forceinline__ void set(uint32_t slot, uint64_t val){
        switch (slot){
            case 0: v0 = val; break; case 1: v1=val; break;case 2: v2=val; break;case 3: v3=val; break;
        }
    }
};

template<>
struct RegSurvStorage<8> {
    uint64_t v0, v1, v2, v3, v4, v5, v6, v7;
    __device__ __forceinline__ uint64_t get(uint32_t slot) const {
        switch (slot) {
            case 0: return v0; case 1: return v1; case 2: return v2; case 3: return v3;
            case 4: return v4; case 5: return v5; case 6: return v6; case 7: return v7;
        }
        return 0;
    }
    __device__ __forceinline__ void set(uint32_t slot, uint64_t val) {
        switch (slot) {
            case 0: v0 = val; break; case 1: v1 = val; break; case 2: v2 = val; break; case 3: v3 = val; break;
            case 4: v4 = val; break; case 5: v5 = val; break; case 6: v6 = val; break; case 7: v7 = val; break;
        }
    }
};

template<>
struct RegSurvStorage<16> {
    uint64_t v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15;
    __device__ __forceinline__ uint64_t get(uint32_t slot) const {
        switch (slot) {
            case 0: return v0; case 1: return v1; case 2: return v2; case 3: return v3;
            case 4: return v4; case 5: return v5; case 6: return v6; case 7: return v7;
            case 8: return v8; case 9: return v9; case 10: return v10; case 11: return v11;
            case 12: return v12; case 13: return v13; case 14: return v14; case 15: return v15;
        }
        return 0;
    }
    __device__ __forceinline__ void set(uint32_t slot, uint64_t val) {
        switch (slot) {
            case 0: v0 = val; break; case 1: v1 = val; break; case 2: v2 = val; break; case 3: v3 = val; break;
            case 4: v4 = val; break; case 5: v5 = val; break; case 6: v6 = val; break; case 7: v7 = val; break;
            case 8: v8 = val; break; case 9: v9 = val; break; case 10: v10 = val; break; case 11: v11 = val; break;
            case 12: v12 = val; break; case 13: v13 = val; break; case 14: v14 = val; break; case 15: v15 = val; break;
        }
    }
};

// [GX938-PORT] IS_LDG_STG_256_AVAILABLE: SM100+ feature, always 0 on gx938 — 256-bit path dropped.
static constexpr uint32_t NUM_BYTES_PER_GMEM_LOAD = 128 / 8;   // 16 bytes (128-bit)
static constexpr uint32_t NUM_BYTES_PER_GMEM_STORE = 128 / 8;
// [GX938-PORT] LOAD_FROM_GMEM / STORE_TO_GMEM → plain float4 (16-byte) loads/stores
// via KU_LDG_128 / KU_STG_128 defined in plain_utils.cuh.
#define LOAD_FROM_GMEM(src_ptr, dst_reg) KU_LDG_128(src_ptr, dst_reg)
#define STORE_TO_GMEM(dst_ptr, src_reg) KU_STG_128(dst_ptr, src_reg)

static constexpr uint32_t NUM_BYTES_PER_SMEM_LOAD = 16;
static constexpr uint32_t NUM_BYTES_PER_SMEM_STORE = 16;


template<uint32_t NUM_VALUES, typename ValueT>
__device__ __forceinline__
void ld_shared(ValueT res[NUM_VALUES], const ValueT* ptr) {
    constexpr uint32_t NUM_BYTES_TO_LOAD = NUM_VALUES * sizeof(ValueT);
    static_assert(NUM_BYTES_TO_LOAD == 16 || NUM_BYTES_TO_LOAD == 8 || NUM_BYTES_TO_LOAD == 4 || NUM_BYTES_TO_LOAD == 2);
    // [GX938-PORT] cute::cast_smem_ptr_to_uint + ld.weak.shared PTX removed —
    // HIP shared memory is directly addressable via normal pointers.
    if constexpr (NUM_BYTES_TO_LOAD == 16) {
        *(__int128_t*)res = ku::ld_shared(ptr);
    } else if constexpr (NUM_BYTES_TO_LOAD == 8) {
        *(int64_t*)res = *(const int64_t*)ptr;
    } else if constexpr (NUM_BYTES_TO_LOAD == 4) {
        *(int32_t*)res = *(const int32_t*)ptr;
    } else if constexpr (NUM_BYTES_TO_LOAD == 2) {
        *(int16_t*)res = *(const int16_t*)ptr;
    } else {
        __builtin_unreachable();
    }
}

template<uint32_t NUM_VALUES, typename ValueT>
__device__ __forceinline__
void ld_shared_with_loop(ValueT res[NUM_VALUES], const ValueT* ptr) {
    constexpr uint32_t NUM_BYTES_TO_LOAD = NUM_VALUES * sizeof(ValueT);
    if constexpr (NUM_BYTES_TO_LOAD <= 16) {
        ld_shared<NUM_VALUES>(res, ptr);
    } else {
        static constexpr uint32_t NUM_LOAD_VALUES_THIS_ROUND = 16 / sizeof(ValueT);
        static_assert(16 % sizeof(ValueT) == 0);
        ld_shared<NUM_LOAD_VALUES_THIS_ROUND>(res, ptr);
        ld_shared_with_loop<NUM_VALUES-NUM_LOAD_VALUES_THIS_ROUND>(res+NUM_LOAD_VALUES_THIS_ROUND, ptr+NUM_LOAD_VALUES_THIS_ROUND);
    }
}

template<uint32_t NUM_VALUES, typename ValueT>
__device__ __forceinline__
void st_global(ValueT* ptr, ValueT src[NUM_VALUES]) {
    constexpr uint32_t NUM_BYTES_TO_STORE = NUM_VALUES * sizeof(ValueT);
    // [GX938-PORT] IS_LDG_STG_256_AVAILABLE removed; 256-bit path dropped.
    static_assert(NUM_BYTES_TO_STORE == 16 || NUM_BYTES_TO_STORE == 8 || NUM_BYTES_TO_STORE == 4 || NUM_BYTES_TO_STORE == 2);
    if constexpr (NUM_BYTES_TO_STORE == 16) {
        KU_STG_128(ptr, src, "no_allocate", "");
    } else if constexpr (NUM_BYTES_TO_STORE == 8) {
        *(uint64_t*)ptr = *(uint64_t*)src;
    } else if constexpr (NUM_BYTES_TO_STORE == 4) {
        *(uint32_t*)ptr = *(uint32_t*)src;
    } else if constexpr (NUM_BYTES_TO_STORE == 2) {
        *(uint16_t*)ptr = *(uint16_t*)src;
    } else {
        __builtin_unreachable();
    }
}

template<
    typename Config,
    uint32_t MAX_TOPK,
    uint32_t NUM_THREADS,
    uint32_t TARGET_OCCUPANCY
>
struct EpilogueRunner {
    using ValueT = typename Config::ValueT;
    using OutIdxT = typename Config::OutIdxT;
    // [GX938-PORT] cute::is_same_v → std::is_same_v throughout EpilogueRunner
    static_assert(std::is_same_v<ValueT, float> || std::is_same_v<ValueT, nv_bfloat16>);
    static_assert(std::is_same_v<OutIdxT, int32_t> || std::is_same_v<OutIdxT, int64_t>);
    // [GX938-PORT] cute::conditional_t → std::conditional_t
    using UIntValueT = std::conditional_t<std::is_same_v<ValueT, float>, uint32_t, uint16_t>;

    static constexpr uint32_t NUM_WARPS = NUM_THREADS / 64;  // [GX938-PORT] wave64
    static_assert(NUM_THREADS % 32 == 0);
    static_assert(NUM_WARPS % 2 == 0);

    static constexpr uint32_t NUM_VALUES_PER_LOAD_STORE = NUM_BYTES_PER_GMEM_STORE / sizeof(ValueT);
    static constexpr uint32_t NUM_VALUES_PER_THREAD_FOR_SORT = MAX_TOPK / NUM_THREADS;
    static_assert(MAX_TOPK % NUM_THREADS == 0);
    static constexpr uint32_t NUM_REGS_PER_THREAD = (65536 / (NUM_THREADS * TARGET_OCCUPANCY)) / 8 * 8;
    // [GX938-PORT] hipcub::BlockRadixSort removed — gx938 has no CUB. This sort only runs
    // when Config::sorted_value == true, which bf16 never sets (checked in api.cpp),
    // so BlockRadixSortTempStorageT is kept as a `char` stub for smem-plan compatibility.
    using BlockRadixSortTempStorageT = char;  // [GX938-PORT] always char (sorted_value=false for bf16)

    template<bool IS_SHORTCUT>  // "shortcut" means `end_vocab_idx` <= `topk`
    static __device__ __forceinline__ void topk_select_epilogue(
        typename Config::ValueT* smem_value_buf,    // [MAX_TOPK]
        uint32_t* smem_index_buf,   // [MAX_TOPK]
        const TopkSelectArgs &args,
        uint32_t batch_idx,
        uint32_t end_vocab_idx,
        uint32_t warp_idx,
        BlockRadixSortTempStorageT &radix_sort_temp_storage
    ) {
        // General epilogue for topk select
        // This epilogue has two modes: shortcut mode and non-shortcut mode.
        // In shortcut mode, it
        //  - Generates indices
        //  - Load values from global memory, if `Config::return_value` is `true`
        //  - Perform sorting, if `Config::sorted_value` is `true`
        //  - Save indices & values to global memory
        // In non-shortcut mode, it
        //  - Assume end_vocab_idx > topk holds, i.e. there are enough values for topk selection
        //  - Assume topk indices locate at smem_index_buf[:topk] and topk values locate at smem_value_buf[:topk] (an extra `__syncthreads()` might be necessary)
        //  - Perform sorting, if `Config::sorted_value` is `true`
        //  - Save indices & values to global memory (values are un-distorted if `UNDISTORT_VALUES` is `true`)

        ValueT* input_values = Config::return_value ? (ValueT*)args.input + (uint64_t)batch_idx * args.stride_input_batch : nullptr;
        OutIdxT* result_indices = (OutIdxT*)args.output_index + (uint64_t)batch_idx * args.stride_output_index_batch;
        ValueT* result_values = Config::return_value ? (ValueT*)args.output_value + (uint64_t)batch_idx * args.stride_output_value_batch : nullptr;
        int32_t output_idx_offset = args.output_idx_offset != nullptr ? __ldg(args.output_idx_offset + batch_idx) : 0;
        ValueT oob_fill_value = Config::return_value && IS_SHORTCUT ? (ValueT)args.value_oob_fill_value : (ValueT)0.0f;

        if constexpr (!Config::sorted_value) {
            if constexpr (IS_SHORTCUT) {
                // Saves indices 0...end_vocab_idx (plus `output_idx_offset`) followed by (args.topk-end_vocab_idx) `args.idx_oob_fill_value` into `result_indices`
                constexpr uint32_t NUM_OUTPUT_IDXS_PER_STORE = NUM_BYTES_PER_GMEM_STORE / sizeof(OutIdxT);
                #pragma unroll 2
                for (uint32_t i = threadIdx.x * NUM_OUTPUT_IDXS_PER_STORE; i < args.topk; i += NUM_THREADS * NUM_OUTPUT_IDXS_PER_STORE) {
                    OutIdxT out[NUM_OUTPUT_IDXS_PER_STORE];
                    CUTE_UNROLL
                    for (uint32_t j = 0; j < NUM_OUTPUT_IDXS_PER_STORE; ++j)
                        out[j] = i+j < end_vocab_idx ? (OutIdxT)(i+j) + output_idx_offset : args.idx_oob_fill_value;
                    STORE_TO_GMEM(result_indices + i, out);
                }

                // Save values into `result_values`, if `RETURN_VALUE` is `True`
                if constexpr (Config::return_value) {
                    #pragma unroll 2
                    for (uint32_t i = threadIdx.x * NUM_VALUES_PER_LOAD_STORE; i < args.topk; i += NUM_THREADS * NUM_VALUES_PER_LOAD_STORE) {
                        ValueT values[NUM_VALUES_PER_LOAD_STORE];
                        if (i < end_vocab_idx) {
                            LOAD_FROM_GMEM(input_values + i, values);
                        }
                        CUTE_UNROLL
                        for (uint32_t j = 0; j < NUM_VALUES_PER_LOAD_STORE; ++j)
                            values[j] = i+j < end_vocab_idx ? values[j] : oob_fill_value;
                        STORE_TO_GMEM(result_values + i, values);
                    }
                }
            } else {
                // Load & cast & save indices
                // [GX938-PORT] cute::min → std::min
                constexpr uint32_t NUM_OUTPUT_IDX_PER_ROUND = ::min(NUM_BYTES_PER_SMEM_STORE / sizeof(uint32_t), NUM_BYTES_PER_GMEM_STORE / sizeof(OutIdxT));
                #pragma unroll 2
                for (uint32_t i = threadIdx.x * NUM_OUTPUT_IDX_PER_ROUND; i < args.topk; i += NUM_THREADS * NUM_OUTPUT_IDX_PER_ROUND) {
                    uint32_t indices_u32[NUM_OUTPUT_IDX_PER_ROUND];
                    OutIdxT out[NUM_OUTPUT_IDX_PER_ROUND];
                    ld_shared<NUM_OUTPUT_IDX_PER_ROUND>(indices_u32, smem_index_buf + i);
                    CUTE_UNROLL
                    for (uint32_t j = 0; j < NUM_OUTPUT_IDX_PER_ROUND; ++j)
                        out[j] = (OutIdxT)indices_u32[j] + output_idx_offset;
                    st_global<NUM_OUTPUT_IDX_PER_ROUND>(result_indices + i, out);
                }

                if constexpr (Config::return_value) {
                    // Load & store values
                    // [GX938-PORT] cute::min → std::min
                    constexpr uint32_t NUM_VALUES_PER_ROUND = ::min(NUM_BYTES_PER_SMEM_STORE, NUM_BYTES_PER_GMEM_STORE) / sizeof(ValueT);
                    #pragma unroll 2
                    for (uint32_t i = threadIdx.x * NUM_VALUES_PER_ROUND; i < args.topk; i += NUM_THREADS * NUM_VALUES_PER_ROUND) {
                        UIntValueT values[NUM_VALUES_PER_ROUND];
                        ld_shared<NUM_VALUES_PER_ROUND>(values, (UIntValueT*)(smem_value_buf + i));
                        st_global<NUM_VALUES_PER_ROUND>((UIntValueT*)(result_values + i), values);
                    }
                }
            }
        } else {
            // Load indices & values into shared memory
            if constexpr (IS_SHORTCUT) {
                if (warp_idx < NUM_WARPS/2) {
                    #pragma unroll 8
                    for (uint32_t i = threadIdx.x; i < args.topk; i += NUM_THREADS/2) {
                        smem_index_buf[i] = i < end_vocab_idx ? i : args.idx_oob_fill_value - output_idx_offset;
                    }
                } else {
                    constexpr uint32_t NUM_VALUES_PER_LDG128 = NUM_BYTES_PER_SMEM_LOAD / sizeof(ValueT);
                    #pragma unroll 2
                    for (uint32_t i = (threadIdx.x-NUM_THREADS/2) * NUM_VALUES_PER_LDG128; i < end_vocab_idx; i += (NUM_THREADS/2) * NUM_VALUES_PER_LDG128) {
                        ValueT values[NUM_VALUES_PER_LDG128];
                        KU_LDG_128(input_values + i, values, ".nc", "no_allocate", "256B");
                        ku::st_shared(smem_value_buf + i, *(__int128_t*)values);
                    }
                }
                __syncthreads();
            }

            // Sort
            UIntValueT local_values[NUM_VALUES_PER_THREAD_FOR_SORT];
            uint32_t local_indices[NUM_VALUES_PER_THREAD_FOR_SORT];
            uint32_t thread_offset = threadIdx.x * NUM_VALUES_PER_THREAD_FOR_SORT;
            ld_shared_with_loop<NUM_VALUES_PER_THREAD_FOR_SORT>(local_values, (UIntValueT*)smem_value_buf + threadIdx.x * NUM_VALUES_PER_THREAD_FOR_SORT);
            ld_shared_with_loop<NUM_VALUES_PER_THREAD_FOR_SORT>(local_indices, smem_index_buf + threadIdx.x * NUM_VALUES_PER_THREAD_FOR_SORT);
            CUTE_UNROLL
            for (uint32_t i = 0; i < NUM_VALUES_PER_THREAD_FOR_SORT; ++i)
                local_values[i] = distort(local_values[i]);
            if (IS_SHORTCUT || args.topk < MAX_TOPK) {
                uint32_t limit = IS_SHORTCUT ? end_vocab_idx : args.topk;
                CUTE_UNROLL
                for (uint32_t i = 0; i < NUM_VALUES_PER_THREAD_FOR_SORT; ++i)
                    local_values[i] = thread_offset + i < limit ? local_values[i] : 0;
            }
            __syncthreads();    // To allow `radix_sort_temp_storage` overlap with `smem_value_buf` and `smem_index_buf`
            // [GX938-PORT] BlockRadixSortT removed; this branch is dead for bf16 (sorted_value=false).
            // ORIGINAL: BlockRadixSortT(radix_sort_temp_storage).SortDescending(local_values, local_indices);
            (void)radix_sort_temp_storage; // suppress unused-variable warning

            // Store directly to gmem (no smem buffering)
            // For common cases, our MAX_TOPK <= 1024 and NUM_THREADS >= 256, so we have NUM_VALUES_PER_THREAD_FOR_SORT <= 8, which means each thread only need to call STG once. So we don't use SMEM to buffer here
            if (thread_offset < args.topk) {
                CUTE_UNROLL
                for (uint32_t i = 0; i < NUM_VALUES_PER_THREAD_FOR_SORT; ++i)
                    local_values[i] = !IS_SHORTCUT || threadIdx.x * NUM_VALUES_PER_THREAD_FOR_SORT + i < end_vocab_idx ? un_distort(local_values[i]) : *(UIntValueT*)&oob_fill_value;
                OutIdxT local_indices_new[NUM_VALUES_PER_THREAD_FOR_SORT];
                CUTE_UNROLL
                for (uint32_t i = 0; i < NUM_VALUES_PER_THREAD_FOR_SORT; ++i)
                    local_indices_new[i] = (OutIdxT)((int32_t)local_indices[i] + output_idx_offset);
                auto store = [&]<uint32_t NUM_VALUES, typename T>(T* dst, T src[NUM_VALUES]) {
                    constexpr uint32_t NUM_BYTES_TO_STORE = NUM_VALUES * sizeof(T);
                    if constexpr (NUM_BYTES_TO_STORE <= NUM_BYTES_PER_GMEM_STORE) {
                        // Don't need to do OOB check because the output array is at least padded to the maximum width of global store.
                        st_global<NUM_VALUES>(dst, src);
                    } else {
                        static_assert(NUM_BYTES_TO_STORE % NUM_BYTES_PER_GMEM_STORE == 0);
                        CUTE_UNROLL
                        for (uint32_t i = 0; i < NUM_BYTES_TO_STORE; i += NUM_BYTES_PER_GMEM_STORE) {
                            uint32_t elem_offset = i / sizeof(T);
                            if (thread_offset + elem_offset < args.topk)
                                STORE_TO_GMEM(dst+elem_offset, src+elem_offset);
                        }
                    }
                };
                store.template operator()<NUM_VALUES_PER_THREAD_FOR_SORT>((UIntValueT*)result_values + thread_offset, local_values);
                store.template operator()<NUM_VALUES_PER_THREAD_FOR_SORT>(result_indices + thread_offset, local_indices_new);
            }
        }
    }
};

/*
// TODO Give a brief introduction to the algorithm here
*/
template<typename Config>
class TopkSelectKernelBase {
public:
    using ValueT = Config::ValueT;
    using OutIdxT = Config::OutIdxT;
    static_assert(std::is_same_v<ValueT, nv_bfloat16> || std::is_same_v<ValueT, float>);
    
    static constexpr uint32_t PLACEHOLDER_U32 = std::is_same_v<ValueT, nv_bfloat16> ? 0xff80 : 0xff800000; // -INF
    static constexpr uint64_t PLACEHOLDER_B64 = std::is_same_v<ValueT, nv_bfloat16> ? 0xff80ff80ff80ff80 : 0xff800000ff800000; 
    static constexpr uint64_t PLACEHOLDER_PAIR = (uint64_t)PLACEHOLDER_U32 << 32;
    
    static constexpr uint32_t TARGET_OCCUPANCY = Config::target_occupancy;
    static constexpr uint32_t NUM_THREADS = Config::num_threads;
    static constexpr uint32_t NUM_WARPS = NUM_THREADS / 64;   // [GX938-PORT] wave64
    static constexpr uint32_t MAX_TOPK = Config::max_topk;
    static_assert(NUM_THREADS == 256 || NUM_THREADS == 512);

    // [GENERALIZE-2048] Register-resident main-scan path, originally K=2048-only.
    // When true: survivor pairs live in reg_surv, incoming candidates live in
    // reg_incoming[16] per lane, init phase seeds registers directly from
    // gmem, and tma_load_buf degenerates to [1][1] (see SharedMemoryPlanBase
    // below). This lets compact scratch drop to MAX_TOPK*6B instead of the
    // older LDS-resident incoming/survivor buffers.
    static constexpr bool USE_REGISTER_MAIN_SCAN = (MAX_TOPK ==512 || MAX_TOPK == 1024 || MAX_TOPK == 2048 || MAX_TOPK == 4096);

    // [GX938-PORT] Register survivor slot count per thread (wave64 survivor buffer).
    // Declared in the BASE class because it is referenced in member function
    // parameter lists of TopkSelectKernelBase itself (stage_output_and_epilogue at
    // ~line 811), as well as by the derived TopkSelectKernelBF16Base (reg_surv_scatter,
    // scan_segs).  A name in a parameter list is not a dependent name, so it must be
    // declared before that point in the SAME class — hence base, not derived.
    static constexpr uint32_t SURV_PER_THREAD = MAX_TOPK / NUM_THREADS;
    static_assert(SURV_PER_THREAD >= 1, "MAX_TOPK must be >= NUM_THREADS");

    static constexpr uint32_t NUM_ELEMS_PER_128b = 16 / sizeof(ValueT); 
    static constexpr uint32_t NUM_UINT32_PER_128b = 4;
    static constexpr uint32_t NUM_ELEMS_PER_ROUND = Config::elements_per_round;
    static constexpr uint32_t NUM_ELEMS_PER_THREAD_PER_ROUND = NUM_ELEMS_PER_ROUND / NUM_THREADS;   // TODO Unify "values", "elements", and "elems" to "elems"
    static constexpr uint32_t NUM_128b_PER_THREAD_PER_ROUND = NUM_ELEMS_PER_THREAD_PER_ROUND / NUM_ELEMS_PER_128b;
    static_assert(NUM_ELEMS_PER_ROUND % (NUM_ELEMS_PER_128b * NUM_THREADS) == 0);
    static constexpr uint32_t ELEMS_PER_THREAD_PER_ROUND_MASK = NUM_ELEMS_PER_THREAD_PER_ROUND - 1;
    // NUM_128b_PER_THREAD_PER_ROUND is the canonical name; no separate NUM_UNITS alias is kept.

    // [GX938-PORT] wave64: b = NUM_THREADS×8, so NUM_ELEMS_PER_THREAD_PER_ROUND = 8. Allow both 8 and 16.
    static_assert(NUM_ELEMS_PER_THREAD_PER_ROUND == 8 || NUM_ELEMS_PER_THREAD_PER_ROUND == 16,
        "[GX938-PORT] wave64 produces 8 elems/thread/round (NUM_THREADS×8); wave32 was 16");

    // Each segment/window contains this many elements. It is the granularity used by both the
    // pseudo-random visit order and the sorted-index epilogue.
    static constexpr uint32_t NUM_ELEMS_PER_SEG = Config::elements_per_segment; // shuffle rule
    static_assert(NUM_ELEMS_PER_SEG == 512);
    // The last NUM_TAIL_ELEMS elements of a row are always visited in their original order.
    // 4096 keeps the tail small enough to fit alongside the init-window perm segments.
    //static constexpr uint32_t NUM_TAIL_ELEMS = 4096;  
    //static constexpr uint32_t NUM_TAIL_SEGS = NUM_TAIL_ELEMS / NUM_ELEMS_PER_SEG; 
    // Keep the tail within one processing round.
    // 4096 elements/round -> 4096-element tail.
    // 2048 elements/round -> 2048-element tail.
    static constexpr uint32_t NUM_TAIL_ELEMS =
        NUM_ELEMS_PER_ROUND < 4096u
            ? NUM_ELEMS_PER_ROUND
            : 4096u;

    static_assert(NUM_TAIL_ELEMS > 0);
    static_assert(NUM_TAIL_ELEMS % NUM_ELEMS_PER_SEG == 0);

    static constexpr uint32_t NUM_TAIL_SEGS =
        NUM_TAIL_ELEMS / NUM_ELEMS_PER_SEG;
    // The init window is 32 KiB of input data
    static constexpr uint32_t NUM_ELEMS_IN_INIT_WINDOW = 32768 / sizeof(ValueT); 
    static constexpr uint32_t NUM_INIT_ROUNDS_MAX = NUM_ELEMS_IN_INIT_WINDOW / NUM_ELEMS_PER_ROUND;
    static_assert(NUM_ELEMS_IN_INIT_WINDOW % NUM_ELEMS_PER_ROUND == 0);
    static_assert(NUM_ELEMS_IN_INIT_WINDOW % NUM_ELEMS_PER_SEG == 0);

    static constexpr uint32_t NUM_SEGS_PER_ROUND = NUM_ELEMS_PER_ROUND / NUM_ELEMS_PER_SEG;
    static_assert(NUM_ELEMS_PER_ROUND % NUM_ELEMS_PER_SEG == 0);
    static_assert(NUM_ELEMS_PER_SEG % NUM_ELEMS_PER_128b == 0);
    static constexpr uint32_t NUM_128b_PER_SEG = NUM_ELEMS_PER_SEG / NUM_ELEMS_PER_128b;
    static_assert(NUM_THREADS % NUM_128b_PER_SEG == 0); 
    static_assert(NUM_128b_PER_SEG % 64 == 0); // [GX938-PORT] wavefront=64: every lane in a wavefront should be in the same seg
    
    static constexpr uint32_t NUM_ISSUE_WARPS = NUM_SEGS_PER_ROUND < 4 ? NUM_SEGS_PER_ROUND : 4;
    static constexpr uint32_t NUM_SEGS_PER_ISSUE_WARP = NUM_SEGS_PER_ROUND / NUM_ISSUE_WARPS;
    static_assert(NUM_SEGS_PER_ROUND % NUM_ISSUE_WARPS == 0);
    static_assert(NUM_TAIL_SEGS % NUM_ISSUE_WARPS == 0);   
    static_assert(NUM_WARPS >= NUM_ISSUE_WARPS);

    static constexpr uint32_t NUM_TMA_LOAD_BUFS = Config::tma_buffer_depth;
    static constexpr uint32_t TMA_PREFETCH_DEPTH = NUM_TMA_LOAD_BUFS - 1;
    static_assert(NUM_TMA_LOAD_BUFS >= 2);

    static constexpr uint32_t RECONSTRUCT_THRESHOLD = Config::reconstruct_threshold;
    static_assert(RECONSTRUCT_THRESHOLD >= MAX_TOPK);

    // Parameters of the pseudo-random permutation over permuted segments:
    //   permuted_id = (linear_id * (PERM_MUL_PRIME % perm_len) + PERM_ADD_BASE) % perm_len.
    static constexpr uint32_t PERM_ADD_BASE = 0x22262226u;
    static constexpr uint32_t PERM_MUL_PRIME = 0xB559EB75u;

    static constexpr uint32_t NUM_SEGS_IN_INIT_WINDOW = NUM_ELEMS_IN_INIT_WINDOW / NUM_ELEMS_PER_SEG;
    // Number of permuted segments included in the init window after reserving room for the tail.
    static constexpr uint32_t NUM_PERM_SEGS_IN_INIT_WINDOW =
        (NUM_ELEMS_IN_INIT_WINDOW - NUM_TAIL_ELEMS) / NUM_ELEMS_PER_SEG;
    static_assert(NUM_PERM_SEGS_IN_INIT_WINDOW % NUM_TAIL_SEGS == 0);
    static_assert(NUM_PERM_SEGS_IN_INIT_WINDOW > 0);
    static constexpr uint32_t NUM_UINT32_IN_INIT_WINDOW_PER_THREAD = NUM_ELEMS_IN_INIT_WINDOW * sizeof(ValueT) / sizeof(uint32_t) / NUM_THREADS;
    static constexpr uint32_t NUM_128b_INIT_PER_THREAD = NUM_UINT32_IN_INIT_WINDOW_PER_THREAD / NUM_UINT32_PER_128b;
    static_assert(NUM_ELEMS_IN_INIT_WINDOW % (sizeof(uint32_t) / sizeof(ValueT) * NUM_THREADS) == 0);
    static_assert(NUM_UINT32_IN_INIT_WINDOW_PER_THREAD % (16 * sizeof(ValueT) / sizeof(uint32_t)) == 0);
    static_assert(2 * NUM_UINT32_IN_INIT_WINDOW_PER_THREAD <= 256);

    // The 2048 path keeps incoming candidates in registers.  Its LDS pair
    // area is only a 512-pair scratch slice per wave, also reused by sorting.
    // K=2048 compact scratch layout:
    //   [0, MAX_TOPK * sizeof(uint32_t))       : indices, 8 KiB
    //   [MAX_TOPK * sizeof(uint32_t), ... )    : BF16 values, 4 KiB
    // Total: 12 KiB instead of 16 KiB packed uint64 pairs.
    static constexpr uint32_t NUM_EXTRA_SLOTS = MAX_TOPK * 3 / 4;

    static constexpr uint32_t NUM_RECONSTRUCT_RADIX_BITS = 8;
    static constexpr uint32_t NUM_RECONSTRUCT_BUCKETS = 1u << NUM_RECONSTRUCT_RADIX_BITS;
    // Each row also holds one sink slot (index NUM_RECONSTRUCT_BUCKETS) that the LSB histogram sends the
    // out-of-bucket elements to; the +4 rounds a row up to a multiple of 16 bytes so that both rows stay
    // 16B-aligned, since the reader relies on for its 128-bit shared-memory loads.
    static constexpr uint32_t NUM_RECONSTRUCT_BUCKET_SLOTS = NUM_RECONSTRUCT_BUCKETS + 4;
    static_assert(sizeof(uint32_t) * NUM_RECONSTRUCT_BUCKET_SLOTS % 16 == 0);
    static_assert(MAX_TOPK + NUM_EXTRA_SLOTS <= 0xFFFF);
    static_assert(NUM_EXTRA_SLOTS % 2 == 0);

    // The 2048 path can hold up to 1024 incoming pairs per wave in registers;
    // reconstruction's per-thread array bound must reflect that capacity,
    // rather than the smaller LDS scratch area.
    static constexpr uint32_t NUM_RECONSTRUCT_UNITS_MAX =
        (MAX_TOPK + NUM_WARPS * 1024) / 2;

    using EpilogueT = EpilogueRunner<Config, MAX_TOPK, NUM_THREADS, TARGET_OCCUPANCY>;
    static_assert(sizeof(typename EpilogueT::BlockRadixSortTempStorageT) <= NUM_EXTRA_SLOTS * sizeof(uint64_t));

    static_assert(MAX_TOPK > 0 && (MAX_TOPK & (MAX_TOPK - 1)) == 0,
              "bitonic sort requires power-of-two MAX_TOPK");

    static_assert(MAX_TOPK % NUM_THREADS == 0,
              "register survivor layout requires equal slots per thread");
    // incoming_topk_pairs is reused across sequential phases:
    // 1. initialization workspace;
    // 2. incoming candidates during selection/reconstruction;
    // 3. MAX_TOPK selected pairs during index sorting.
    // No window_scatter_delta table or separate output staging arrays.
    static_assert(2 * MAX_TOPK * sizeof(uint64_t) % 1024 == 0);

    static constexpr uint32_t SWIZZLE_SHIFT = 3;
    static constexpr uint32_t SWIZZLE_MASK = 7 * (16 / sizeof(ValueT));

    static constexpr uint32_t NUM_BYTES_PER_TMA_ROW = 128;  // Limit the innermost box dim of TMA to 1) prevent OOB 2) swizzling has limitations on the innermost box dim
    static_assert(NUM_BYTES_PER_TMA_ROW <= INPUT_STRIDE_ALIGNMENT_REQUIREMENT); // To prevent OOB
    static constexpr uint32_t NUM_ELEMS_PER_TMA_ROW = NUM_BYTES_PER_TMA_ROW / sizeof(ValueT);
    static_assert(NUM_ELEMS_PER_SEG % NUM_ELEMS_PER_TMA_ROW == 0);
    static constexpr uint32_t NUM_TMA_ROWS_PER_SEG = NUM_ELEMS_PER_SEG / NUM_ELEMS_PER_TMA_ROW;
    static_assert(SWIZZLE_MASK == ((1u << SWIZZLE_SHIFT) - 1) * NUM_ELEMS_PER_128b);
    static_assert(NUM_ELEMS_PER_TMA_ROW == (1u << SWIZZLE_SHIFT) * NUM_ELEMS_PER_128b);
    static_assert(NUM_TMA_ROWS_PER_SEG % (1u << SWIZZLE_SHIFT) == 0);

    static_assert(NUM_SEGS_PER_ROUND == NUM_WARPS);
    static_assert(NUM_SEGS_PER_ROUND >= NUM_TAIL_SEGS);
    static_assert(NUM_ELEMS_PER_SEG % (Config::elements_per_round/NUM_WARPS) == 0);
    
    // [GX938-PORT] TmaParams / make_topk_tensor_map removed — gx938 has no TMA hardware.
    // Input loading is now done via plain global memory loads in scan_segs.

    struct SharedMemoryPlanBase {
        // bf16: pair(64b) = unused(16b) | value(16b) | index(32b)
        // fp32: pair(64b) = value(32b) | index(32b)
        // candidate[0]/candidate[1] are the A/B buffers swapped on each reconstruct;
        // incoming holds the pairs scanned since the last reconstruct.

        // [GX938-PORT] surviving_topk_pairs moved from smem to per-thread registers.
        // gx938 LDS = 64 KB; at topk=4096 this buffer alone (2×4096×8B = 64KB) would
        // consume the whole budget, leaving no room for staging data. The register
        // arrays are declared locally in each function that needs them; see
        // reg_surv_scatter above.
        // Now each thread owns SURV_PER_THREAD = MAX_TOPK / NUM_THREADS slots in register arrays.
        // Register arrays (uint64_t reg_surv[2][SURV_PER_THREAD]) are declared in the kernel devfunc.
        // NOTE: surviving_topk_pairs kept as a zero-size stub for sites that cast its address.
        // Those call sites are updated to use smem.incoming_topk_pairs or nullptrs as appropriate.
        CUTE_ALIGNAS(1024) uint64_t surviving_topk_pairs[2][0];  // [GX938-PORT] zero-size stub; was [2][MAX_TOPK]

        CUTE_ALIGNAS(1024) uint64_t incoming_topk_pairs[NUM_EXTRA_SLOTS];
        // [GX938-PORT] tma_load_buf: was filled by TMA, now filled by plain global loads.
        // Buffer name kept to minimise diff.
        CUTE_ALIGNAS(1024) ValueT tma_load_buf[1][1];
        // [GX938-PORT] mbarrier arrays removed — gx938 has no SM90 mbarrier.
        // TMA/init synchronisation replaced with __syncthreads().
        // [DEBUG-SPLIT] Was a single warp_cnt[NUM_WARPS] reused for three
        // different per-round purposes (hit-count tally, overflow flag, pool
        // full flag). Split into three separate arrays to test whether the
        // intermittent K=2048 golden failures are caused by address reuse
        // across these phases. Revert to one shared array once ruled in/out.
        uint32_t round_hit_counts[NUM_WARPS];
        uint32_t pool_overflow_flags[NUM_WARPS];
        uint32_t pool_full_flags[NUM_WARPS];
        uint32_t reconstruct_pivot_bucket;
        uint32_t reconstruct_num_should_select;
        CUTE_ALIGNAS(16) uint32_t reconstruct_bucket_counter[2][NUM_RECONSTRUCT_BUCKET_SLOTS];
    };

    static __device__ __forceinline__ uint32_t *compact_scratch_indices(SharedMemoryPlanBase &smem){
        return reinterpret_cast<uint32_t *>(smem.incoming_topk_pairs);
    }
    static __device__ __forceinline__ uint16_t *compact_scratch_values(SharedMemoryPlanBase &smem){
        return reinterpret_cast<uint16_t *>(smem.incoming_topk_pairs) +MAX_TOPK * 2;
    }
    static __device__ __forceinline__ void compact_scratch_store(SharedMemoryPlanBase &smem, uint32_t pos, uint64_t pair){
        compact_scratch_indices(smem)[pos] = static_cast<uint32_t>(pair);
        compact_scratch_values(smem)[pos] = static_cast<uint16_t>(pair >> 32);
    }
    static __device__ __forceinline__ uint64_t compact_scratch_load(SharedMemoryPlanBase &smem, uint32_t pos){
        const uint64_t index = compact_scratch_indices(smem)[pos];
        const uint64_t value = compact_scratch_values(smem)[pos];
        return index | (value << 32);
    }

    // Map a linear visit index to the actual permuted segment id.
    static __device__ __forceinline__
    uint32_t get_permuted_seg_idx(uint32_t linear_id, uint32_t perm_len, uint32_t perm_mul) {
        return ((linear_id % perm_len) * perm_mul + PERM_ADD_BASE) % perm_len;
    }

    static __device__ __forceinline__ 
    void advance_perm_state(uint32_t &state, uint32_t stride, uint32_t perm_len) {
        state += stride;
        if (state >= perm_len) state -= perm_len;
    }

    static __device__ __forceinline__ 
    uint32_t sw_msk(uint32_t e) {
        return (e >> SWIZZLE_SHIFT) & SWIZZLE_MASK;
    }
    static __device__ __forceinline__ 
    uint32_t sw_elem(uint32_t e) {
        return e ^ sw_msk(e);
    }
    static __device__ __forceinline__ 
    uint32_t sw_b128(uint32_t u) {
        return u ^ ((u >> 3) & (7));
    }

    struct EqGtPrefix { uint32_t start_pos_in_collector; uint32_t eq_quota; };
    // Given local > pivot and == pivot counts, compute this thread's output prefix (start position in the final output buffer) and how many equal
    // elements it may still append (eq_quota).
    // Should be called by all threads
    static __device__ __forceinline__
    EqGtPrefix compute_equal_quota_and_prefix(uint32_t cnt_gt, uint32_t cnt_eq, uint32_t topk, uint32_t warp_idx, uint32_t lane_idx, uint32_t *warp_cnt) {
        static_assert(NUM_WARPS <= 64);  // [GX938-PORT] wave64
        // The reconstruction candidate set is bounded below 65536 elements,
        // so a 16-bit lane for each count is sufficient and keeps the two
        // prefix scans coupled exactly as in the original algorithm.
        uint32_t cnt_packed = (cnt_gt << 16) | cnt_eq;
        uint32_t warp_total_packed = __reduce_add_sync(0xFFFFFFFFFFFFFFFFULL, cnt_packed);
        if (lane_idx == 0) {
            warp_cnt[warp_idx] = warp_total_packed;
        }
        __syncthreads();

        uint32_t off_lane_packed = warp_level_exclusive_prefix_sum(cnt_packed, lane_idx);
        uint32_t stored_warp_packed = lane_idx < NUM_WARPS ? warp_cnt[lane_idx] : 0u;
        uint32_t off_warp_packed = ds_wave_reduce_first_n_add_broadcast<NUM_WARPS>(lane_idx < warp_idx ? stored_warp_packed : 0u);
        uint32_t total_packed = ds_wave_reduce_first_n_add_broadcast<NUM_WARPS>(stored_warp_packed);
        uint32_t num_total_gt = total_packed >> 16;
        uint32_t num_total_eq_quota = topk - num_total_gt;
        uint32_t off_packed = off_warp_packed + off_lane_packed;
        uint32_t num_gt_before = off_packed >> 16;
        uint32_t num_eq_before = off_packed & 0xFFFFu;
        uint32_t eq_quota = num_total_eq_quota > num_eq_before ? num_total_eq_quota - num_eq_before : 0u;
        uint32_t num_elems_should_select_before = num_gt_before + min(num_eq_before, num_total_eq_quota);
        return {num_elems_should_select_before, eq_quota};
    }

    // Load this thread's slice from the swizzled smem round buffer into registers.
    template<uint32_t NUM_128b>
    static __device__ __forceinline__
    void load_swizzled_slice(
        ValueT dst[NUM_128b * NUM_ELEMS_PER_128b],
        const ValueT *smem_buf,
        uint32_t smem_slice_elem_offset, // element offset into smem_buf where this thread's slice starts
        uint32_t unit_swizzle_mask,      // swizzle mask applied to each 128-bit unit inside the slice
        uint32_t first_128b_unit_in_slice = 0 // which 128-bit unit of this slice to start loading from
    ) {
        CUTE_UNROLL
        for (uint32_t u = 0; u < NUM_128b; ++u) {
            ld_shared<NUM_ELEMS_PER_128b>(
                dst + u * NUM_ELEMS_PER_128b,
                smem_buf + smem_slice_elem_offset +
                    (((first_128b_unit_in_slice + u) * NUM_ELEMS_PER_128b) ^ unit_swizzle_mask));
        }
    }

    // Find the bucket id that the topk-th element resides in, and get how many elements we should select from that bucket
    // Save result to `smem.reconstruct_pivot_bucket` and `smem.reconstruct_num_should_select`
    // If `CHECK_IF_SHOULD_SELECT_WHOLE_BUCKET`, return whether we should select all elements in that bucket.
    // Should be called by a whole warp
    template<bool CHECK_IF_SHOULD_SELECT_WHOLE_BUCKET>
    static __device__ __forceinline__
    bool find_pivot_in_histogram(SharedMemoryPlanBase &smem, const uint32_t *bucket_counter, uint32_t topk, uint32_t lane_idx) {
        constexpr uint32_t BUCKETS_PER_LANE = 4;
        static_assert(NUM_RECONSTRUCT_BUCKETS == 64 * BUCKETS_PER_LANE);
        uint32_t counts[BUCKETS_PER_LANE];
        ld_shared<4>(counts, bucket_counter + lane_idx * BUCKETS_PER_LANE);

        uint32_t local_sum = 0;
        #pragma unroll
        for (uint32_t j = 0; j < BUCKETS_PER_LANE; ++j)
            local_sum += counts[j];

        uint32_t suffix_count[BUCKETS_PER_LANE + 1];
        suffix_count[BUCKETS_PER_LANE] =
            warp_level_exclusive_suffix_sum(local_sum, lane_idx);
        #pragma unroll
        for (int j = BUCKETS_PER_LANE - 1; j >= 0; --j)
            suffix_count[j] = suffix_count[j + 1] + counts[j];

        uint32_t selected_pivot_bucket = 0;
        uint32_t selected_num_should_select = 0;
        bool has_selected_bucket = false;
        bool should_select_whole_bucket = false;
        #pragma unroll
        for (uint32_t j = 0; j < BUCKETS_PER_LANE; ++j) {
            // if (suffix_count[j + 1] < topk && topk <= suffix_count[j]) {
            //     smem.reconstruct_pivot_bucket = lane_idx * BUCKETS_PER_LANE + j;
            //     smem.reconstruct_num_should_select = topk - suffix_count[j + 1];
            //     if constexpr (CHECK_IF_SHOULD_SELECT_WHOLE_BUCKET)
            //         should_select_whole_bucket = topk == suffix_count[j];
            // }
            if (suffix_count[j + 1] < topk && topk <= suffix_count[j]) {
                    selected_pivot_bucket = lane_idx * BUCKETS_PER_LANE + j;
                    selected_num_should_select = topk - suffix_count[j + 1];
                    has_selected_bucket = true;
                    if constexpr (CHECK_IF_SHOULD_SELECT_WHOLE_BUCKET) {
                        should_select_whole_bucket = topk == suffix_count[j];
                    }
                }
        }
        has_selected_bucket ? (smem.reconstruct_pivot_bucket = selected_pivot_bucket) : 0;
        has_selected_bucket ? (smem.reconstruct_num_should_select = selected_num_should_select) : 0;
        // if (has_selected_bucket) {
        //     smem.reconstruct_pivot_bucket = selected_pivot_bucket;
        //     smem.reconstruct_num_should_select = selected_num_should_select;
        // }
        if constexpr (CHECK_IF_SHOULD_SELECT_WHOLE_BUCKET) {
            return __reduce_or_sync(0xFFFFFFFFFFFFFFFFULL,
                static_cast<uint32_t>(should_select_whole_bucket)) != 0;
        }
        return false;
    }

    template<bool CHECK_IF_SHOULD_SELECT_WHOLE_BUCKET>
    static __device__ __forceinline__
    bool find_pivot_in_histogram_16lane(
        SharedMemoryPlanBase &smem,
        const uint32_t *bucket_counter,
        uint32_t topk,
        uint32_t lane_idx) {

        constexpr uint32_t BUCKETS_PER_LANE = 16;
        static_assert(NUM_RECONSTRUCT_BUCKETS == 16 * BUCKETS_PER_LANE);

        alignas(16) uint32_t counts[BUCKETS_PER_LANE];
        uint32_t local_sum = 0;

        // 只有第一个 16-lane row 读桶；仍让整个 wave 执行下面的 DPP。
        if (lane_idx < 16u) {
            #pragma unroll
            for (uint32_t chunk = 0; chunk < 4; ++chunk) {
                ld_shared<4>(
                    counts + chunk * 4,
                    bucket_counter + lane_idx * BUCKETS_PER_LANE + chunk * 4);
            }

            #pragma unroll
            for (uint32_t j = 0; j < BUCKETS_PER_LANE; ++j) {
                local_sum += counts[j];
            }
        }

        uint32_t suffix = ds_wave16_exclusive_suffix_sum(local_sum, lane_idx);
        uint32_t selected_pivot_bucket = 0;
        uint32_t selected_num_should_select = 0;
        bool has_selected_bucket = false;
        bool should_select_whole_bucket = false;

        if (lane_idx < 16u) {
            #pragma unroll
            for (int j = BUCKETS_PER_LANE - 1; j >= 0; --j) {
                const uint32_t suffix_after = suffix;
                suffix += counts[j];

                if (suffix_after < topk && topk <= suffix) {
                    selected_pivot_bucket = lane_idx * BUCKETS_PER_LANE + j;
                    selected_num_should_select = topk - suffix_after;
                    has_selected_bucket = true;

                    if constexpr (CHECK_IF_SHOULD_SELECT_WHOLE_BUCKET) {
                        should_select_whole_bucket = (topk == suffix);
                    }
                }
            }
        }

        has_selected_bucket ? (smem.reconstruct_pivot_bucket = selected_pivot_bucket) : 0;
        has_selected_bucket ? (smem.reconstruct_num_should_select = selected_num_should_select) : 0;

        if constexpr (CHECK_IF_SHOULD_SELECT_WHOLE_BUCKET) {
            return __reduce_or_sync(
                0xFFFFFFFFFFFFFFFFULL,
                static_cast<uint32_t>(should_select_whole_bucket)) != 0;
        }
        return false;
    }

    // Clean every bucket counter using 16-byte shared-memory writes.
    // Need to be called by all threads.
    static __device__ __forceinline__ 
    void clear_reconstruct_histograms(SharedMemoryPlanBase &smem, uint32_t thread_idx) {
        static_assert((2 * NUM_RECONSTRUCT_BUCKET_SLOTS) % 4 == 0);
        __int128_t zero = (__int128_t)0ull;
        for (uint32_t i = thread_idx; i < (2 * NUM_RECONSTRUCT_BUCKET_SLOTS) / 4; i += NUM_THREADS) {
            reinterpret_cast<__int128_t*>(smem.reconstruct_bucket_counter)[i] = zero;
        }
    }

    template<typename ExtraBarInitF>
    static __device__ __forceinline__
    void init_shared_memory(SharedMemoryPlanBase &smem, uint32_t warp_idx, ExtraBarInitF &&init_extra_bar_func) {
        // [GX938-PORT] surviving_topk_pairs is now per-thread registers, not smem, so
        // there is nothing here to pre-pad; each kernel function that declares
        // reg_survivor[] initialises it to PLACEHOLDER_U32 itself.
        static_assert((2 * MAX_TOPK) % NUM_THREADS == 0);

        clear_reconstruct_histograms(smem, threadIdx.x);

        // [GX938-PORT] mbarrier init removed — using __syncthreads() instead.
        // cute::elect_one_sync() replaced by threadIdx.x == 0 check.
        if (warp_idx == 0 && threadIdx.x == 0) {
            init_extra_bar_func();
        }
        __syncthreads();
    }

    static __device__ __forceinline__
    void init_shared_memory(SharedMemoryPlanBase &smem, uint32_t warp_idx) {
        init_shared_memory(smem, warp_idx, [] {});
    }

    // [GX938-PORT] issue_tma_loads_for_round removed — TMA not available on gx938.
    // Replaced by the plain global-memory load below (load_round_from_gmem).

    // [GX938-PORT] Plain global memory load into staging buffer (Route A replacement).
    // All NUM_THREADS threads cooperatively load NUM_ELEMS_PER_ROUND elements
    // from global memory into smem.tma_load_buf[buf_idx].
    // 'base_elem_offset' is the logical visit offset. For long rows the tail
    // comes first, followed by permuted 512-element segments.
    // Out-of-bounds elements are filled with PLACEHOLDER_PAIR values.
    // Fill the invalid (padded) tail segments with PLACEHOLDER (-INF).
    // [GX938-PORT] CHANGE 14: no TMA or mbarrier references found inside this function.
    // ku::ceil and ku::st_shared are provided by plain_utils.cuh. No other changes needed.
    static __device__ __forceinline__ void fill_padded_tail_segments(ValueT *init_buf, uint32_t num_tail_elems) {
        uint32_t tail_covered_by_tma = ku::ceil(num_tail_elems, (uint32_t)NUM_ELEMS_PER_SEG);
        constexpr __int128_t FILLER_128b = ((__int128_t)PLACEHOLDER_B64 << 64) | PLACEHOLDER_B64;
        for (uint32_t i = tail_covered_by_tma + threadIdx.x * NUM_ELEMS_PER_128b; i < NUM_TAIL_ELEMS; i += NUM_THREADS * NUM_ELEMS_PER_128b) {
            ku::st_shared(init_buf + i, FILLER_128b);
        }
    }

    // Stage the final top-k candidates from the survivor buffer into a contiguous smem layout
    // and run the epilogue.
    //
    // When SORT_BY_INDEX is true, each 512-element window is visited as a whole in the permuted
    // order, so the survivors are already sorted inside each window. Only the window groups need
    // to be reordered by their window id
    //
    // Input cannot contain NaN
    template<bool SORT_BY_INDEX>
    static __device__ __forceinline__
    void stage_output_and_epilogue(
        SharedMemoryPlanBase &smem,
        typename EpilogueT::BlockRadixSortTempStorageT &sort_temp_storage,
        const TopkSelectArgs &args,
        uint32_t batch_idx,
        uint32_t end_vocab_idx,
        uint32_t warp_idx,
        uint32_t lane_idx,
        RegSurvStorage<SURV_PER_THREAD> &reg_surv
    ) {
        static_assert(std::is_same_v<ValueT, nv_bfloat16>,
                    "This output path is BF16-only");
        static_assert(!Config::sorted_value,
                    "Value sorting is not implemented in this output path");
        static_assert(MAX_TOPK > 0 &&
                    (MAX_TOPK & (MAX_TOPK - 1)) == 0);
        static_assert(MAX_TOPK % NUM_THREADS == 0);

        // Retain the old signature so existing call sites remain valid.
        (void)sort_temp_storage;
        (void)end_vocab_idx;
        (void)warp_idx;
        (void)lane_idx;

        OutIdxT *result_indices =
            static_cast<OutIdxT *>(args.output_index)
            + static_cast<uint64_t>(batch_idx)
                * args.stride_output_index_batch;

        ValueT *result_values = nullptr;
        if constexpr (Config::return_value) {
            result_values =
                static_cast<ValueT *>(args.output_value)
                + static_cast<uint64_t>(batch_idx)
                    * args.stride_output_value_batch;
        }

        const int32_t output_idx_offset =
            args.output_idx_offset != nullptr
                ? __ldg(args.output_idx_offset + batch_idx)
                : 0;

        // The register layout is:
        // global_slot = threadIdx.x * SURV_PER_THREAD + local_slot.
        const uint32_t thread_base =
            threadIdx.x * SURV_PER_THREAD;

        if constexpr (!SORT_BY_INDEX) {
            // No LDS staging: each thread writes its selected pairs directly.
            #pragma unroll
            for (uint32_t slot = 0; slot < SURV_PER_THREAD; ++slot) {
                const uint32_t output_pos = thread_base + slot;

                if (output_pos < args.topk) {
                    const uint64_t pair =
                        reg_surv.get(slot);
                    const uint32_t index =
                        static_cast<uint32_t>(pair);

                    result_indices[output_pos] =
                        static_cast<OutIdxT>(index)
                        + static_cast<OutIdxT>(output_idx_offset);

                    if constexpr (Config::return_value) {
                        const uint16_t value_bits =
                            static_cast<uint16_t>(pair >> 32);

                        result_values[output_pos] =
                            __ushort_as_bfloat16(value_bits);
                    }
                }
            }
        } else {
            // Selection/reconstruction is finished. All threads must stop
            // using incoming_topk_pairs before it becomes the sorting array.
            __syncthreads();

            if constexpr (USE_REGISTER_MAIN_SCAN) {
                uint32_t *sort_indices = compact_scratch_indices(smem);
                uint16_t *sort_values = compact_scratch_values(smem);

                constexpr uint32_t PAD_INDEX = 0xFFFFFFFFu;
                constexpr uint16_t PAD_VALUE = 0u;

                #pragma unroll
                for (uint32_t slot = 0; slot < SURV_PER_THREAD; ++slot) {
                    const uint32_t pos =
                        thread_base + slot;

                    const uint64_t pair =
                        reg_surv.get(slot);

                    sort_indices[pos] =
                        pos < args.topk
                            ? static_cast<uint32_t>(pair)
                            : PAD_INDEX;

                    sort_values[pos] =
                        pos < args.topk
                            ? static_cast<uint16_t>(pair >> 32)
                            : PAD_VALUE;
                }

                __syncthreads();

                for (uint32_t width = 2; width <= MAX_TOPK; width <<= 1) {
                    for (uint32_t distance = width >> 1; distance > 0; distance >>= 1) {
                        for (uint32_t i = threadIdx.x; i < MAX_TOPK; i += NUM_THREADS) {
                            const uint32_t partner = i ^ distance;

                            if (partner > i) {
                                const uint32_t index_a = sort_indices[i];
                                const uint32_t index_b = sort_indices[partner];
                                const bool ascending = (i & width) == 0;
                                const bool do_swap = ascending ? index_a > index_b : index_a < index_b;
                                if (do_swap) {
                                    const uint16_t value_a = sort_values[i];
                                    const uint16_t value_b = sort_values[partner];

                                    sort_indices[i] = index_b;
                                    sort_indices[partner] = index_a;

                                    sort_values[i] = value_b;
                                    sort_values[partner] = value_a;
                                }
                            }
                        }

                        // Every distance step remains a workgroup synchronization
                        // point.  The custom form removes only the redundant
                        // post-barrier lgkmcnt wait emitted by __syncthreads().
                        sort_block_barrier();
                    }
                }

                for (uint32_t pos = threadIdx.x;
                    pos < args.topk;
                    pos += NUM_THREADS) {
                    const uint32_t index =
                        sort_indices[pos];

                    result_indices[pos] =
                        static_cast<OutIdxT>(index)
                        + static_cast<OutIdxT>(
                            output_idx_offset);

                    if constexpr (Config::return_value) {
                        result_values[pos] =
                            __ushort_as_bfloat16(
                                sort_values[pos]);
                    }
                }
            }
        }
    }

        // Take the appropriate action when we see a NaN (i.e. `trap()` or write 0x3f3f3f3f)
        static __device__ __forceinline__
        void take_action_when_have_nan(const TopkSelectArgs &args, uint32_t batch_idx) {
            if (args.abort_when_nan_found) {
                if (threadIdx.x == 0) {
                    printf("[topk_select] NaN detected. Calling `trap;` which will result in \"unspecified launch failure\"\n");
                }
                __syncthreads();
                ku::trap();
            } else {
                if (threadIdx.x == 0) {
                    *((OutIdxT*)args.output_index + batch_idx * args.stride_output_index_batch) = 0x3F3F3F3F;
                }
            }
        }
    };

    template<typename Config>
    class TopkSelectKernelBF16Base : public TopkSelectKernelBase<Config> {
        using Base = TopkSelectKernelBase<Config>;
    public:
        using ValueT = typename Base::ValueT;
        using OutIdxT = typename Base::OutIdxT;
        // [GX938-PORT] TmaParams removed — gx938 has no TMA.
        using SharedMemoryPlanBase = typename Base::SharedMemoryPlanBase;
        using EpilogueT = typename Base::EpilogueT;
        using Base::NUM_THREADS;
        using Base::NUM_WARPS;
        using Base::MAX_TOPK;
        using Base::NUM_ELEMS_PER_128b;
        using Base::NUM_UINT32_PER_128b;
        using Base::NUM_ELEMS_PER_ROUND;
        using Base::NUM_ELEMS_PER_THREAD_PER_ROUND;
        using Base::ELEMS_PER_THREAD_PER_ROUND_MASK;
        using Base::NUM_128b_PER_THREAD_PER_ROUND;
        using Base::NUM_ELEMS_PER_SEG;
        using Base::NUM_TAIL_ELEMS;
        using Base::NUM_TAIL_SEGS;
        using Base::NUM_ELEMS_IN_INIT_WINDOW;
        using Base::NUM_SEGS_IN_INIT_WINDOW;
        using Base::NUM_INIT_ROUNDS_MAX;
        using Base::NUM_UINT32_IN_INIT_WINDOW_PER_THREAD;
        using Base::NUM_128b_INIT_PER_THREAD;
        using Base::NUM_SEGS_PER_ROUND;
        using Base::NUM_SEGS_PER_ISSUE_WARP;
        using Base::NUM_ISSUE_WARPS;
        using Base::NUM_TMA_LOAD_BUFS;
        using Base::TMA_PREFETCH_DEPTH;
        using Base::RECONSTRUCT_THRESHOLD;
        using Base::PERM_ADD_BASE;
        using Base::PERM_MUL_PRIME;
        using Base::NUM_EXTRA_SLOTS;
        using Base::PLACEHOLDER_PAIR;
        using Base::NUM_RECONSTRUCT_BUCKETS;
        using Base::NUM_RECONSTRUCT_UNITS_MAX;
        // [GX938-PORT] Inherited from TopkSelectKernelBase — the base declares it so that
        // its own member functions (stage_output_and_epilogue) can name it in parameter
        // lists.  The derived class only needs to make the name visible.
        using Base::SURV_PER_THREAD;
        // [GENERALIZE-2048] Now defined in the base class (TopkSelectKernelBase);
        // this just makes the name visible here, same pattern as the other
        // `using Base::...` lines above.
        using Base::USE_REGISTER_MAIN_SCAN;

        static_assert(std::is_same_v<ValueT, nv_bfloat16>);
        static_assert(!Config::sorted_value);
        static constexpr uint32_t NUM_UINT32_RECONSTRUCT_PER_THREAD =
            ((NUM_RECONSTRUCT_UNITS_MAX + NUM_THREADS - 1) / NUM_THREADS) | 1u; // padding
        static_assert(2 * NUM_UINT32_RECONSTRUCT_PER_THREAD <= 256);
        static constexpr uint16_t PLACEHOLDER = 0xff80; // -INF
        static constexpr uint32_t NEG_INF_X2_BITS = 0xFF80FF80u;

        // Histogram pass 1 (MSB radix): for each distorted bf16x2 value, retrieve the upper 8 bits and performs atomicAdd on the bucket counter
        // `num_packed_values` should be guaranteed to be aligned by `NUM_PACKED_VALUES_ALIGNMENT`
        template<uint32_t N, uint32_t NUM_PACKED_VALUES_ALIGNMENT = 1>
        static __device__ __forceinline__
        void histogram_radix_msb(uint32_t *bucket_counter, const nv_bfloat162 (&packed_values)[N], uint32_t num_packed_values) {
            // [GX938-PORT] NVIDIA used PTX red.shared.add.u32 via cast_smem_ptr_to_uint;
            // replaced with HIP atomicAdd to shared memory.
            CUTE_UNROLL
            for (uint32_t i = 0; i < N; i++) {
                if (i % NUM_PACKED_VALUES_ALIGNMENT == 0 && i == num_packed_values) break;
                uint32_t raw = bf16x2_to_u32(packed_values[i]);
                uint32_t distorted;
                distort_x2<uint16_t>((uint16_t*)&distorted, (const uint16_t*)&raw);
                // [GX938-PORT] Extract MSB byte of each bf16 half → bucket index, then atomicAdd.
                uint32_t i0 = (distorted >>  8) & 0xFFu;
                uint32_t i1 = (distorted >> 24) & 0xFFu;
                atomicAdd(&bucket_counter[i0], 1u);
                atomicAdd(&bucket_counter[i1], 1u);
            }
        }

        // Histogram pass 2 (LSB radix refinement): among values whose distorted MSB equals pivot_hi8, retrieve the lower 8 bits and performs atomicAdd on the bucket counter
        // `num_packed_values` should be guaranteed to be aligned by `NUM_PACKED_VALUES_ALIGNMENT`
        // `pivot_hi8` is the highest 8 bit of the DISTORTED pivot
        template<bool USE_CLUSTER_ADDRESSING, uint32_t N, uint32_t NUM_PACKED_VALUES_ALIGNMENT = 1>
        static __device__ __forceinline__
        void histogram_radix_lsb_for_pivot_msb(uint32_t *bucket_counter, uint32_t pivot_hi8, const nv_bfloat162 (&packed_values)[N], uint32_t num_packed_values) {
            // [GX938-PORT] NVIDIA used PTX (prmt.b32, set.eq.s32.bf16x2, lop3.b32,
            // red.shared.add.u32) — all PTX-only; replaced with equivalent C++ below,
            // annotated per instruction.
            bool bucket_negative = pivot_hi8 < 0x80;
            uint32_t orig_pivot_hi8 = bucket_negative ? 0xFF - pivot_hi8 : pivot_hi8 - 0x80;
            uint32_t raw_hi8_x2 = (orig_pivot_hi8 << 16) | orig_pivot_hi8;
            uint32_t low_byte_xor = bucket_negative ? 0xFFFFFFFFu : 0u;
            uint32_t scratch_bucket_idx_x2 = 0x01000100u;    // 2x 256 — sink slot for out-of-bucket elements
            CUTE_UNROLL
            for (uint32_t i = 0; i < N; i++) {
                if (i % NUM_PACKED_VALUES_ALIGNMENT == 0 && i == num_packed_values) break;
                uint32_t raw = bf16x2_to_u32(packed_values[i]);
                // prmt.b32 hi, raw, 0, 0x5341 → extract high bytes of each bf16 half into
                //   bits[7:0] and bits[23:16] of hi (format 0x00HH_00HH).
                uint32_t hi = ((raw >>  8) & 0x00FFu) | (((raw >> 24) & 0x00FFu) << 16);
                // set.eq.s32.bf16x2 sel, hi, raw_hi8_x2 → 0xFFFF per 16-bit half where high bytes match.
                uint32_t sel = 0u;
                if ((hi & 0xFFFFu) == (raw_hi8_x2 & 0xFFFFu)) sel |= 0x0000FFFFu;
                if ((hi >> 16)     == (raw_hi8_x2 >> 16))      sel |= 0xFFFF0000u;
                // lop3 lo = (raw ^ low_byte_xor) & 0x00ff00ff → un-distorted low bytes at [7:0] and [23:16].
                uint32_t lo = (raw ^ low_byte_xor) & 0x00FF00FFu;
                // lop3 t = sel ? lo : scratch_bucket_idx_x2 (per-bit MUX).
                uint32_t t  = (sel & lo) | (~sel & scratch_bucket_idx_x2);
                // Isolate the two 16-bit bucket indices and atomicAdd.
                uint32_t t0 = t & 0xFFFFu;
                uint32_t t1 = t >> 16;
                atomicAdd(&bucket_counter[t0], 1u);
                atomicAdd(&bucket_counter[t1], 1u);
            }
        }

        // Count the number of elements that are 1) > pivot 2) = pivot 3) NaN in the given array
        struct CensusCounts { uint32_t cnt_gt; uint32_t cnt_eq; uint32_t cnt_nan; };
        // `num_packed_values` should be guaranteed to be aligned by `NUM_PACKED_VALUES_ALIGNMENT`
        template<uint32_t N, uint32_t NUM_PACKED_VALUES_ALIGNMENT = 1>
        static __device__ __forceinline__
        CensusCounts get_census_counts(const nv_bfloat162 (&values)[N], uint32_t num_packed_values, uint32_t pivot_value_x2_bits) {
            static_assert(2 * N <= 256);    // Since we're going to use bf16 for accumulation
            // [GX938-PORT] NVIDIA used bf16 SIMD accumulators + PTX set.gt/eq/min.NaN.bf16x2 +
            // add.rn.bf16x2 (PTX-only); replaced with float-promoted scalar C++ below.
            // Static assert guarantees max count ≤ 256, so uint32_t counters are correct.
            uint32_t cnt_gt = 0u, cnt_eq = 0u;
            bool     found_nan = false;
            CUTE_UNROLL
            for (uint32_t i = 0; i < N; i++) {
                if (i % NUM_PACKED_VALUES_ALIGNMENT == 0 && i == num_packed_values) break;
                uint32_t raw = bf16x2_to_u32(values[i]);
                // Keep the census ordering bit-identical to the radix
                // histogram and the later selection pass.  Converting BF16
                // subnormals to float here can be flushed to zero by the
                // target, which makes a tie-heavy input receive a different
                // quota from the one used while writing survivors.
                uint16_t value_bits0 = static_cast<uint16_t>(raw & 0xFFFFu);
                uint16_t value_bits1 = static_cast<uint16_t>(raw >> 16);
                uint16_t pivot_bits0 = static_cast<uint16_t>(pivot_value_x2_bits & 0xFFFFu);
                uint16_t pivot_bits1 = static_cast<uint16_t>(pivot_value_x2_bits >> 16);
                uint16_t distorted0 = distort<uint16_t>(value_bits0);
                uint16_t distorted1 = distort<uint16_t>(value_bits1);
                uint16_t distorted_pivot0 = distort<uint16_t>(pivot_bits0);
                uint16_t distorted_pivot1 = distort<uint16_t>(pivot_bits1);

                cnt_gt += (distorted0 > distorted_pivot0) ? 1u : 0u;
                cnt_gt += (distorted1 > distorted_pivot1) ? 1u : 0u;
                cnt_eq += (distorted0 == distorted_pivot0) ? 1u : 0u;
                cnt_eq += (distorted1 == distorted_pivot1) ? 1u : 0u;

                // BF16 NaN：指数全1且尾数不为0。
                // 使用位判断，避免 -ffast-math 将 fv != fv 优化为恒假。
                bool is_nan0 = (value_bits0 & 0x7FFFu) > 0x7F80u;
                bool is_nan1 = (value_bits1 & 0x7FFFu) > 0x7F80u;
                found_nan |= is_nan0 | is_nan1;
            }
            uint32_t cnt_nan = found_nan ? 1u : 0u;
            return {cnt_gt, cnt_eq, cnt_nan};
        }

        // [GX938-PORT] Scatter pairs to per-thread register slots (was smem-direct writes).
        // Uses warp-shuffle broadcast: each lane that has a pair broadcasts it to the owning lane.
        // Owner of global position 'pos' = pos / SURV_PER_THREAD (thread index within block).

        static __device__ __forceinline__
        void reg_surv_scatter(
            SharedMemoryPlanBase &smem,
            RegSurvStorage<SURV_PER_THREAD> &reg_surv,
            uint32_t start_pos,
            uint32_t count,
            uint64_t const* src_pairs,
            uint32_t valid_count
        ) {
            __syncthreads();
            const uint32_t write_limit = valid_count < MAX_TOPK ? valid_count : MAX_TOPK;
            const uint32_t remaining = start_pos < write_limit ? write_limit - start_pos : 0u;
            const uint32_t write_count = count < remaining ? count : remaining;

            for (uint32_t i = 0; i < write_count; ++i) {
                const uint32_t pos = start_pos + i;
                Base::compact_scratch_store(smem, pos, src_pairs[i]);
            }
            __syncthreads();
            const uint32_t thread_base = threadIdx.x * SURV_PER_THREAD;
            #pragma unroll
            for (uint32_t slot = 0; slot < SURV_PER_THREAD; ++slot) {
                const uint32_t pos = thread_base + slot;
                if (pos < valid_count) {
                    reg_surv.set(slot, Base::compact_scratch_load(smem, pos));
                } else {
                    reg_surv.set(slot, PLACEHOLDER_PAIR);
                }
            }
            __syncthreads();
        }


    // [GX938-PORT] copy_selected_pairs_to_survivor / append_selected_pairs_from_registers
    // (the original PTX-based smem survivor-write helpers) are unused now that survivor
    // pairs live in per-thread registers and go through reg_surv_scatter above instead.

    // Get the pivot via a two-stage histogram and get PivotAndQuota
    // The MSB histogram should be ready and all threads should be able to see it (e.g. via a `__syncthreads()`) before we call the function
    // We don't absorb MSB histogram's logic inside since sometimes we'd like to overlap TMA load and MSB histogram's modification
    struct PivotAndQuota {
        uint32_t pivot_value_x2_bits;
        uint32_t start_pos_in_collector;
        uint32_t eq_quota;
        uint32_t cnt_nan;
    };
    // `num_my` should be guaranteed to be aligned by `NUM_PACKED_VALUES_ALIGNMENT`
    template<bool USE_CLUSTER_ADDRESSING, uint32_t N, uint32_t NUM_PACKED_VALUES_ALIGNMENT = 1>
    static __device__ __forceinline__
    PivotAndQuota compute_pivot_and_quota(uint32_t topk, const nv_bfloat162 (&values)[N],
                                       uint32_t num_values, uint32_t warp_idx, uint32_t lane_idx, SharedMemoryPlanBase &smem) {
        if (warp_idx == 0) {
            Base::template find_pivot_in_histogram_16lane<false>(smem, smem.reconstruct_bucket_counter[0], topk, lane_idx);
        }
        __syncthreads();
        uint32_t pivot_hi8 = smem.reconstruct_pivot_bucket;
        uint32_t num_elem_should_select_in_pivot_bucket = smem.reconstruct_num_should_select;

        histogram_radix_lsb_for_pivot_msb<USE_CLUSTER_ADDRESSING, N, NUM_PACKED_VALUES_ALIGNMENT>(smem.reconstruct_bucket_counter[1], pivot_hi8, values, num_values);
        __syncthreads();


        if (warp_idx == 0) {
            Base::template find_pivot_in_histogram_16lane<false>(smem, smem.reconstruct_bucket_counter[1], num_elem_should_select_in_pivot_bucket, lane_idx);
        }
        __syncthreads();
        uint32_t pivot_lo8 = smem.reconstruct_pivot_bucket;
        uint32_t pivot_distorted = (pivot_hi8 << 8) | pivot_lo8;
        uint16_t pivot_value = un_distort((uint16_t)pivot_distorted);
        uint32_t pivot_value_x2_bits = ((uint32_t)pivot_value << 16) | pivot_value;

        auto census = get_census_counts<N, NUM_PACKED_VALUES_ALIGNMENT>(values, num_values, pivot_value_x2_bits);

        static_assert(NUM_WARPS <= NUM_RECONSTRUCT_BUCKETS);
        auto eqgt = Base::compute_equal_quota_and_prefix(census.cnt_gt, census.cnt_eq, topk, warp_idx, lane_idx, smem.reconstruct_bucket_counter[0]);
        return {pivot_value_x2_bits, eqgt.start_pos_in_collector, eqgt.eq_quota, census.cnt_nan};
    }

    // Main part of the normal kernel and phase A of the cluster kernel.
    // The input is divided into:
    //  - a "perm" prefix [0, num_perm_segs * NUM_ELEMS_PER_SEG), visited in pseudo-random order;
    //  - a "tail" suffix [num_perm_segs * NUM_ELEMS_PER_SEG, end_vocab_idx), visited sequentially.
    // The init phase loads the tail plus the first perm segments into one init window, selects
    // the initial top-k from it, then the main loop continues over the remaining perm segments.
    //
    // Returns the number of real selected pairs in the final survivor buffer; this is normally
    // `topk`, but can be smaller in a cluster CTA whose local range has fewer real elements.
    template<bool USE_CLUSTER_ADDRESSING, typename IsWarpActiveF>
    static __device__ __forceinline__
    uint32_t scan_segs(SharedMemoryPlanBase &smem,
                       // [GX938-PORT] tma_params removed; scan_segs now takes row_base from args.
                       const ValueT* __restrict__ row_base,  // pointer to start of this batch row in global mem
                       uint32_t batch_idx, uint32_t end_vocab_idx, uint32_t topk,
                       uint32_t warp_idx, uint32_t lane_idx,
                       uint32_t num_perm_segs,
                       uint32_t local_start_seg_idx,
                       uint32_t num_local_perm_segs,
                       uint32_t num_local_tail_elems_padded,
                       uint32_t num_local_tail_elems,
                       bool &have_nan,
                       RegSurvStorage<SURV_PER_THREAD> &reg_surv,  // [GX938-PORT] per-thread register survivor arrays [2][SURV_PER_THREAD]
                       IsWarpActiveF &&is_warp_active_f) {
        uint32_t num_local_elems_padded = num_local_tail_elems_padded + num_local_perm_segs * NUM_ELEMS_PER_SEG;
        // MAX_TOPK and B only coincide on the 2048 tier;
        // the main-loop work covers [MAX_TOPK, num_local_elems_padded).
        uint32_t num_main_elems_remaining = num_local_elems_padded > MAX_TOPK ? num_local_elems_padded - MAX_TOPK : 0u;
        uint32_t num_main_rounds = ku::ceil_div(num_main_elems_remaining, (uint32_t)NUM_ELEMS_PER_ROUND);

        // Permutation generation arguments
        uint32_t perm_len = max(num_perm_segs, 1u);
        uint32_t perm_mul = PERM_MUL_PRIME % perm_len;

        // Permutation state
        // [GX938-PORT] TMA permutation state and issue_tma_copy lambdas removed — TMA is not
        // available on gx938; replaced by the load_round_from_gmem calls below with __syncthreads().

        uint32_t threshold_x2_bits = NEG_INF_X2_BITS;
        uint32_t num_incomers = 0;
        uint32_t num_survivors = 0;

        // Init phase
        if constexpr (USE_REGISTER_MAIN_SCAN) {
            // All valid rows reaching scan_segs have end_vocab_idx > topk.
            // With the 2048 path's linear visit order, the first round holds
            // at least topk real values.  Seed the survivor registers directly
            // and let reconstruct(0) establish the first exact pivot.
            if (num_local_elems_padded != 0) {
                alignas(16) ValueT seed_values[SURV_PER_THREAD];
                const uint32_t base = threadIdx.x * SURV_PER_THREAD;
                if (base + SURV_PER_THREAD <= end_vocab_idx) {
                    if constexpr (SURV_PER_THREAD == 16){
                        KU_LDG_128(row_base + base, seed_values); //4096 tier:32B.
                        KU_LDG_128(row_base + base + 8, seed_values + 8);
                    }else if constexpr (SURV_PER_THREAD == 8){
                        KU_LDG_128(row_base + base, seed_values); //2048 tier.
                    }else if constexpr (SURV_PER_THREAD == 4){
                        *reinterpret_cast<float2*>(seed_values) = *reinterpret_cast<const float2*>(row_base + base); //1024 tier.
                    }else if constexpr (SURV_PER_THREAD == 2){
                        *reinterpret_cast<float*>(seed_values) = *reinterpret_cast<const float*>(row_base + base); //512 tier.
                    }  
                } else {
                    #pragma unroll
                    for (uint32_t slot = 0; slot < SURV_PER_THREAD; ++slot) {
                        seed_values[slot] = base + slot < end_vocab_idx
                            ? row_base[base + slot]
                            : __ushort_as_bfloat16(PLACEHOLDER);
                    }
                }
                #pragma unroll
                for (uint32_t slot = 0; slot < SURV_PER_THREAD; ++slot) {
                    uint16_t bits;
                    __builtin_memcpy(&bits, &seed_values[slot], sizeof(bits));
                    reg_surv.set(slot, uint64_t(base + slot) | (uint64_t(bits) << 32));
                }
                num_survivors = topk;
            }
        }
        __syncthreads();

        // In the 2048 tier, each wave owns 512 candidate slots.  A round adds
        // at most 512 candidates per wave; reconstruct before the next round
        // whenever its register pool has grown beyond 512.
        uint64_t reg_incoming[16];
        uint32_t wave_incoming_len = 0;
        uint32_t lane_incoming_len = 0;
        bool register_seed_pending = USE_REGISTER_MAIN_SCAN;
        static_assert(NUM_THREADS == 256 && NUM_WARPS == 4);
        static_assert(NUM_ELEMS_PER_THREAD_PER_ROUND == 8);

        // Re-select the top-k elements from the smem.surviving_topk_pairs[survivor_buf_idx][:num_survivors] + smem.incoming_topk_pairs[:num_incomers],
        // Write the selected pairs into the other survivor buffer, and return the new pivot
        auto reconstruct = [&](uint32_t cur_extra_len) -> uint32_t {
            uint32_t tid = threadIdx.x;
            Base::clear_reconstruct_histograms(smem, tid);

            uint32_t padded_extra_len = ku::ceil(cur_extra_len, 2u);    // Since we process elements in pairs (uint32_t)
            // The histogram clear above must complete across the whole block
            // before any wave starts its atomic histogram updates.
            __syncthreads();

            // units [0, MAX_TOPK/2): the current survivor buffer
            // The rest: incomers
            uint32_t num_uint32 = (MAX_TOPK + padded_extra_len) / 2;
            uint32_t num_uint32_per_thread = ku::ceil_div(num_uint32, (uint32_t)NUM_THREADS) | 1u;   // force odd => bank-conflict-free smem gathers
            uint32_t unit_base = tid * num_uint32_per_thread;
            uint32_t num_my_units = unit_base < num_uint32 ? min(num_uint32_per_thread, num_uint32 - unit_base) : 0u;
            const uint32_t survivor_base = tid * SURV_PER_THREAD;
            const uint32_t valid_survivor_pairs = register_seed_pending
                ? SURV_PER_THREAD
                : (survivor_base < topk
                    ? min(SURV_PER_THREAD, topk - survivor_base) : 0u);
            const uint32_t survivor_units = (valid_survivor_pairs + 1) / 2;
            const uint32_t incoming_units = (lane_incoming_len + 1) / 2;
            {
                // The instantiated register layout is sized for MAX_TOPK, but
                // runtime topk may be smaller (for example 1231 on the 2048
                // instance).  Only this thread's prefix of the survivor array
                // is valid; the remaining seed/old slots must not enter the
                // histogram or tie quota.
                const uint32_t valid_pairs = lane_incoming_len;
                num_my_units = (valid_survivor_pairs + 1) / 2
                    + (valid_pairs + 1) / 2;
            }

            auto pack_pair_words = [](uint64_t a, uint64_t b, uint32_t words[4]) {
                words[0] = static_cast<uint32_t>(a);
                words[1] = static_cast<uint32_t>(a >> 32);
                words[2] = static_cast<uint32_t>(b);
                words[3] = static_cast<uint32_t>(b >> 32);
            };
            auto load_survivor_words = [&](uint32_t slot, uint32_t words[4]) {
                const uint64_t a = reg_surv.get(2 * slot);
                const uint64_t b = 2 * slot + 1 < valid_survivor_pairs
                    ? reg_surv.get(2 * slot + 1) : PLACEHOLDER_PAIR;
                pack_pair_words(a, b, words);
            };
            auto load_incoming_words = [&](uint32_t slot, uint32_t words[4]) {
                // Both indices become constants after the incoming loop is unrolled.
                const uint64_t a = reg_incoming[2 * slot];
                const uint64_t b = 2 * slot + 1 < lane_incoming_len
                    ? reg_incoming[2 * slot + 1] : PLACEHOLDER_PAIR;
                pack_pair_words(a, b, words);
            };

            nv_bfloat162 values[NUM_UINT32_RECONSTRUCT_PER_THREAD];
            auto store_pair_value = [&](uint32_t m, const uint32_t pair2[4]) {
                values[m] = u32_to_bf16x2((pair2[1] & 0x0000FFFFu) | ((pair2[3] & 0x0000FFFFu) << 16));
            };
            CUTE_UNROLL
            for (uint32_t m = 0; m < (SURV_PER_THREAD + 1) / 2; m++) {
                if (m < survivor_units) {
                    uint32_t pair2[4];
                    load_survivor_words(m, pair2);
                    store_pair_value(m, pair2);
                }
            }
            if constexpr (MAX_TOPK == 4096) {
                // Keep the incoming segment, but use a runtime loop in this tier.
                #pragma unroll 1
                for (uint32_t slot = 0; slot < incoming_units; ++slot) {
                    uint32_t pair2[4];
                    load_incoming_words(slot, pair2);
                    store_pair_value(survivor_units + slot, pair2);
                }
            } else {
                CUTE_UNROLL
                for (uint32_t slot = 0; slot < 8; slot++) {
                    if (slot < incoming_units) {
                        uint32_t pair2[4];
                        load_incoming_words(slot, pair2);
                        store_pair_value(survivor_units + slot, pair2);
                    }
                }
            }

            histogram_radix_msb(smem.reconstruct_bucket_counter[0], values, num_my_units);
            __syncthreads();

            auto [pivot_value_x2_bits, out_prefix, eq_quota, cnt_nan] = 
                compute_pivot_and_quota<USE_CLUSTER_ADDRESSING>(topk, values, num_my_units, warp_idx, lane_idx, smem);
            // Every NaN that the main loop collected is part of the buffer this census just walked (the hit
            // test is `.gtu`, so NaN always becomes an incomer).
            have_nan |= cnt_nan != 0;

            { // write back
                uint64_t local_selected[2 * NUM_UINT32_RECONSTRUCT_PER_THREAD];
                uint32_t local_count = 0;
                uint32_t local_eq_quota = eq_quota;
                auto select_pair = [&](uint32_t m, const uint32_t pair_words[4]) {
                    // Determine if this pair is selected (GT or EQ with quota)
                    uint32_t raw = bf16x2_to_u32(values[m]);
                    uint32_t distorted_raw; distort_x2<uint16_t>((uint16_t*)&distorted_raw, (const uint16_t*)&raw);
                    // pair0: {pair_words[0]=idx0, pair_words[1]=val0}, pair1: {pair_words[2]=idx1, pair_words[3]=val1}
                    // For each of the two packed bf16 values, check gt/eq against pivot
                    uint16_t v0 = (uint16_t)(raw & 0xFFFF);
                    uint16_t v1 = (uint16_t)(raw >> 16);
                    uint16_t piv = (uint16_t)(pivot_value_x2_bits & 0xFFFF);
                    // distorted comparison: gtu means gt in distorted space
                    const uint16_t dv0 = distort<uint16_t>(v0);
                    const uint16_t dv1 = distort<uint16_t>(v1);
                    const uint16_t dpiv = distort<uint16_t>(piv);
                    bool gt0 = dv0 > dpiv, eq0 = dv0 == dpiv;
                    bool gt1 = dv1 > dpiv, eq1 = dv1 == dpiv;
                    bool sel0 = gt0 || (eq0 && local_eq_quota > 0);
                    if (sel0 && eq0) local_eq_quota--;
                    bool sel1 = gt1 || (eq1 && local_eq_quota > 0);
                    if (sel1 && eq1) local_eq_quota--;
                    sel0 ? (local_selected[local_count++] = ((uint64_t)pair_words[1] << 32) | pair_words[0]) : 0;
                    sel1 ? (local_selected[local_count++] = ((uint64_t)pair_words[3] << 32) | pair_words[2]) : 0;
                };
                CUTE_UNROLL
                for (uint32_t m = 0; m < (SURV_PER_THREAD + 1) / 2; m++) {
                    if (m < survivor_units) {
                        uint32_t pair_words[4];
                        load_survivor_words(m, pair_words);
                        select_pair(m, pair_words);
                    }
                }
                if constexpr (MAX_TOPK == 4096) {
                    #pragma unroll 1
                    for (uint32_t slot = 0; slot < incoming_units; ++slot) {
                        uint32_t pair_words[4];
                        load_incoming_words(slot, pair_words);
                        select_pair(survivor_units + slot, pair_words);
                    }
                } else {
                    CUTE_UNROLL
                    for (uint32_t slot = 0; slot < 8; slot++) {
                        if (slot < incoming_units) {
                            uint32_t pair_words[4];
                            load_incoming_words(slot, pair_words);
                            select_pair(survivor_units + slot, pair_words);
                        }
                    }
                }
                reg_surv_scatter(smem, reg_surv, out_prefix, local_count, local_selected, topk);
            }
            __syncthreads();

            return pivot_value_x2_bits;
        };

        if constexpr (USE_REGISTER_MAIN_SCAN) {
            if (num_local_elems_padded != 0) {
                threshold_x2_bits = reconstruct(0);
                register_seed_pending = false;
            }
        }

        // Reconstruct only when the incoming buffer reaches its normal threshold.
        // This keeps the existing selection rule while reducing histogram, LDS, and
        // barrier work on long rows; short rows already follow this same path.
        uint32_t reconstruct_trigger = RECONSTRUCT_THRESHOLD;

        using RoundBits = unsigned __int128;
        static_assert(sizeof(ValueT) == 2);
        static_assert(NUM_ELEMS_PER_THREAD_PER_ROUND == 8);
        static_assert(NUM_ELEMS_PER_THREAD_PER_ROUND == NUM_ELEMS_PER_128b);

        auto elem_off_for_round = [&](uint32_t round_idx) -> uint32_t {
            const uint32_t main_elem_offset = MAX_TOPK + round_idx * NUM_ELEMS_PER_ROUND;
            const uint32_t logical_off =
                main_elem_offset + threadIdx.x * NUM_ELEMS_PER_THREAD_PER_ROUND;
            uint32_t elem_off = logical_off;
            if (num_perm_segs != 0) {
                if (logical_off < num_local_tail_elems_padded) {
                    elem_off = num_perm_segs * NUM_ELEMS_PER_SEG + logical_off;
                } else {
                    const uint32_t perm_logical = logical_off - num_local_tail_elems_padded;
                    const uint32_t seg = Base::get_permuted_seg_idx(
                        perm_logical / NUM_ELEMS_PER_SEG, num_perm_segs, perm_mul);
                    elem_off = seg * NUM_ELEMS_PER_SEG + perm_logical % NUM_ELEMS_PER_SEG;
                }
            }
            return elem_off;
        };

        auto make_distorted_threshold = [&]() -> uint32_t {
            uint32_t distorted_threshold;
            asm volatile(
                "v_lshlrev_b32_e32 %0, 16, %1\n\t"
                "v_ashrrev_i32_e32 %0, 31, %0\n\t"
                "v_or_b32_e32 %0, 0x8000, %0\n\t"
                "v_xor_b32_e32 %0, %1, %0\n\t"
                "v_and_b32_e32 %0, 0xffff, %0\n\t"
                : "=&v"(distorted_threshold)
                : "v"(threshold_x2_bits));
            return distorted_threshold;
        };

        auto process_round = [&](uint32_t round_idx, bool is_warp_active, uint32_t direct_elem_base, const RoundBits& round_bits, uint32_t distorted_threshold){
            // One bit per element of this thread's slice, in element order.
            // Hits are rare, so appending through the set bits of this mask is faster than testing + storing every element again.
            static_assert(NUM_ELEMS_PER_THREAD_PER_ROUND <= 32);        // hit_mask is a uint32_t
            static_assert(NUM_ELEMS_PER_THREAD_PER_ROUND % 4 == 0);     // the loop below packs 4 elements per nibble
            uint32_t hit_mask = 0;
            if (is_warp_active) {
                // The 128-bit round value is held in registers after the load.
                // [GX938-PORT] ORIGINAL PTX: set.gtu.s32.bf16x2 + prmt.b32 + dp4a.s32.s32 + mad.lo.u32
                // Build hit mask: bit k=1 if element j+k exceeds the threshold (NaN counts as hit).
                // Loop decrements from high to low so MSB nibbles are inserted first.
                CUTE_UNROLL
                for (int32_t j = NUM_ELEMS_PER_THREAD_PER_ROUND - 4; j >= 0; j -= 4) {
                    uint32_t r0 = static_cast<uint32_t>(round_bits >> (16u * j));
                    uint32_t r1 = static_cast<uint32_t>(round_bits >> (16u * (j + 2)));

                    uint16_t value_bits0 = static_cast<uint16_t>(r0 & 0xFFFFu);
                    uint16_t value_bits1 = static_cast<uint16_t>(r0 >> 16);
                    uint16_t value_bits2 = static_cast<uint16_t>(r1 & 0xFFFFu);
                    uint16_t value_bits3 = static_cast<uint16_t>(r1 >> 16);

                    // Use the same BF16 total ordering as histogram and
                    // reconstruction.  A float conversion may flush BF16
                    // subnormals to zero on this target, which would drop
                    // valid candidates from a narrow-range input.
                    bool hit0 = ((value_bits0 & 0x7FFFu) > 0x7F80u) ||
                        (distort<uint16_t>(value_bits0) > distorted_threshold);
                    bool hit1 = ((value_bits1 & 0x7FFFu) > 0x7F80u) ||
                        (distort<uint16_t>(value_bits1) > distorted_threshold);
                    bool hit2 = ((value_bits2 & 0x7FFFu) > 0x7F80u) ||
                        (distort<uint16_t>(value_bits2) > distorted_threshold);
                    bool hit3 = ((value_bits3 & 0x7FFFu) > 0x7F80u) ||
                        (distort<uint16_t>(value_bits3) > distorted_threshold);

                    uint32_t nib = (hit0 ? 1u : 0u)
                                 | (hit1 ? 2u : 0u)
                                 | (hit2 ? 4u : 0u)
                                 | (hit3 ? 8u : 0u);
                    hit_mask = hit_mask * 16u + nib;
                }
            }
            uint32_t num_new_incomers = __popc(hit_mask);

            // [GX938-PORT] Warp mask 0xFFFFFFFF → 0xFFFFFFFFFFFFFFFFULL for wave64.
            // uint32_t warp_total_hits = __reduce_add_sync(0xFFFFFFFFFFFFFFFFULL, num_new_incomers);
            static_assert(NUM_ELEMS_PER_THREAD_PER_ROUND ==8 );
            uint32_t warp_total_hits = 0;
            #pragma unroll
            for(uint32_t bit = 0; bit<4; ++bit){
                uint64_t lanes = __ballot(((num_new_incomers >>bit) & 1u) != 0u);
                warp_total_hits += static_cast<uint32_t>(__builtin_popcountll(lanes)) <<bit;
            }

            if (lane_idx == 0) {
                smem.round_hit_counts[warp_idx] = warp_total_hits;
            }
            // The read-only prefetch may be outstanding; publishing round_hit_counts in LDS
            // requires waiting for LDS writes, so lgkmcnt alone is sufficient here.
            __builtin_amdgcn_sched_barrier(0);
            asm volatile(
                "s_waitcnt lgkmcnt(0)\n\t"
                "s_barrier\n\t"
                :
                :
                : "memory"
            );
            __builtin_amdgcn_sched_barrier(0);

            // [GX938-PORT] wave64: NUM_WARPS <= 64 (was <= 32 for wave32).
            static_assert(NUM_WARPS <= 64);
            uint32_t stored_warp_hits = lane_idx < NUM_WARPS ? smem.round_hit_counts[lane_idx] : 0u;
            // [GX938-PORT] Warp mask 0xFFFFFFFF → 0xFFFFFFFFFFFFFFFFULL for wave64.
            uint32_t num_total_hits_in_this_round = ds_wave_reduce_first_n_add_broadcast<NUM_WARPS>(stored_warp_hits);

            uint32_t seg_elem_base = direct_elem_base;

            uint32_t first_hit_e = hit_mask != 0 ? __ffs(hit_mask) - 1u : 0u;
            uint32_t first_hit_val = 0;
            if (is_warp_active && warp_total_hits != 0) {
                // Keep first-hit extraction before the prefix scan.
                uint16_t tmp = 0;
                CUTE_UNROLL
                for (uint32_t e = 0; e < NUM_ELEMS_PER_THREAD_PER_ROUND; ++e) {
                    if (first_hit_e == e) {
                        tmp = static_cast<uint16_t>(round_bits >> (16u * e));
                    }
                }
                first_hit_val = (uint32_t)tmp;
            }

            // Lane prefix via one ballot per bit of the (<= 16) hit count: the ballots are independent,
            // so this is much shorter on the critical path than a 5-step shuffle scan.
            static_assert(NUM_ELEMS_PER_THREAD_PER_ROUND < 32);     // one ballot per bit of num_new_incomers
            uint32_t lane_prefix = 0;
            CUTE_UNROLL
            for (uint32_t k = 0; k < 5; ++k) {
                // [GX938-PORT] __ballot_sync(mask, pred) → __ballot(pred) (HIP has no mask arg).
                // wave64 returns a 64-bit ballot mask, so the lane mask must be 64-bit too.
                uint64_t bit = __ballot((num_new_incomers >> k) & 1u) & ((1ull << lane_idx) - 1ull);
                lane_prefix += (uint32_t)__builtin_popcountll(bit) << k;
            }

            {
                // Keep the incoming pool directly in each lane's 16 registers.
                // A lane-local overflow is published through one LDS flag per
                // wave; all waves reconstruct before appending this round.
                // This avoids staging a dense round in the 512-pair LDS slice,
                // which is insufficient when a narrow-value round produces
                // more than 512 hits in one wave.
                const uint64_t overflow_mask = __ballot(
                    lane_incoming_len + num_new_incomers > 16u);
                if (lane_idx == 0) {
                    smem.pool_overflow_flags[warp_idx] = overflow_mask != 0 ? 1u : 0u;
                }
                __builtin_amdgcn_sched_barrier(0);
                asm volatile(
                    "s_waitcnt lgkmcnt(0)\n\t"
                    "s_barrier\n\t"
                    : : : "memory");
                __builtin_amdgcn_sched_barrier(0);
                uint32_t local_overflow_flag = lane_idx <NUM_WARPS ? smem.pool_overflow_flags[lane_idx] : 0u;
                uint32_t incoming_overflow = __ballot(local_overflow_flag  != 0u) != 0u;
                if (incoming_overflow != 0) {
                    threshold_x2_bits = reconstruct(num_incomers);
                    num_incomers = 0;
                    wave_incoming_len = 0;
                    lane_incoming_len = 0;
                }
            }

            if (is_warp_active && warp_total_hits != 0) {
                // [GX938-PORT] ORIGINAL: cast_smem_ptr_to_uint + PTX st.shared.v2.u32 + ld.shared.u16.
                // Replaced with direct C++ pointer writes/reads to smem.incoming_topk_pairs (uint64_t[]).
                // Pair format: lower 32 bits = element index, upper 32 bits = value word (uint16 zero-extended).
                uint32_t written = 0u;
                if (hit_mask != 0) {
                    const uint64_t pair = (uint64_t)(seg_elem_base + first_hit_e) |
                        ((uint64_t)first_hit_val << 32);
                    reg_incoming[lane_incoming_len + written] = pair;
                    written++;
                }

                uint32_t mask = hit_mask & (hit_mask - 1u);
                const uint64_t waves_with_more_hits = __ballot(mask != 0u);
                if (waves_with_more_hits != 0u) {
                    CUTE_UNROLL
                    for (uint32_t e = 0; e < NUM_ELEMS_PER_THREAD_PER_ROUND; ++e) {
                        if ((mask & (1u << e)) != 0u) {
                            const uint16_t val_tmp = static_cast<uint16_t>(round_bits >> (16u * e));

                            const uint64_t pair = (uint64_t)(seg_elem_base + e) |
                                ((uint64_t)val_tmp << 32);
                            reg_incoming[lane_incoming_len + written] = pair;
                            written++;
                        }
                    }
                }
            }
            wave_incoming_len += warp_total_hits;
            lane_incoming_len += num_new_incomers;

            num_incomers += num_total_hits_in_this_round;
            if (lane_idx == 0) {
                smem.pool_full_flags[warp_idx] = lane_incoming_len >= 16u;
            }
            // The next input may already be prefetched, but no wave may advance its pool
            // processing before all waves publish and read pool_full_flags.
            __builtin_amdgcn_sched_barrier(0);
            asm volatile(
                "s_waitcnt lgkmcnt(0)\n\t"
                "s_barrier\n\t"
                :
                :
                : "memory"
            );
            __builtin_amdgcn_sched_barrier(0);

            uint32_t local_pool_full_flag = lane_idx < NUM_WARPS ? smem.pool_full_flags[lane_idx] : 0u;
            uint32_t wave_pool_full = __ballot(local_pool_full_flag != 0u) != 0u;

            // On long rows the init window is a tiny fraction of the row, so its pivot stays far above the
            // row's true one and the append rate (hence the store path) stays high for the whole scan:
            // reconstruct early to tighten the pivot. Short rows would pay more for the reconstruct than
            // the extra appends cost, so they keep the plain threshold.
            if ((num_incomers >= reconstruct_trigger || wave_pool_full != 0) &&
                round_idx + 1 < num_main_rounds) {
                threshold_x2_bits = reconstruct(num_incomers);
                num_incomers = 0;
                wave_incoming_len = 0;
                lane_incoming_len = 0;
            }
        };

        auto issue_full = [&](RoundBits& dst, uint32_t round_idx) {
            const uint32_t elem_off = elem_off_for_round(round_idx);
            const uint64_t addr = reinterpret_cast<uint64_t>(row_base + elem_off);
            asm volatile(
                "global_load_dwordx4 %0, %1, off\n\t"
                : "=&v"(dst)
                : "v"(addr));
        };

        auto wait_full = [&](RoundBits& bits) {
            asm volatile("s_waitcnt vmcnt(0)\n\t" : "+v"(bits));
        };

        if (num_perm_segs == 0) {
            // Every thread owns a complete eight-element slice in these rounds.
            const uint32_t full_rounds = end_vocab_idx > MAX_TOPK
                ? min(num_main_rounds,
                      (end_vocab_idx - MAX_TOPK) / NUM_ELEMS_PER_ROUND)
                : 0u;
            RoundBits bits_even = 0;
            RoundBits bits_odd = 0;

            if (full_rounds != 0) {
                issue_full(bits_even, 0);
            }

            uint32_t r = 0;
            for (; r + 1 < full_rounds; r += 2) {
                const uint32_t threshold_even = make_distorted_threshold();
                wait_full(bits_even);
                issue_full(bits_odd, r + 1);
                process_round(r, true, elem_off_for_round(r), bits_even, threshold_even);

                const uint32_t threshold_odd = make_distorted_threshold();
                wait_full(bits_odd);
                if (r + 2 < full_rounds) {
                    issue_full(bits_even, r + 2);
                }
                process_round(r + 1, true, elem_off_for_round(r + 1),
                              bits_odd, threshold_odd);
            }

            if (r < full_rounds) {
                const uint32_t threshold_even = make_distorted_threshold();
                wait_full(bits_even);
                process_round(r, true, elem_off_for_round(r),
                              bits_even, threshold_even);
            }

            // The padded final round may have inactive waves or fewer than eight values.
            for (uint32_t round_idx = full_rounds;
                 round_idx < num_main_rounds; ++round_idx) {
                const bool is_warp_active = is_warp_active_f(round_idx);
                RoundBits round_bits = 0;
                uint32_t direct_elem_base = 0;
                uint32_t distorted_threshold = 0;

                if (is_warp_active) {
                    const uint32_t elem_off = elem_off_for_round(round_idx);
                    direct_elem_base = elem_off;
                    const bool full = elem_off <= end_vocab_idx &&
                        end_vocab_idx - elem_off >= NUM_ELEMS_PER_128b;

                    if (full) {
                        const uint64_t addr =
                            reinterpret_cast<uint64_t>(row_base + elem_off);
                        asm volatile(
                            "global_load_dwordx4 %0, %1, off\n\t"
                            : "=&v"(round_bits)
                            : "v"(addr));
                    }

                    distorted_threshold = make_distorted_threshold();
                    if (full) {
                        wait_full(round_bits);
                    } else {
                        #pragma unroll
                        for (uint32_t k = 0; k < NUM_ELEMS_PER_128b; ++k) {
                            const uint32_t e = elem_off + k;
                            const ValueT value = e < end_vocab_idx
                                ? row_base[e]
                                : __ushort_as_bfloat16(
                                      static_cast<uint16_t>(Base::PLACEHOLDER_U32));
                            uint16_t bits;
                            __builtin_memcpy(&bits, &value, sizeof(bits));
                            round_bits |= static_cast<RoundBits>(bits) << (16u * k);
                        }
                    }
                }

                process_round(round_idx, is_warp_active, direct_elem_base,
                              round_bits, distorted_threshold);
            }
        } else {
            // Preserve the existing prefetch path for permuted scans.
            RoundBits prefetched_round_bits = 0;
            uint32_t prefetched_elem_off = 0;
            bool prefetched_full = false;

            for (uint32_t round_idx = 0; round_idx < num_main_rounds; ++round_idx) {
                const bool is_warp_active = is_warp_active_f(round_idx);
                RoundBits round_bits = 0;
                uint32_t distorted_threshold = 0;
                uint32_t direct_elem_base = 0;

                if (is_warp_active) {
                    const uint32_t elem_off = prefetched_full
                        ? prefetched_elem_off : elem_off_for_round(round_idx);
                    direct_elem_base = elem_off;
                    const bool full = elem_off <= end_vocab_idx &&
                        end_vocab_idx - elem_off >= NUM_ELEMS_PER_128b;

                    if (!prefetched_full && full) {
                        const uint64_t addr =
                            reinterpret_cast<uint64_t>(row_base + elem_off);
                        asm volatile(
                            "global_load_dwordx4 %0, %1, off\n\t"
                            : "=&v"(round_bits)
                            : "v"(addr));
                    }

                    distorted_threshold = make_distorted_threshold();
                    if (prefetched_full) {
                        wait_full(prefetched_round_bits);
                        round_bits = prefetched_round_bits;
                    } else if (full) {
                        wait_full(round_bits);
                    } else {
                        #pragma unroll
                        for (uint32_t k = 0; k < NUM_ELEMS_PER_128b; ++k) {
                            const uint32_t e = elem_off + k;
                            const ValueT value = e < end_vocab_idx
                                ? row_base[e]
                                : __ushort_as_bfloat16(
                                      static_cast<uint16_t>(Base::PLACEHOLDER_U32));
                            uint16_t bits;
                            __builtin_memcpy(&bits, &value, sizeof(bits));
                            round_bits |= static_cast<RoundBits>(bits) << (16u * k);
                        }
                    }
                }

                prefetched_full = false;
                if (round_idx + 1 < num_main_rounds &&
                    is_warp_active_f(round_idx + 1)) {
                    const uint32_t next_elem_off = elem_off_for_round(round_idx + 1);
                    if (next_elem_off <= end_vocab_idx &&
                        end_vocab_idx - next_elem_off >= NUM_ELEMS_PER_128b) {
                        const uint64_t next_addr =
                            reinterpret_cast<uint64_t>(row_base + next_elem_off);
                        asm volatile(
                            "global_load_dwordx4 %0, %1, off\n\t"
                            : "=&v"(prefetched_round_bits)
                            : "v"(next_addr));
                        prefetched_elem_off = next_elem_off;
                        prefetched_full = true;
                    }
                }

                process_round(round_idx, is_warp_active, direct_elem_base,
                              round_bits, distorted_threshold);
            }
        }

        if (num_incomers > 0) {
            reconstruct(num_incomers);
            num_incomers = 0;
        }

        return num_survivors;
    }
};

} // namespace topk_select_common
