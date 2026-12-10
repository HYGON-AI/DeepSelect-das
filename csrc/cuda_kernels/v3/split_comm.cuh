#pragma once

#include "cuda_kernels/plain_utils.cuh"
#include "cuda_kernels/v3/split_topk.h"

namespace topk_select_bf16_split {

constexpr uint32_t HIGH_HISTOGRAM = 0;
constexpr uint32_t LOW_HISTOGRAM = 256;
constexpr uint32_t GREATER_COUNTS = 512;
constexpr uint32_t EQUAL_COUNTS = GREATER_COUNTS + MAX_PARTS;
constexpr uint32_t HIGH_PIVOT = EQUAL_COUNTS + MAX_PARTS;
constexpr uint32_t RESIDUAL_RANK = HIGH_PIVOT + 1;
constexpr uint32_t FINAL_PIVOT = HIGH_PIVOT + 2;
constexpr uint32_t SHARED_THRESHOLD = HIGH_PIVOT + 3;
constexpr uint32_t NAN_FOUND = HIGH_PIVOT + 4;
constexpr uint32_t BARRIER_COUNTERS = HIGH_PIVOT + 5;
static_assert(BARRIER_COUNTERS + 6 <= ROW_WORDS);
static_assert(16 * ROW_WORDS * sizeof(uint32_t) <= 64 * 1024);

template<bool USE_GDS>
struct Communication {
    uint32_t* global;
    uint32_t row;

    __device__ __forceinline__ uint32_t load(uint32_t slot) const {
        if constexpr (USE_GDS) {
            uint32_t saved_descriptor;
            uint32_t result;
            const uint32_t address = (row * ROW_WORDS + slot) * sizeof(uint32_t);
            asm volatile(
                "s_mov_b32 %0, m0\n\t"
                "s_mov_b32 m0, 0xffff\n\t"
                "s_nop 0\n\t"
                "ds_read_b32 %1, %2 gds\n\t"
                "s_waitcnt lgkmcnt(0) expcnt(0)\n\t"
                "s_mov_b32 m0, %0"
                : "=&s"(saved_descriptor), "=&v"(result)
                : "v"(address) : "memory");
            return result;
        } else {
            return __hip_atomic_load(global + row * ROW_WORDS + slot,
                                     __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    __device__ __forceinline__ void store(uint32_t slot, uint32_t value) const {
        if constexpr (USE_GDS) {
            uint32_t saved_descriptor;
            const uint32_t address = (row * ROW_WORDS + slot) * sizeof(uint32_t);
            asm volatile(
                "s_mov_b32 %0, m0\n\t"
                "s_mov_b32 m0, 0xffff\n\t"
                "s_nop 0\n\t"
                "ds_write_b32 %1, %2 gds\n\t"
                "s_waitcnt lgkmcnt(0) expcnt(0)\n\t"
                "s_mov_b32 m0, %0"
                : "=&s"(saved_descriptor)
                : "v"(address), "v"(value) : "memory");
        } else {
            __hip_atomic_store(global + row * ROW_WORDS + slot, value,
                               __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    __device__ __forceinline__ uint32_t add(uint32_t slot, uint32_t value) const {
        if constexpr (USE_GDS) {
            uint32_t saved_descriptor;
            uint32_t previous;
            const uint32_t address = (row * ROW_WORDS + slot) * sizeof(uint32_t);
            asm volatile(
                "s_mov_b32 %0, m0\n\t"
                "s_mov_b32 m0, 0xffff\n\t"
                "s_nop 0\n\t"
                "ds_add_rtn_u32 %1, %2, %3 gds\n\t"
                "s_waitcnt lgkmcnt(0) expcnt(0)\n\t"
                "s_mov_b32 m0, %0"
                : "=&s"(saved_descriptor), "=&v"(previous)
                : "v"(address), "v"(value) : "memory");
            return previous;
        } else {
            return __hip_atomic_fetch_add(global + row * ROW_WORDS + slot, value,
                                          __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    __device__ __forceinline__ void raise_threshold(uint32_t value) const {
        if constexpr (USE_GDS) {
            uint32_t saved_descriptor;
            uint32_t previous;
            const uint32_t address = (row * ROW_WORDS + SHARED_THRESHOLD) * sizeof(uint32_t);
            asm volatile(
                "s_mov_b32 %0, m0\n\t"
                "s_mov_b32 m0, 0xffff\n\t"
                "s_nop 0\n\t"
                "ds_max_rtn_u32 %1, %2, %3 gds\n\t"
                "s_waitcnt lgkmcnt(0) expcnt(0)\n\t"
                "s_mov_b32 m0, %0"
                : "=&s"(saved_descriptor), "=&v"(previous)
                : "v"(address), "v"(value) : "memory");
        } else {
            __hip_atomic_fetch_max(global + row * ROW_WORDS + SHARED_THRESHOLD, value,
                                   __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    __device__ __forceinline__ void barrier(uint32_t phase, uint32_t parts) const {
        if constexpr (!USE_GDS)
            __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            add(BARRIER_COUNTERS + phase, 1);
            while (load(BARRIER_COUNTERS + phase) != parts)
                __builtin_amdgcn_s_sleep(1);
        }
        __syncthreads();
    }
};

template<bool USE_GDS>
struct SharedScanThreshold {
    Communication<USE_GDS> communication;
    uint32_t cutoff = 0;

    __device__ __forceinline__ void publish(uint32_t key) {
        if (threadIdx.x == 0)
            communication.raise_threshold(key);
        uint32_t observed = 0;
        if (threadIdx.x % 64 == 0)
            observed = communication.load(SHARED_THRESHOLD);
        cutoff = max(cutoff, max(key, __shfl(observed, 0, 64)));
    }

    __device__ __forceinline__ uint32_t filter(uint32_t local_threshold) const {
        return max(local_threshold, cutoff == 0 ? 0u : cutoff - 1);
    }
};

}
