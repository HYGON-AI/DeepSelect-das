#pragma once

#include <cstdint>

// ============================================================
// utils.cuh — warp-level prefix / suffix sums
// [GX938-PORT] Wave32 → Wave64
// Original used 5-step Hillis-Steele (offsets 1,2,4,8,16) with CUDA PTX
// `shfl.sync.up.b32` / `shfl.sync.down.b32` and a 32-bit lane mask 0xffffffff.
//
// gx938 (Hygon HCU) has wavefront size = 64 threads.
// Changes:
//   1. Loop runs 6 steps: offsets 1,2,4,8,16,32.
//   2. PTX replaced by HIP C++ intrinsics __shfl_up / __shfl_down with width=64.
//   3. Explicit guard (lane_idx >= offset) for up-shuffle, because on gx938
//      out-of-range __shfl_up returns 0 (not self), so we must not add it.
//   4. Explicit guard (lane_idx + offset < 64) for down-shuffle, same reason.
// ============================================================

// ---- ORIGINAL wave32 implementation (commented out) ----
// [GX938-PORT] The PTX below uses shfl.sync.up.b32 with mask 0xffffffff,
// which covers only 32 lanes.  Keeping it as reference.
//
// template<typename T>
// __device__ __forceinline__ T warp_level_inclusive_prefix_sum(T x, uint32_t lane_idx) {
//     static_assert(sizeof(T) == 4);
//     #pragma unroll
//     for (uint32_t i = 1; i <= 16; i <<= 1) {
//         asm volatile (
//             "{\n"
//             ".reg .pred p;\n"
//             ".reg .b32 t;\n"
//             "shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff;\n"
//             "@p add.u32 %0, %0, t;\n"
//             "}\n"
//             : "+r"(x)
//             : "r"(i)
//         );
//     }
//     return x;
// }

// ---- NEW wave64 implementation ----
template<typename T>
__device__ __forceinline__ T warp_level_inclusive_prefix_sum(T x, uint32_t lane_idx) {
    static_assert(sizeof(T) == 4);
    // [GX938-PORT] 6 steps for wave64 (was 5 for wave32)
    #pragma unroll
    for (uint32_t i = 1; i <= 32; i <<= 1) {
        T t = __shfl_up(x, i, 64);
        // [GX938-PORT] gx938 __shfl_up returns 0 (not self) when lane < offset.
        // Guard explicitly: only accumulate if the source lane is valid.
        if (lane_idx >= i) x += t;
    }
    return x;
}

template<typename T>
__device__ __forceinline__ T warp_level_exclusive_prefix_sum(T x, uint32_t lane_idx) {
    T inclusive = warp_level_inclusive_prefix_sum(x, lane_idx);
    return inclusive - x;
}

// ---- ORIGINAL wave32 suffix sum (commented out) ----
// [GX938-PORT] Same reasoning as above; shfl.sync.down.b32 with 5 steps.
//
// template<typename T>
// __device__ __forceinline__ T warp_level_inclusive_suffix_sum(T x, uint32_t lane_idx) {
//     static_assert(sizeof(T) == 4);
//     #pragma unroll
//     for (uint32_t i = 1; i <= 16; i <<= 1) {
//         asm volatile (
//             "{\n"
//             ".reg .pred p;\n"
//             ".reg .b32 t;\n"
//             "shfl.sync.down.b32 t|p, %0, %1, 31, 0xffffffff;\n"
//             "@p add.u32 %0, %0, t;\n"
//             "}\n"
//             : "+r"(x)
//             : "r"(i)
//         );
//     }
//     return x;
// }
//new 16lane suffix_sum
template<int OFFSET>
__device__ __forceinline__
uint32_t ds_suffix16_step(uint32_t x, uint32_t lane_idx) {
    static_assert(OFFSET == 1 || OFFSET == 2 || OFFSET == 4 || OFFSET == 8);
    uint32_t other = static_cast<uint32_t>( __builtin_amdgcn_update_dpp(0, static_cast<int>(x), 0x100 + OFFSET, 0xf, 0xf, false));
    return ((lane_idx & 15u) + OFFSET < 16u) ? x + other : x;
}

__device__ __forceinline__
uint32_t ds_wave16_exclusive_suffix_sum(uint32_t x, uint32_t lane_idx) {
    uint32_t original = x;
    x = ds_suffix16_step<1>(x, lane_idx);
    x = ds_suffix16_step<2>(x, lane_idx);
    x = ds_suffix16_step<4>(x, lane_idx);
    x = ds_suffix16_step<8>(x, lane_idx);
    return x - original;
}


// ---- NEW wave64 suffix sum ----
template<typename T>
__device__ __forceinline__ T warp_level_inclusive_suffix_sum(T x, uint32_t lane_idx) {
    static_assert(sizeof(T) == 4);
    // [GX938-PORT] 6 steps for wave64 (was 5 for wave32)
    #pragma unroll
    for (uint32_t i = 1; i <= 32; i <<= 1) {
        T t = __shfl_down(x, i, 64);
        // [GX938-PORT] gx938 __shfl_down returns 0 when lane + offset >= 64.
        if (lane_idx + i < 64u) x += t;
    }
    return x;
}

template<typename T>
__device__ __forceinline__ T warp_level_exclusive_suffix_sum(T x, uint32_t lane_idx) {
    T inclusive = warp_level_inclusive_suffix_sum(x, lane_idx);
    return inclusive - x;
}
