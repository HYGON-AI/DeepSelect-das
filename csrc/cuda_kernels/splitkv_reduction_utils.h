/******************************************************************************
 * Copyright (c) 2026, Chang Liu
 ******************************************************************************/
#pragma once
#include "numeric_types.h"
#include "splitkv.h"
#include "utils.h"
using namespace flash;


namespace paged_attention {

template<typename T>
__forceinline__ __device__ T __shfl_via_lane(T x, const int lane_idx) {
    // broadcast value from lane_idx to all lanes, which is different from xor-shuffle
    int index = lane_idx << 2;
    int res = __builtin_amdgcn_ds_bpermute(index, *(int*)&x);
    return *(T*)&res;
}


__forceinline__ __device__ float __readlane_via_lane(float x, const int lane_idx) {
    union {
        float f32;
        int i32;
    } src = {x}, dst;
    dst.i32 = __builtin_amdgcn_readlane(src.i32, lane_idx);
    return dst.f32;
}


template<int lane_mask, typename T>
__forceinline__ __device__ T __shfl_swap(T x) {
    int result;
    if constexpr (lane_mask == 16) {
        result = __builtin_amdgcn_ds_swizzle(*(int*)&x, 0x401F);
    } else if constexpr (lane_mask == 8) {
        result = __builtin_amdgcn_ds_swizzle(*(int*)&x, 0x201F);
    } else if constexpr (lane_mask == 4) {
        result = __builtin_amdgcn_ds_swizzle(*(int*)&x, 0x101F);
    } else if constexpr (lane_mask == 2) {
        result = __builtin_amdgcn_ds_swizzle(*(int*)&x, 0x081F);
    } else if constexpr (lane_mask == 1) {
        result = __builtin_amdgcn_ds_swizzle(*(int*)&x, 0x041F);
    }
    return *(T*)&result;
}

template<int laneMask>
__forceinline__ __device__ float dpp_swap(float x) {
    union {
        float f32;
        int i32;
    } src = {x}, dst;
    if constexpr (laneMask == 8) {
        dst.i32 = __builtin_amdgcn_update_dpp(src.i32, src.i32, 0x118, 0xf, 0xc, false);
        dst.i32 = __builtin_amdgcn_update_dpp(dst.i32, src.i32, 0x108, 0xf, 0x3, false);
    } else if constexpr (laneMask == 4) {
        dst.i32 = __builtin_amdgcn_update_dpp(src.i32, src.i32, 0x114, 0xf, 0xa, false);
        dst.i32 = __builtin_amdgcn_update_dpp(dst.i32, src.i32, 0x104, 0xf, 0x5, false);
    } else if constexpr (laneMask == 2) {
        dst.i32 = __builtin_amdgcn_update_dpp(src.i32, src.i32, 0x04e, 0xf, 0xf, false);
    } else {
        static_assert(laneMask == 1, "unsupported DPP lane mask");
        dst.i32 = __builtin_amdgcn_update_dpp(src.i32, src.i32, 0x0b1, 0xf, 0xf, false);
    }
    return dst.f32;
}

template<int laneMask>
__forceinline__ __device__ float dpp_sum_asm(float x) {
    float result;
    if constexpr (laneMask == 8) {
        result = x;
        asm volatile(
            "v_add_f32 %0, %1, %1 row_shr:8 row_mask:0xf bank_mask:0xc\n\t"
            "v_add_f32 %0, %1, %1 row_shl:8 row_mask:0xf bank_mask:0x3\n\t"
            : "+&v"(result): "v"(x));
    } else if constexpr (laneMask == 4) {
        result = x;
        asm volatile(
            "v_add_f32 %0, %1, %1 row_shr:4 row_mask:0xf bank_mask:0xa\n\t"
            "v_add_f32 %0, %1, %1 row_shl:4 row_mask:0xf bank_mask:0x5\n\t"
            : "+&v"(result): "v"(x));
    } else if constexpr (laneMask == 2) {
        asm volatile(
            "v_add_f32 %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
            : "=&v"(result): "v"(x));
    } else {
        static_assert(laneMask == 1, "unsupported DPP lane mask");
        asm volatile(
            "v_add_f32 %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            : "=&v"(result): "v"(x));
    }
    return result;
}

template<int laneMask>
__forceinline__ __device__ float dpp_max_asm(float x) {
    float result;
    if constexpr (laneMask == 8) {
        result = x;
        asm volatile(
            "v_max_f32 %0, %1, %1 row_shr:8 row_mask:0xf bank_mask:0xc\n\t"
            "v_max_f32 %0, %1, %1 row_shl:8 row_mask:0xf bank_mask:0x3\n\t"
            : "+&v"(result): "v"(x));
    } else if constexpr (laneMask == 4) {
        result = x;
        asm volatile(
            "v_max_f32 %0, %1, %1 row_shr:4 row_mask:0xf bank_mask:0xa\n\t"
            "v_max_f32 %0, %1, %1 row_shl:4 row_mask:0xf bank_mask:0x5\n\t"
            : "+&v"(result): "v"(x));
    } else if constexpr (laneMask == 2) {
        asm volatile(
            "v_max_f32 %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
            : "=&v"(result): "v"(x));
    } else {
        static_assert(laneMask == 1, "unsupported DPP lane mask");
        asm volatile(
            "v_max_f32 %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            : "=&v"(result): "v"(x));
    }
    return result;
}

__forceinline__ __device__ float wait_before_dpp(float x) {
    // GFX9 needs two wait states before a freshly written VGPR is consumed
    // through a DPP cross-lane source. s_nop 1 supplies those two cycles.
    asm volatile("s_nop 1\n\t" : "+v"(x));
    return x;
}

template<int initRange, bool useAsm=false>
__forceinline__ __device__ float descending_binary_shfl_sum_dpp(float x) {
    if constexpr (initRange >= 64) x = x + __shfl_xor_tmp(x, 32);
    if constexpr (initRange >= 32) x = x + __shfl_swap<16>(x);
    if constexpr (useAsm) {
        if constexpr (initRange >= 16) x = dpp_sum_asm<8>(wait_before_dpp(x));
        if constexpr (initRange >= 8)  x = dpp_sum_asm<4>(wait_before_dpp(x));
        if constexpr (initRange >= 4)  x = dpp_sum_asm<2>(wait_before_dpp(x));
        if constexpr (initRange >= 2)  x = dpp_sum_asm<1>(wait_before_dpp(x));
    } else {
#if 0 // for unsupported archs
        if constexpr (initRange >= 16) x = x + dpp_swap<8>(x);
        if constexpr (initRange >= 8)  x = x + __shfl_swap<4>(x);
        if constexpr (initRange >= 4)  x = x + __shfl_swap<2>(x);
        if constexpr (initRange >= 2)  x = x + __shfl_swap<1>(x);
#else
        if constexpr (initRange >= 16) x = x + dpp_swap<8>(x);
        if constexpr (initRange >= 8)  x = x + dpp_swap<4>(x);
        if constexpr (initRange >= 4)  x = x + dpp_swap<2>(x);
        if constexpr (initRange >= 2)  x = x + dpp_swap<1>(x);
#endif
    }
    return x;
}

template<int initRange, bool useAsm=false>
__forceinline__ __device__ float descending_binary_shfl_max_dpp(float x) {
    if constexpr (initRange >= 64) x = max(x, __shfl_xor_tmp(x, 32));
    if constexpr (initRange >= 32) x = max(x, __shfl_swap<16>(x));
    if constexpr (useAsm) {
        if constexpr (initRange >= 16) x = dpp_max_asm<8>(wait_before_dpp(x));
        if constexpr (initRange >= 8)  x = dpp_max_asm<4>(wait_before_dpp(x));
        if constexpr (initRange >= 4)  x = dpp_max_asm<2>(wait_before_dpp(x));
        if constexpr (initRange >= 2)  x = dpp_max_asm<1>(wait_before_dpp(x));
    } else {
#if 0 // for unsupported archs
        if constexpr (initRange >= 16) x = max(x, __shfl_swap<8>(x));
        if constexpr (initRange >= 8)  x = max(x, __shfl_swap<4>(x));
        if constexpr (initRange >= 4)  x = max(x, __shfl_swap<2>(x));
        if constexpr (initRange >= 2)  x = max(x, __shfl_swap<1>(x));
#else
        if constexpr (initRange >= 16) x = max(x, dpp_swap<8>(x));
        if constexpr (initRange >= 8)  x = max(x, dpp_swap<4>(x));
        if constexpr (initRange >= 4)  x = max(x, dpp_swap<2>(x));
        if constexpr (initRange >= 2)  x = max(x, dpp_swap<1>(x));
#endif
    }
    return x;
}


template<int initRange, bool opType, typename T>
__forceinline__ __device__ T descending_binary_shfl(T x) {
    if constexpr (opType == 0/*max*/) {
        if constexpr (true) {
            if constexpr (initRange >= 64) x = max(x, __shfl_xor_tmp(x, 32));
            if constexpr (initRange >= 32) x = max(x, __shfl_swap<16>(x));
            if constexpr (initRange >= 16) x = max(x, __shfl_swap<8>(x));
            if constexpr (initRange >= 8)  x = max(x, __shfl_swap<4>(x));
            if constexpr (initRange >= 4)  x = max(x, __shfl_swap<2>(x));
            if constexpr (initRange >= 2)  x = max(x, __shfl_swap<1>(x));
        } else {
            // default path
            #pragma unroll
            for (int step = initRange >> 1; step > 0; step = (step >> 1)) {
                auto shfl_res = __shfl_xor_tmp(x, step);
                x = max(x, shfl_res);
            }
        }
    } else if constexpr (opType == 1/*sum*/) {
        if constexpr (true) {
            if constexpr (initRange >= 64) x = x + __shfl_xor_tmp(x, 32);
            if constexpr (initRange >= 32) x = x + __shfl_swap<16>(x);
            if constexpr (initRange >= 16) x = x + __shfl_swap<8>(x);
            if constexpr (initRange >= 8)  x = x + __shfl_swap<4>(x);
            if constexpr (initRange >= 4)  x = x + __shfl_swap<2>(x);
            if constexpr (initRange >= 2)  x = x + __shfl_swap<1>(x);
        } else {
            // default path
            #pragma unroll
            for (int step = initRange >> 1; step > 0; step = (step >> 1)) {
                auto shfl_res = __shfl_xor_tmp(x, step);
                x = x + shfl_res;
            }
        }
    }
    return x;
}

template<bool useAsm=false>
__forceinline__ __device__ void init_ds_max_f32(float* max_lds, const int lane) {
    if constexpr (useAsm) {
        int max_lds_base = reinterpret_cast<size_t>(max_lds + lane);
        asm volatile("ds_write_b32 %0, %1\n"
            :: "v"(max_lds_base), "v"(0xFF800000)
            :);
    } else {
        max_lds[lane] = -INFINITY;
    }
}

__forceinline__ __device__ float wave_ds_max_f32(float* max_lds, float x) {
    __builtin_amdgcn_ds_fmaxf((__attribute__((address_space(3))) float *)max_lds, x, 0, 0, false);
    return *max_lds;
}

} // namespace paged_attention
