#pragma once

#include <cstdint>
// [GX938-PORT] cuda_bf16.h → plain_utils.cuh (defines nv_bfloat16/nv_bfloat162 via hip_bfloat16.h)
// #include <cuda_bf16.h>  // ORIGINAL
#include "plain_utils.cuh"

namespace topk_select_common {

__device__ __forceinline__
uint32_t bf16x2_to_u32(const nv_bfloat162 &v) {
    static_assert(sizeof(nv_bfloat162) == sizeof(uint32_t));
    uint32_t u;
    __builtin_memcpy(&u, &v, sizeof(u));
    return u;
}

__device__ __forceinline__
nv_bfloat162 u32_to_bf16x2(uint32_t u) {
    static_assert(sizeof(nv_bfloat162) == sizeof(uint32_t));
    nv_bfloat162 v;
    __builtin_memcpy(&v, &u, sizeof(v));
    return v;
}

// Distort and un-distort: Map IEEE 754 floating-point total order to unsigned integer order.
// IEEE 754 bit representation (sign-magnitude with biased exponent and mantissa) does not
// preserve value order when interpreted as unsigned integer, and distort() fixes this:
//   - For positive values (sign bit = 0): flip only the sign bit, mapping all positives to [0x80..., 0xFF...]
//   - For negative values (sign bit = 1): flip all bits (~), inverting the magnitude order so that
//     more negative (smaller value) => smaller uint
// After distortion, all negatives (0x00... ~ 0x7F...) < all positives (0x80... ~ 0xFF...) in
// unsigned integer comparison, which matches the floating-point total order.
//
// un_distort() is the exact inverse: flips the sign bit back for positives, flips all bits back for negatives.
template<typename UIntValueT>
__device__ __forceinline__
UIntValueT distort(const UIntValueT &x) {
    static_assert(sizeof(UIntValueT) == 2 || sizeof(UIntValueT) == 4);
    if constexpr (sizeof(UIntValueT) == 2) {
        UIntValueT mask = (x&0x8000) ? 0xFFFF : 0x8000;
        return x ^ mask;
    } else {
        // [GX938-PORT] lop3.b32 is CUDA-only PTX, not available on HIP/gx938.
        // Commented out original PTX; replaced with equivalent C++.
        // ORIGINAL:
        // uint32_t t, d;
        // asm ("shr.s32 %0, %2, 31;\n"
        //      "lop3.b32 %1, %2, %0, 0x80000000, 0x1e;\n"
        //      : "=r"(t), "=r"(d)
        //      : "r"((uint32_t)x));
        // return (UIntValueT)d;
        //
        // Equivalent: mask = (x >> 31) | 0x80000000; result = x ^ mask.
        // For positive x (sign bit 0): t=0, result = x ^ 0x80000000 (flip sign bit).
        // For negative x (sign bit 1): t=0xFFFFFFFF, result = x ^ 0xFFFFFFFF = ~x.
        uint32_t t = (uint32_t)((int32_t)(uint32_t)x >> 31);
        return (UIntValueT)((uint32_t)x ^ (t | 0x80000000u));
    }
}

// A SIMD-like version of `distort`, which uses more efficient instructions for calculation
template<typename UIntValueT>
__device__ __forceinline__
void distort_x2(UIntValueT result[2], const UIntValueT input[2]) {
    static_assert(sizeof(UIntValueT) == 2 || sizeof(UIntValueT) == 4);
    if constexpr (sizeof(UIntValueT) == 2) {
        // [GX938-PORT] ORIGINAL PTX (prmt.b32 is NVIDIA PTX, not valid GCN asm):
        // asm volatile (
        //     "{"
        //     ".reg .u32 mask;"
        //     "prmt.b32 mask, %1, 0, 0xbb99;" // mask[0:16] will be 0xFF if cur_value_packed[0]'s MSB is 1, 0x00 otherwise
        //     "or.b32 mask, mask, 0x80008000;"
        //     "xor.b32 %0, mask, %1;"
        //     "}"
        //     : "=r"(*(uint32_t*)(result))
        //     : "r"(*(uint32_t*)(input))
        // );
        // [GX938-PORT] C++ equivalent — exact same logic as above:
        //   prmt 0xbb99 sign-extends bytes 1 and 3 of input:
        //     mask[15:0]  = (sign_bit_of_lower_bf16 ? 0xFFFF : 0x0000)
        //     mask[31:16] = (sign_bit_of_upper_bf16 ? 0xFFFF : 0x0000)
        //   then OR with 0x80008000 to always set both sign bits,
        //   then XOR to distort (positive: flip sign bit; negative: flip all bits).
        uint32_t raw32 = *(const uint32_t*)(input);
        uint32_t sign0 = (raw32 >> 15) & 1u;  // sign bit of lower bf16
        uint32_t sign1 = (raw32 >> 31) & 1u;  // sign bit of upper bf16
        uint32_t mask  = (sign0 ? 0x0000FFFFu : 0u)
                       | (sign1 ? 0xFFFF0000u : 0u)
                       | 0x80008000u;
        *(uint32_t*)(result) = raw32 ^ mask;
    } else {
        // [GX938-PORT] fp32 distort_x2 falls back to scalar distort() calls.
        // On HIP/gx938 this path is unused (bf16-only port), but kept as reference.
        // ORIGINAL (identical logic, no PTX used here):
        // result[0] = distort(input[0]);
        // result[1] = distort(input[1]);
        result[0] = distort(input[0]);
        result[1] = distort(input[1]);
    }
}

template<typename UIntValueT>
__device__ __forceinline__
UIntValueT un_distort(const UIntValueT &x) {
    static_assert(sizeof(UIntValueT) == 2 || sizeof(UIntValueT) == 4);
    if constexpr (sizeof(UIntValueT) == 2) {
        UIntValueT mask = (x&0x8000) ? 0x8000 : 0xFFFF;
        return x ^ mask;
    } else {
        // [GX938-PORT] lop3.b32 is CUDA-only PTX, not available on HIP/gx938.
        // Commented out original PTX; replaced with equivalent C++.
        // ORIGINAL:
        // uint32_t t, d;
        // asm ("shr.s32 %0, %2, 31;\n"
        //      "lop3.b32 %1, %2, %0, 0x80000000, 0x4b;\n"
        //      : "=r"(t), "=r"(d)
        //      : "r"((uint32_t)x));
        // return (UIntValueT)d;
        //
        // Equivalent: mask = ~(x >> 31) | 0x80000000; result = x ^ mask.
        // For distorted positive (sign bit 1 after distort): t=0xFFFFFFFF, ~t=0, mask=0x80000000 → flip sign bit back.
        // For distorted negative (sign bit 0 after distort): t=0, ~t=0xFFFFFFFF, mask=0xFFFFFFFF → flip all bits back.
        uint32_t t = (uint32_t)((int32_t)(uint32_t)x >> 31);
        return (UIntValueT)((uint32_t)x ^ (~t | 0x80000000u));
    }
}

} // namespace topk_select_common
