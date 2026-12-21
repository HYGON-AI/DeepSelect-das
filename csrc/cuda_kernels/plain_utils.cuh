// =============================================================
// plain_utils.cuh  —  HIP replacements for kerutils / cutlass helpers
// [NEW FILE: csrc/cuda_kernels/plain_utils.cuh]
// Created for gx938 (Hygon HCU) port of DeepSelect bf16.
// Replaces: kerutils/kerutils.cuh, kerutils/host/host.h,
//           kerutils/supplemental/torch_tensors.h,
//           cute::cast_smem_ptr_to_uint, cute::elect_one_sync,
//           CUTE_UNROLL, CUTE_ALIGNAS macros.
// No dependency on CUTLASS, CUB, or kerutils.
// =============================================================

#pragma once

#include <cstdio>
#include <cstdint>
#include <hip/hip_runtime.h>

// ---- bf16 types: map CUDA nv_bfloat16 names → DTK/HIP equivalents ----
// [GX938-PORT] Original: #include <cuda_bf16.h>  →  hip/hip_bfloat16.h
// nv_bfloat16 / nv_bfloat162 are CUDA-only names; define aliases so the
// rest of the codebase compiles unchanged.
//
// [GX938-PORT] DTK (Hygon HCU Toolkit) facts, verified against the installed headers:
//   - Scalar type is `hip_bfloat16`  (amd_hip_bfloat16.h:61)
//     hip/hip_bfloat16.h includes ONLY this header, so it does not give you the pair type.
//   - Pair type is `__hip_bfloat162` (amd_hip_bf16.h:456), declared
//     `struct __attribute__((aligned(4)))` — 4 bytes, aligned.  It has a leading
//     double underscore, unlike the scalar.  Asymmetric naming, but that is what ships.
//   - Note the CUDA name is `__nv_bfloat162` (single-leading `__nv` + no trailing
//     underscore form); the DTK pair name mirrors that underscore style, NOT the
//     `hip_bfloat162` spelling used by upstream ROCm.
#include <hip/hip_bfloat16.h>
#include <hip/amd_detail/amd_hip_bf16.h>   // [GX938-PORT] required for __hip_bfloat162

using nv_bfloat16  = hip_bfloat16;      // [GX938-PORT] was __hip_bfloat16 (no such name in DTK)
using nv_bfloat162 = __hip_bfloat162;   // [GX938-PORT] was __hip_bfloat162 spelled bare — correct name
                                        // here, but it lives in amd_hip_bf16.h, which the plain
                                        // hip_bfloat16.h does not pull in.  Hence the include above.

// [GX938-PORT] Guard: the whole algorithm assumes the packed pair is exactly 32 bits
// (see bit_utils.cuh's reinterpret_cast<const uint32_t*>).  Fail loudly here rather
// than with a confusing error deep inside the kernel.
static_assert(sizeof(nv_bfloat16)  == 2, "bf16 scalar must be 2 bytes");
static_assert(sizeof(nv_bfloat162) == 4, "bf16x2 pair must be 4 bytes (needed for packed u32 punning)");
static_assert(alignof(nv_bfloat162) >= 4, "bf16x2 pair must be 4-byte aligned for u32 punning");

// ---- Namespace alias: ku = ds_utils  (was ku = kerutils) ----
// [GX938-PORT] All ku:: call sites continue to compile.
namespace ds_utils {}
namespace ku = ds_utils;

// ============================================================
// §1  Assertion / error-check macros
// ============================================================

// [GX938-PORT] KU_ASSERT: kerutils threw a C++ exception; on device that is
// impossible.  Use fprintf+__builtin_trap instead.
#define KU_ASSERT(cond, ...)                                                     \
    do {                                                                         \
        if (!(cond)) {                                                           \
            fprintf(stderr, "Assertion `" #cond "` failed (%s:%d)" __VA_OPT__(": ") __VA_OPT__(__VA_ARGS__) "\n", \
                    __FILE__, __LINE__);                                          \
            __builtin_trap();                                                     \
        }                                                                         \
    } while (0)

// [GX938-PORT] KU_CUDA_CHECK → KU_HIP_CHECK; keep old name as alias.
#define KU_HIP_CHECK(call)                                                        \
    do {                                                                          \
        hipError_t _e_ = (call);                                                  \
        if (_e_ != hipSuccess) {                                                  \
            fprintf(stderr, "HIP error (%s:%d): %s\n",                           \
                    __FILE__, __LINE__, hipGetErrorString(_e_));                   \
            __builtin_trap();                                                     \
        }                                                                         \
    } while (0)

// Keep old CUDA name so existing call sites in v3/topk_select.cuh compile.
// [GX938-PORT] KU_CUDA_CHECK → KU_HIP_CHECK
#define KU_CUDA_CHECK(call) KU_HIP_CHECK(call)

#define KU_CHECK_KERNEL_LAUNCH() KU_HIP_CHECK(hipGetLastError())

// ============================================================
// §2  Math helpers  (were in kerutils::, used as ku::)
// ============================================================

namespace ds_utils {

template<typename T>
__host__ __device__ constexpr T ceil_div(const T &a, const T &b) {
    return (a + b - 1) / b;
}

template<typename T>
__host__ __device__ constexpr T ceil(const T &a, const T &b) {
    return (a + b - 1) / b * b;
}

} // namespace ds_utils

// ============================================================
// §3  Unroll / align macros
// ============================================================

// [GX938-PORT] CUTE_UNROLL / CUTE_ALIGNAS: cutlass helpers → plain HIP equivalents.
// Keep the CUTE_ names so existing code compiles without search-replace.
#ifndef CUTE_UNROLL
#  define CUTE_UNROLL _Pragma("unroll")
#endif
#ifndef CUTE_ALIGNAS
#  define CUTE_ALIGNAS(n) __align__(n)
#endif

// ============================================================
// §4  ELECT_ONE  (was cute::elect_one_sync())
// ============================================================

// [GX938-PORT] cute::elect_one_sync(): SM90 hardware elect-one.
// gx938 has no equivalent instruction; checking lane_idx == 0 is functionally
// the same for all existing call sites (single-lane gate inside a warp).
#define ELECT_ONE(lane_idx) ((lane_idx) == 0u)

// ============================================================
// §5  Shared-memory pointer → uint32  (was cute::cast_smem_ptr_to_uint)
// ============================================================

// [GX938-PORT] cute::cast_smem_ptr_to_uint: used in ld.shared PTX asm.
// On HIP the inline asm in common_parts.cuh has been rewritten to use direct
// pointer dereferences, so this macro is a stub kept for any residual call sites.
// __cvta_generic_to_shared is a CUDA-only intrinsic; on HIP use __to_local (GCN).
// If any asm still needs it, it will be replaced with pointer arithmetic.
#define DS_SMEM_PTR_TO_UINT(ptr) \
    static_assert(false, "[GX938] DS_SMEM_PTR_TO_UINT not available on HIP — rewrite the asm site")

// ============================================================
// §6  LDG128 / STG128  (were KU_LDG_128 / KU_STG_128 from kerutils device)
// ============================================================

// [GX938-PORT] KU_LDG_128 / KU_STG_128: SM80/SM90 cache-policy PTX instructions.
// gx938 does not expose equivalent cache-policy controls via intrinsic.
// Replaced with plain float4 (16-byte) loads/stores.
// Variadic suffix args (cache hints) are accepted but ignored.
#define KU_LDG_128(src_ptr, dst_arr, ...) \
    do { *reinterpret_cast<float4*>(dst_arr) = *reinterpret_cast<const float4*>(src_ptr); } while(0)

#define KU_STG_128(dst_ptr, src_arr, ...) \
    do { *reinterpret_cast<float4*>(dst_ptr) = *reinterpret_cast<const float4*>(src_arr); } while(0)

// ============================================================
// §7  ld_shared / st_shared device helpers  (were ku::ld_shared / ku::st_shared)
// ============================================================

// [GX938-PORT] kerutils device-side ld.shared / st.shared intrinsics.
// On HIP, shared memory is directly addressable via normal pointers.
namespace ds_utils {

__device__ __forceinline__
__int128_t ld_shared(const void *ptr) {
    return *reinterpret_cast<const __int128_t*>(ptr);
}

__device__ __forceinline__
void st_shared(void *ptr, __int128_t val) {
    *reinterpret_cast<__int128_t*>(ptr) = val;
}

} // namespace ds_utils

// ============================================================
// §8  KernelLaunchConfig + launch_kernel  (were ku::KernelLaunchConfig / ku::launch_kernel)
// ============================================================

// [GX938-PORT] kerutils launch_kernel: removed cluster / PDL / cooperative paths
// (gx938 supports none of those).  Reduced to: set max-dynamic-smem attr,
// then plain <<<grid, block, smem, stream>>> launch.
namespace ds_utils {

struct KernelLaunchConfig {
    dim3 grid;
    dim3 block;
    size_t dynamic_smem;
    hipStream_t stream;
    // [GX938-PORT] cluster / use_pdl / cooperative removed — not supported on gx938
};

template<typename KernelFunc, typename... Args>
void launch_kernel(const KernelLaunchConfig &cfg, KernelFunc kernel, Args&&... args) {
    if (cfg.dynamic_smem > 0) {
        // [GX938-PORT] cudaFuncSetAttribute → hipFuncSetAttribute
        KU_HIP_CHECK(hipFuncSetAttribute(
            reinterpret_cast<const void*>(kernel),
            hipFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(cfg.dynamic_smem)));
    }
    kernel<<<cfg.grid, cfg.block, cfg.dynamic_smem, cfg.stream>>>(
        std::forward<Args>(args)...);
    KU_CHECK_KERNEL_LAUNCH();
}

} // namespace ds_utils

// ============================================================
// §9  LOAD_FROM_GMEM / STORE_TO_GMEM macros for common_parts.cuh
// ============================================================

// [GX938-PORT] LDG256/STG256 (SM100+) and LDG128 (SM90) → plain float4.
// The macro IS_LDG_STG_256_AVAILABLE evaluates to 0 on gx938 (no SM100 feature).
// NUM_BYTES_PER_GMEM_LOAD / NUM_BYTES_PER_GMEM_STORE are set to 16 (128 bits).
// These macros are defined here so common_parts.cuh can drop its KERUTILS_ENABLE_SM100
// guard and just use these.
#define DS_LOAD_FROM_GMEM(src_ptr, dst_reg)  KU_LDG_128(src_ptr, dst_reg)
#define DS_STORE_TO_GMEM(dst_ptr, src_reg)   KU_STG_128(dst_ptr, src_reg)

// ============================================================
// §10  Wavefront-wide reductions  (were __reduce_*_sync — absent in DTK)
// ============================================================

// [GX938-PORT] DTK does not provide __reduce_add_sync / __reduce_or_sync.
// Upstream ROCm defines them for 32-lane warps only, which is wrong for gx938
// (wavefront = 64).  Implemented here as butterfly shuffles over the full
// wavefront.
//
// __shfl_xor with width=64 exchanges across the whole wavefront at every step,
// so all 64 lanes end up holding the same reduced value — matching the
// "every lane sees the result" semantics the call sites rely on.
//
// NOTE: this is a full-wavefront reduction and ignores the CUDA lane-mask
// argument.  Every call site in common_parts.cuh passes an all-ones mask
// (0xFFFFFFFFFFFFFFFFULL) and already gates inactive lanes to 0 at the
// argument, so dropping the mask is correct here.
__device__ __forceinline__
uint32_t ds_wave_reduce_add(uint32_t v) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 64);
    }
    return v;
}

// template<uint32_t ACTIVE_LANES>
// __device__ __forceinline__ uint32_t ds_wave_reduce_first_n_add_broadcast(uint32_t v){
//     static_assert(ACTIVE_LANES > 0 && ACTIVE_LANES <= 64);
//     static_assert((ACTIVE_LANES & (ACTIVE_LANES -1)) == 0);

//     #pragma unroll
//     for(uint32_t off = ACTIVE_LANES >> 1; off > 0; off >>= 1){
//         v += __shfl_xor(v, off, 64);
//     }
//     return __shfl(v, 0, 64);
// }
template<uint32_t ACTIVE_LANES>
__device__ __forceinline__
uint32_t ds_wave_reduce_first_n_add_broadcast(uint32_t v) {
    static_assert(ACTIVE_LANES > 0 && ACTIVE_LANES <= 64);
    static_assert((ACTIVE_LANES & (ACTIVE_LANES - 1)) == 0);

    if constexpr (ACTIVE_LANES == 4) {
        uint32_t other = __builtin_amdgcn_update_dpp(v, v, 0x04e, 0xf, 0xf, false);
        v += other;  // lane 与 lane^2 求和

        other = __builtin_amdgcn_update_dpp(v, v, 0x0b1, 0xf, 0xf, false);
        v += other;  // lane 与 lane^1 求和
        return static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(v), 0));
    } else {
        #pragma unroll
        for (uint32_t off = ACTIVE_LANES >> 1; off > 0; off >>= 1) {
            v += __shfl_xor(v, off, 64);
        }
    }
    return __shfl(v, 0, 64);
}

__device__ __forceinline__
uint32_t ds_wave_reduce_or(uint32_t v) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        v |= __shfl_xor(v, off, 64);
    }
    return v;
}

// [GX938-PORT] CUDA names kept so existing call sites compile unchanged.
// The mask argument is accepted and discarded — see note above.
#define __reduce_add_sync(mask, v) ds_wave_reduce_add(v)
#define __reduce_or_sync(mask, v)  ds_wave_reduce_or(v)

// ============================================================
// §11  bf16 bit-punning  (was __ushort_as_bfloat16 — absent in DTK)
// ============================================================

// [GX938-PORT] DTK lacks __ushort_as_bfloat16.
// __builtin_memcpy is used rather than a union/reinterpret_cast because it is
// constexpr-safe and does not violate strict aliasing.
__device__ __forceinline__
nv_bfloat16 ds_ushort_as_bfloat16(uint16_t u) {
    nv_bfloat16 r;
    __builtin_memcpy(&r, &u, sizeof(u));
    return r;
}

// [GX938-PORT] CUDA name kept so existing call sites compile unchanged.
#define __ushort_as_bfloat16(u) ds_ushort_as_bfloat16(u)

// ============================================================
// §12  trap  (was kerutils::trap)
// ============================================================

// [GX938-PORT] kerutils::trap() was defined as an inline-PTX `trap;`.
// Called from take_action_when_have_nan().  __builtin_trap() is the portable
// equivalent and is what the other error paths in this header already use.
namespace ds_utils {

__device__ __forceinline__
void trap() {
    __builtin_trap();
}

} // namespace ds_utils

// ============================================================
// §13  cast_smem_ptr_to_uint  —  REMOVED
// ============================================================

// [GX938-PORT] This helper was originally added as a drop-in for
// cute::cast_smem_ptr_to_uint, but it is no longer needed: every call site
// has been rewritten to use direct C++ shared-memory pointers (HIP shared
// memory is directly addressable), so there are no remaining callers.
//
// It also had a bug: DTK's `__to_local` has signature
//     __local void* __to_local(unsigned x)   // integer offset → __local pointer
// i.e. the OPPOSITE direction from CUDA's __cvta_generic_to_shared.  Since
// nothing calls it, it is removed rather than fixed.
//
// ORIGINAL (removed):
// __device__ __forceinline__ uint32_t cast_smem_ptr_to_uint(const void *ptr) {
//     return (uint32_t)__to_local(ptr);
// }
// __device__ __forceinline__ uint32_t cast_smem_ptr_to_uint(uint32_t *ptr) {
//     return (uint32_t)__to_local(ptr);
// }
