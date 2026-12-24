#pragma once

namespace topk_select_common {

// Each of 256 threads owns two consecutive columns in a 512-key bitonic network.
// Exchange pairs in registers for distance 1, by shuffle within a wave, and
// through the existing scan workspace only for the three cross-wave layers.
template<unsigned Width = 2, unsigned Distance = 1>
__device__ __forceinline__ void sort_index_pair_512(uint32_t& x, uint32_t& y, uint32_t* scratch) {
    constexpr unsigned delta = Distance / 2;
    const unsigned t = threadIdx.x;
    const bool ascending = ((2 * t) & Width) == 0;
    if constexpr (Distance == 1) {
        const auto lo = min(x, y), hi = max(x, y);
        x = ascending ? lo : hi;
        y = ascending ? hi : lo;
    } else {
        uint32_t u, v;
        if constexpr (delta < 64) {
            u = __shfl_xor(x, delta, 64);
            v = __shfl_xor(y, delta, 64);
        } else {
            scratch[t] = x;
            scratch[t + 256] = y;
            __syncthreads();
            u = scratch[t ^ delta];
            v = scratch[(t ^ delta) + 256];
            __syncthreads();
        }
        const bool keep_min = ascending == ((t & delta) == 0);
        x = keep_min ? min(x, u) : max(x, u);
        y = keep_min ? min(y, v) : max(y, v);
    }
    if constexpr (Distance > 1)
        sort_index_pair_512<Width, Distance / 2>(x, y, scratch);
    else if constexpr (Width < 512)
        sort_index_pair_512<2 * Width, Width>(x, y, scratch);
}


template<uint32_t CAPACITY, uint32_t THREAD_COUNT>
__device__ __forceinline__ void sort_indices_wave(uint32_t* indices, uint16_t* values,
                                                 uint32_t count) {
    constexpr uint32_t ITEMS = CAPACITY / THREAD_COUNT;
    uint32_t local_indices[ITEMS];
    uint32_t local_values[ITEMS];
    #pragma unroll
    for (uint32_t slot = 0; slot < ITEMS; ++slot) {
        const uint32_t position = threadIdx.x + slot * THREAD_COUNT;
        local_indices[slot] = indices[position];
        local_values[slot] = values[position];
    }
    uint32_t limit = 1;
    while (limit < count)
        limit *= 2;
    for (uint32_t width = 2; width <= limit; width *= 2) {
        for (uint32_t distance = width / 2; distance; distance /= 2) {
            if (distance >= 64) {
                #pragma unroll
                for (uint32_t slot = 0; slot < ITEMS; ++slot) {
                    const uint32_t position = threadIdx.x + slot * THREAD_COUNT;
                    indices[position] = local_indices[slot];
                    values[position] = local_values[slot];
                }
                __syncthreads();
            }
            #pragma unroll
            for (uint32_t slot = 0; slot < ITEMS; ++slot) {
                const uint32_t position = threadIdx.x + slot * THREAD_COUNT;
                const uint32_t partner_index = distance < 64
                    ? __shfl_xor(local_indices[slot], distance, 64) : indices[position ^ distance];
                const uint32_t partner_value = distance < 64
                    ? __shfl_xor(local_values[slot], distance, 64) : values[position ^ distance];
                const bool keep_minimum = ((position & width) == 0) == ((position & distance) == 0);
                if (position < limit && (keep_minimum
                        ? partner_index < local_indices[slot] : partner_index > local_indices[slot])) {
                    local_indices[slot] = partner_index;
                    local_values[slot] = partner_value;
                }
            }
            if (distance >= 64)
                __syncthreads();
        }
    }
    #pragma unroll
    for (uint32_t slot = 0; slot < ITEMS; ++slot) {
        const uint32_t position = threadIdx.x + slot * THREAD_COUNT;
        indices[position] = local_indices[slot];
        values[position] = local_values[slot];
    }
    __syncthreads();
}

}
