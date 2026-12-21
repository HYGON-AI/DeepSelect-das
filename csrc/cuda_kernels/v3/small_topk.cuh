#pragma once

namespace topk_select_bf16_split {

template<uint32_t THREAD_COUNT>
struct SmallScanStorage {
    static constexpr uint32_t TILE = THREAD_COUNT * 4;
    static constexpr uint32_t CAPACITY = 128 + 2 * TILE;
    uint64_t pairs[CAPACITY];
    uint32_t bins[THREAD_COUNT / 64][256];
    uint32_t scratch[THREAD_COUNT / 64];
    uint32_t pivot;
    uint32_t quota;
};

template<uint32_t THREAD_COUNT>
__device__ __forceinline__ uint32_t small_prefix(uint32_t count, uint32_t* scratch,
                                                uint32_t* total = nullptr) {
    const uint32_t lane = threadIdx.x % 64;
    const uint32_t wave = threadIdx.x / 64;
    uint32_t inclusive = count;
    for (uint32_t distance = 1; distance < 64; distance *= 2) {
        const uint32_t other = __shfl_up(inclusive, distance, 64);
        if (lane >= distance)
            inclusive += other;
    }
    if (lane == 63)
        scratch[wave] = inclusive;
    __syncthreads();
    uint32_t prefix = inclusive - count;
    for (uint32_t previous = 0; previous < wave; ++previous)
        prefix += scratch[previous];
    if (total) {
        *total = 0;
        for (uint32_t previous = 0; previous < THREAD_COUNT / 64; ++previous)
            *total += scratch[previous];
    }
    __syncthreads();
    return prefix;
}

template<uint32_t THREAD_COUNT>
__device__ __forceinline__ void small_select_bin(SmallScanStorage<THREAD_COUNT>& storage,
                                                uint32_t rank) {
    constexpr uint32_t BINS_PER_THREAD = 256 / THREAD_COUNT;
    uint32_t counts[BINS_PER_THREAD];
    uint32_t count = 0;
    #pragma unroll
    for (uint32_t slot = 0; slot < BINS_PER_THREAD; ++slot) {
        const uint32_t bin = 255 - threadIdx.x * BINS_PER_THREAD - slot;
        counts[slot] = 0;
        #pragma unroll
        for (uint32_t wave = 0; wave < THREAD_COUNT / 64; ++wave)
            counts[slot] += storage.bins[wave][bin];
        count += counts[slot];
    }
    uint32_t above = small_prefix<THREAD_COUNT>(count, storage.scratch);
    #pragma unroll
    for (uint32_t slot = 0; slot < BINS_PER_THREAD; ++slot) {
        if (above < rank && rank <= above + counts[slot]) {
            storage.pivot = 255 - threadIdx.x * BINS_PER_THREAD - slot;
            storage.quota = rank - above;
        }
        above += counts[slot];
    }
    __syncthreads();
}

template<uint32_t THREAD_COUNT>
__device__ __forceinline__ uint32_t small_compact(SmallScanStorage<THREAD_COUNT>& storage,
                                                 uint32_t count, uint32_t topk) {
    constexpr uint32_t ITEMS = (SmallScanStorage<THREAD_COUNT>::CAPACITY + THREAD_COUNT - 1) / THREAD_COUNT;
    uint64_t pairs[ITEMS];
    uint32_t keys[ITEMS];
    auto* bins = storage.bins[threadIdx.x / 64];
    for (auto& histogram : storage.bins)
        for (uint32_t bin = threadIdx.x; bin < 256; bin += THREAD_COUNT)
            histogram[bin] = 0;
    __syncthreads();
    #pragma unroll
    for (uint32_t slot = 0; slot < ITEMS; ++slot) {
        const uint32_t position = threadIdx.x + slot * THREAD_COUNT;
        pairs[slot] = position < count ? storage.pairs[position] : 0;
        keys[slot] = topk_select_common::distort(uint16_t(pairs[slot] >> 32));
        if (position < count)
            atomicAdd(bins + (keys[slot] >> 8), 1u);
    }
    __syncthreads();
    small_select_bin(storage, topk);
    const uint32_t high = storage.pivot;
    const uint32_t rank = storage.quota;
    for (auto& histogram : storage.bins)
        for (uint32_t bin = threadIdx.x; bin < 256; bin += THREAD_COUNT)
            histogram[bin] = 0;
    __syncthreads();
    #pragma unroll
    for (uint32_t slot = 0; slot < ITEMS; ++slot)
        if (threadIdx.x + slot * THREAD_COUNT < count && (keys[slot] >> 8) == high)
            atomicAdd(bins + (keys[slot] & 255), 1u);
    __syncthreads();
    small_select_bin(storage, rank);
    const uint32_t pivot = (high << 8) | storage.pivot;
    const uint32_t quota = storage.quota;
    uint32_t greater = 0;
    uint32_t equal = 0;
    #pragma unroll
    for (uint32_t slot = 0; slot < ITEMS; ++slot) {
        const bool valid = threadIdx.x + slot * THREAD_COUNT < count;
        greater += valid && keys[slot] > pivot;
        equal += valid && keys[slot] == pivot;
    }
    const uint32_t prefix = small_prefix<THREAD_COUNT>((greater << 16) | equal, storage.scratch);
    const uint32_t equal_prefix = prefix & 65535;
    uint32_t available = equal_prefix < quota ? min(equal, quota - equal_prefix) : 0;
    uint32_t output = (prefix >> 16) + min(equal_prefix, quota);
    #pragma unroll
    for (uint32_t slot = 0; slot < ITEMS; ++slot) {
        if (threadIdx.x + slot * THREAD_COUNT < count) {
            const bool take_equal = keys[slot] == pivot && available;
            if (keys[slot] > pivot || take_equal) {
                storage.pairs[output++] = pairs[slot];
                available -= take_equal;
            }
        }
    }
    __syncthreads();
    return pivot;
}

template<uint32_t THREAD_COUNT>
__device__ __forceinline__ bool small_scan(SmallScanStorage<THREAD_COUNT>& storage,
                                          const uint16_t* input, uint32_t begin, uint32_t end,
                                          uint32_t topk) {
    uint32_t kept = 0;
    uint32_t cutoff = 0;
    bool have_nan = false;
    for (uint32_t tile = begin; tile < end; tile += SmallScanStorage<THREAD_COUNT>::TILE) {
        uint64_t entries[4];
        uint32_t mask = 0;
        #pragma unroll
        for (uint32_t slot = 0; slot < 4; ++slot) {
            const uint32_t column = tile + threadIdx.x * 4 + slot;
            if (column < end) {
                const uint16_t raw = input[column];
                const uint32_t key = topk_select_common::distort(raw);
                have_nan |= (raw & 0x7fff) > 0x7f80;
                entries[slot] = (uint64_t(raw) << 32) | column;
                mask |= uint32_t(key > cutoff) << slot;
            }
        }
        uint32_t total;
        uint32_t output = kept + small_prefix<THREAD_COUNT>(__popc(mask), storage.scratch, &total);
        #pragma unroll
        for (uint32_t slot = 0; slot < 4; ++slot)
            if (mask & (1u << slot))
                storage.pairs[output++] = entries[slot];
        kept += total;
        __syncthreads();
        if (kept > topk && (kept > topk + SmallScanStorage<THREAD_COUNT>::TILE ||
                           tile + SmallScanStorage<THREAD_COUNT>::TILE >= end)) {
            cutoff = small_compact(storage, kept, topk);
            kept = topk;
        }
    }
    return __syncthreads_or(have_nan) != 0;
}

}
