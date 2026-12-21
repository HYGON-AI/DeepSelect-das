#pragma once

#include "staged_tiles.cuh"
#include <type_traits>
#include <hipcub/block/block_radix_sort.hpp>

namespace topk_select_bf16_streaming {

template <int Capacity> struct WindowMap {
    static constexpr int batch = 512;
    unsigned offsets[batch];
    int gather[Capacity];
};

template <int ThreadCount, int Capacity, int Tile>
__device__ void index_windows(const Entry* keys, int count, int length, WindowMap<Capacity>& map,
                              typename hipcub::BlockScan<int, ThreadCount>::TempStorage& scan) {
    int dst_base = 0;
    for (int base = 0; base * Tile < length; base += map.batch) {
        for (int item = threadIdx.x; item < map.batch; item += ThreadCount)
            map.offsets[item] = 0;
        __syncthreads();
        for (int item = threadIdx.x; item < count; item += ThreadCount) {
            unsigned wave_number = column_of(keys[item]) / Tile - base;
            if (wave_number < map.batch)
                atomicAdd(&map.offsets[wave_number], 1u);
        }
        __syncthreads();
        for (int position = 0; position < map.batch; position += ThreadCount) {
            int wave_number = position + threadIdx.x, start, total;
            hipcub::BlockScan<int, ThreadCount>(scan).ExclusiveSum(int(map.offsets[wave_number]), start, total);
            map.offsets[wave_number] = dst_base + start;
            dst_base += total;
            __syncthreads();
        }
        for (int item = threadIdx.x; item < count; item += ThreadCount) {
            unsigned wave_number = column_of(keys[item]) / Tile;
            if (wave_number - base < map.batch && (item == 0 || column_of(keys[item - 1]) / Tile != wave_number))
                map.offsets[wave_number - base] -= item;
        }
        __syncthreads();
        for (int item = threadIdx.x; item < count; item += ThreadCount) {
            unsigned wave_number = column_of(keys[item]) / Tile - base;
            if (wave_number < map.batch)
                map.gather[item + map.offsets[wave_number]] = item;
        }
        __syncthreads();
    }
}

template <class V, int W> __device__ void store_group(V* output, int base, int limit, const V (&vector_values)[W]) {
    if (base >= limit)
        return;
    if (base + W <= limit && !(reinterpret_cast<uintptr_t>(output + base) % (sizeof(V) * W))) {
        using Store = std::conditional_t<sizeof(V) * W == 16, CacheLine,
                                         std::conditional_t<sizeof(V) * W == 8, CachePair, unsigned>>;
        static_assert(sizeof(Store) == sizeof(vector_values));
        Store line;
        __builtin_memcpy(&line, vector_values, sizeof(line));
        __builtin_nontemporal_store(line, reinterpret_cast<Store*>(output + base));
    } else {
        for (int item = 0; item < W && base + item < limit; ++item)
            output[base + item] = vector_values[item];
    }
}

template <class Word, class Index, int ThreadCount, bool Indexed, bool Values>
__device__ void write_outputs(const TopkSelectArgs& args, int row, int count, const Entry* keys,
                              const int* map) {
    constexpr int group = 16 / sizeof(Index);
    auto* idx = static_cast<Index*>(args.output_index) + row * args.stride_output_index_batch;
    Word* val = Values ? static_cast<Word*>(args.output_value) + row * args.stride_output_value_batch : nullptr;
    const int offset = args.output_idx_offset ? args.output_idx_offset[row] : 0;
    hip_bfloat16 fill_value(args.value_oob_fill_value);
    Word fill;
    __builtin_memcpy(&fill, &fill_value, sizeof(fill_value));
    for (int pos = group * threadIdx.x; pos < args.topk; pos += ThreadCount * group) {
        Index indices[group];
        Word values[group];
        for (int item = 0; item < group; ++item) {
            int position = pos + item;
            Entry entry = position < count ? keys[Indexed ? map[position] : position] : 0;
            indices[item] = position < count ? Index(int64_t(column_of(entry)) + offset) : Index(args.idx_oob_fill_value);
            if constexpr (Values)
                values[item] = position < count ? unpack<Word>(entry) : fill;
        }
        store_group(idx, pos, args.topk, indices);
        if constexpr (Values)
            store_group(val, pos, args.topk, values);
    }
}

}
