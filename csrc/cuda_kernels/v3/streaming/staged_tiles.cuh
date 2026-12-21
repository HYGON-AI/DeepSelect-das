#pragma once

#include "radix.cuh"

namespace topk_select_bf16_streaming {

struct VisitOrder {
    int first, length;
    int current, stride, prefix, step;
    bool sequential;

    __device__ VisitOrder(int begin, int end, int tile, int depth)
        : first(begin), length(max(0, end - begin)), step(0) {
        prefix = length ? (length - 1) / tile : 0;
        sequential = prefix + 1 <= depth;
        current = prefix >= 8 ? 0x22262226u % prefix : 0;
        stride = prefix >= 8 ? 0xB559EB75u % prefix : 1;
    }

    __device__ int next(int tile) {
        if (sequential)
            return first + step++ * tile;
        if (step++ == 0)
            return first + prefix * tile;
        if (step == 2)
            return first;
        int result = first + current * tile;
        current += stride;
        if (current >= prefix)
            current -= prefix;
        if (result == first) {
            result = first + current * tile;
            current += stride;
            if (current >= prefix)
                current -= prefix;
        }
        return result;
    }
};

using CacheLine = unsigned __attribute__((ext_vector_type(4), may_alias));
using CachePair = unsigned __attribute__((ext_vector_type(2), may_alias));

template <class Word, int Width> struct alignas(sizeof(Word) * Width) Vector {
    Word vector_values[Width];
};

template <class Word, int ThreadCount, int Loads, int Depth> struct StagedTiles {
    static constexpr int tile = ThreadCount * Loads;
    static constexpr int width = 16 / sizeof(Word);
    static constexpr int vectors = tile / width;
    alignas(16) Vector<Word, width> data[Depth][vectors];

    __device__ static unsigned bank(unsigned vec) { return vec ^ ((vec >> 3) & 7); }

    __device__ static Vector<Word, width> fetch(const Word* input, int start, int end) {
        Vector<Word, width> result{};
        int base = start + int(threadIdx.x) * width;
        if (threadIdx.x < vectors && base < end) {
            if (base + width <= end && !(reinterpret_cast<uintptr_t>(input + base) & 15)) {
                auto vector_values = __builtin_nontemporal_load(reinterpret_cast<const CacheLine*>(input + base));
                __builtin_memcpy(&result, &vector_values, 16);
            } else {
                for (int item = 0; item < width; ++item)
                    if (base + item < end)
                        result.vector_values[item] = input[base + item];
            }
        }
        return result;
    }

    __device__ void publish(unsigned slot, Vector<Word, width> vector_values) {
        if (threadIdx.x < vectors)
            data[slot][bank(threadIdx.x)] = vector_values;
    }

    __device__ Word load(unsigned slot, int item) const {
        unsigned col = threadIdx.x * Loads + item;
        return data[slot][bank(col / width)].vector_values[col % width];
    }
};

template <class Word, int Loads>
__device__ unsigned survivor_mask(const Word (&bits)[Loads], Entry (&keys)[Loads], int col, int stop,
                                  Entry cutoff, bool check_nan) {
    unsigned mask = 0;
    for (int item = 0; item < Loads; ++item)
        keys[item] = pack(bits[item], col + item, check_nan);
    if constexpr (sizeof(Word) == 2 && Loads >= 2) {
        using Pair = unsigned short __attribute__((ext_vector_type(2)));
        Word limit = Word(cutoff >> payload_bits);
        Pair limits = {limit, limit};
        for (int item = 0; item < Loads; item += 2) {
            Pair scores = {Word(keys[item] >> payload_bits), Word(keys[item + 1] >> payload_bits)};
            auto above = scores > limits;
            for (int vector_values = 0; vector_values < 2; ++vector_values)
                mask |= unsigned(col + item + vector_values < stop && above[vector_values])
                        << (item + vector_values);
        }
    } else {
        for (int item = 0; item < Loads; ++item)
            mask |= unsigned(col + item < stop && Word(keys[item] >> payload_bits) > Word(cutoff >> payload_bits)) << item;
    }
    return mask;
}

}
