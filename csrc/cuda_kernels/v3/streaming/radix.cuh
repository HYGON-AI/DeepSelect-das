#pragma once

#include "common.cuh"
#include <hipcub/block/block_scan.hpp>

namespace topk_select_bf16_streaming {

using Entry = uint64_t;
constexpr unsigned column_bits = 23;
constexpr unsigned column_mask = (1u << column_bits) - 1;
constexpr unsigned payload_bits = column_bits + 1;

template <class Word> __device__ Word score_bits(Word bits, bool check_nan) {
    constexpr unsigned sign = 1u << (8 * sizeof(Word) - 1);
    constexpr unsigned inf = sizeof(Word) == 2 ? 0x7f80u : 0x7f800000u;
    return check_nan && (bits & (sign - 1)) > inf ? Word(~0u) : Word(order_key(bits));
}

template <class Word> __device__ Entry pack(Word bits, unsigned column, bool check_nan) {
    constexpr unsigned sign = 1u << (8 * sizeof(Word) - 1);
    return (Entry(score_bits(bits, check_nan)) << payload_bits) | ((column_mask - column) << 1) |
           (bits == sign);
}

__device__ inline unsigned column_of(Entry entry) { return column_mask - ((entry >> 1) & column_mask); }

template <class Word> __device__ Word unpack(Entry entry) {
    constexpr unsigned sign = 1u << (8 * sizeof(Word) - 1);
    Word key = Word(entry >> payload_bits);
    if (key == sign)
        return (entry & 1) ? Word(sign) : Word(0);
    return Word(key ^ ((key & sign) ? Word(sign) : Word(~0u)));
}

template <int ThreadCount, bool SingleBit>
__device__ void append_offset(int count, int& offset, int& total, unsigned* wave_totals) {
    const int lane = threadIdx.x & 63, wave = threadIdx.x / 64;
    int inclusive;
    if constexpr (SingleBit) {
        unsigned long long mask = __ballot(count != 0);
        unsigned before = __builtin_amdgcn_mbcnt_lo(unsigned(mask), 0);
        before = __builtin_amdgcn_mbcnt_hi(unsigned(mask >> 32), before);
        inclusive = before + count;
        if (lane == 0)
            wave_totals[wave] = __popcll(mask);
    } else {
        float sum = float(count);
        for (int delta = 1; delta < 64; delta *= 2) {
            float other = __shfl_up(sum, delta, 64);
            if (lane >= delta)
                sum += other;
        }
        inclusive = int(sum);
        if (lane == 63)
            wave_totals[wave] = inclusive;
    }
    __syncthreads();
    offset = inclusive - count;
    total = 0;
    for (int wave_number = 0; wave_number < ThreadCount / 64; ++wave_number) {
        unsigned size = wave_totals[wave_number];
        if (wave_number < wave)
            offset += size;
        total += size;
    }
    __syncthreads();
}

struct Digit {
    unsigned bin;
    unsigned rank;
    unsigned population;
};

struct Histogram {
    alignas(16) unsigned bins[2][256];
    Digit selected;
};

template <int ThreadCount> __device__ void clear_bins(unsigned* bins) {
    if (threadIdx.x < 64)
        reinterpret_cast<uint4*>(bins)[threadIdx.x] = make_uint4(0, 0, 0, 0);
}

__device__ inline Digit choose_digit(const unsigned* bins, unsigned rank, Digit& selected) {
    unsigned lane = threadIdx.x;
    if (lane < 64) {
        uint4 counts = reinterpret_cast<const uint4*>(bins)[63 - lane];
        unsigned sum = counts.x + counts.y + counts.z + counts.w;
        unsigned inclusive = sum;
        for (unsigned distance = 1; distance < 64; distance *= 2) {
            unsigned vector_values = __shfl_up(inclusive, distance, 64);
            if (lane >= distance)
                inclusive += vector_values;
        }
        unsigned before = inclusive - sum;
        if (before < rank && rank <= inclusive) {
            unsigned pos = 255 - 4 * lane;
            unsigned need = rank - before;
            unsigned cnt = counts.w;
            if (need > cnt) {
                need -= cnt;
                --pos;
                cnt = counts.z;
            }
            if (need > cnt) {
                need -= cnt;
                --pos;
                cnt = counts.y;
            }
            if (need > cnt) {
                need -= cnt;
                --pos;
                cnt = counts.x;
            }
            selected = {pos, need, cnt};
        }
    }
    __syncthreads();
    Digit result = selected;
    __syncthreads();
    return result;
}

struct Pivot {
    unsigned floor;
    unsigned equal_quota;
    bool split;
};

template <int Bytes, int ThreadCount, class Read>
__device__ Pivot select_prefix(int size, unsigned rank, Histogram& hist, Read read, bool high_ready) {
    unsigned floor = 0, mask = 0;
    if (!high_ready) {
        clear_bins<ThreadCount>(hist.bins[0]);
        __syncthreads();
    }
    for (int pass = 0; pass < Bytes; ++pass) {
        int shift = (Bytes - 1 - pass) * 8;
        unsigned* bins = hist.bins[pass & 1];
        if (pass || !high_ready) {
            for (int position = threadIdx.x; position < size; position += ThreadCount) {
                unsigned val = read(position);
                if ((val & mask) == floor)
                    atomicAdd(&bins[(val >> shift) & 255], 1u);
            }
        }
        if (pass + 1 < Bytes)
            clear_bins<ThreadCount>(hist.bins[(pass + 1) & 1]);
        __syncthreads();
        Digit digit = choose_digit(bins, rank, hist.selected);
        floor |= digit.bin << shift;
        if (digit.rank == digit.population)
            return {floor, digit.rank, false};
        rank = digit.rank;
        mask |= 255u << shift;
    }
    return {floor, rank, true};
}

template <int ThreadCount> __device__ Entry minimum_key(Entry value, Entry* waves) {
    for (int distance = 32; distance; distance /= 2) {
        Entry other = __shfl_down(value, distance, 64);
        value = value < other ? value : other;
    }
    if (!(threadIdx.x & 63))
        waves[threadIdx.x / 64] = value;
    __syncthreads();
    Entry result = waves[0];
    for (int position = 1; position < ThreadCount / 64; ++position)
        result = result < waves[position] ? result : waves[position];
    __syncthreads();
    return result;
}

template <class Word, int ThreadCount, class Read>
__device__ unsigned tie_floor(int count, Pivot pivot, Histogram& hist, Read read) {
    if (!pivot.split)
        return 0;

    auto equal_col = [&](int position) {
        Entry entry = read(position);
        return unsigned(entry >> payload_bits) == pivot.floor ? unsigned(entry >> 1) & column_mask : 0u;
    };
    return select_prefix<3, ThreadCount>(count, pivot.equal_quota, hist, equal_col, false).floor;
}

template <int ThreadCount>
__device__ void quota_offset(bool higher, bool equal, int& offset, int& total, unsigned* wave_totals) {
    const int wave = threadIdx.x / 64;
    const unsigned long long higher_mask = __ballot(higher);
    const unsigned long long equal_mask = __ballot(equal);
    unsigned higher_before = __builtin_amdgcn_mbcnt_lo(unsigned(higher_mask), 0);
    higher_before = __builtin_amdgcn_mbcnt_hi(unsigned(higher_mask >> 32), higher_before);
    unsigned equal_before = __builtin_amdgcn_mbcnt_lo(unsigned(equal_mask), 0);
    equal_before = __builtin_amdgcn_mbcnt_hi(unsigned(equal_mask >> 32), equal_before);
    if (!(threadIdx.x & 63))
        wave_totals[wave] = (unsigned(__popcll(higher_mask)) << 16) | unsigned(__popcll(equal_mask));
    __syncthreads();
    offset = (higher_before << 16) | equal_before;
    total = 0;
    for (int wave_number = 0; wave_number < ThreadCount / 64; ++wave_number) {
        const unsigned counts = wave_totals[wave_number];
        if (wave_number < wave)
            offset += counts;
        total += counts;
    }
    __syncthreads();
}

template <class Word, int ThreadCount>
__device__ Entry compact(Entry* keys, int kept, int topk, Histogram& hist, unsigned* wave_totals, Entry* waves) {
    auto score = [&](int position) { return unsigned(keys[position] >> payload_bits); };
    Pivot pivot = select_prefix<sizeof(Word), ThreadCount>(kept, topk, hist, score, true);
    unsigned remaining = pivot.equal_quota;
    int written = 0;
    Entry local_min = ~Entry(0);
    clear_bins<ThreadCount>(hist.bins[0]);
    __syncthreads();
    for (int pos = 0; pos < kept; pos += ThreadCount) {
        int position = pos + threadIdx.x;
        Entry entry = position < kept ? keys[position] : 0;
        const unsigned score_key = unsigned(entry >> payload_bits);
        const bool higher = position < kept && (score_key > pivot.floor || (!pivot.split && score_key == pivot.floor));
        const bool equal = position < kept && pivot.split && score_key == pivot.floor;
        int prefix, total;
        quota_offset<ThreadCount>(higher, equal, prefix, total, wave_totals);
        const unsigned equal_prefix = unsigned(prefix) & 65535u;
        const bool keep = higher || (equal && equal_prefix < remaining);
        const unsigned destination = written + (unsigned(prefix) >> 16) + min(remaining, equal_prefix);
        __syncthreads();
        if (keep) {
            keys[destination] = entry;
            local_min = local_min < entry ? local_min : entry;
            atomicAdd(&hist.bins[0][entry >> (payload_bits + 8 * (sizeof(Word) - 1))], 1u);
        }
        const unsigned taken = min(remaining, unsigned(total) & 65535u);
        remaining -= taken;
        written += (unsigned(total) >> 16) + taken;
        __syncthreads();
    }
    return minimum_key<ThreadCount>(local_min, waves);
}

}
