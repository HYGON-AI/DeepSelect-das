// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Adapted from LightOP csrc/kernels/topk/adaptive_topk.h (9d7f99fc).
// The DeepSelect port handles runtime K, BF16, and the DeepSelect output contract.

#include "topk_select_hcu.h"
#include "topk_epilogue.cuh"

#include <climits>
#include <cstdlib>
#include <hip/hip_fp16.h>
#include <hipcub/block/block_reduce.hpp>
#include <hipcub/warp/warp_merge_sort.hpp>

namespace topk_select_hcu {
namespace {

constexpr int Samples = 2048;
struct Counts { int positive, zero, nan; };
struct AddCounts {
  __device__ Counts operator()(const Counts& a, const Counts& b) const {
    return {a.positive+b.positive, a.zero+b.zero, a.nan+b.nan};
  }
};
struct KeyRange { uint32_t low, high; };
struct MergeRange {
  __device__ KeyRange operator()(const KeyRange& a, const KeyRange& b) const {
    return {::min(a.low,b.low), ::max(a.high,b.high)};
  }
};

template <int Threads>
union Temporary {
  typename hipcub::BlockScan<int, Threads>::TempStorage scan;
  typename hipcub::BlockReduce<int, Threads>::TempStorage reduce;
  typename hipcub::BlockReduce<Counts, Threads>::TempStorage counts;
  typename hipcub::BlockReduce<KeyRange, Threads>::TempStorage range;
};

template <int K, int Threads>
struct Shared {
  static constexpr int capacity = K == 4096 ? K + K/4 : 2*K;
  uint32_t keys[capacity];
  int ids[capacity];
  int selected[K];
  int hist[256];
  Temporary<Threads> temp;
  uint32_t pivot, prefix, mask;
  uint32_t low, high;
  int count, equal, rank, active, emitted, eq_used;
  bool has_nan;
};

__device__ __forceinline__ uint32_t key(float value) {
  return order_key(__float_as_uint(value));
}

template <class Word>
struct ScoreRow {
  const Word* data;

  __device__ float operator[](int index) const {
    if constexpr (sizeof(Word) == 2)
      return __uint_as_float(uint32_t(data[index]) << 16);
    else
      return __uint_as_float(data[index]);
  }
};

__device__ __forceinline__ int reserve_wave(bool keep, int* counter) {
  const int lane = threadIdx.x % 64;
  const uint64_t votes = __ballot(keep);
  if (!votes) return 0;
  int base = 0;
  if (lane == 0 && votes) base = atomicAdd(counter, __popcll(votes));
  base = __shfl(base, 0, 64);
  const uint64_t before = lane ? ((uint64_t{1} << lane) - 1) : 0;
  return base + __popcll(votes & before);
}

__device__ __forceinline__ void histogram_add(int* hist, bool valid, int digit) {
  // Concentrated waves issue one atomic, ordinary waves retain direct atomics.
  const int first = __shfl(digit, 0, 64);
  if (__all(valid && digit == first)) {
    if (threadIdx.x % 64 == 0) atomicAdd(hist + first, 64);
  } else if (valid) {
    atomicAdd(hist + digit, 1);
  }
  return;
}

// Select one sample order statistic without sorting the other samples.
// Keep ordered FP32 keys throughout, including signed zero and NaN payloads.
template <int K, int Threads, int Items>
__device__ void sample_select(const uint32_t (&samples)[Items],
                              int rank, Shared<K, Threads>& s) {
  const int tid = threadIdx.x;
  KeyRange local{UINT_MAX, 0};
  for (int j = 0; j < Items; ++j) {
    local.low = ::min(local.low, samples[j]);
    local.high = ::max(local.high, samples[j]);
  }
  const KeyRange range = hipcub::BlockReduce<KeyRange, Threads>(s.temp.range).Reduce(local, MergeRange{});
  if (tid == 0) { s.low = range.low; s.high = range.high; }
  __syncthreads();
  if (s.low == s.high) {
    if (tid == 0) s.pivot = s.low;
    __syncthreads();
    return;
  }
  const int first_shift = ((31 - __clz(s.low ^ s.high)) / 8) * 8;
  if (tid == 0) {
    s.mask = first_shift == 24 ? 0 : ~((1u << (first_shift + 8)) - 1);
    s.prefix = s.low & s.mask;
    s.rank = rank;
  }
  __syncthreads();
  for (int shift = first_shift; shift >= 0; shift -= 8) {
    if (tid < 256) s.hist[tid] = 0;
    __syncthreads();
    const uint32_t prefix = s.prefix, mask = s.mask;
    for (int j = 0; j < Items; ++j)
      histogram_add(s.hist, (samples[j] & mask) == prefix,
                    (samples[j] >> shift) & 255);
    __syncthreads();
    const int count = tid < 256 ? s.hist[tid] : 0;
    int cumulative = 0, total = 0;
    hipcub::BlockScan<int, Threads>(s.temp.scan).InclusiveSum(count, cumulative, total);
    __syncthreads();
    const int above = total - cumulative;
    if (tid < 256 && above < s.rank && above + count >= s.rank) {
      s.active = count;
      s.hist[0] = s.rank - above;
      s.hist[1] = tid;
    }
    __syncthreads();
    if (tid == 0) {
      s.rank = s.hist[0];
      s.prefix |= static_cast<uint32_t>(s.hist[1]) << shift;
      s.mask |= 0xffu << shift;
    }
    __syncthreads();
    if (s.active == s.rank || shift == 0) break;
  }
  // If the whole boundary bucket is needed, its minimum is the exact pivot.
  local = {UINT_MAX, 0};
  for (int j = 0; j < Items; ++j)
    if ((samples[j] & s.mask) == s.prefix)
      local.low = ::min(local.low, samples[j]);
  const KeyRange boundary = hipcub::BlockReduce<KeyRange, Threads>(s.temp.range).Reduce(local, MergeRange{});
  if (tid == 0) s.pivot = boundary.low;
  __syncthreads();
}

// Full-width fallback or exact refinement of a certified, bounded candidate set.
// When selecting_id, select the smallest logical IDs among equal-score ties.
template <bool Cached, bool SelectingID, int K, int Threads, typename Row>
__device__ uint32_t refine(Row input, int n, Shared<K, Threads>& s,
                          int rank, uint32_t score_boundary = 0) {
  const int tid = threadIdx.x;
  if (tid == 0) { s.prefix = 0; s.mask = 0; s.rank = rank; }
  __syncthreads();
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (tid < 256) s.hist[tid] = 0;
    __syncthreads();
    const uint32_t prefix = s.prefix, mask = s.mask;
    for (int base = 0; base < n; base += Threads) {
      const int i = base + tid;
      uint32_t score_key = 0, candidate_key = 0;
      bool valid = i < n;
      if (valid) {
        score_key = Cached ? s.keys[i] : key(input[i]);
        const int id = Cached ? s.ids[i] : i;
        candidate_key = SelectingID ? ~static_cast<uint32_t>(id) : score_key;
        if (SelectingID) valid = score_key == score_boundary;
        valid = valid && ((candidate_key & mask) == prefix);
      }
      histogram_add(s.hist, valid, (candidate_key >> shift) & 255);
    }
    __syncthreads();
    int cumulative = 0, total = 0;
    const int count = tid < 256 ? s.hist[tid] : 0;
    hipcub::BlockScan<int, Threads>(s.temp.scan).InclusiveSum(count, cumulative, total);
    __syncthreads();
    const int above = total - cumulative;
    if (tid < 256 && above < s.rank && above + count >= s.rank) {
      s.active = count;
      s.hist[0] = s.rank - above;
      s.hist[1] = tid;
    }
    __syncthreads();
    if (tid == 0) {
      s.rank = s.hist[0];
      s.prefix |= static_cast<uint32_t>(s.hist[1]) << shift;
      s.mask |= 0xffu << shift;
    }
    __syncthreads();
    // The entire boundary bucket is needed; lower bits cannot affect selection.
    if (s.active == s.rank) break;
  }
  const uint32_t result = s.prefix;
  // A following tie refinement reuses prefix/rank. Every lane must read this
  // result before any lane can initialize the next refinement's shared state.
  __syncthreads();
  return result;
}

template <bool Cached, int K, int Threads, typename Row>
__device__ void exact_select(Row input, int n, Shared<K, Threads>& s,
                             int requested, int output_limit, int output_offset = 0) {
  const int tid = threadIdx.x;
  const uint32_t boundary = refine<Cached, false>(input, n, s, requested);
  const int ties_needed = s.rank;
  const int ties_present = s.active;
  __syncthreads();
  uint32_t min_id_key = 0;
  if (ties_present > ties_needed) {
    min_id_key = refine<Cached, true>(input, n, s, ties_needed, boundary);
  }
  if (tid == 0) s.emitted = output_offset;
  __syncthreads();
  for (int base = 0; base < n; base += Threads) {
    const int i = base + tid;
    uint32_t value = 0;
    int id = 0;
    if (i < n) {
      value = Cached ? s.keys[i] : key(input[i]);
      id = Cached ? s.ids[i] : i;
    }
    const bool keep = i < n && (value > boundary ||
        (value == boundary && ~static_cast<uint32_t>(id) >= min_id_key));
    const int out = reserve_wave(keep, &s.emitted);
    if (keep && out < output_limit) s.selected[out] = id;
  }
  __syncthreads();
  return;
}

__device__ __forceinline__ int coarse_bin(float value) {
  uint16_t bits = __half_as_ushort(__float2half_rn(value));
  if ((bits & 0x7fffu) == 0) bits = 0;
  const uint16_t ordered = bits & 0x8000u ? static_cast<uint16_t>(~bits)
                                        : static_cast<uint16_t>(bits | 0x8000u);
  return ordered >> 8;
}

// Continue an oversized coarse bucket without restarting selection over all
// FP32 bits. Elements above the original bucket are already in selected[].
// Uncompacted rounds still read the row, but only the unresolved range votes.
template <int K, int Threads, typename Row>
__device__ void range_select(Row input, int n, int k, Shared<K, Threads>& s,
                             uint32_t low, uint32_t high, int remaining) {
  const int tid = threadIdx.x;
  const uint32_t original_high = high;
  const int offset = k-remaining;
  int rank = remaining;
  for (;;) {
    if (low == high) {
      // Exact-key plateau: retain higher keys and the earliest required IDs.
      if (tid == 0) { s.emitted = offset; s.eq_used = 0; }
      __syncthreads();
      for (int base=0; base<n; base+=Threads) {
        const int i=base+tid;
        const uint32_t v=i<n ? key(input[i]) : 0;
        const bool greater=i<n && v>low && v<=original_high;
        const int pos=reserve_wave(greater,&s.emitted);
        if (greater) s.selected[pos]=i;
        if (s.eq_used < rank) {
          const int match=i<n && v==low;
          int index=0,total=0;
          hipcub::BlockScan<int, Threads>(s.temp.scan).ExclusiveSum(match,index,total);
          __syncthreads();
          const int dest=k-rank+s.eq_used+index;
          if (match && dest<k) s.selected[dest]=i;
          __syncthreads();
          if (tid==0) s.eq_used+=total;
          __syncthreads();
        }
      }
      __syncthreads();
      return;
    }
    // Skip the bits shared by the entire certified range. This operates on
    // integer keys, preserving FP32 ordering without arithmetic rounding.
    const int shift=::max(0,32-__clz(low^high)-8);
    if (tid<256) s.hist[tid]=0;
    __syncthreads();
    for (int base=0; base<n; base+=Threads) {
      const int i=base+tid;
      const uint32_t v=i<n ? key(input[i]) : 0;
      histogram_add(s.hist,i<n && v>=low && v<=high,(v>>shift)&255);
    }
    __syncthreads();
    const int count=tid<256 ? s.hist[tid] : 0;
    int cumulative=0,total=0;
    hipcub::BlockScan<int, Threads>(s.temp.scan).InclusiveSum(count,cumulative,total);
    __syncthreads();
    const int above=total-cumulative;
    if (tid<256 && above<rank && above+count>=rank) {
      s.pivot=tid; s.rank=rank-above; s.active=count;
    }
    __syncthreads();
    const uint64_t digit_low=(static_cast<uint64_t>(low) &
        ~((uint64_t{1}<<(shift+8))-1)) | (static_cast<uint64_t>(s.pivot)<<shift);
    low=::max(low,static_cast<uint32_t>(digit_low));
    high=::min(high,static_cast<uint32_t>(digit_low+((uint64_t{1}<<shift)-1)));
    rank=s.rank;
    const int active=s.active;
    __syncthreads();
    if (active==rank) {
      if (tid==0) s.emitted=offset;
      __syncthreads();
      for (int base=0; base<n; base+=Threads) {
        const int i=base+tid;
        const uint32_t v=i<n ? key(input[i]) : 0;
        const bool keep=i<n && v>=low && v<=original_high;
        const int pos=reserve_wave(keep,&s.emitted);
        if (keep) s.selected[pos]=i;
      }
      __syncthreads();
      return;
    }
    if (active<=Shared<K, Threads>::capacity) {
      if (tid==0) { s.emitted=offset; s.count=0; }
      __syncthreads();
      for (int base=0; base<n; base+=Threads) {
        const int i=base+tid;
        const uint32_t v=i<n ? key(input[i]) : 0;
        const bool greater=i<n && v>high && v<=original_high;
        const bool boundary=i<n && v>=low && v<=high;
        const int pos=reserve_wave(greater,&s.emitted);
        if (greater) s.selected[pos]=i;
        const int dest=reserve_wave(boundary,&s.count);
        if (boundary) { s.keys[dest]=v; s.ids[dest]=i; }
      }
      __syncthreads();
      exact_select<true>(input, active, s, rank, k, k-rank);
      return;
    }
  }
}

// Conventional exact path for shorter rows and rejected sampled proposals.
// The coarse FP16 conversion is only a monotone partition of non-NaN inputs;
// winners within the boundary bucket are always refined with full FP32 keys.
template <int K, int Threads, typename Row>
__device__ void coarse_select(Row input, int n, int k, Shared<K, Threads>& s) {
  constexpr int Capacity = Shared<K, Threads>::capacity;
  const int tid = threadIdx.x;
  if (tid < 256) s.hist[tid] = 0;
  if (tid == 0) s.count = 0;
  __syncthreads();
  Counts local{0, 0, 0};
  for (int base = 0; base < n; base += Threads) {
    const int i = base + tid;
    const float value = i < n ? input[i] : 0.f;
    const uint32_t bits = __float_as_uint(value);
    const uint32_t ordered = key(value);
    local.positive += i < n && ordered > 0x80000000u;
    local.zero += i < n && ordered == 0x80000000u;
    local.nan += i < n && (bits & 0x7fffffffu) > 0x7f800000u;
    // Positive-zero is counted by reduction, avoiding its hot histogram bin.
    histogram_add(s.hist, i < n && ordered != 0x80000000u, coarse_bin(value));
    const bool positive = i < n && ordered > 0x80000000u;
    const int dest = reserve_wave(positive, &s.count);
    if (positive && dest < k) s.ids[dest] = i;
  }
  __syncthreads();
  const Counts all = hipcub::BlockReduce<Counts, Threads>(s.temp.counts).Reduce(local, AddCounts{});
  if (tid == 0) {
    s.count = all.positive; s.equal = all.zero; s.has_nan = all.nan != 0;
    s.hist[coarse_bin(0.f)] += all.zero;
  }
  __syncthreads();
  if (s.has_nan) return;
  const int positive = s.count;
  if (positive <= k && positive + s.equal >= k) {
    // The first full scan already collected every positive ID. Only the
    // earliest zeros needed to fill k remain; no second full-row gather.
    for (int i=tid; i<positive; i+=Threads) s.selected[i]=s.ids[i];
    if (tid == 0) { s.eq_used = 0; }
    __syncthreads();
    for (int base = 0; base < n && s.eq_used < k-positive; base += Threads) {
      const int i = base + tid;
      const uint32_t value = i < n ? key(input[i]) : 0;
      if (s.eq_used < k-positive) {
        const int match = i < n && value == 0x80000000u;
        int pos = 0, total = 0;
        hipcub::BlockScan<int, Threads>(s.temp.scan).ExclusiveSum(match, pos, total);
        __syncthreads();
        const int out = positive + s.eq_used + pos;
        if (match && out < k) s.selected[out] = i;
        __syncthreads();
        if (tid == 0) s.eq_used += total;
        __syncthreads();
      }
    }
    __syncthreads();
    return;
  }
  int cumulative = 0, total = 0;
  const int count = tid < 256 ? s.hist[tid] : 0;
  hipcub::BlockScan<int, Threads>(s.temp.scan).InclusiveSum(count, cumulative, total);
  __syncthreads();
  const int above = total - cumulative;
  if (tid < 256 && above < k && above + count >= k) {
    s.pivot = tid; s.rank = k-above; s.active = count;
  }
  __syncthreads();
  const int bin = s.pivot, remaining = s.rank, boundary_size = s.active;
  __syncthreads();
  if (tid == 0) { s.count = 0; s.emitted = 0; }
  __syncthreads();
  KeyRange local_range{0xffffffffu,0};
  for (int base = 0; base < n; base += Threads) {
    const int i = base + tid;
    const float value = i < n ? input[i] : 0.f;
    const int digit = coarse_bin(value);
    const bool greater = i < n && digit > bin;
    const bool boundary = i < n && digit == bin;
    const int pos = reserve_wave(greater, &s.emitted);
    if (greater) s.selected[pos] = i;
    if (boundary_size <= Capacity) {
      const int dest = reserve_wave(boundary, &s.count);
      if (boundary) { s.keys[dest] = key(value); s.ids[dest] = i; }
    } else if (boundary) {
      const uint32_t v=key(value);
      local_range.low=::min(local_range.low,v);
      local_range.high=::max(local_range.high,v);
    }
  }
  __syncthreads();
  if (boundary_size > Capacity) {
    const KeyRange range=hipcub::BlockReduce<KeyRange, Threads>(s.temp.range).Reduce(local_range,MergeRange{});
    if (tid==0) { s.low=range.low; s.high=range.high; }
    __syncthreads();
    const uint32_t low=s.low,high=s.high;
    __syncthreads();
    range_select(input, n, k, s, low, high, remaining);
    return;
  }
  exact_select<true>(input, boundary_size, s, remaining, k, k-remaining);
  return;
}


template <class Row, int K, int Threads>
__device__ bool try_sample(Row input, int n, int k, Shared<K, Threads>& s) {
  constexpr int capacity = Shared<K, Threads>::capacity;
  constexpr int SampleItems = Samples / Threads;
  const int tid = threadIdx.x;
  uint32_t samples[SampleItems];
  for (int j = 0; j < SampleItems; ++j) {
    const int sample = tid * SampleItems + j;
    samples[j] = key(input[int64_t(sample) * n / Samples]);
  }
  const int target = k + min(k / 2, (capacity - k + 1) / 2);
  int proposal_rank = min(Samples, max(1, int((int64_t(target) * Samples + n - 1) / n)));
  int min_rank = 1, max_rank = Samples;
  const int proposals = k == 512 && n >= 131072 && gridDim.x <= 6 ? 3 : 1;
  for (int attempt = 0; attempt < proposals; ++attempt) {
    if (tid == 0) s.count = 0;
    __syncthreads();
    sample_select(samples, proposal_rank, s);
    const uint32_t pivot = s.pivot;
    int equal = 0;
    bool has_nan = false;
    // Full-row certification and collection share the same scan.
    for (int base = 0; base < n; base += Threads) {
      const int i = base + tid;
      const float score = i < n ? input[i] : 0.f;
      has_nan |= (__float_as_uint(score) & 0x7fffffffu) > 0x7f800000u;
      const uint32_t value = key(score);
      const bool greater = i < n && value > pivot;
      equal += i < n && value == pivot;
      const int dest = reserve_wave(greater, &s.count);
      if (greater && dest < capacity) {
        s.keys[dest] = value;
        s.ids[dest] = i;
      }
    }
    if (__syncthreads_or(has_nan)) {
      if (tid == 0) s.has_nan = true;
      __syncthreads();
      return true;
    }
    const int equal_total = hipcub::BlockReduce<int, Threads>(s.temp.reduce).Sum(equal);
    if (tid == 0) s.equal = equal_total;
    __syncthreads();
    const int greater = s.count;
    if (greater <= k && greater + s.equal >= k) {
      for (int i = tid; i < greater; i += Threads) s.selected[i] = s.ids[i];
      if (tid == 0) s.eq_used = 0;
      __syncthreads();
      for (int base = 0; base < n && s.eq_used < k - greater; base += Threads) {
        const int i = base + tid;
        const int match = i < n && key(input[i]) == pivot;
        int pos = 0, total = 0;
        hipcub::BlockScan<int, Threads>(s.temp.scan).ExclusiveSum(match, pos, total);
        __syncthreads();
        const int out = greater + s.eq_used + pos;
        if (match && out < k) s.selected[out] = i;
        __syncthreads();
        if (tid == 0) s.eq_used += total;
        __syncthreads();
      }
      return true;
    }
    if (greater >= k && greater <= capacity) {
      exact_select<true>(input, greater, s, k, k);
      return true;
    }
    // A truncated or underfilled candidate set can never commit output.
    if (greater < k) min_rank = proposal_rank + 1;
    else max_rank = proposal_rank - 1;
    if (min_rank > max_rank) break;
    const int denominator = max(greater, 1);
    const int next_rank = int((int64_t(proposal_rank) * target + denominator / 2) / denominator);
    proposal_rank = max(min_rank, min(max_rank, next_rank));
    __syncthreads();
  }
  return false;
}

template <int K, int Threads>
union Storage {
  static constexpr int items = (K + Threads - 1) / Threads;
  using Sort = hipcub::BlockRadixSort<Entry, Threads, items>;
  Shared<K, Threads> selection;
  typename Sort::TempStorage sort;
  Entry output[K];
};

template <int K, int Threads>
union IndicesOnlyStorage {
  Shared<K, Threads> selection;
  typename std::conditional<
      (K <= 512),
      typename hipcub::WarpMergeSort<int, (K <= 512 ? K / 64 : 1), 64>::TempStorage,
      typename hipcub::BlockRadixSort<unsigned, Threads, (K + Threads - 1) / Threads>::TempStorage
  >::type sort_temp;
};

template <class Word, int K>
__global__ __launch_bounds__(1024) void adaptive_compact_proposal_kernel(
    TopkSelectArgs args, uint32_t* pivots, int* counts, int* nan_flags) {
  __shared__ Shared<K, 1024> s;
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int width = args.vocab_size;
  const int k = args.topk;
  const int n = args.end_ptr ? min(width, max(0, args.end_ptr[row])) : width;
  if (tid == 0) {
    counts[row] = 0;
    pivots[row] = UINT_MAX;
    nan_flags[row] = 0;
    s.has_nan = false;
  }
  __syncthreads();
  if (n <= k || n < 32768) return;
  const auto* scores = static_cast<const Word*>(args.input) + int64_t(row) * args.stride_input_batch;
  const ScoreRow<Word> input{scores};
  if (n > 131072) {
    constexpr int LongSamples = 32768;
    constexpr int LongItems = LongSamples / 1024;
    uint32_t samples[LongItems];
    for (int j = 0; j < LongItems; ++j) {
      const int sid = tid * LongItems + j;
      const float fv = input[int64_t(sid) * n / LongSamples];
      if (isnan(fv)) s.has_nan = true;
      samples[j] = key(fv);
    }
    const int proposed = int((int64_t(k + k / 2) * LongSamples + n - 1) / n);
    const int rank = min(LongSamples, max(1, proposed));
    sample_select(samples, rank, s);
  } else {
    constexpr int SampleItems = Samples / 1024;
    uint32_t samples[SampleItems];
    for (int j = 0; j < SampleItems; ++j) {
      const int sid = tid * SampleItems + j;
      const float fv = input[int64_t(sid) * n / Samples];
      if (isnan(fv)) s.has_nan = true;
      samples[j] = key(fv);
    }
    const int proposed = int((int64_t(k + k / 2) * Samples + n - 1) / n);
    const int rank = min(Samples, max(1, proposed));
    sample_select(samples, rank, s);
  }
  if (tid == 0) {
    pivots[row] = s.pivot;
    if (s.has_nan) nan_flags[row] = 1;
  }
}

template <class Word, int K>
__global__ __launch_bounds__(256) void adaptive_parallel_compact_kernel(
    TopkSelectArgs args, const uint32_t* pivots, uint32_t* cand_keys,
    int* cand_ids, int* counts, int* nan_flags, int splits) {
  using LocalScan = hipcub::BlockScan<int, 256>;
  __shared__ typename LocalScan::TempStorage temp;
  __shared__ int global_offset;
  const int row = blockIdx.y;
  const int part = blockIdx.x;
  const int tid = threadIdx.x;
  const int width = args.vocab_size;
  const int k = args.topk;
  const int n = args.end_ptr ? min(width, max(0, args.end_ptr[row])) : width;
  if (n <= k || n < 32768) return;

  constexpr int Capacity = Shared<K, 1024>::capacity;
  const int segment = ((n + splits * 256 - 1) / (splits * 256)) * 256;
  const int start = part * segment;
  const int end = min(n, start + segment);
  if (start >= end) return;

  const auto* scores = static_cast<const Word*>(args.input) + int64_t(row) * args.stride_input_batch;
  const ScoreRow<Word> input{scores};
  const uint32_t pivot = pivots[row];
  bool saw_nan = false;

  for (int base = start; base < end; base += 8 * 256) {
    uint32_t vals[8];
    uint32_t keep_bits = 0;
    int count = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int at = base + i * 256 + tid;
      const float fv = at < end ? input[at] : 0.0f;
      const uint32_t v = at < end ? key(fv) : 0;
      vals[i] = v;
      if (at < end && isnan(fv)) saw_nan = true;
      const bool keep = at < end && v > pivot;
      keep_bits |= uint32_t(keep) << i;
      count += keep;
    }
    int prefix = 0, total = 0;
    LocalScan(temp).ExclusiveSum(count, prefix, total);
    __syncthreads();
    if (tid == 0) {
      global_offset = total ? atomicAdd(counts + row, total) : 0;
    }
    __syncthreads();
    if (total) {
      int out = global_offset + prefix;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        if ((keep_bits >> i) & 1u) {
          if (out < Capacity) {
            cand_keys[int64_t(row) * Capacity + out] = vals[i];
            cand_ids[int64_t(row) * Capacity + out] = base + i * 256 + tid;
          }
          ++out;
        }
      }
    }
    __syncthreads();
  }
  if (saw_nan) atomicExch(nan_flags + row, 1);
}

template <class Word, int K, int Threads, bool SuppliedCandidates = false>
__global__ __launch_bounds__(Threads) void adaptive_topk_indices_kernel(
    TopkSelectArgs args, bool index64,
    const uint32_t* cand_keys = nullptr, const int* cand_ids = nullptr,
    const int* cand_counts = nullptr, const int* nan_flags = nullptr) {
  __shared__ IndicesOnlyStorage<K, Threads> storage;
  auto& selection = storage.selection;
  const int row = blockIdx.x;
  const int k = args.topk;
  const int width = args.vocab_size;
  const int n = args.end_ptr ? min(width, max(0, args.end_ptr[row])) : width;
  const int count = min(n, k);
  const auto* scores = static_cast<const Word*>(args.input);
  if (n) scores += int64_t(row) * args.stride_input_batch;
  const ScoreRow<Word> input{scores};
  const int tid = threadIdx.x;
  if (tid == 0) selection.has_nan = (SuppliedCandidates && nan_flags && nan_flags[row] != 0);
  __syncthreads();

  if (n <= k) {
    for (int i = tid; i < n; i += Threads) selection.selected[i] = i;
  } else if constexpr (SuppliedCandidates) {
    constexpr int Capacity = Shared<K, Threads>::capacity;
    const int c = cand_counts[row];
    if (!selection.has_nan && n >= 32768 && c >= k && c <= Capacity) {
      for (int i = tid; i < c; i += Threads) {
        selection.keys[i] = cand_keys[int64_t(row) * Capacity + i];
        selection.ids[i] = cand_ids[int64_t(row) * Capacity + i];
      }
      if (tid == 0) {
        selection.count = c;
        selection.rank = k;
        selection.emitted = 0;
        selection.eq_used = 0;
      }
      __syncthreads();
      exact_select<true>(input, c, selection, k, k);
    } else if (!selection.has_nan) {
      coarse_select(input, n, k, selection);
    }
  } else if (n < 32768 || !try_sample(input, n, k, selection)) {
    coarse_select(input, n, k, selection);
  }
  __syncthreads();
  if (selection.has_nan) {
    if (args.abort_when_nan_found) __builtin_trap();
    if (tid == 0) {
      const int64_t dst = int64_t(row) * args.stride_output_index_batch;
      if (index64) static_cast<int64_t*>(args.output_index)[dst] = 0x3f3f3f3f;
      else static_cast<int32_t*>(args.output_index)[dst] = 0x3f3f3f3f;
    }
    return;
  }

  const int offset = args.output_idx_offset ? args.output_idx_offset[row] : 0;
  const int64_t dst = int64_t(row) * args.stride_output_index_batch;

  if (!args.sorted_index || n <= k) {
    if (index64) {
      auto* out = static_cast<int64_t*>(args.output_index) + dst;
      for (int j = tid; j < k; j += Threads)
        out[j] = j < count ? int64_t(selection.selected[j] + offset) : int64_t(args.idx_oob_fill_value);
    } else {
      auto* out = static_cast<int32_t*>(args.output_index) + dst;
      for (int j = tid; j < k; j += Threads)
        out[j] = j < count ? int32_t(selection.selected[j] + offset) : int32_t(args.idx_oob_fill_value);
    }
    return;
  }

  if constexpr (K <= 512) {
    constexpr int WItems = K / 64;
    if (tid < 64) {
      int vals[WItems];
      #pragma unroll
      for (int i = 0; i < WItems; ++i) {
        const int idx = tid * WItems + i;
        vals[i] = idx < count ? selection.selected[idx] : INT_MAX;
      }
      using WSort = hipcub::WarpMergeSort<int, WItems, 64>;
      WSort(storage.sort_temp).Sort(vals, rocprim::less<int>{});
      if (index64) {
        auto* out = static_cast<int64_t*>(args.output_index) + dst;
        #pragma unroll
        for (int i = 0; i < WItems; ++i) {
          const int j = tid * WItems + i;
          if (j < k) out[j] = j < count ? int64_t(vals[i] + offset) : int64_t(args.idx_oob_fill_value);
        }
      } else {
        auto* out = static_cast<int32_t*>(args.output_index) + dst;
        #pragma unroll
        for (int i = 0; i < WItems; ++i) {
          const int j = tid * WItems + i;
          if (j < k) out[j] = j < count ? int32_t(vals[i] + offset) : int32_t(args.idx_oob_fill_value);
        }
      }
    }
    return;
  } else {
    constexpr int items = (K + Threads - 1) / Threads;
    unsigned keys[items];
    for (int i = 0; i < items; ++i) {
      const int j = tid * items + i;
      keys[i] = j < count ? static_cast<unsigned>(selection.selected[j]) : 0xffffffffu;
    }
    __syncthreads();
    hipcub::BlockRadixSort<unsigned, Threads, items>(storage.sort_temp).Sort(keys, 0, column_bits + 1);
    if (index64) {
      auto* out = static_cast<int64_t*>(args.output_index) + dst;
      for (int i = 0; i < items; ++i) {
        const int j = tid * items + i;
        if (j < k) out[j] = j < count ? int64_t(int(keys[i]) + offset) : int64_t(args.idx_oob_fill_value);
      }
    } else {
      auto* out = static_cast<int32_t*>(args.output_index) + dst;
      for (int i = 0; i < items; ++i) {
        const int j = tid * items + i;
        if (j < k) out[j] = j < count ? int32_t(int(keys[i]) + offset) : int32_t(args.idx_oob_fill_value);
      }
    }
  }
}

// Per-device reusable workspace for 3-kernel parallel candidate compaction (CUDA-graph safe once sized)
struct CompactWorkspace {
  uint32_t* keys = nullptr;
  int* ids = nullptr;
  uint32_t* pivots = nullptr;
  int* counts = nullptr;
  int* nan_flags = nullptr;
  size_t cap_elems = 0;
  size_t cap_rows = 0;

  void ensure(size_t rows, size_t capacity) {
    const size_t need_elems = rows * capacity;
    if (need_elems > cap_elems) {
      if (keys) hipFree(keys);
      if (ids) hipFree(ids);
      size_t alloc_elems = need_elems < 64 * 4096 ? 64 * 4096 : need_elems;
      hipMalloc(&keys, alloc_elems * sizeof(uint32_t));
      hipMalloc(&ids, alloc_elems * sizeof(int));
      cap_elems = alloc_elems;
    }
    if (rows > cap_rows) {
      if (pivots) hipFree(pivots);
      if (counts) hipFree(counts);
      if (nan_flags) hipFree(nan_flags);
      size_t alloc_rows = rows < 64 ? 64 : rows;
      hipMalloc(&pivots, alloc_rows * sizeof(uint32_t));
      hipMalloc(&counts, alloc_rows * sizeof(int));
      hipMalloc(&nan_flags, alloc_rows * sizeof(int));
      cap_rows = alloc_rows;
    }
  }
};

CompactWorkspace& get_compact_workspace() {
  static CompactWorkspace ws[16];
  int dev = 0;
  hipGetDevice(&dev);
  return ws[dev & 15];
}

template <class Word, int K>
void launch_3kernel_indices(const TopkSelectArgs& args, bool index64) {
  constexpr int Capacity = Shared<K, 1024>::capacity;
  auto& ws = get_compact_workspace();
  ws.ensure(args.batch_size, Capacity);
  int splits = args.vocab_size >= 131072 ? 64 : 16;
  if (args.batch_size * splits > 512) splits = max(4, 512 / int(args.batch_size));
  hipLaunchKernelGGL((adaptive_compact_proposal_kernel<Word, K>),
                     dim3(args.batch_size), dim3(1024), 0, args.stream,
                     args, ws.pivots, ws.counts, ws.nan_flags);
  hipLaunchKernelGGL((adaptive_parallel_compact_kernel<Word, K>),
                     dim3(splits, args.batch_size), dim3(256), 0, args.stream,
                     args, ws.pivots, ws.keys, ws.ids, ws.counts, ws.nan_flags, splits);
  hipLaunchKernelGGL((adaptive_topk_indices_kernel<Word, K, 1024, true>),
                     dim3(args.batch_size), dim3(1024), 0, args.stream,
                     args, index64, ws.keys, ws.ids, ws.counts, ws.nan_flags);
}

template <class Word, class Index, int K, int Threads>
__device__ void write_adaptive_outputs(const TopkSelectArgs& args, int row, int count, const Entry* output) {
  if (args.return_value)
    write_outputs<Word, Index, Threads, false, true>(args, row, count, output, nullptr);
  else
    write_outputs<Word, Index, Threads, false, false>(args, row, count, output, nullptr);
}

template <class Word, int K, int Threads>
__global__ __launch_bounds__(Threads) void adaptive_topk_kernel(TopkSelectArgs args, bool index64) {
  __shared__ Storage<K, Threads> storage;
  auto& selection = storage.selection;
  const int row = blockIdx.x;
  const int k = args.topk;
  const int width = args.vocab_size;
  const int n = args.end_ptr ? min(width, max(0, args.end_ptr[row])) : width;
  const int count = min(n, k);
  const auto* scores = static_cast<const Word*>(args.input);
  if (n) scores += int64_t(row) * args.stride_input_batch;
  const ScoreRow<Word> input{scores};
  const int tid = threadIdx.x;
  if (tid == 0) selection.has_nan = false;
  __syncthreads();
  if (n <= k) {
    for (int i = tid; i < n; i += Threads) selection.selected[i] = i;
  } else if (n < 32768 || !try_sample(input, n, k, selection)) {
    coarse_select(input, n, k, selection);
  }
  __syncthreads();
  if (selection.has_nan) {
    if (args.abort_when_nan_found) __builtin_trap();
    if (tid == 0) {
      const int64_t dst = int64_t(row) * args.stride_output_index_batch;
      if (index64) static_cast<int64_t*>(args.output_index)[dst] = 0x3f3f3f3f;
      else static_cast<int32_t*>(args.output_index)[dst] = 0x3f3f3f3f;
    }
    return;
  }

  constexpr int items = Storage<K, Threads>::items;
  Entry keys[items];
  for (int i = 0; i < items; ++i) {
    const int j = tid * items + i;
    keys[i] = 0;
    if (j < count) {
      const unsigned column = selection.selected[j];
      keys[i] = args.sorted_value ? pack(scores[column], column, false)
                                  : Entry(column_mask + 1u - column);
    }
  }
  __syncthreads();
  if (args.sorted_value || (args.sorted_index && n > k)) {
    typename Storage<K, Threads>::Sort(storage.sort).SortDescending(
        keys, 0, args.sorted_value ? 8 * sizeof(Word) + payload_bits : column_bits + 1);
    __syncthreads();
  }
  for (int i = 0; i < items; ++i) {
    const int j = tid * items + i;
    if (j < count) {
      Entry entry = keys[i];
      if (!args.sorted_value) {
        const unsigned column = column_mask + 1u - entry;
        entry = args.return_value ? pack(scores[column], column, false)
                                  : Entry(column_mask - column) << 1;
      }
      storage.output[j] = entry;
    }
  }
  __syncthreads();
  if (index64) write_adaptive_outputs<Word, int64_t, K, Threads>(args, row, count, storage.output);
  else write_adaptive_outputs<Word, int32_t, K, Threads>(args, row, count, storage.output);
}

template <class Word>
void launch_adaptive(const TopkSelectArgs& args, bool index64) {
  const dim3 grid(args.batch_size);
  if (!args.return_value && !args.sorted_value) {
    // Allow env override for A/B testing: DEEP_SELECT_3KERNEL=0 (off), 1 (force on for W>=32K), auto (default)
    static const int split_mode = [] {
      const char* v = std::getenv("DEEP_SELECT_3KERNEL");
      if (!v || !v[0]) return 2; // auto
      return std::atoi(v);
    }();
    const bool use_3k =
        args.topk <= 2048 && args.vocab_size >= 32768 &&
        ((split_mode == 1) ||
         (split_mode == 2 && ((args.batch_size <= 24 && args.vocab_size >= 32768) || (args.batch_size <= 40 && args.vocab_size >= 65536))));
    if (use_3k) {
      if (args.topk <= 256) launch_3kernel_indices<Word, 256>(args, index64);
      else if (args.topk <= 512) launch_3kernel_indices<Word, 512>(args, index64);
      else if (args.topk <= 1024) launch_3kernel_indices<Word, 1024>(args, index64);
      else launch_3kernel_indices<Word, 2048>(args, index64);
      return;
    }
    if (args.topk <= 256) {
      if (args.vocab_size >= 32768 && args.batch_size >= 512)
        hipLaunchKernelGGL((adaptive_topk_indices_kernel<Word, 256, 256>), grid, dim3(256), 0, args.stream, args, index64);
      else
        hipLaunchKernelGGL((adaptive_topk_indices_kernel<Word, 256, 1024>), grid, dim3(1024), 0, args.stream, args, index64);
    } else if (args.topk <= 512) {
      hipLaunchKernelGGL((adaptive_topk_indices_kernel<Word, 512, 1024>), grid, dim3(1024), 0, args.stream, args, index64);
    } else if (args.topk <= 1024) {
      hipLaunchKernelGGL((adaptive_topk_indices_kernel<Word, 1024, 1024>), grid, dim3(1024), 0, args.stream, args, index64);
    } else if (args.topk <= 2048) {
      hipLaunchKernelGGL((adaptive_topk_indices_kernel<Word, 2048, 1024>), grid, dim3(1024), 0, args.stream, args, index64);
    } else {
      hipLaunchKernelGGL((adaptive_topk_indices_kernel<Word, 4096, 256>), grid, dim3(256), 0, args.stream, args, index64);
    }
    return;
  }
  if (args.topk <= 256)
    hipLaunchKernelGGL((adaptive_topk_kernel<Word, 256, 256>), grid, dim3(256), 0, args.stream, args, index64);
  else if (args.topk <= 512)
    hipLaunchKernelGGL((adaptive_topk_kernel<Word, 512, 256>), grid, dim3(256), 0, args.stream, args, index64);
  else if (args.topk <= 1024)
    hipLaunchKernelGGL((adaptive_topk_kernel<Word, 1024, 256>), grid, dim3(256), 0, args.stream, args, index64);
  else if (args.topk <= 2048)
    hipLaunchKernelGGL((adaptive_topk_kernel<Word, 2048, 256>), grid, dim3(256), 0, args.stream, args, index64);
  else
    hipLaunchKernelGGL((adaptive_topk_kernel<Word, 4096, 256>), grid, dim3(256), 0, args.stream, args, index64);
}

} // namespace

void run_adaptive_topk(const TopkSelectArgs& args, bool bf16, bool index64) {
  if (bf16) launch_adaptive<uint16_t>(args, index64);
  else launch_adaptive<uint32_t>(args, index64);
}

} // namespace topk_select_hcu
