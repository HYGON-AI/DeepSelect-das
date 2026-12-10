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


// ============================================================================
// Radix Bit-Filtering TopK (BF16: 12-4, FP32: 12-10-10)
// Decoupled selection + 256-thread BlockRadixSort epilogue for sorted_value / sorted_index.
// ============================================================================
namespace radix11 {

constexpr int kThreads = 1024;
constexpr int kEpiThreads = 256;
constexpr int kBins12 = 4096;
constexpr int kBins11 = 2048;
constexpr int kBins10 = 1024;
constexpr int kBins4 = 16;
constexpr int kCandCapBF16 = 3072;
constexpr int kCandCapFP32 = 1984;

__device__ __forceinline__ bool is_nan_u16(uint16_t b) {
  return (b & 0x7FFFu) > 0x7F80u;
}
__device__ __forceinline__ uint16_t ord_u16(uint16_t b) {
  b = (b == 0x8000u) ? static_cast<uint16_t>(0u) : b;
  return (b & 0x8000u) ? static_cast<uint16_t>(~b) : static_cast<uint16_t>(b | 0x8000u);
}
__device__ __forceinline__ bool is_nan_u32(uint32_t b) {
  return (b & 0x7FFFFFFFu) > 0x7F800000u;
}
__device__ __forceinline__ uint32_t ord_u32(uint32_t b) {
  b = (b == 0x80000000u) ? 0u : b;
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Descending prefix sum over `NBins` (1024, 2048, or 4096) with kThreads=1024 (16 wave64s).
// Outputs: thresh_bin, prefix_above (strictly > thresh_bin), thresh_cnt (count in thresh_bin).
template <int NBins>
__device__ __forceinline__ void find_threshold_desc(
    const uint32_t* __restrict__ hist,
    uint32_t target_k,
    uint32_t* __restrict__ wave_sums,
    uint32_t& smem_thresh_bin,
    uint32_t& smem_prefix_above,
    uint32_t& smem_thresh_cnt) {
  constexpr int kPerThread = NBins / kThreads; // 4 for 4096, 2 for 2048, 1 for 1024
  const int tid = threadIdx.x;
  const int lane = tid & 63;
  const int wave = tid >> 6;
  const int base_idx = (NBins - 1) - tid * kPerThread;

  uint32_t c0 = hist[base_idx];
  uint32_t c1 = (kPerThread >= 2) ? hist[base_idx - 1] : 0u;
  uint32_t c2 = (kPerThread == 4) ? hist[base_idx - 2] : 0u;
  uint32_t c3 = (kPerThread == 4) ? hist[base_idx - 3] : 0u;
  uint32_t v = c0 + c1 + c2 + c3;

#pragma unroll
  for (int off = 1; off < 64; off <<= 1) {
    uint32_t n = __shfl_up(v, off, 64);
    if (lane >= off) v += n;
  }
  if (lane == 63) wave_sums[wave] = v;
  __syncthreads();

  if (wave == 0) {
    uint32_t wv = (lane < 16) ? wave_sums[lane] : 0u;
#pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      uint32_t n = __shfl_up(wv, off, 64);
      if (lane >= off) wv += n;
    }
    if (lane < 16) wave_sums[lane] = wv;
  }
  __syncthreads();

  const uint32_t wave_off = (wave > 0) ? wave_sums[wave - 1] : 0u;
  const uint32_t incl_group = wave_off + v;
  const uint32_t excl0 = incl_group - (c0 + c1 + c2 + c3);
  const uint32_t incl0 = excl0 + c0;
  const uint32_t incl1 = incl0 + c1;
  const uint32_t incl2 = incl1 + c2;

  if (excl0 < target_k && incl0 >= target_k) {
    smem_thresh_bin = static_cast<uint32_t>(base_idx);
    smem_prefix_above = excl0;
    smem_thresh_cnt = c0;
  } else if constexpr (kPerThread >= 2) {
    if (incl0 < target_k && incl1 >= target_k) {
      smem_thresh_bin = static_cast<uint32_t>(base_idx - 1);
      smem_prefix_above = incl0;
      smem_thresh_cnt = c1;
    } else if constexpr (kPerThread == 4) {
      if (incl1 < target_k && incl2 >= target_k) {
        smem_thresh_bin = static_cast<uint32_t>(base_idx - 2);
        smem_prefix_above = incl1;
        smem_thresh_cnt = c2;
      } else if (incl2 < target_k && incl_group >= target_k) {
        smem_thresh_bin = static_cast<uint32_t>(base_idx - 3);
        smem_prefix_above = incl2;
        smem_thresh_cnt = c3;
      }
    }
  }
  __syncthreads();
}

// Descending prefix sum over <= 64 bins (single wave)
template <int NBins>
__device__ __forceinline__ void find_threshold_small_desc(
    const uint32_t* __restrict__ hist_small,
    uint32_t target_k,
    uint32_t& smem_thresh_bin,
    uint32_t& smem_prefix_above) {
  if (threadIdx.x < NBins) {
    const int lane = threadIdx.x;
    const uint32_t bin = static_cast<uint32_t>(NBins - 1 - lane);
    const uint32_t c = hist_small[bin];
    uint32_t v = c;
#pragma unroll
    for (int off = 1; off < NBins; off <<= 1) {
      uint32_t n = __shfl_up(v, off, 64);
      if (lane >= off) v += n;
    }
    const uint32_t excl = v - c;
    if (excl < target_k && v >= target_k) {
      smem_thresh_bin = bin;
      smem_prefix_above = excl;
    }
  }
  __syncthreads();
}

template <class Index>
__device__ __forceinline__ void resolve_lds_ties_out(
    uint32_t tie_avail,
    uint32_t need_ties,
    uint32_t gt_total,
    const uint32_t* __restrict__ tie_cols,
    Index* __restrict__ out_idx,
    int64_t idx_offset) {
  __syncthreads();
  const int tid = threadIdx.x;
  for (uint32_t idx = static_cast<uint32_t>(tid); idx < tie_avail; idx += kThreads) {
    const uint32_t my_c = tie_cols[idx];
    uint32_t rank = 0u;
    for (uint32_t j = 0u; j < tie_avail; ++j) {
      rank += (tie_cols[j] < my_c) ? 1u : 0u;
    }
    if (rank < need_ties) {
      out_idx[gt_total + rank] = static_cast<Index>(static_cast<int64_t>(my_c) + idx_offset);
    }
  }
}

template <class Word, class Index>
__device__ __forceinline__ void collect_ties_ordered_out(
    uint32_t row_len,
    uint32_t kth,
    uint32_t gt_total,
    uint32_t need_ties,
    const Word* __restrict__ row_ptr,
    Index* __restrict__ out_idx,
    int64_t idx_offset,
    uint32_t* __restrict__ wave_sums) {
  const int tid = threadIdx.x;
  const int lane = tid & 63;
  const int wave = tid >> 6;
  __syncthreads();
  uint32_t written_ties = 0u;
  for (uint32_t base = 0u; base < row_len && written_ties < need_ties; base += kThreads) {
    const uint32_t col = base + tid;
    uint32_t o = 0u;
    if (col < row_len) {
      if constexpr (sizeof(Word) == 2) o = static_cast<uint32_t>(ord_u16(row_ptr[col]));
      else o = ord_u32(row_ptr[col]);
    }
    const bool hit = (col < row_len) && (o == kth);
    const uint64_t mask = __ballot(hit);
    if (lane == 0) wave_sums[wave] = __popcll(mask);
    __syncthreads();
    if (wave == 0) {
      const uint32_t wv = (lane < 16) ? wave_sums[lane] : 0u;
      uint32_t ex = wv;
#pragma unroll
      for (int off = 1; off < 16; off <<= 1) {
        uint32_t n = __shfl_up(ex, off, 64);
        if (lane >= off) ex += n;
      }
      if (lane < 16) wave_sums[lane] = ex - wv;
      if (lane == 15) wave_sums[16] = ex;
    }
    __syncthreads();
    const uint32_t block_total = wave_sums[16];
    if (block_total > 0u) {
      if (hit) {
        const uint64_t low_mask = (lane == 0) ? 0ULL : ((1ULL << lane) - 1ULL);
        const uint32_t in_wave = __popcll(mask & low_mask);
        const uint32_t rank = written_ties + wave_sums[wave] + in_wave;
        if (rank < need_ties) {
          out_idx[gt_total + rank] = static_cast<Index>(static_cast<int64_t>(col) + idx_offset);
        }
      }
      written_ties += block_total;
    }
    __syncthreads();
  }
}

template <class Index, bool RawColForEpilogue>
__global__ void __launch_bounds__(kThreads) radix11_bf16_select_kernel(TopkSelectArgs args) {
  const uint32_t row = blockIdx.x;
  const int tid = threadIdx.x;
  uint32_t row_len = args.vocab_size;
  if (args.end_ptr != nullptr) {
    int e = args.end_ptr[row];
    row_len = e <= 0 ? 0u : (static_cast<uint32_t>(e) < args.vocab_size ? static_cast<uint32_t>(e) : args.vocab_size);
  }
  const uint32_t topk = args.topk;
  Index* __restrict__ out_idx =
      static_cast<Index*>(args.output_index) + static_cast<int64_t>(row) * args.stride_output_index_batch;
  const int64_t idx_offset =
      RawColForEpilogue ? 0 : (args.output_idx_offset ? static_cast<int64_t>(args.output_idx_offset[row]) : 0);

  if (row_len <= topk) {
    if constexpr (!RawColForEpilogue) {
      for (uint32_t i = tid; i < row_len; i += kThreads) {
        out_idx[i] = static_cast<Index>(static_cast<int64_t>(i) + idx_offset);
      }
      const Index oob = static_cast<Index>(args.idx_oob_fill_value);
      for (uint32_t i = row_len + tid; i < topk; i += kThreads) {
        out_idx[i] = oob;
      }
    }
    return;
  }

  const uint16_t* __restrict__ row_ptr =
      static_cast<const uint16_t*>(args.input) + static_cast<int64_t>(row) * args.stride_input_batch;

  __shared__ uint32_t smem_hist[kBins12];
  __shared__ uint32_t smem_sub_hist[kBins4];
  __shared__ uint32_t smem_wave[17];
  __shared__ uint32_t smem_cand[kCandCapBF16];
  __shared__ uint32_t smem_has_nan;
  __shared__ uint32_t smem_b0, smem_above0, smem_cnt0;
  __shared__ uint32_t smem_sub_b, smem_sub_above;
  __shared__ uint32_t smem_gt_cnt, smem_tie_cnt, smem_cand_cnt;

#pragma unroll
  for (int i = 0; i < 4; ++i) smem_hist[tid + i * kThreads] = 0u;
  if (tid < kBins4) smem_sub_hist[tid] = 0u;
  if (tid == 0) {
    smem_has_nan = 0u;
    smem_gt_cnt = 0u;
    smem_cand_cnt = 0u;
  }
  __syncthreads();

  uint32_t local_nan = 0u;
  const uint32_t vec_end = row_len & ~7u;
  const bool aligned16 = (reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u;
  if (aligned16) {
    const uint4* __restrict__ vptr = reinterpret_cast<const uint4*>(row_ptr);
    const uint32_t nvec = vec_end >> 3;
    for (uint32_t vi = tid; vi < nvec; vi += kThreads) {
      uint4 v = vptr[vi];
      uint16_t lanes[8];
      lanes[0] = v.x & 0xFFFFu; lanes[1] = v.x >> 16;
      lanes[2] = v.y & 0xFFFFu; lanes[3] = v.y >> 16;
      lanes[4] = v.z & 0xFFFFu; lanes[5] = v.z >> 16;
      lanes[6] = v.w & 0xFFFFu; lanes[7] = v.w >> 16;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        local_nan |= static_cast<uint32_t>(is_nan_u16(lanes[j]));
        atomicAdd(&smem_hist[ord_u16(lanes[j]) >> 4], 1u);
      }
    }
    for (uint32_t i = vec_end + tid; i < row_len; i += kThreads) {
      uint16_t b = row_ptr[i];
      local_nan |= static_cast<uint32_t>(is_nan_u16(b));
      atomicAdd(&smem_hist[ord_u16(b) >> 4], 1u);
    }
  } else {
    for (uint32_t i = tid; i < row_len; i += kThreads) {
      uint16_t b = row_ptr[i];
      local_nan |= static_cast<uint32_t>(is_nan_u16(b));
      atomicAdd(&smem_hist[ord_u16(b) >> 4], 1u);
    }
  }
  if (local_nan) smem_has_nan = 1u;
  __syncthreads();

  if (smem_has_nan) {
    if (args.abort_when_nan_found) __builtin_trap();
    if (tid == 0) out_idx[0] = static_cast<Index>(0x3F3F3F3F);
    return;
  }

  find_threshold_desc<kBins12>(smem_hist, topk, smem_wave, smem_b0, smem_above0, smem_cnt0);
  const uint32_t b0 = smem_b0;
  const uint32_t above0 = smem_above0;
  const uint32_t cnt0 = smem_cnt0;
  const uint32_t rem0 = topk - above0;
  const bool fast_lds = (cnt0 <= kCandCapBF16);

  if (aligned16) {
    const uint4* __restrict__ vptr = reinterpret_cast<const uint4*>(row_ptr);
    const uint32_t nvec = vec_end >> 3;
    for (uint32_t vi = tid; vi < nvec; vi += kThreads) {
      uint4 v = vptr[vi];
      uint16_t lanes[8];
      lanes[0] = v.x & 0xFFFFu; lanes[1] = v.x >> 16;
      lanes[2] = v.y & 0xFFFFu; lanes[3] = v.y >> 16;
      lanes[4] = v.z & 0xFFFFu; lanes[5] = v.z >> 16;
      lanes[6] = v.w & 0xFFFFu; lanes[7] = v.w >> 16;
      const uint32_t base_col = vi << 3;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint16_t o = ord_u16(lanes[j]);
        const uint32_t bin = o >> 4;
        if (bin > b0) {
          uint32_t dst = atomicAdd(&smem_gt_cnt, 1u);
          out_idx[dst] = static_cast<Index>(static_cast<int64_t>(base_col + j) + idx_offset);
        } else if (bin == b0) {
          const uint32_t sub = o & 0xFu;
          atomicAdd(&smem_sub_hist[sub], 1u);
          if (fast_lds) {
            uint32_t p = atomicAdd(&smem_cand_cnt, 1u);
            smem_cand[p] = (sub << 23) | (base_col + j);
          }
        }
      }
    }
    for (uint32_t i = vec_end + tid; i < row_len; i += kThreads) {
      const uint16_t o = ord_u16(row_ptr[i]);
      const uint32_t bin = o >> 4;
      if (bin > b0) {
        uint32_t dst = atomicAdd(&smem_gt_cnt, 1u);
        out_idx[dst] = static_cast<Index>(static_cast<int64_t>(i) + idx_offset);
      } else if (bin == b0) {
        const uint32_t sub = o & 0xFu;
        atomicAdd(&smem_sub_hist[sub], 1u);
        if (fast_lds) {
          uint32_t p = atomicAdd(&smem_cand_cnt, 1u);
          smem_cand[p] = (sub << 23) | i;
        }
      }
    }
  } else {
    for (uint32_t i = tid; i < row_len; i += kThreads) {
      const uint16_t o = ord_u16(row_ptr[i]);
      const uint32_t bin = o >> 4;
      if (bin > b0) {
        uint32_t dst = atomicAdd(&smem_gt_cnt, 1u);
        out_idx[dst] = static_cast<Index>(static_cast<int64_t>(i) + idx_offset);
      } else if (bin == b0) {
        const uint32_t sub = o & 0xFu;
        atomicAdd(&smem_sub_hist[sub], 1u);
        if (fast_lds) {
          uint32_t p = atomicAdd(&smem_cand_cnt, 1u);
          smem_cand[p] = (sub << 23) | i;
        }
      }
    }
  }
  __syncthreads();

  find_threshold_small_desc<kBins4>(smem_sub_hist, rem0, smem_sub_b, smem_sub_above);
  const uint32_t sub_b = smem_sub_b;
  const uint32_t gt_total = above0 + smem_sub_above;
  const uint32_t need_ties = topk - gt_total;
  const uint32_t tie_avail = smem_sub_hist[sub_b];
  const bool ordered_ties = (tie_avail > need_ties);
  const bool lds_ties = fast_lds && ordered_ties && (tie_avail <= kCandCapBF16);
  if (tid == 0) smem_tie_cnt = lds_ties ? 0u : gt_total;
  __syncthreads();

  const uint16_t kth_u16 = static_cast<uint16_t>((b0 << 4) | sub_b);
  if (fast_lds) {
    const uint32_t ncand = smem_cand_cnt;
    for (uint32_t i = tid; i < ncand; i += kThreads) {
      const uint32_t packed = smem_cand[i];
      const uint32_t sub = packed >> 23;
      const uint32_t col = packed & 0x7FFFFFu;
      if (sub > sub_b) {
        uint32_t dst = atomicAdd(&smem_gt_cnt, 1u);
        out_idx[dst] = static_cast<Index>(static_cast<int64_t>(col) + idx_offset);
      } else if (sub == sub_b) {
        if (!ordered_ties) {
          uint32_t dst = atomicAdd(&smem_tie_cnt, 1u);
          if (dst < topk) {
            out_idx[dst] = static_cast<Index>(static_cast<int64_t>(col) + idx_offset);
          }
        } else if (lds_ties) {
          uint32_t p = atomicAdd(&smem_tie_cnt, 1u);
          smem_hist[p] = col;
        }
      }
    }
    if (!ordered_ties) return;
    if (lds_ties) {
      resolve_lds_ties_out<Index>(tie_avail, need_ties, gt_total, smem_hist, out_idx, idx_offset);
      return;
    }
  } else {
    if (aligned16) {
      const uint4* __restrict__ vptr = reinterpret_cast<const uint4*>(row_ptr);
      const uint32_t nvec = vec_end >> 3;
      for (uint32_t vi = tid; vi < nvec; vi += kThreads) {
        uint4 v = vptr[vi];
        uint16_t lanes[8];
        lanes[0] = v.x & 0xFFFFu; lanes[1] = v.x >> 16;
        lanes[2] = v.y & 0xFFFFu; lanes[3] = v.y >> 16;
        lanes[4] = v.z & 0xFFFFu; lanes[5] = v.z >> 16;
        lanes[6] = v.w & 0xFFFFu; lanes[7] = v.w >> 16;
        const uint32_t base_col = vi << 3;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const uint16_t o = ord_u16(lanes[j]);
          if ((o >> 4) == b0) {
            if (o > kth_u16) {
              uint32_t dst = atomicAdd(&smem_gt_cnt, 1u);
              out_idx[dst] = static_cast<Index>(static_cast<int64_t>(base_col + j) + idx_offset);
            } else if (o == kth_u16 && !ordered_ties) {
              uint32_t dst = atomicAdd(&smem_tie_cnt, 1u);
              if (dst < topk) {
                out_idx[dst] = static_cast<Index>(static_cast<int64_t>(base_col + j) + idx_offset);
              }
            }
          }
        }
      }
      for (uint32_t i = vec_end + tid; i < row_len; i += kThreads) {
        const uint16_t o = ord_u16(row_ptr[i]);
        if ((o >> 4) == b0) {
          if (o > kth_u16) {
            uint32_t dst = atomicAdd(&smem_gt_cnt, 1u);
            out_idx[dst] = static_cast<Index>(static_cast<int64_t>(i) + idx_offset);
          } else if (o == kth_u16 && !ordered_ties) {
            uint32_t dst = atomicAdd(&smem_tie_cnt, 1u);
            if (dst < topk) {
              out_idx[dst] = static_cast<Index>(static_cast<int64_t>(i) + idx_offset);
            }
          }
        }
      }
    } else {
      for (uint32_t i = tid; i < row_len; i += kThreads) {
        const uint16_t o = ord_u16(row_ptr[i]);
        if ((o >> 4) == b0) {
          if (o > kth_u16) {
            uint32_t dst = atomicAdd(&smem_gt_cnt, 1u);
            out_idx[dst] = static_cast<Index>(static_cast<int64_t>(i) + idx_offset);
          } else if (o == kth_u16 && !ordered_ties) {
            uint32_t dst = atomicAdd(&smem_tie_cnt, 1u);
            if (dst < topk) {
              out_idx[dst] = static_cast<Index>(static_cast<int64_t>(i) + idx_offset);
            }
          }
        }
      }
    }
  }

  if (ordered_ties) {
    collect_ties_ordered_out<uint16_t, Index>(
        row_len, kth_u16, gt_total, need_ties, row_ptr, out_idx, idx_offset, smem_wave);
  }
}

template <class Index, bool RawColForEpilogue>
__global__ void __launch_bounds__(kThreads) radix11_fp32_select_kernel(TopkSelectArgs args) {
  const uint32_t row = blockIdx.x;
  const int tid = threadIdx.x;
  uint32_t row_len = args.vocab_size;
  if (args.end_ptr != nullptr) {
    int e = args.end_ptr[row];
    row_len = e <= 0 ? 0u : (static_cast<uint32_t>(e) < args.vocab_size ? static_cast<uint32_t>(e) : args.vocab_size);
  }
  const uint32_t topk = args.topk;
  Index* __restrict__ out_idx =
      static_cast<Index*>(args.output_index) + static_cast<int64_t>(row) * args.stride_output_index_batch;
  const int64_t idx_offset =
      RawColForEpilogue ? 0 : (args.output_idx_offset ? static_cast<int64_t>(args.output_idx_offset[row]) : 0);

  if (row_len <= topk) {
    if constexpr (!RawColForEpilogue) {
      for (uint32_t i = tid; i < row_len; i += kThreads) {
        out_idx[i] = static_cast<Index>(static_cast<int64_t>(i) + idx_offset);
      }
      const Index oob = static_cast<Index>(args.idx_oob_fill_value);
      for (uint32_t i = row_len + tid; i < topk; i += kThreads) {
        out_idx[i] = oob;
      }
    }
    return;
  }

  const uint32_t* __restrict__ row_ptr =
      static_cast<const uint32_t*>(args.input) + static_cast<int64_t>(row) * args.stride_input_batch;

  __shared__ uint32_t smem_hist[kBins12];
  __shared__ uint32_t smem_wave[17];
  __shared__ uint32_t smem_cand_key[kCandCapFP32];
  __shared__ uint32_t smem_cand_col[kCandCapFP32];
  __shared__ uint32_t smem_has_nan;
  __shared__ uint32_t smem_b0, smem_above0, smem_cnt0;
  __shared__ uint32_t smem_b1, smem_above1, smem_cnt1;
  __shared__ uint32_t smem_b2, smem_above2, smem_cnt2;
  __shared__ uint32_t smem_gt_cnt, smem_tie_cnt, smem_cand_cnt;
  __shared__ uint32_t smem_kth, smem_gt_total, smem_need_ties, smem_ordered_ties;

#pragma unroll
  for (int i = 0; i < 4; ++i) smem_hist[tid + i * kThreads] = 0u;
  if (tid == 0) {
    smem_has_nan = 0u;
    smem_gt_cnt = 0u;
    smem_cand_cnt = 0u;
  }
  __syncthreads();

  uint32_t local_nan = 0u;
  const uint32_t vec_end = row_len & ~3u;
  const bool aligned16 = (reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u;
  if (aligned16) {
    const uint4* __restrict__ vptr = reinterpret_cast<const uint4*>(row_ptr);
    const uint32_t nvec = vec_end >> 2;
    for (uint32_t vi = tid; vi < nvec; vi += kThreads) {
      uint4 v = vptr[vi];
      uint32_t lanes[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        local_nan |= static_cast<uint32_t>(is_nan_u32(lanes[j]));
        atomicAdd(&smem_hist[ord_u32(lanes[j]) >> 20], 1u);
      }
    }
    for (uint32_t i = vec_end + tid; i < row_len; i += kThreads) {
      uint32_t b = row_ptr[i];
      local_nan |= static_cast<uint32_t>(is_nan_u32(b));
      atomicAdd(&smem_hist[ord_u32(b) >> 20], 1u);
    }
  } else {
    for (uint32_t i = tid; i < row_len; i += kThreads) {
      uint32_t b = row_ptr[i];
      local_nan |= static_cast<uint32_t>(is_nan_u32(b));
      atomicAdd(&smem_hist[ord_u32(b) >> 20], 1u);
    }
  }
  if (local_nan) smem_has_nan = 1u;
  __syncthreads();

  if (smem_has_nan) {
    if (args.abort_when_nan_found) __builtin_trap();
    if (tid == 0) out_idx[0] = static_cast<Index>(0x3F3F3F3F);
    return;
  }

  find_threshold_desc<kBins12>(smem_hist, topk, smem_wave, smem_b0, smem_above0, smem_cnt0);
  const uint32_t b0 = smem_b0;
  const uint32_t above0 = smem_above0;
  const uint32_t cnt0 = smem_cnt0;
  const uint32_t rem0 = topk - above0;
  const bool fast_lds0 = (cnt0 <= kCandCapFP32);

  smem_hist[tid] = 0u;
  __syncthreads();

  if (aligned16) {
    const uint4* __restrict__ vptr = reinterpret_cast<const uint4*>(row_ptr);
    const uint32_t nvec = vec_end >> 2;
    for (uint32_t vi = tid; vi < nvec; vi += kThreads) {
      uint4 v = vptr[vi];
      uint32_t lanes[4] = {v.x, v.y, v.z, v.w};
      const uint32_t base_col = vi << 2;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t o = ord_u32(lanes[j]);
        const uint32_t hi = o >> 20;
        if (hi > b0) {
          uint32_t dst = atomicAdd(&smem_gt_cnt, 1u);
          out_idx[dst] = static_cast<Index>(static_cast<int64_t>(base_col + j) + idx_offset);
        } else if (hi == b0) {
          atomicAdd(&smem_hist[(o >> 10) & 0x3FFu], 1u);
          if (fast_lds0) {
            uint32_t p = atomicAdd(&smem_cand_cnt, 1u);
            smem_cand_key[p] = o;
            smem_cand_col[p] = base_col + j;
          }
        }
      }
    }
    for (uint32_t i = vec_end + tid; i < row_len; i += kThreads) {
      const uint32_t o = ord_u32(row_ptr[i]);
      const uint32_t hi = o >> 20;
      if (hi > b0) {
        uint32_t dst = atomicAdd(&smem_gt_cnt, 1u);
        out_idx[dst] = static_cast<Index>(static_cast<int64_t>(i) + idx_offset);
      } else if (hi == b0) {
        atomicAdd(&smem_hist[(o >> 10) & 0x3FFu], 1u);
        if (fast_lds0) {
          uint32_t p = atomicAdd(&smem_cand_cnt, 1u);
          smem_cand_key[p] = o;
          smem_cand_col[p] = i;
        }
      }
    }
  } else {
    for (uint32_t i = tid; i < row_len; i += kThreads) {
      const uint32_t o = ord_u32(row_ptr[i]);
      const uint32_t hi = o >> 20;
      if (hi > b0) {
        uint32_t dst = atomicAdd(&smem_gt_cnt, 1u);
        out_idx[dst] = static_cast<Index>(static_cast<int64_t>(i) + idx_offset);
      } else if (hi == b0) {
        atomicAdd(&smem_hist[(o >> 10) & 0x3FFu], 1u);
        if (fast_lds0) {
          uint32_t p = atomicAdd(&smem_cand_cnt, 1u);
          smem_cand_key[p] = o;
          smem_cand_col[p] = i;
        }
      }
    }
  }
  __syncthreads();

  find_threshold_desc<kBins10>(smem_hist, rem0, smem_wave, smem_b1, smem_above1, smem_cnt1);
  const uint32_t b1 = smem_b1;
  const uint32_t above1 = smem_above1;
  const uint32_t cnt1 = smem_cnt1;
  const uint32_t rem1 = rem0 - above1;

  smem_hist[tid] = 0u;
  __syncthreads();

  if (fast_lds0) {
    const uint32_t ncand = smem_cand_cnt;
    for (uint32_t i = tid; i < ncand; i += kThreads) {
      const uint32_t o = smem_cand_key[i];
      const uint32_t mid = (o >> 10) & 0x3FFu;
      if (mid > b1) {
        uint32_t dst = atomicAdd(&smem_gt_cnt, 1u);
        out_idx[dst] = static_cast<Index>(static_cast<int64_t>(smem_cand_col[i]) + idx_offset);
      } else if (mid == b1) {
        atomicAdd(&smem_hist[o & 0x3FFu], 1u);
      }
    }
    __syncthreads();
    find_threshold_desc<kBins10>(smem_hist, rem1, smem_wave, smem_b2, smem_above2, smem_cnt2);
    const uint32_t kth_u32 = (b0 << 20) | (b1 << 10) | smem_b2;
    const uint32_t gt_total = above0 + above1 + smem_above2;
    const uint32_t need_ties = topk - gt_total;
    const uint32_t tie_avail = smem_cnt2;
    const bool ordered_ties = (tie_avail > need_ties);
    const bool lds_ties = ordered_ties && (tie_avail <= kCandCapFP32);
    if (tid == 0) {
      smem_tie_cnt = lds_ties ? 0u : gt_total;
      smem_kth = kth_u32;
      smem_gt_total = gt_total;
      smem_need_ties = need_ties;
      smem_ordered_ties = (ordered_ties && !lds_ties) ? 1u : 0u;
    }
    __syncthreads();
    for (uint32_t i = tid; i < ncand; i += kThreads) {
      const uint32_t o = smem_cand_key[i];
      if (((o >> 10) & 0x3FFu) == b1) {
        if (o > kth_u32) {
          uint32_t dst = atomicAdd(&smem_gt_cnt, 1u);
          out_idx[dst] = static_cast<Index>(static_cast<int64_t>(smem_cand_col[i]) + idx_offset);
        } else if (o == kth_u32) {
          if (!ordered_ties) {
            uint32_t dst = atomicAdd(&smem_tie_cnt, 1u);
            if (dst < topk) {
              out_idx[dst] = static_cast<Index>(static_cast<int64_t>(smem_cand_col[i]) + idx_offset);
            }
          } else if (lds_ties) {
            uint32_t p = atomicAdd(&smem_tie_cnt, 1u);
            smem_hist[p] = smem_cand_col[i];
          }
        }
      }
    }
    if (!ordered_ties) return;
    if (lds_ties) {
      resolve_lds_ties_out<Index>(tie_avail, need_ties, gt_total, smem_hist, out_idx, idx_offset);
      return;
    }
  } else {
    const bool fast_lds1 = (cnt1 <= kCandCapFP32);
    if (tid == 0) smem_cand_cnt = 0u;
    __syncthreads();

    if (aligned16) {
      const uint4* __restrict__ vptr = reinterpret_cast<const uint4*>(row_ptr);
      const uint32_t nvec = vec_end >> 2;
      for (uint32_t vi = tid; vi < nvec; vi += kThreads) {
        uint4 v = vptr[vi];
        uint32_t lanes[4] = {v.x, v.y, v.z, v.w};
        const uint32_t base_col = vi << 2;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t o = ord_u32(lanes[j]);
          if ((o >> 20) == b0) {
            const uint32_t mid = (o >> 10) & 0x3FFu;
            if (mid > b1) {
              uint32_t dst = atomicAdd(&smem_gt_cnt, 1u);
              out_idx[dst] = static_cast<Index>(static_cast<int64_t>(base_col + j) + idx_offset);
            } else if (mid == b1) {
              atomicAdd(&smem_hist[o & 0x3FFu], 1u);
              if (fast_lds1) {
                uint32_t p = atomicAdd(&smem_cand_cnt, 1u);
                smem_cand_key[p] = o;
                smem_cand_col[p] = base_col + j;
              }
            }
          }
        }
      }
      for (uint32_t i = vec_end + tid; i < row_len; i += kThreads) {
        const uint32_t o = ord_u32(row_ptr[i]);
        if ((o >> 20) == b0) {
          const uint32_t mid = (o >> 10) & 0x3FFu;
          if (mid > b1) {
            uint32_t dst = atomicAdd(&smem_gt_cnt, 1u);
            out_idx[dst] = static_cast<Index>(static_cast<int64_t>(i) + idx_offset);
          } else if (mid == b1) {
            atomicAdd(&smem_hist[o & 0x3FFu], 1u);
            if (fast_lds1) {
              uint32_t p = atomicAdd(&smem_cand_cnt, 1u);
              smem_cand_key[p] = o;
              smem_cand_col[p] = i;
            }
          }
        }
      }
    } else {
      for (uint32_t i = tid; i < row_len; i += kThreads) {
        const uint32_t o = ord_u32(row_ptr[i]);
        if ((o >> 20) == b0) {
          const uint32_t mid = (o >> 10) & 0x3FFu;
          if (mid > b1) {
            uint32_t dst = atomicAdd(&smem_gt_cnt, 1u);
            out_idx[dst] = static_cast<Index>(static_cast<int64_t>(i) + idx_offset);
          } else if (mid == b1) {
            atomicAdd(&smem_hist[o & 0x3FFu], 1u);
            if (fast_lds1) {
              uint32_t p = atomicAdd(&smem_cand_cnt, 1u);
              smem_cand_key[p] = o;
              smem_cand_col[p] = i;
            }
          }
        }
      }
    }
    __syncthreads();

    find_threshold_desc<kBins10>(smem_hist, rem1, smem_wave, smem_b2, smem_above2, smem_cnt2);
    const uint32_t kth_u32 = (b0 << 20) | (b1 << 10) | smem_b2;
    const uint32_t gt_total = above0 + above1 + smem_above2;
    const uint32_t need_ties = topk - gt_total;
    const uint32_t tie_avail = smem_cnt2;
    const bool ordered_ties = (tie_avail > need_ties);
    const bool lds_ties = fast_lds1 && ordered_ties && (tie_avail <= kCandCapFP32);
    if (tid == 0) {
      smem_tie_cnt = lds_ties ? 0u : gt_total;
      smem_kth = kth_u32;
      smem_gt_total = gt_total;
      smem_need_ties = need_ties;
      smem_ordered_ties = (ordered_ties && !lds_ties) ? 1u : 0u;
    }
    __syncthreads();

    if (fast_lds1) {
      const uint32_t ncand = smem_cand_cnt;
      for (uint32_t i = tid; i < ncand; i += kThreads) {
        const uint32_t o = smem_cand_key[i];
        if (o > kth_u32) {
          uint32_t dst = atomicAdd(&smem_gt_cnt, 1u);
          out_idx[dst] = static_cast<Index>(static_cast<int64_t>(smem_cand_col[i]) + idx_offset);
        } else if (o == kth_u32) {
          if (!ordered_ties) {
            uint32_t dst = atomicAdd(&smem_tie_cnt, 1u);
            if (dst < topk) {
              out_idx[dst] = static_cast<Index>(static_cast<int64_t>(smem_cand_col[i]) + idx_offset);
            }
          } else if (lds_ties) {
            uint32_t p = atomicAdd(&smem_tie_cnt, 1u);
            smem_hist[p] = smem_cand_col[i];
          }
        }
      }
      if (!ordered_ties) return;
      if (lds_ties) {
        resolve_lds_ties_out<Index>(tie_avail, need_ties, gt_total, smem_hist, out_idx, idx_offset);
        return;
      }
    } else {
      const uint32_t prefix22 = (b0 << 10) | b1;
      for (uint32_t i = tid; i < row_len; i += kThreads) {
        const uint32_t o = ord_u32(row_ptr[i]);
        if ((o >> 10) == prefix22) {
          if (o > kth_u32) {
            uint32_t dst = atomicAdd(&smem_gt_cnt, 1u);
            out_idx[dst] = static_cast<Index>(static_cast<int64_t>(i) + idx_offset);
          } else if (o == kth_u32 && !ordered_ties) {
            uint32_t dst = atomicAdd(&smem_tie_cnt, 1u);
            if (dst < topk) {
              out_idx[dst] = static_cast<Index>(static_cast<int64_t>(i) + idx_offset);
            }
          }
        }
      }
    }
  }

  if (smem_ordered_ties) {
    collect_ties_ordered_out<uint32_t, Index>(
        row_len, smem_kth, smem_gt_total, smem_need_ties, row_ptr, out_idx, idx_offset, smem_wave);
  }
}

// Mode 0: return_value only; Mode 1: sorted_index (+ optional return_value); Mode 2: sorted_value (FP32)
template <class Word, class Index, int MaxK, int Mode>
__global__ void __launch_bounds__(kEpiThreads) radix11_epilogue_kernel(TopkSelectArgs args) {
  constexpr int kItems = MaxK / kEpiThreads;
  const uint32_t row = blockIdx.x;
  const int tid = threadIdx.x;
  uint32_t row_len = args.vocab_size;
  if (args.end_ptr != nullptr) {
    int e = args.end_ptr[row];
    row_len = e <= 0 ? 0u : (static_cast<uint32_t>(e) < args.vocab_size ? static_cast<uint32_t>(e) : args.vocab_size);
  }
  const uint32_t topk = args.topk;
  const Word* __restrict__ row_ptr =
      static_cast<const Word*>(args.input) + static_cast<int64_t>(row) * args.stride_input_batch;
  Index* __restrict__ out_idx =
      static_cast<Index*>(args.output_index) + static_cast<int64_t>(row) * args.stride_output_index_batch;
  Word* __restrict__ out_val =
      args.return_value
          ? static_cast<Word*>(args.output_value) + static_cast<int64_t>(row) * args.stride_output_value_batch
          : nullptr;
  const int64_t idx_offset = args.output_idx_offset ? static_cast<int64_t>(args.output_idx_offset[row]) : 0;
  const Index oob_idx = static_cast<Index>(args.idx_oob_fill_value);
  const Word oob_val = (sizeof(Word) == 2) ? static_cast<Word>(args.value_oob_fill_bits)
                                           : static_cast<Word>(__float_as_uint(args.value_oob_fill_value));

  __shared__ uint32_t smem_nan;
  if (tid == 0) {
    smem_nan = (row_len > topk && out_idx[0] == static_cast<Index>(0x3F3F3F3F)) ? 1u : 0u;
  }
  __syncthreads();
  if (smem_nan) return;

  if constexpr (Mode == 0) {
    if (row_len <= topk) {
      for (uint32_t i = tid; i < row_len; i += kEpiThreads) {
        out_idx[i] = static_cast<Index>(static_cast<int64_t>(i) + idx_offset);
        if (out_val != nullptr) out_val[i] = row_ptr[i];
      }
      for (uint32_t i = row_len + tid; i < topk; i += kEpiThreads) {
        out_idx[i] = oob_idx;
        if (out_val != nullptr) out_val[i] = oob_val;
      }
      return;
    }
    for (uint32_t i = tid; i < topk; i += kEpiThreads) {
      const uint32_t col = static_cast<uint32_t>(out_idx[i]);
      if (out_val != nullptr) out_val[i] = row_ptr[col];
      if (idx_offset != 0) out_idx[i] = static_cast<Index>(static_cast<int64_t>(col) + idx_offset);
    }
    return;
  } else if constexpr (Mode == 1) {
    if (row_len <= topk) {
      for (uint32_t i = tid; i < row_len; i += kEpiThreads) {
        out_idx[i] = static_cast<Index>(static_cast<int64_t>(i) + idx_offset);
        if (out_val != nullptr) out_val[i] = row_ptr[i];
      }
      for (uint32_t i = row_len + tid; i < topk; i += kEpiThreads) {
        out_idx[i] = oob_idx;
        if (out_val != nullptr) out_val[i] = oob_val;
      }
      return;
    }
    uint32_t my_col[kItems];
#pragma unroll
    for (int m = 0; m < kItems; ++m) {
      const uint32_t j = static_cast<uint32_t>(tid) + static_cast<uint32_t>(m) * kEpiThreads;
      my_col[m] = (j < topk) ? static_cast<uint32_t>(out_idx[j]) : 0xFFFFFFFFu;
    }
    __shared__ typename hipcub::BlockRadixSort<uint32_t, kEpiThreads, kItems>::TempStorage sort_smem;
    hipcub::BlockRadixSort<uint32_t, kEpiThreads, kItems>(sort_smem).SortBlockedToStriped(my_col, 0, 24);
#pragma unroll
    for (int m = 0; m < kItems; ++m) {
      const uint32_t j = static_cast<uint32_t>(tid) + static_cast<uint32_t>(m) * kEpiThreads;
      if (j < topk) {
        const uint32_t col = my_col[m];
        out_idx[j] = static_cast<Index>(static_cast<int64_t>(col) + idx_offset);
        if (out_val != nullptr) out_val[j] = row_ptr[col];
      }
    }
    return;
  } else {
    if constexpr (sizeof(Word) == 4) {
      if (row_len == 0u) {
        for (uint32_t i = tid; i < topk; i += kEpiThreads) {
          out_idx[i] = oob_idx;
          out_val[i] = oob_val;
        }
        return;
      }
      const uint32_t count = (row_len <= topk) ? row_len : topk;
      const bool short_row = (row_len <= topk);
      uint64_t packed[kItems];
#pragma unroll
      for (int m = 0; m < kItems; ++m) {
        const uint32_t j = static_cast<uint32_t>(tid) + static_cast<uint32_t>(m) * kEpiThreads;
        if (j < count) {
          const uint32_t col = short_row ? j : static_cast<uint32_t>(out_idx[j]);
          const uint32_t raw = row_ptr[col];
          const uint32_t k32 = is_nan_u32(raw) ? 0xFFFFFFFFu : ord_u32(raw);
          packed[m] = (static_cast<uint64_t>(k32) << 23) | static_cast<uint64_t>(0x7FFFFFu - col);
        } else {
          packed[m] = 0ULL;
        }
      }
      __shared__ typename hipcub::BlockRadixSort<uint64_t, kEpiThreads, kItems>::TempStorage sort_smem;
      hipcub::BlockRadixSort<uint64_t, kEpiThreads, kItems>(sort_smem).SortDescendingBlockedToStriped(packed, 0, 55);
#pragma unroll
      for (int m = 0; m < kItems; ++m) {
        const uint32_t j = static_cast<uint32_t>(tid) + static_cast<uint32_t>(m) * kEpiThreads;
        if (j < topk) {
          if (j < count) {
            const uint32_t col = 0x7FFFFFu - static_cast<uint32_t>(packed[m] & 0x7FFFFFu);
            out_idx[j] = static_cast<Index>(static_cast<int64_t>(col) + idx_offset);
            out_val[j] = row_ptr[col];
          } else {
            out_idx[j] = oob_idx;
            out_val[j] = oob_val;
          }
        }
      }
    }
  }
}

template <class Word, class Index, int Mode>
void launch_radix11_epi_mode(const TopkSelectArgs& args) {
  const dim3 grid(args.batch_size);
  const dim3 block(kEpiThreads);
  if constexpr (Mode == 0) {
    hipLaunchKernelGGL((radix11_epilogue_kernel<Word, Index, 512, 0>), grid, block, 0, args.stream, args);
  } else {
    if (args.topk <= 512)
      hipLaunchKernelGGL((radix11_epilogue_kernel<Word, Index, 512, Mode>), grid, block, 0, args.stream, args);
    else if (args.topk <= 1024)
      hipLaunchKernelGGL((radix11_epilogue_kernel<Word, Index, 1024, Mode>), grid, block, 0, args.stream, args);
    else if (args.topk <= 2048)
      hipLaunchKernelGGL((radix11_epilogue_kernel<Word, Index, 2048, Mode>), grid, block, 0, args.stream, args);
    else
      hipLaunchKernelGGL((radix11_epilogue_kernel<Word, Index, 4096, Mode>), grid, block, 0, args.stream, args);
  }
}

template <class Word, class Index>
void launch_radix11_typed(const TopkSelectArgs& args) {
  const dim3 grid(args.batch_size);
  const dim3 block(kThreads);
  const bool need_epi = args.sorted_index || args.sorted_value || args.return_value;
  if (!need_epi) {
    if constexpr (sizeof(Word) == 2)
      hipLaunchKernelGGL((radix11_bf16_select_kernel<Index, false>), grid, block, 0, args.stream, args);
    else
      hipLaunchKernelGGL((radix11_fp32_select_kernel<Index, false>), grid, block, 0, args.stream, args);
    return;
  }

  if constexpr (sizeof(Word) == 2)
    hipLaunchKernelGGL((radix11_bf16_select_kernel<Index, true>), grid, block, 0, args.stream, args);
  else
    hipLaunchKernelGGL((radix11_fp32_select_kernel<Index, true>), grid, block, 0, args.stream, args);

  if (args.sorted_value) {
    if constexpr (sizeof(Word) == 4) {
      launch_radix11_epi_mode<Word, Index, 2>(args);
    }
  } else if (args.sorted_index) {
    launch_radix11_epi_mode<Word, Index, 1>(args);
  } else {
    launch_radix11_epi_mode<Word, Index, 0>(args);
  }
}

template <class Word>
void launch_radix11(const TopkSelectArgs& args, bool index64) {
  if (index64) launch_radix11_typed<Word, int64_t>(args);
  else launch_radix11_typed<Word, int32_t>(args);
}

} // namespace radix11

template <class Word>
void launch_adaptive(const TopkSelectArgs& args, bool index64) {
  const dim3 grid(args.batch_size);
  // Allow env override for A/B testing:
  // DEEP_SELECT_RADIX11=0 (off), 1 (force on for all topk), 2 (auto, default)
  static const int radix11_mode = [] {
    const char* v = std::getenv("DEEP_SELECT_RADIX11");
    if (!v || !v[0]) return 2;
    return std::atoi(v);
  }();
  // Allow env override for A/B testing: DEEP_SELECT_3KERNEL=0 (off), 1 (force on for W>=32K), 2 (auto, default)
  static const int split_mode = [] {
    const char* v = std::getenv("DEEP_SELECT_3KERNEL");
    if (!v || !v[0]) return 2;
    return std::atoi(v);
  }();

  if (!args.return_value && !args.sorted_value) {
    const bool use_3k =
        radix11_mode != 1 &&
        args.topk <= 2048 && args.vocab_size >= 32768 &&
        (split_mode == 1);
    if ((radix11_mode == 1) ||
        (radix11_mode == 2 && !use_3k && args.vocab_size >= 32768)) {
      radix11::launch_radix11<Word>(args, index64);
      return;
    }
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

  if ((radix11_mode == 1) ||
      (radix11_mode == 2 && args.vocab_size >= 32768)) {
    radix11::launch_radix11<Word>(args, index64);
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
