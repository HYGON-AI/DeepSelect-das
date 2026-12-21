#include "cuda_kernels/v3/split_comm.cuh"
#include "cuda_kernels/bit_utils.cuh"
#include "cuda_kernels/index_sort.cuh"

namespace topk_select_bf16_split {

namespace {

constexpr uint32_t MERGE_THREADS = 256;
constexpr uint32_t MERGE_CAPACITY = 256;

struct SmallOrderedMergeStorage {
    uint32_t bins[4][256];
    uint32_t scratch[4];
    uint32_t selected_bin;
    uint32_t quota;
    uint32_t ticket;
    uint32_t indices[MERGE_CAPACITY];
    uint16_t values[MERGE_CAPACITY];
};

__device__ __forceinline__ uint32_t merge_pair_key(uint64_t pair) {
    return topk_select_common::distort<uint16_t>(static_cast<uint16_t>(pair >> 32));
}

__device__ __forceinline__ uint32_t merge_prefix(uint32_t count, uint32_t* scratch) {
    const uint32_t lane = threadIdx.x % 64;
    const uint32_t wave = threadIdx.x / 64;
    uint32_t inclusive = count;
    for (uint32_t offset = 1; offset < 64; offset *= 2) {
        const uint32_t other = __shfl_up(inclusive, offset, 64);
        if (lane >= offset)
            inclusive += other;
    }
    __syncthreads();
    if (lane == 63)
        scratch[wave] = inclusive;
    __syncthreads();
    uint32_t prefix = inclusive - count;
    for (uint32_t previous = 0; previous < wave; ++previous)
        prefix += scratch[previous];
    __syncthreads();
    return prefix;
}

__device__ __forceinline__ void merge_select_bin(SmallOrderedMergeStorage& storage, uint32_t rank) {
    const uint32_t bin = 255 - threadIdx.x;
    const uint32_t count = storage.bins[0][bin] + storage.bins[1][bin]
                         + storage.bins[2][bin] + storage.bins[3][bin];
    const uint32_t above = merge_prefix(count, storage.scratch);
    if (above < rank && rank <= above + count) {
        storage.selected_bin = bin;
        storage.quota = rank - above;
    }
    __syncthreads();
}

__device__ __forceinline__ void merge_write_result(const TopkSelectArgs& args, bool index64,
                                                   uint32_t row, uint32_t output, uint64_t pair) {
    int64_t index = static_cast<uint32_t>(pair);
    if (args.output_idx_offset)
        index += args.output_idx_offset[row];
    const uint64_t destination = uint64_t(row) * args.stride_output_index_batch + output;
    if (index64)
        static_cast<int64_t*>(args.output_index)[destination] = index;
    else
        static_cast<int32_t*>(args.output_index)[destination] = static_cast<int32_t>(index);
    if (args.return_value)
        static_cast<uint16_t*>(args.output_value)[uint64_t(row) * args.stride_output_value_batch + output]
            = static_cast<uint16_t>(pair >> 32);
}

__global__ void small_ordered_merge(const TopkSelectArgs args, uint32_t parts, bool index64,
                                   const uint32_t* global, const uint64_t* candidates) {
    extern __shared__ __align__(1024) char shared_buffer[];
    auto& storage = *reinterpret_cast<SmallOrderedMergeStorage*>(shared_buffer);
    const uint32_t row = blockIdx.x;
    if (__syncthreads_or(threadIdx.x < parts && global[row * ROW_WORDS + threadIdx.x] != 0)) {
        if (args.abort_when_nan_found)
            __builtin_trap();
        if (threadIdx.x == 0) {
            const uint64_t destination = uint64_t(row) * args.stride_output_index_batch;
            if (index64)
                static_cast<int64_t*>(args.output_index)[destination] = 0x3f3f3f3f;
            else
                static_cast<int32_t*>(args.output_index)[destination] = 0x3f3f3f3f;
        }
        return;
    }
    const uint64_t* input = candidates + uint64_t(row) * parts * args.topk;
    const uint32_t count = parts * args.topk;
    auto* bins = storage.bins[threadIdx.x / 64];
    for (auto& histogram : storage.bins)
        histogram[threadIdx.x] = 0;
    __syncthreads();
    for (uint32_t position = threadIdx.x; position < count; position += MERGE_THREADS)
        atomicAdd(bins + (merge_pair_key(input[position]) >> 8), 1u);
    __syncthreads();
    merge_select_bin(storage, args.topk);
    const uint32_t high = storage.selected_bin;
    const uint32_t rank = storage.quota;
    for (auto& histogram : storage.bins)
        histogram[threadIdx.x] = 0;
    __syncthreads();
    for (uint32_t position = threadIdx.x; position < count; position += MERGE_THREADS) {
        const uint32_t key = merge_pair_key(input[position]);
        if ((key >> 8) == high)
            atomicAdd(bins + (key & 255), 1u);
    }
    __syncthreads();
    merge_select_bin(storage, rank);
    const uint32_t pivot = (high << 8) | storage.selected_bin;
    const uint32_t quota = storage.quota;
    uint32_t greater = 0;
    uint32_t equal = 0;
    for (uint32_t position = threadIdx.x; position < count; position += MERGE_THREADS) {
        const uint32_t key = merge_pair_key(input[position]);
        greater += key > pivot;
        equal += key == pivot;
    }
    const uint32_t equal_prefix = merge_prefix(equal, storage.scratch);
    uint32_t available = equal_prefix < quota ? min(equal, quota - equal_prefix) : 0;
    uint32_t output = merge_prefix(greater + available, storage.scratch);
    for (uint32_t position = threadIdx.x; position < MERGE_CAPACITY; position += MERGE_THREADS) {
        storage.indices[position] = 0xffffffffu;
        storage.values[position] = 0;
    }
    __syncthreads();
    for (uint32_t position = threadIdx.x; position < count; position += MERGE_THREADS) {
        const uint64_t pair = input[position];
        const uint32_t key = merge_pair_key(pair);
        const bool take_equal = key == pivot && available;
        if (key > pivot || take_equal) {
            storage.indices[output] = uint32_t(pair);
            storage.values[output] = uint16_t(pair >> 32);
            ++output;
            available -= take_equal;
        }
    }
    __syncthreads();
    topk_select_common::sort_indices_wave<MERGE_CAPACITY, MERGE_THREADS>(
        storage.indices, storage.values, args.topk);
    for (uint32_t position = threadIdx.x; position < args.topk; position += MERGE_THREADS)
        merge_write_result(args, index64, row, position,
                           (uint64_t(storage.values[position]) << 32) | storage.indices[position]);
}

}

void launch_small_ordered_merge(const TopkSelectArgs& args, uint32_t parts, bool index64,
                                uint32_t* global, const uint64_t* candidates) {
    small_ordered_merge<<<args.batch_size, MERGE_THREADS, sizeof(SmallOrderedMergeStorage), args.stream>>>(
        args, parts, index64, global, candidates);
}

}
