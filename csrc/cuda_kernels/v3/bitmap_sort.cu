#include "cuda_kernels/v3/split_comm.cuh"

namespace topk_select_bf16_split {

constexpr uint32_t BITMAP_THREADS = 256;

__device__ __forceinline__ uint32_t bitmap_prefix(uint32_t count, uint32_t* scratch) {
    const uint32_t lane = threadIdx.x % 64;
    const uint32_t wave = threadIdx.x / 64;
    uint32_t inclusive = count;
    for (uint32_t distance = 1; distance < 64; distance *= 2) {
        const uint32_t other = __shfl_up(inclusive, distance, 64);
        if (lane >= distance)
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

__global__ void bitmap_selected_indices(const TopkSelectArgs args, bool index64,
                                        uint32_t* global, const uint64_t* selected_pairs) {
    extern __shared__ uint32_t bitmap[];
    __shared__ uint32_t scratch[4];
    const uint32_t row = blockIdx.x;
    if (Communication<false>{global, row}.load(NAN_FOUND))
        return;
    const uint32_t words = ku::ceil_div(args.vocab_size, 32u);
    auto* offsets = reinterpret_cast<uint16_t*>(bitmap + words);
    for (uint32_t word = threadIdx.x; word < words; word += BITMAP_THREADS)
        bitmap[word] = 0;
    __syncthreads();
    for (uint32_t position = threadIdx.x; position < args.topk; position += BITMAP_THREADS) {
        const uint32_t index = uint32_t(selected_pairs[uint64_t(row) * args.topk + position]);
        atomicOr(bitmap + index / 32, 1u << (index % 32));
    }
    __syncthreads();
    const uint32_t begin = uint64_t(words) * threadIdx.x / BITMAP_THREADS;
    const uint32_t end = uint64_t(words) * (threadIdx.x + 1) / BITMAP_THREADS;
    uint32_t count = 0;
    for (uint32_t word = begin; word < end; ++word)
        count += __popc(bitmap[word]);
    uint32_t output = bitmap_prefix(count, scratch);
    for (uint32_t word = begin; word < end; ++word) {
        offsets[word ^ ((word >> 5) & 31)] = uint16_t(output);
        output += __popc(bitmap[word]);
    }
    __syncthreads();
    const auto* input = static_cast<const uint16_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
    for (uint32_t word = threadIdx.x; word < words; word += BITMAP_THREADS) {
        uint32_t bits = bitmap[word];
        output = offsets[word ^ ((word >> 5) & 31)];
        while (bits) {
            const uint32_t column = word * 32 + uint32_t(__ffs(bits) - 1);
            int64_t index = column;
            if (args.output_idx_offset)
                index += args.output_idx_offset[row];
            const uint64_t destination = uint64_t(row) * args.stride_output_index_batch + output;
            if (index64)
                static_cast<int64_t*>(args.output_index)[destination] = index;
            else
                static_cast<int32_t*>(args.output_index)[destination] = int32_t(index);
            if (args.return_value)
                static_cast<uint16_t*>(args.output_value)[uint64_t(row) * args.stride_output_value_batch + output] = input[column];
            ++output;
            bits &= bits - 1;
        }
    }
}

void launch_bitmap_indices(const TopkSelectArgs& args, bool index64,
                           uint32_t* global, const uint64_t* selected_pairs) {
    const uint32_t words = ku::ceil_div(args.vocab_size, 32u);
    const uint32_t bytes = words * sizeof(uint32_t) + ku::ceil(words, 32u) * sizeof(uint16_t);
    bitmap_selected_indices<<<args.batch_size, BITMAP_THREADS, bytes, args.stream>>>(
        args, index64, global, selected_pairs);
}

}
