#include "cuda_kernels/v3/split_comm.cuh"
#include <rocprim/block/block_radix_sort.hpp>

namespace topk_select_bf16_split {

namespace {

constexpr uint32_t SORT_THREADS = 256;

template<uint32_t CAPACITY>
__global__ void radix_sort_fused_output(const TopkSelectArgs args, bool index64, uint32_t* global) {
    constexpr uint32_t ITEMS = CAPACITY / SORT_THREADS;
    using Sort = rocprim::block_radix_sort<uint32_t, SORT_THREADS, ITEMS>;
    __shared__ typename Sort::storage_type storage;
    const uint32_t row = blockIdx.x;
    if (Communication<false>{global, row}.load(NAN_FOUND))
        return;
    const int64_t offset = args.output_idx_offset ? args.output_idx_offset[row] : 0;
    uint32_t indices[ITEMS];
    #pragma unroll
    for (uint32_t slot = 0; slot < ITEMS; ++slot) {
        const uint32_t position = threadIdx.x + slot * SORT_THREADS;
        indices[slot] = 0xffffffffu;
        if (position < args.topk) {
            const uint64_t source = uint64_t(row) * args.stride_output_index_batch + position;
            const uint32_t index = index64 ? uint32_t(static_cast<const int64_t*>(args.output_index)[source])
                                           : uint32_t(static_cast<const int32_t*>(args.output_index)[source]);
            indices[slot] = index - uint32_t(offset);
        }
    }
    Sort{}.sort_to_striped(indices, storage);
    #pragma unroll
    for (uint32_t slot = 0; slot < ITEMS; ++slot) {
        const uint32_t position = threadIdx.x + slot * SORT_THREADS;
        if (position >= args.topk)
            continue;
        const uint32_t column = indices[slot];
        const int64_t index = int64_t(column) + offset;
        const uint64_t destination = uint64_t(row) * args.stride_output_index_batch + position;
        if (index64)
            static_cast<int64_t*>(args.output_index)[destination] = index;
        else
            static_cast<int32_t*>(args.output_index)[destination] = static_cast<int32_t>(index);
        if (args.return_value)
            static_cast<uint16_t*>(args.output_value)[uint64_t(row) * args.stride_output_value_batch + position]
                = static_cast<const uint16_t*>(args.input)[uint64_t(row) * args.stride_input_batch + column];
    }
}

}

void launch_fused_output_sort(const TopkSelectArgs& args, bool index64, uint32_t* global) {
    if (args.topk <= 512)
        radix_sort_fused_output<512><<<args.batch_size, SORT_THREADS, 0, args.stream>>>(args, index64, global);
    else if (args.topk <= 1024)
        radix_sort_fused_output<1024><<<args.batch_size, SORT_THREADS, 0, args.stream>>>(args, index64, global);
    else
        radix_sort_fused_output<2048><<<args.batch_size, SORT_THREADS, 0, args.stream>>>(args, index64, global);
}

}
