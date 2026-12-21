#include "cuda_kernels/v3/split_comm.cuh"
#include <rocprim/block/block_radix_sort.hpp>

namespace topk_select_bf16_split {

namespace {

constexpr uint32_t SORT_THREADS = 256;

template<uint32_t CAPACITY>
__global__ void sort_selected_indices_only(const TopkSelectArgs args, bool index64,
                                           uint32_t* global, const uint64_t* selected_pairs) {
    constexpr uint32_t ITEMS = CAPACITY / SORT_THREADS;
    using Sort = rocprim::block_radix_sort<uint32_t, SORT_THREADS, ITEMS>;
    __shared__ typename Sort::storage_type storage;
    uint32_t indices[ITEMS];
    const uint32_t row = blockIdx.x;
    if (Communication<false>{global, row}.load(NAN_FOUND))
        return;
    #pragma unroll
    for (uint32_t slot = 0; slot < ITEMS; ++slot) {
        const uint32_t position = threadIdx.x + slot * SORT_THREADS;
        indices[slot] = position < args.topk
            ? uint32_t(selected_pairs[uint64_t(row) * args.topk + position]) : 0xffffffffu;
    }
    Sort{}.sort_to_striped(indices, storage);
    #pragma unroll
    for (uint32_t slot = 0; slot < ITEMS; ++slot) {
        const uint32_t position = threadIdx.x + slot * SORT_THREADS;
        if (position >= args.topk)
            continue;
        int64_t index = indices[slot];
        if (args.output_idx_offset)
            index += args.output_idx_offset[row];
        const uint64_t destination = uint64_t(row) * args.stride_output_index_batch + position;
        if (index64)
            static_cast<int64_t*>(args.output_index)[destination] = index;
        else
            static_cast<int32_t*>(args.output_index)[destination] = static_cast<int32_t>(index);
    }
}

}

void launch_large_index_sort(const TopkSelectArgs& args, bool index64,
                              uint32_t* global, const uint64_t* selected_pairs) {
    if (args.topk <= 2048)
        sort_selected_indices_only<2048><<<args.batch_size, SORT_THREADS, 0, args.stream>>>(
            args, index64, global, selected_pairs);
    else
        sort_selected_indices_only<4096><<<args.batch_size, SORT_THREADS, 0, args.stream>>>(
            args, index64, global, selected_pairs);
}

}
