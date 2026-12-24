#pragma once

#include "structs.h"
#include <hip/hip_bfloat16.h>

namespace topk_select_bf16_end {

template<class Index>
__device__ __forceinline__ void copy_row(const TopkSelectArgs& args, uint32_t row, uint32_t length) {
    auto* indices = static_cast<Index*>(args.output_index) + row * args.stride_output_index_batch;
    const int offset = args.output_idx_offset ? args.output_idx_offset[row] : 0;
    for (uint32_t column = threadIdx.x; column < args.topk; column += blockDim.x) {
        indices[column] = column < length ? Index(int64_t(column) + offset) : Index(args.idx_oob_fill_value);
        if (args.return_value && args.output_value) {
            const auto* input = static_cast<const hip_bfloat16*>(args.input) + row * args.stride_input_batch;
            auto* values = static_cast<hip_bfloat16*>(args.output_value) + row * args.stride_output_value_batch;
            values[column] = column < length ? input[column] : hip_bfloat16(args.value_oob_fill_value);
        }
    }
}

}
