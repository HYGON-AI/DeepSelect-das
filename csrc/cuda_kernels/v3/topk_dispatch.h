#pragma once

#include "split_topk.h"
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace topk_select_bf16_dispatch {

enum class Path { Streaming, ShortRow, Split, Ordinary };

struct Decision {
    Path path = Path::Ordinary;
    topk_select_bf16_split::ShortRowPath short_row = topk_select_bf16_split::ShortRowPath::None;
    topk_select_bf16_split::Options split;
};

inline bool prefer_streaming(const TopkSelectArgs& args,
                             topk_select_bf16_split::ShortRowPath previous,
                             uint32_t compute_units) {
    using ShortRowPath = topk_select_bf16_split::ShortRowPath;
    if (previous == ShortRowPath::Small)
        return args.sorted_index && args.vocab_size >= 4096 &&
               args.batch_size <= 4u * compute_units;
    if (previous == ShortRowPath::CachedDense && args.batch_size <= compute_units) {
        const uint32_t minimum_width = args.topk <= 128 ? 10240u : 15360u;
        return args.topk <= 512 && args.vocab_size >= minimum_width;
    }
    return false;
}

inline Decision select(const TopkSelectArgs& args, uint32_t compute_units) {
    Decision result;
    const char* policy = std::getenv("DEEP_SELECT_SHORT_ROW_POLICY");
    if (policy && std::strcmp(policy, "auto") && std::strcmp(policy, "legacy") && std::strcmp(policy, "streaming"))
        throw std::runtime_error("DEEP_SELECT_SHORT_ROW_POLICY must be auto, legacy, or streaming");
    const char* short_rows = std::getenv("DEEP_SELECT_DENSE_SHORT_ROWS");
    const bool enabled = !short_rows || std::strcmp(short_rows, "0") != 0;
    const bool legacy = policy && std::strcmp(policy, "legacy") == 0;
    const bool forced = policy && std::strcmp(policy, "streaming") == 0;
    const bool aligned = (reinterpret_cast<uintptr_t>(args.input) & 15u) == 0 && args.stride_input_batch % 8 == 0;
    result.short_row = topk_select_bf16_split::select_short_row(args);
    const bool supported = enabled && aligned && args.batch_size && !args.begin_ptr && !args.end_ptr && !args.sorted_value &&
        args.vocab_size > args.topk && args.vocab_size <= 1048576 && args.topk > 1 && args.topk <= 1024;
    if (!legacy && supported && (forced || prefer_streaming(args, result.short_row, compute_units))) {
        result.path = Path::Streaming;
        return result;
    }
    if (result.short_row != topk_select_bf16_split::ShortRowPath::None) {
        result.path = Path::ShortRow;
        return result;
    }
    result.split = topk_select_bf16_split::options_from_environment(args);
    if (topk_select_bf16_split::eligible(args, result.split))
        result.path = Path::Split;
    return result;
}

}
