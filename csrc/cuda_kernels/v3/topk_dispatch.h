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
    // end is device-resident and may change on each graph replay. Dispatch on
    // the physical bounds only. The chosen kernel must handle every 0 <= L <= N.
    if (args.end_ptr && enabled && !legacy && aligned && !args.begin_ptr &&
        !args.sorted_value && !args.return_value && compute_units == 72 &&
        args.batch_size && args.batch_size <= 256 && args.vocab_size > args.topk &&
        args.vocab_size >= 2048 && args.vocab_size <= 65536) {
        using Short = topk_select_bf16_split::ShortRowPath;
        const uint32_t m = args.batch_size, n = args.vocab_size, k = args.topk;
        const bool one_block_per_cu = m <= compute_units;
        auto short_path = [&](Short path) {
            Decision choice;
            choice.path = Path::ShortRow;
            choice.short_row = path;
            return choice;
        };
        if (k == 1)
            return short_path(Short::Top1);

        if (k == 512) {
            if (n <= 8192)
                return short_path(Short::CachedDense);
            if (m <= 32 && n > 12288 && (n <= 32768 || m <= 16)) {
                const auto options = topk_select_bf16_split::options_from_environment(args);
                const char* parts = std::getenv("DEEP_SELECT_SPLIT_PARTS");
                if ((options.mode == topk_select_bf16_split::Mode::GlobalHistogram ||
                     options.mode == topk_select_bf16_split::Mode::GlobalBoth) &&
                    (!parts || !std::strcmp(parts, "auto") || !std::strcmp(parts, "inf") || options.parts == 4)) {
                    result.path = Path::Split;
                    result.split.mode = topk_select_bf16_split::Mode::EndPartitions;
                    result.split.parts = 4;
                    return result;
                }
            }
            if (one_block_per_cu && n <= 32768) {
                if (n < 15360)
                    return short_path(Short::CachedDense);
                result.path = Path::Streaming;
                return result;
            }
            if (n <= 16384 && m <= 192)
                return short_path(Short::Dense);
        }

        if (!args.sorted_index && k != 512 && n >= 4096) {
            if (k >= 64 && k <= 4096 && n <= 8192)
                return short_path(Short::CachedDense);
            if (one_block_per_cu && k >= 512 && n <= 16384)
                return short_path(Short::CachedDense);
            if ((k >= 1024 && n <= 16384) ||
                (k >= 2048 && n <= (one_block_per_cu ? 32768u : 24576u)) || k == 4096)
                return short_path(Short::Dense);
            // Smaller K loses the early cutoff advantage on longer, tie-heavy rows.
            const bool stream_small = k >= 32 && k < 64 && n > 8192 && n <= 16384;
            const bool stream_medium = k >= 64 && k <= 1024 &&
                                       n <= (k >= 256 ? 32768u : 24576u);
            if (one_block_per_cu && (stream_small || stream_medium)) {
                result.path = Path::Streaming;
                return result;
            }
        }
    }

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
