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
    const topk_select_bf16_split::DispatchContext ctx{compute_units};
    const char* policy = std::getenv("DEEP_SELECT_SHORT_ROW_POLICY");
    if (policy && std::strcmp(policy, "auto") && std::strcmp(policy, "legacy") && std::strcmp(policy, "streaming"))
        throw std::runtime_error("DEEP_SELECT_SHORT_ROW_POLICY must be auto, legacy, or streaming");
    const char* short_rows = std::getenv("DEEP_SELECT_DENSE_SHORT_ROWS");
    const bool enabled = !short_rows || std::strcmp(short_rows, "0") != 0;
    const bool legacy = policy && std::strcmp(policy, "legacy") == 0;
    const bool forced = policy && std::strcmp(policy, "streaming") == 0;
    const bool aligned = (reinterpret_cast<uintptr_t>(args.input) & 15u) == 0 && args.stride_input_batch % 8 == 0;
    result.short_row = topk_select_bf16_split::select_short_row(args, ctx);
    // end is device-resident and may change on each graph replay. Dispatch on
    // the physical bounds only. The chosen kernel must handle every 0 <= L <= N.
    if (args.end_ptr && enabled && !legacy && aligned && !args.begin_ptr &&
        !args.sorted_value && !args.return_value &&
        args.batch_size && args.vocab_size > args.topk &&
        args.vocab_size >= 2048 && args.vocab_size <= 262144) {
        using Short = topk_select_bf16_split::ShortRowPath;
        const uint32_t m = args.batch_size, n = args.vocab_size, k = args.topk;
        const bool one_block_per_cu = m <= compute_units;
        auto short_path = [&](Short path) {
            Decision choice;
            choice.path = Path::ShortRow;
            choice.short_row = path;
            return choice;
        };
        if (k == 512 && !args.sorted_index) {
            const uint32_t count = ctx.prefix_parts(m, n);
            const char* parts = std::getenv("DEEP_SELECT_SPLIT_PARTS");
            const char* mode = std::getenv("DEEP_SELECT_SPLIT_MODE");
            const bool automatic = !parts || !std::strcmp(parts, "auto") || !std::strcmp(parts, "inf");
            if (count && automatic && mode &&
                (!std::strcmp(mode, "global_histogram") || !std::strcmp(mode, "global_both"))) {
                result.path = Path::Split;
                result.split = {topk_select_bf16_split::Mode::PrefixRadix, count};
                return result;
            }
        }
        if (m > 256) return result;
        const uint32_t large_parts = ctx.large_end_parts(m, n, k, args.sorted_index);
        if (large_parts) {
            const char* parts = std::getenv("DEEP_SELECT_SPLIT_PARTS");
            const char* mode = std::getenv("DEEP_SELECT_SPLIT_MODE");
            const bool automatic = !parts || !std::strcmp(parts, "auto") || !std::strcmp(parts, "inf");
            if (automatic && mode && (!std::strcmp(mode, "global_histogram") || !std::strcmp(mode, "global_both"))) {
                result.path = Path::Split;
                result.split = {topk_select_bf16_split::Mode::EndPartitions, large_parts};
                return result;
            }
        }
        if (n > 65536)
            return result;
        if (k == 1)
            return short_path(Short::Top1);

        if (k == 512) {
            if (n <= 8192)
                return short_path(Short::CachedDense);
            // On gfx938 an uneven distribution across eight CU groups can
            // serialize the last rows of a one-resident-block scan. Avoid
            // using the partial group as a full round of parallel work.
            constexpr uint32_t groups = 8;
            const uint32_t balanced_rows = compute_units - compute_units % groups;
            if (balanced_rows && balanced_rows < compute_units && m > balanced_rows && n >= 15360)
                return result;
            const bool wider_split = n >= 49152 && m <= balanced_rows / 2;
            if (n > 12288 && (m <= ctx.split_limit() || wider_split)) {
                const auto options = topk_select_bf16_split::options_from_environment(args, ctx);
                const char* parts = std::getenv("DEEP_SELECT_SPLIT_PARTS");
                const bool automatic = !parts || !std::strcmp(parts, "auto") || !std::strcmp(parts, "inf");
                const bool explicit_four = options.parts == 4 && (n <= 32768 || m <= ctx.single_cutoff() / 4);
                if ((options.mode == topk_select_bf16_split::Mode::GlobalHistogram ||
                     options.mode == topk_select_bf16_split::Mode::GlobalBoth) &&
                    (automatic || explicit_four)) {
                    result.path = Path::Split;
                    result.split.mode = topk_select_bf16_split::Mode::EndPartitions;
                    result.split.parts = automatic ? ctx.end_parts(m, n) : 4u;
                    return result;
                }
            }
            if (one_block_per_cu && (n <= 32768 || m > ctx.split_limit())) {
                if (n < 15360)
                    return short_path(Short::CachedDense);
                result.path = Path::Streaming;
                return result;
            }
            if (n <= 16384 && m <= ctx.dense_limit())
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
    // A second pass of 16K cached blocks is slower than the ordered
    // ordinary kernel here. Preserve explicit policies and value outputs.
    if (supported && !legacy && !forced && args.topk == 512 && args.sorted_index &&
        !args.return_value && args.batch_size > compute_units && args.vocab_size >= 14336 &&
        result.short_row == topk_select_bf16_split::ShortRowPath::CachedDense)
        return Decision{};
    if (!legacy && supported && (forced || prefer_streaming(args, result.short_row, compute_units))) {
        result.path = Path::Streaming;
        return result;
    }
    if (result.short_row != topk_select_bf16_split::ShortRowPath::None) {
        result.path = Path::ShortRow;
        return result;
    }
    result.split = topk_select_bf16_split::options_from_environment(args, ctx);
    if (topk_select_bf16_split::eligible(args, result.split))
        result.path = Path::Split;
    return result;
}

}
