#pragma once

#include "structs.h"
#include "cu_policy.h"

namespace topk_select_bf16_split {

enum class Mode {
    Off,
    Candidates,
    CandidatesGds,
    CandidatesGlobal,
    GdsHistogram,
    GdsBoth,
    GlobalHistogram,
    GlobalBoth,
    EndPartitions,
    PrefixRadix,
};

struct Options {
    Mode mode = Mode::Off;
    uint32_t parts = 8;
};

constexpr uint32_t ROW_WORDS = 704;
constexpr uint32_t MAX_PARTS = 64;

Options options_from_environment(const TopkSelectArgs& args, DispatchContext ctx);
bool eligible(const TopkSelectArgs& args, const Options& options);
size_t workspace_bytes(const TopkSelectArgs& args, const Options& options);
void run(const TopkSelectArgs& args, const Options& options,
         bool index64, void* workspace);
bool try_run_dense_short_row(const TopkSelectArgs& args, bool index64, DispatchContext ctx);
enum class ShortRowPath { None, Top1, CachedDense, Small, Dense };
ShortRowPath select_short_row(const TopkSelectArgs& args, DispatchContext ctx);
void run_short_row(const TopkSelectArgs& args, bool index64, ShortRowPath path, DispatchContext ctx);

}
