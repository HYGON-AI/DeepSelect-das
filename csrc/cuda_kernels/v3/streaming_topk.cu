#include "streaming_topk.h"
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include "streaming/topk_epilogue.cuh"
#include "end_row.cuh"
#include <stdexcept>
#include <string>

namespace topk_select_bf16_streaming {

template<int Capacity, int ThreadCount, int Depth>
struct StreamConfig {
    static constexpr int loads = 4;
    static constexpr int tile = ThreadCount * loads;
    static constexpr int capacity = Capacity + 2 * tile;
    using Stages = StagedTiles<uint16_t, ThreadCount, loads, Depth>;
    using Scan = hipcub::BlockScan<int, ThreadCount>;
    struct Work {
        Entry keys[capacity];
        Entry wave_min[ThreadCount / 64];
        unsigned wave_totals[ThreadCount / 64];
        Histogram histogram;
        Stages stages;
    };
    struct Output {
        Entry keys[Capacity];
        WindowMap<Capacity> windows;
        typename Scan::TempStorage scan;
    };
};

template<int Capacity, int ThreadCount, int Depth>
__device__ int scan_partition(typename StreamConfig<Capacity, ThreadCount, Depth>::Work& work,
                              const uint16_t* input, int length, int topk) {
    using Config = StreamConfig<Capacity, ThreadCount, Depth>;
    using Stages = typename Config::Stages;
    const int tiles = (length + Config::tile - 1) / Config::tile;
    clear_bins<ThreadCount>(work.histogram.bins[0]);
    VisitOrder order(0, length, Config::tile, Depth);
    int positions[Depth];
    for (int stage = 0; stage < min(tiles, Depth); ++stage) {
        positions[stage] = order.next(Config::tile);
        work.stages.publish(stage, Stages::fetch(input, positions[stage], length));
    }
    __syncthreads();
    int kept = 0;
    Entry cutoff = 0;
    int slot = 0;
    int trigger = Config::capacity - Config::tile;
    if (tiles - Depth > 16)
        trigger = min(trigger, topk + max(topk / 2, Config::tile / 4));
    for (int step = 0; step < tiles; ++step) {
        const int begin = positions[slot];
        const int next = step + Depth < tiles ? order.next(Config::tile) : length;
        auto future = Stages::fetch(input, next, length);
        uint16_t raw[Config::loads];
        Entry entries[Config::loads];
        for (int item = 0; item < Config::loads; ++item)
            raw[item] = work.stages.load(slot, item);
        unsigned mask = survivor_mask(raw, entries, begin + threadIdx.x * Config::loads, length, cutoff, true);
        int prefix, total;
        append_offset<ThreadCount, false>(__popc(mask), prefix, total, work.wave_totals);
        int destination = kept + prefix;
        while (mask) {
            const int item = __ffs(mask) - 1;
            work.keys[destination++] = entries[item];
            atomicAdd(&work.histogram.bins[0][entries[item] >> (payload_bits + 8)], 1u);
            mask &= mask - 1;
        }
        kept += total;
        __syncthreads();
        if (step + Depth < tiles) {
            work.stages.publish(slot, future);
            positions[slot] = next;
        }
        if (kept > topk && (kept > trigger || step + 1 == tiles)) {
            __syncthreads();
            cutoff = compact<uint16_t, ThreadCount>(work.keys, kept, topk, work.histogram,
                                                   work.wave_totals, work.wave_min);
            kept = topk;
            trigger = Config::capacity - Config::tile;
        }
        if (++slot == Depth)
            slot = 0;
        __syncthreads();
    }
    return kept;
}

template<class Index, int Capacity, int ThreadCount, int Depth, bool HasEnd>
__global__ __launch_bounds__(ThreadCount) void short_streaming_kernel(TopkSelectArgs args) {
    using Config = StreamConfig<Capacity, ThreadCount, Depth>;
    extern __shared__ __align__(16) unsigned char shared[];
    auto& work = *reinterpret_cast<typename Config::Work*>(shared);
    const int row = blockIdx.x;
    const auto* input = static_cast<const uint16_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
    uint32_t length = args.vocab_size;
    if constexpr (HasEnd) {
        length = __ldg(args.end_ptr + row);
        if (length <= args.topk) {
            topk_select_bf16_end::copy_row<Index>(args, row, length);
            return;
        }
    }
    const int count = scan_partition<Capacity, ThreadCount, Depth>(work, input, length, args.topk);
    bool nan = false;
    for (int position = threadIdx.x; position < count; position += ThreadCount)
        nan |= (work.keys[position] >> payload_bits) == uint16_t(~0u);
    if (__syncthreads_or(nan)) {
        if (args.abort_when_nan_found)
            __builtin_trap();
        if (!threadIdx.x)
            static_cast<Index*>(args.output_index)[uint64_t(row) * args.stride_output_index_batch] = 0x3f3f3f3f;
        return;
    }
    const bool values = args.return_value && args.output_value;
    if (args.sorted_index && (length + Config::tile - 1) / Config::tile > Depth) {
        auto& output = *reinterpret_cast<typename Config::Output*>(shared);
        index_windows<ThreadCount, Capacity, Config::tile>(output.keys, count, length,
                                                          output.windows, output.scan);
        if (values)
            write_outputs<uint16_t, Index, ThreadCount, true, true>(args, row, count, output.keys, output.windows.gather);
        else
            write_outputs<uint16_t, Index, ThreadCount, true, false>(args, row, count, output.keys, output.windows.gather);
    } else if (values) {
        write_outputs<uint16_t, Index, ThreadCount, false, true>(args, row, count, work.keys, nullptr);
    } else {
        write_outputs<uint16_t, Index, ThreadCount, false, false>(args, row, count, work.keys, nullptr);
    }
}

template<class Index, int Capacity, int ThreadCount, int Depth, bool HasEnd>
void launch(const TopkSelectArgs& args) {
    using Config = StreamConfig<Capacity, ThreadCount, Depth>;
    const size_t bytes = args.sorted_index && sizeof(typename Config::Output) > sizeof(typename Config::Work)
        ? sizeof(typename Config::Output) : sizeof(typename Config::Work);
    hipLaunchKernelGGL((short_streaming_kernel<Index, Capacity, ThreadCount, Depth, HasEnd>),
                      dim3(args.batch_size), dim3(ThreadCount), bytes, args.stream, args);
}

template<class Index, int Capacity, bool HasEnd = false>
void launch_shape(const TopkSelectArgs& args, uint32_t compute_units) {
    if (args.batch_size <= compute_units)
        launch<Index, Capacity, 256, 5, HasEnd>(args);
    else
        launch<Index, Capacity, 128, 3, HasEnd>(args);
}

template<class Index, bool HasEnd>
void launch_capacity(const TopkSelectArgs& args, uint32_t compute_units) {
    if (args.topk <= 128)
        launch_shape<Index, 128, HasEnd>(args, compute_units);
    else if (args.topk <= 512)
        launch_shape<Index, 512, HasEnd>(args, compute_units);
    else
        launch_shape<Index, 1024, HasEnd>(args, compute_units);
}

void run(const TopkSelectArgs& args, bool index64, uint32_t compute_units) {
    if (args.end_ptr) {
        if (index64)
            launch_capacity<int64_t, true>(args, compute_units);
        else
            launch_capacity<int32_t, true>(args, compute_units);
    } else if (index64)
        launch_capacity<int64_t, false>(args, compute_units);
    else
        launch_capacity<int32_t, false>(args, compute_units);
    const auto status = hipGetLastError();
    if (status != hipSuccess)
        throw std::runtime_error(std::string("launch short streaming: ") + hipGetErrorString(status));
}

}
