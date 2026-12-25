#include "cuda_kernels/v3/topk_select.cuh"
#include "cuda_kernels/v3/split_topk.h"
#include "cuda_kernels/v3/split_comm.cuh"
#include "cuda_kernels/config.h"
#include "cuda_kernels/common_parts.cuh"
#include "cuda_kernels/v3/small_topk.cuh"
#include "cuda_kernels/v3/end_row.cuh"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace topk_select_bf16_split {

template<uint32_t MAX_TOPK>
struct ScanTypes {
    using Config = TopkSelectConfig<nv_bfloat16, int32_t, false, false, false,
        MAX_TOPK, 256, MAX_TOPK <= 512 ? 8 : MAX_TOPK <= 1024 ? 6 : MAX_TOPK <= 2048 ? 4 : 2,
        2048, MAX_TOPK <= 512 ? 2048 : MAX_TOPK, 2>;
    using Scanner = topk_select_common::TopkSelectKernelBF16Base<Config>;
    using Survivors = topk_select_common::RegSurvStorage<Scanner::SURV_PER_THREAD>;
    using Memory = typename Scanner::SharedMemoryPlanBase;
};
using Scanner = ScanTypes<512>::Scanner;
using Survivors = ScanTypes<512>::Survivors;
using ScanMemory = ScanTypes<512>::Memory;
constexpr uint32_t THREADS = 256;
constexpr uint32_t TOPK = 512;
constexpr uint32_t CANDIDATE_MAX_PARTS = 12;

void launch_bitmap_indices(const TopkSelectArgs& args, bool index64,
                           uint32_t* global, const uint64_t* selected_pairs);

void launch_small_ordered_merge(const TopkSelectArgs& args, uint32_t parts, bool index64,
                                uint32_t* global, const uint64_t* candidates);

void launch_large_index_sort(const TopkSelectArgs& args, bool index64,
                              uint32_t* global, const uint64_t* selected_pairs);

void launch_large_value_sort(const TopkSelectArgs& args, bool index64,
                              uint32_t* global, const uint64_t* selected_pairs);

void launch_fused_output_sort(const TopkSelectArgs& args, bool index64, uint32_t* global);

static void check_hip(hipError_t status, const char* operation);

static bool uses_gds(Mode mode) {
    return mode == Mode::CandidatesGds || mode == Mode::GdsHistogram || mode == Mode::GdsBoth;
}

static bool uses_candidates(Mode mode) {
    return mode == Mode::Candidates || mode == Mode::CandidatesGds || mode == Mode::CandidatesGlobal;
}

static bool extended_histogram(Mode mode) {
    return mode == Mode::GlobalHistogram || mode == Mode::GlobalBoth;
}

static bool extended_batch(const TopkSelectArgs& args) {
    return args.vocab_size == 65536 && args.topk == 1024 &&
           args.batch_size > 16 && args.batch_size <= 64;
}

static uint32_t inf_parts(const TopkSelectArgs& args, DispatchContext ctx) {
    if (extended_batch(args))
        return 2;
    if (args.batch_size == 0 || args.batch_size > 16 ||
        args.vocab_size < std::max(65536u, 32u * args.topk))
        return 1;
    const uint32_t part_size = args.topk <= 1024 ? 4096 : 4 * args.topk;
    uint32_t parts = std::min(MAX_PARTS, std::min((args.vocab_size + part_size - 1) / part_size,
                              std::max(1u, ctx.cu / args.batch_size)));
    if (args.sorted_index && args.topk >= 256 && args.topk <= 1024 && args.vocab_size <= 262144 &&
        (args.vocab_size <= 131072 || args.topk == 1024)) {
        const uint32_t target_length = args.topk == 1024 && args.vocab_size > 131072 ? 32768 : 16384;
        parts = std::max(parts, ku::ceil_div(args.vocab_size, target_length));
    }
    return parts;
}

static bool fused_reduction(const TopkSelectArgs& args, const Options& options);

Options options_from_environment(const TopkSelectArgs& args, DispatchContext ctx) {
    Options options;
    const char* mode = std::getenv("DEEP_SELECT_SPLIT_MODE");
    if (!mode || std::strcmp(mode, "off") == 0)
        return options;
    const struct { const char* name; Mode mode; } modes[] = {
        {"candidates", Mode::Candidates},
        {"candidates_gds", Mode::CandidatesGds},
        {"candidates_global", Mode::CandidatesGlobal},
        {"gds_histogram", Mode::GdsHistogram},
        {"gds_both", Mode::GdsBoth},
        {"global_histogram", Mode::GlobalHistogram},
        {"global_both", Mode::GlobalBoth},
    };
    bool found = false;
    for (const auto& entry : modes) {
        if (std::strcmp(mode, entry.name) == 0) {
            options.mode = entry.mode;
            found = true;
            break;
        }
    }
    if (!found)
        throw std::invalid_argument("unknown DEEP_SELECT_SPLIT_MODE: " + std::string(mode));
    const char* parts = std::getenv("DEEP_SELECT_SPLIT_PARTS");
    if (!parts || std::strcmp(parts, "auto") == 0) {
        if (options.mode == Mode::GlobalHistogram && args.vocab_size == 1048576 &&
            args.topk == TOPK && args.batch_size > 0 && args.batch_size <= 16 &&
            (args.batch_size <= 6 || (args.batch_size >= 10 && args.batch_size <= 12)))
            options.parts = 12;
    } else if (std::strcmp(parts, "inf") == 0) {
        if (!extended_histogram(options.mode))
            throw std::invalid_argument("inf parts require global_histogram or global_both");
        options.parts = inf_parts(args, ctx);
        if (!args.end_ptr && !args.return_value) {
            const bool fused = fused_reduction(args, options);
            if (args.topk == 512 && fused)
                options.parts = ctx.fixed_parts(args.vocab_size, args.sorted_index, options.parts);
            else if (options.mode == Mode::GlobalHistogram)
                options.parts = ctx.large_fixed_parts(args.batch_size, args.vocab_size, args.topk,
                                                      args.sorted_index, fused, options.parts);
        }
    } else {
        char* end = nullptr;
        const unsigned long parsed = std::strtoul(parts, &end, 10);
        if (*parts < '0' || *parts > '9' || *end != '\0' || parsed == 0 || parsed > MAX_PARTS)
            throw std::invalid_argument("DEEP_SELECT_SPLIT_PARTS must be auto, inf or an integer from 1 to 64");
        options.parts = uint32_t(parsed);
        if (!extended_histogram(options.mode) && options.parts != 4 && options.parts != 8 && options.parts != 12)
            throw std::invalid_argument("candidate and GDS experiments require 4, 8 or 12 parts");
    }
    return options;
}

bool eligible(const TopkSelectArgs& args, const Options& options) {
    const bool extended = extended_histogram(options.mode);
    if (!extended && args.vocab_size < 131072)
        return false;
    const bool batch_eligible = args.batch_size <= 16 || (extended && extended_batch(args));
    if (!(options.mode != Mode::Off && args.batch_size > 0 && batch_eligible &&
           args.vocab_size >= 65536 && args.topk > 0 && args.topk <= 4096 &&
           (extended || (args.topk == TOPK && !args.sorted_index)) && args.end_ptr == nullptr &&
           args.begin_ptr == nullptr && !args.sorted_value))
        return false;
    const uint32_t max_topk = args.topk <= 512 ? 512 : args.topk <= 1024 ? 1024 : args.topk <= 2048 ? 2048 : 4096;
    const uint32_t segments = (args.vocab_size + 511) / 512;
    const uint32_t last_begin = (segments * (options.parts - 1) / options.parts) * 512;
    const uint32_t minimum_length = std::min((segments / options.parts) * 512, args.vocab_size - last_begin);
    return minimum_length >= max_topk;
}

static bool fused_reduction(const TopkSelectArgs& args, const Options& options) {
    const char* enable = std::getenv("DEEP_SELECT_FUSED_REDUCE");
    if (enable && std::strcmp(enable, "0") == 0)
        return false;
    return extended_histogram(options.mode) && args.topk > 1 && args.topk <= 2048 &&
        ((args.vocab_size <= 262144 && args.sorted_index && args.topk <= 1024 &&
          (args.vocab_size <= 131072 || args.topk >= 256 || args.batch_size <= 3)) || args.vocab_size == 65536 ||
         (args.batch_size <= 3 && args.topk <= 64));
}

// Two 256-bin histograms and four metadata words per partition.
constexpr uint32_t PREFIX_WORDS = 2 * 256 + 4;

size_t workspace_bytes(const TopkSelectArgs& args, const Options& options) {
    if (args.topk == 1 && extended_histogram(options.mode))
        return size_t(args.batch_size) * options.parts * sizeof(uint64_t);
    if (options.mode == Mode::PrefixRadix)
        return options.parts == 1 ? 0 : size_t(args.batch_size) * options.parts * PREFIX_WORDS * sizeof(uint32_t);
    if (options.mode == Mode::EndPartitions || fused_reduction(args, options))
        return size_t(args.batch_size) * (ROW_WORDS * sizeof(uint32_t) + options.parts * args.topk * sizeof(uint64_t));
    const size_t metadata = uses_gds(options.mode) ? 0 : args.batch_size * ROW_WORDS * sizeof(uint32_t);
    const size_t candidates = uses_candidates(options.mode)
        ? size_t(args.batch_size) * options.parts * TOPK * sizeof(uint64_t) : 0;
    const size_t sorting = args.sorted_index ? size_t(args.batch_size) * args.topk * sizeof(uint64_t) : 0;
    return metadata + candidates + sorting;
}

static void check_hip(hipError_t status, const char* operation) {
    if (status != hipSuccess)
        throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(status));
}

static uint32_t cooperative_capacity(const void* kernel, dim3 block, size_t shared_bytes) {
    int device = 0;
    int cooperative = 0;
    int multiprocessors = 0;
    int resident_blocks = 0;
    check_hip(hipGetDevice(&device), "hipGetDevice");
    check_hip(hipDeviceGetAttribute(&cooperative, hipDeviceAttributeCooperativeLaunch, device), "query cooperative launch");
    check_hip(hipDeviceGetAttribute(&multiprocessors, hipDeviceAttributeMultiprocessorCount, device), "query multiprocessors");
    check_hip(hipOccupancyMaxActiveBlocksPerMultiprocessor(&resident_blocks, kernel,
                                                         block.x * block.y * block.z, shared_bytes),
              "query split occupancy");
    return cooperative ? resident_blocks * multiprocessors : 0;
}

static void launch_cooperative(const void* kernel, dim3 grid, dim3 block, void** parameters,
                               size_t shared_bytes, hipStream_t stream) {
    const uint32_t capacity = cooperative_capacity(kernel, block, shared_bytes);
    const uint64_t blocks = uint64_t(grid.x) * grid.y * grid.z;
    if (blocks > capacity)
        throw std::runtime_error("split kernel requires cooperative admission for " + std::to_string(blocks) +
                                 " blocks; resident capacity=" + std::to_string(capacity));
    hipStreamCaptureStatus capture_status = hipStreamCaptureStatusNone;
    hipGraph_t graph = nullptr;
    const hipGraphNode_t* dependencies = nullptr;
    size_t dependency_count = 0;
    check_hip(hipStreamGetCaptureInfo_v2(stream, &capture_status, nullptr, &graph,
                                       &dependencies, &dependency_count), "query split capture");
    if (capture_status == hipStreamCaptureStatusActive) {
        hipKernelNodeParams node_parameters{};
        node_parameters.func = const_cast<void*>(kernel);
        node_parameters.gridDim = grid;
        node_parameters.blockDim = block;
        node_parameters.sharedMemBytes = shared_bytes;
        node_parameters.kernelParams = parameters;
        hipGraphNode_t node = nullptr;
        check_hip(hipGraphAddKernelNode(&node, graph, dependencies, dependency_count,
                                      &node_parameters), "capture split histogram");
        hipKernelNodeAttrValue attributes{};
        attributes.cooperative = 1;
        check_hip(hipGraphKernelNodeSetAttribute(node, hipKernelNodeAttributeCooperative,
                                               &attributes), "set split cooperative node");
        check_hip(hipStreamUpdateCaptureDependencies(stream, &node, 1,
                                                    hipStreamSetCaptureDependencies),
                  "update split capture dependencies");
        return;
    }
    if (capture_status != hipStreamCaptureStatusNone)
        throw std::runtime_error("split histogram capture is invalidated");
    check_hip(hipLaunchCooperativeKernel(kernel, grid, block, parameters, shared_bytes, stream),
              "launch split histogram");
}

static void prepare_gds(hipStream_t stream) {
    static std::mutex prepare_mutex;
    std::lock_guard<std::mutex> lock(prepare_mutex);
    const char* path = std::getenv("DEEP_SELECT_GDS_TOOL");
    if (!path)
        path = std::getenv("HSA_TOOLS_LIB");
    if (!path)
        throw std::runtime_error("GDS requires HSA_TOOLS_LIB pointing to libdeep_select_gds.so before importing torch");
    void* tool = dlopen(path, RTLD_NOW | RTLD_NOLOAD);
    if (!tool)
        throw std::runtime_error("GDS queue tool is not loaded: " + std::string(path));
    auto prepare = reinterpret_cast<unsigned (*)(uint64_t, size_t)>(
        dlsym(tool, "deep_select_gds_prepare"));
    if (!prepare) {
        dlclose(tool);
        throw std::runtime_error("GDS queue tool does not export deep_select_gds_prepare");
    }
    uint64_t identity = 0;
    hipError_t query_status = duStreamGetHwQueue(stream, &identity);
    if (query_status != hipSuccess) {
        dlclose(tool);
        check_hip(query_status, "duStreamGetHwQueue");
    }
    const unsigned status = prepare(identity, 64 * 1024);
    dlclose(tool);
    if (status != 0)
        throw std::runtime_error("GDS queue preparation failed with HSA status " + std::to_string(status));
}

template<bool USE_GDS>
__global__ void initialize_communication(uint32_t* global) {
    Communication<USE_GDS> communication{global, blockIdx.x};
    for (uint32_t slot = threadIdx.x; slot < ROW_WORDS; slot += blockDim.x)
        communication.store(slot, 0);
}

__device__ __forceinline__ uint32_t pair_key(uint64_t pair) {
    return topk_select_common::distort<uint16_t>(static_cast<uint16_t>(pair >> 32));
}

__device__ __forceinline__ uint32_t block_prefix(uint32_t count, uint32_t* scratch,
                                                 uint32_t* total = nullptr) {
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
    if (total)
        *total = scratch[0] + scratch[1] + scratch[2] + scratch[3];
    __syncthreads();
    return prefix;
}

__device__ __forceinline__ void write_result(const TopkSelectArgs& args, bool index64,
                                            uint32_t row, uint32_t output, uint64_t pair) {
    int64_t index = static_cast<uint32_t>(pair);
    if (args.output_idx_offset)
        index += args.output_idx_offset[row];
    const uint64_t destination = uint64_t(row) * args.stride_output_index_batch + output;
    if (index64)
        static_cast<int64_t*>(args.output_index)[destination] = index;
    else
        static_cast<int32_t*>(args.output_index)[destination] = static_cast<int32_t>(index);
    if (args.return_value) {
        const uint16_t bits = static_cast<uint16_t>(pair >> 32);
        static_cast<uint16_t*>(args.output_value)[uint64_t(row) * args.stride_output_value_batch + output] = bits;
    }
}

__device__ __forceinline__ void write_nan(const TopkSelectArgs& args, bool index64, uint32_t row) {
    if (args.abort_when_nan_found)
        __builtin_trap();
    if (threadIdx.x == 0) {
        if (index64)
            static_cast<int64_t*>(args.output_index)[uint64_t(row) * args.stride_output_index_batch] = 0x3f3f3f3f;
        else
            static_cast<int32_t*>(args.output_index)[uint64_t(row) * args.stride_output_index_batch] = 0x3f3f3f3f;
    }
}

constexpr uint32_t DENSE_ROW_LIMIT = 16384;

__device__ __forceinline__ uint64_t block_maximum(uint64_t value, uint64_t* scratch) {
    for (uint32_t distance = 32; distance; distance /= 2) {
        const uint64_t other = __shfl_xor(value, distance, 64);
        value = max(value, other);
    }
    if (threadIdx.x % 64 == 0)
        scratch[threadIdx.x / 64] = value;
    __syncthreads();
    value = max(max(scratch[0], scratch[1]), max(scratch[2], scratch[3]));
    return value;
}

__device__ __forceinline__ void write_maximum(const TopkSelectArgs& args, bool index64,
                                             uint32_t row, uint64_t maximum) {
    if (maximum == ~uint64_t(0)) {
        write_nan(args, index64, row);
    } else if (threadIdx.x == 0) {
        const uint32_t column = ~uint32_t(maximum);
        const auto* input = static_cast<const uint16_t*>(args.input) + row * args.stride_input_batch;
        write_result(args, index64, row, 0, (uint64_t(input[column]) << 32) | column);
    }
}

__device__ __forceinline__ uint64_t maximum_candidate(uint16_t raw, uint32_t column) {
    return (raw & 0x7fff) > 0x7f80 ? ~uint64_t(0)
        : (uint64_t(topk_select_common::distort(raw)) << 32) | ~column;
}

__device__ __forceinline__ bool copy_if_short(const TopkSelectArgs& args, bool index64,
                                             uint32_t row, uint32_t length) {
    if (length > args.topk)
        return false;
    if (index64)
        topk_select_bf16_end::copy_row<int64_t>(args, row, length);
    else
        topk_select_bf16_end::copy_row<int32_t>(args, row, length);
    return true;
}

template<bool DIRECT, bool HasEnd = false>
__global__ void select_top1(TopkSelectArgs args, bool index64, uint32_t parts, uint64_t* partials) {
    __shared__ uint64_t scratch[4];
    const uint32_t row = blockIdx.x / parts;
    const uint32_t part = blockIdx.x % parts;
    uint32_t length = args.vocab_size;
    if constexpr (HasEnd) {
        static_assert(DIRECT);
        length = __ldg(args.end_ptr + row);
        if (copy_if_short(args, index64, row, length))
            return;
    }
    const uint32_t begin = uint64_t(length) * part / parts;
    const uint32_t end = uint64_t(length) * (part + 1) / parts;
    const auto* input = static_cast<const uint16_t*>(args.input) + row * args.stride_input_batch;
    uint64_t maximum = 0;
    if ((reinterpret_cast<uintptr_t>(input) & 15u) == 0) {
        const uint32_t bulk_begin = min(end, (begin + 7u) & ~7u);
        const uint32_t bulk_end = max(bulk_begin, end & ~7u);
        uint64_t maxima[4] = {};
        for (uint32_t column = bulk_begin + threadIdx.x * 8; column < bulk_end; column += THREADS * 8) {
            const uint4 packed = *reinterpret_cast<const uint4*>(input + column);
            const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
            #pragma unroll
            for (uint32_t slot = 0; slot < 4; ++slot) {
                maxima[slot] = max(maxima[slot], maximum_candidate(uint16_t(words[slot]), column + slot * 2));
                maxima[slot] = max(maxima[slot], maximum_candidate(uint16_t(words[slot] >> 16), column + slot * 2 + 1));
            }
        }
        maximum = max(max(maxima[0], maxima[1]), max(maxima[2], maxima[3]));
        for (uint32_t column = begin + threadIdx.x; column < bulk_begin; column += THREADS)
            maximum = max(maximum, maximum_candidate(input[column], column));
        for (uint32_t column = bulk_end + threadIdx.x; column < end; column += THREADS)
            maximum = max(maximum, maximum_candidate(input[column], column));
    } else {
        for (uint32_t column = begin + threadIdx.x; column < end; column += THREADS)
            maximum = max(maximum, maximum_candidate(input[column], column));
    }
    maximum = block_maximum(maximum, scratch);
    if constexpr (DIRECT)
        write_maximum(args, index64, row, maximum);
    else if (threadIdx.x == 0)
        partials[blockIdx.x] = maximum;
}

__global__ void merge_top1(TopkSelectArgs args, bool index64, uint32_t parts, const uint64_t* partials) {
    __shared__ uint64_t scratch[4];
    const uint64_t local = threadIdx.x < parts ? partials[blockIdx.x * parts + threadIdx.x] : 0;
    write_maximum(args, index64, blockIdx.x, block_maximum(local, scratch));
}

template<uint32_t CACHE_SIZE>
struct DenseRowStorage {
    uint16_t keys[CACHE_SIZE];
    uint32_t bins[4][256];
    uint32_t scratch[4];
    uint32_t selected_bin;
    uint32_t quota;
};

template<typename Storage>
__device__ __forceinline__ void select_histogram_bin(Storage& storage, uint32_t rank) {
    const uint32_t bin = 255 - threadIdx.x;
    const uint32_t count = storage.bins[0][bin] + storage.bins[1][bin]
                         + storage.bins[2][bin] + storage.bins[3][bin];
    const uint32_t above = block_prefix(count, storage.scratch);
    if (above < rank && rank <= above + count) {
        storage.selected_bin = bin;
        storage.quota = rank - above;
    }
    __syncthreads();
}

template<bool CACHE, uint32_t CACHE_SIZE = DENSE_ROW_LIMIT>
__device__ __forceinline__ bool dense_partition(const TopkSelectArgs& args, bool index64,
                                                uint32_t row, uint32_t begin, uint32_t end,
                                                uint64_t* partials) {
    __shared__ DenseRowStorage<CACHE ? CACHE_SIZE : 1> storage;
    const uint32_t rank = threadIdx.x;
    const uint32_t length = end - begin;
    const auto* input = static_cast<const uint16_t*>(args.input) + row * args.stride_input_batch + begin;
    auto* bins = storage.bins[rank / 64];
    for (auto& histogram : storage.bins)
        histogram[rank] = 0;
    __syncthreads();
    bool have_nan = false;
    for (uint32_t column = rank; column < length; column += THREADS) {
        const uint16_t raw = input[column];
        const uint16_t key = topk_select_common::distort(raw);
        have_nan |= (raw & 0x7fff) > 0x7f80;
        if constexpr (CACHE)
            storage.keys[column] = key;
        atomicAdd(bins + (key >> 8), 1u);
    }
    if (__syncthreads_or(have_nan)) {
        return true;
    }
    select_histogram_bin(storage, args.topk);
    const uint32_t high_bin = storage.selected_bin;
    const uint32_t high_quota = storage.quota;
    for (auto& histogram : storage.bins)
        histogram[rank] = 0;
    __syncthreads();
    for (uint32_t column = rank; column < length; column += THREADS) {
        const uint16_t key = CACHE ? storage.keys[column] : topk_select_common::distort(input[column]);
        if ((key >> 8) == high_bin)
            atomicAdd(bins + (key & 0xff), 1u);
    }
    __syncthreads();
    select_histogram_bin(storage, high_quota);
    const uint32_t cutoff = (high_bin << 8) | storage.selected_bin;
    uint32_t quota = storage.quota;
    uint32_t written = 0;
    constexpr uint32_t group = CACHE ? 8 : 32;
    for (uint32_t tile = 0; tile < length; tile += THREADS * group) {
        const uint32_t base = tile + rank * group;
        uint32_t greater = 0, equal = 0;
        uint16_t keys[group];
        #pragma unroll
        for (uint32_t item = 0; item < group; ++item) {
            const uint32_t column = base + item;
            const uint16_t key = column < length
                ? (CACHE ? storage.keys[column] : topk_select_common::distort(input[column])) : 0;
            keys[item] = key;
            greater |= uint32_t(column < length && key > cutoff) << item;
            equal |= uint32_t(column < length && key == cutoff) << item;
        }
        uint32_t total;
        const uint32_t prefix = block_prefix((__popc(greater) << 16) | __popc(equal),
                                             storage.scratch, &total);
        const uint32_t equal_before = prefix & 0xffff;
        uint32_t available = quota > equal_before ? quota - equal_before : 0;
        uint32_t output = written + (prefix >> 16) + min(quota, equal_before);
        #pragma unroll
        for (uint32_t item = 0; item < group; ++item) {
            const bool take_equal = available != 0 && (equal & (1u << item));
            if ((greater & (1u << item)) || take_equal) {
                const uint16_t raw = topk_select_common::un_distort(keys[item]);
                const uint64_t pair = (uint64_t(raw) << 32) | (begin + base + item);
                if (partials)
                    partials[output++] = pair;
                else
                    write_result(args, index64, row, output++, pair);
                available -= take_equal;
            }
        }
        const uint32_t take_equal = min(quota, total & 0xffff);
        written += (total >> 16) + take_equal;
        quota -= take_equal;
    }
    return false;
}

template<bool CACHE>
__global__ void dense_short_row(TopkSelectArgs args, bool index64) {
    if (dense_partition<CACHE>(args, index64, blockIdx.x, 0, args.vocab_size, nullptr))
        write_nan(args, index64, blockIdx.x);
}

template<uint32_t CACHE_SIZE>
__global__ void cached_short_row(TopkSelectArgs args, bool index64) {
    if (dense_partition<true, CACHE_SIZE>(args, index64, blockIdx.x, 0, args.vocab_size, nullptr))
        write_nan(args, index64, blockIdx.x);
}

template<bool Cache, uint32_t CacheSize = DENSE_ROW_LIMIT>
__global__ void end_dense_row(TopkSelectArgs args, bool index64) {
    const uint32_t row = blockIdx.x;
    const uint32_t length = __ldg(args.end_ptr + row);
    if (length <= args.topk) {
        if (index64)
            topk_select_bf16_end::copy_row<int64_t>(args, row, length);
        else
            topk_select_bf16_end::copy_row<int32_t>(args, row, length);
        return;
    }
    if (dense_partition<Cache, CacheSize>(args, index64, row, 0, length, nullptr))
        write_nan(args, index64, row);
}

static void launch_cached_short_row(const TopkSelectArgs& args, bool index64, DispatchContext ctx) {
    const bool compact_cache = ctx.compact(args.batch_size, args.vocab_size);
    if (args.end_ptr) {
        if (compact_cache && args.vocab_size <= 4096)
            end_dense_row<true, 4096><<<args.batch_size, THREADS, 0, args.stream>>>(args, index64);
        else if (compact_cache)
            end_dense_row<true, 8192><<<args.batch_size, THREADS, 0, args.stream>>>(args, index64);
        else
            end_dense_row<true><<<args.batch_size, THREADS, 0, args.stream>>>(args, index64);
    } else if (compact_cache && args.vocab_size <= 4096)
        cached_short_row<4096><<<args.batch_size, THREADS, 0, args.stream>>>(args, index64);
    else if (compact_cache)
        cached_short_row<8192><<<args.batch_size, THREADS, 0, args.stream>>>(args, index64);
    else
        dense_short_row<true><<<args.batch_size, THREADS, 0, args.stream>>>(args, index64);
}

__global__ void small_row(TopkSelectArgs args, bool index64) {
    __shared__ SmallScanStorage<128> storage;
    const uint32_t row = blockIdx.x;
    const auto* input = static_cast<const uint16_t*>(args.input) + row * args.stride_input_batch;
    if (small_scan(storage, input, 0, args.vocab_size, args.topk)) {
        write_nan(args, index64, row);
        return;
    }
    const uint64_t pair = threadIdx.x < args.topk ? storage.pairs[threadIdx.x] : uint64_t(0xffffffffu);
    __syncthreads();
    auto* indices = reinterpret_cast<uint32_t*>(storage.pairs);
    auto* values = reinterpret_cast<uint16_t*>(indices + 128);
    indices[threadIdx.x] = uint32_t(pair);
    values[threadIdx.x] = uint16_t(pair >> 32);
    __syncthreads();
    if (args.sorted_index)
        topk_select_common::sort_indices_wave<128, 128>(indices, values, args.topk);
    if (threadIdx.x < args.topk)
        write_result(args, index64, row, threadIdx.x,
                     (uint64_t(values[threadIdx.x]) << 32) | indices[threadIdx.x]);
}

__global__ void small_parts(TopkSelectArgs args, uint32_t parts, uint32_t* global, uint64_t* candidates) {
    __shared__ SmallScanStorage<256> storage;
    const uint32_t row = blockIdx.x / parts;
    const uint32_t part = blockIdx.x % parts;
    const uint32_t segments = ku::ceil_div(args.vocab_size, 512u);
    const uint32_t begin = (segments * part / parts) * 512u;
    const uint32_t end = min((segments * (part + 1) / parts) * 512u, args.vocab_size);
    const auto* input = static_cast<const uint16_t*>(args.input) + row * args.stride_input_batch;
    const bool have_nan = small_scan(storage, input, begin, end, args.topk);
    if (threadIdx.x == 0)
        global[row * ROW_WORDS + part] = have_nan;
    if (!have_nan && threadIdx.x < args.topk)
        candidates[uint64_t(blockIdx.x) * args.topk + threadIdx.x] = storage.pairs[threadIdx.x];
}

ShortRowPath select_short_row(const TopkSelectArgs& args, DispatchContext ctx) {
    if (!args.batch_size || args.vocab_size <= args.topk || args.begin_ptr || args.end_ptr || args.sorted_value)
        return ShortRowPath::None;
    const char* enable = std::getenv("DEEP_SELECT_DENSE_SHORT_ROWS");
    if (enable && std::strcmp(enable, "0") == 0)
        return ShortRowPath::None;
    // The 64/128 cutoffs below protect short-row reuse, even on smaller
    // devices. The one-block-per-CU scheduling test uses the actual count.
    if (args.topk == 1 &&
        (args.vocab_size <= DENSE_ROW_LIMIT ||
         (args.batch_size > 16 &&
          (args.vocab_size <= 65536 || (reinterpret_cast<uintptr_t>(args.input) & 15u) == 0)))) {
        return ShortRowPath::Top1;
    } else if (args.vocab_size >= 15360 && args.vocab_size <= DENSE_ROW_LIMIT &&
               args.batch_size > 64 && args.batch_size <= ctx.cu &&
               args.topk > 32 && args.topk <= 128 && args.sorted_index) {
        return ShortRowPath::CachedDense;
    } else if (args.vocab_size <= DENSE_ROW_LIMIT && args.topk > 32 && args.topk <= 128 &&
               (args.sorted_index || (args.topk == 64 && args.batch_size > 128)) &&
               args.batch_size > 64 && args.batch_size <= 512) {
        return ShortRowPath::Small;
    } else if (args.vocab_size <= DENSE_ROW_LIMIT &&
               ((args.batch_size <= 64 && (args.sorted_index || args.topk >= 64 ||
                                          (args.topk >= 32 && args.batch_size > 32))) ||
                args.topk > 2048 ||
                (args.topk > 1024 && (args.sorted_index || args.batch_size <= 256)) ||
                (args.topk >= 512 && args.batch_size <= (args.sorted_index ? 128u : 64u)))) {
        return ShortRowPath::CachedDense;
    } else if (args.vocab_size <= 65536 && args.topk > 2048 && args.batch_size <= 64) {
        return ShortRowPath::Dense;
    } else {
        return ShortRowPath::None;
    }
}

void run_short_row(const TopkSelectArgs& args, bool index64, ShortRowPath path, DispatchContext ctx) {
    switch (path) {
        case ShortRowPath::Top1:
            if (args.end_ptr)
                select_top1<true, true><<<args.batch_size, THREADS, 0, args.stream>>>(args, index64, 1, nullptr);
            else
                select_top1<true><<<args.batch_size, THREADS, 0, args.stream>>>(args, index64, 1, nullptr);
            break;
        case ShortRowPath::CachedDense:
            launch_cached_short_row(args, index64, ctx);
            break;
        case ShortRowPath::Small:
            small_row<<<args.batch_size, 128, 0, args.stream>>>(args, index64);
            break;
        case ShortRowPath::Dense:
            if (args.end_ptr)
                end_dense_row<false><<<args.batch_size, THREADS, 0, args.stream>>>(args, index64);
            else
                dense_short_row<false><<<args.batch_size, THREADS, 0, args.stream>>>(args, index64);
            break;
        case ShortRowPath::None:
            return;
    }
    check_hip(hipGetLastError(), "launch dense short row");
}

bool try_run_dense_short_row(const TopkSelectArgs& args, bool index64, DispatchContext ctx) {
    const auto path = select_short_row(args, ctx);
    if (path == ShortRowPath::None)
        return false;
    run_short_row(args, index64, path, ctx);
    return true;
}

template<bool SHARE_THRESHOLD, bool USE_GDS, uint32_t MAX_TOPK = 512>
__device__ __forceinline__ void scan_part(const TopkSelectArgs& args, uint32_t parts,
                                         typename ScanTypes<MAX_TOPK>::Memory& memory,
                                         typename ScanTypes<MAX_TOPK>::Survivors& survivors,
                                         Communication<USE_GDS> communication, bool& have_nan,
                                         uint32_t row_begin = 0) {
    using Scanner = typename ScanTypes<MAX_TOPK>::Scanner;
    const uint32_t part = blockIdx.x % parts;
    const uint32_t row = row_begin + blockIdx.x / parts;
    const uint32_t segments = ku::ceil_div(args.vocab_size, 512u);
    const uint32_t begin = (segments * part / parts) * 512u;
    const uint32_t end = min((segments * (part + 1) / parts) * 512u, args.vocab_size);
    const uint32_t length = end - begin;
    const uint32_t lane = threadIdx.x % 64;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    const auto* input = static_cast<const nv_bfloat16*>(args.input) +
                        uint64_t(row) * args.stride_input_batch + begin;
    #pragma unroll
    for (uint32_t slot = 0; slot < Scanner::SURV_PER_THREAD; ++slot)
        survivors.set(slot, Scanner::PLACEHOLDER_PAIR);
    Scanner::init_shared_memory(memory, wave);
    if constexpr (SHARE_THRESHOLD) {
        Scanner::template scan_segs<false>(
            memory, input, row, length, args.topk, wave, lane, 0, 0, 0,
            ku::ceil(length, 512u), length, have_nan, survivors,
            [](uint32_t) { return true; }, SharedScanThreshold<USE_GDS>{communication});
    } else {
        Scanner::template scan_segs<false>(
            memory, input, row, length, args.topk, wave, lane, 0, 0, 0,
            ku::ceil(length, 512u), length, have_nan, survivors,
            [](uint32_t) { return true; });
    }
    have_nan = __syncthreads_or(have_nan) != 0;
    #pragma unroll
    for (uint32_t slot = 0; slot < Scanner::SURV_PER_THREAD; ++slot) {
        const uint64_t pair = survivors.get(slot);
        survivors.set(slot, (pair & 0xffffffff00000000ull) |
                           (static_cast<uint32_t>(pair) + begin));
    }
}

__global__ __launch_bounds__(THREADS, 2)
void finalize_single_partition(const TopkSelectArgs args, bool index64, uint32_t* global,
                               uint64_t* selected_pairs) {
    using Types = ScanTypes<4096>;
    extern __shared__ __align__(1024) char shared_buffer[];
    auto& memory = *reinterpret_cast<Types::Memory*>(shared_buffer);
    const uint32_t row = blockIdx.x;
    Communication<false> communication{global, row};
    Types::Survivors survivors;
    bool have_nan = false;
    scan_part<false, false, 4096>(args, 1, memory, survivors, communication, have_nan);
    if (threadIdx.x == 0)
        communication.store(NAN_FOUND, uint32_t(have_nan));
    if (have_nan) {
        write_nan(args, index64, row);
        return;
    }
    #pragma unroll
    for (uint32_t slot = 0; slot < Types::Scanner::SURV_PER_THREAD; ++slot) {
        const uint32_t position = threadIdx.x * Types::Scanner::SURV_PER_THREAD + slot;
        if (position < args.topk) {
            if (selected_pairs)
                selected_pairs[uint64_t(row) * args.topk + position] = survivors.get(slot);
            else
                write_result(args, index64, row, position, survivors.get(slot));
        }
    }
}

template<bool USE_GDS, bool SHARE_THRESHOLD>
__global__ __launch_bounds__(THREADS, 2)
void scan_candidates(const TopkSelectArgs args, uint32_t parts, uint32_t* global, uint64_t* candidates) {
    extern __shared__ __align__(1024) char shared_buffer[];
    auto& memory = *reinterpret_cast<ScanMemory*>(shared_buffer);
    const uint32_t row = blockIdx.x / parts;
    Communication<USE_GDS> communication{global, row};
    Survivors survivors;
    bool have_nan = false;
    scan_part<SHARE_THRESHOLD>(args, parts, memory, survivors, communication, have_nan);
    if (threadIdx.x == 0 && have_nan)
        communication.add(NAN_FOUND, 1);
    #pragma unroll
    for (uint32_t slot = 0; slot < Scanner::SURV_PER_THREAD; ++slot)
        candidates[uint64_t(blockIdx.x) * TOPK + threadIdx.x * Scanner::SURV_PER_THREAD + slot] = survivors.get(slot);
}

template<uint32_t MAX_TOPK>
struct FusedReductionStorage {
    uint32_t bins[4][256];
    uint32_t scratch[4];
    uint32_t selected_bin;
    uint32_t quota;
    uint32_t ticket;
    uint32_t indices[MAX_TOPK];
    uint16_t values[MAX_TOPK];
};

__device__ __forceinline__ void write_natural_candidates(const TopkSelectArgs& args, bool index64,
                                                        uint32_t row, uint32_t count,
                                                        const uint64_t* input, uint32_t pivot,
                                                        uint32_t quota, uint32_t* scratch) {
    constexpr uint32_t GROUP = 16;
    uint32_t written = 0;
    for (uint32_t tile = 0; tile < count; tile += THREADS * GROUP) {
        const uint32_t base = tile + threadIdx.x * GROUP;
        uint32_t greater = 0;
        uint32_t equal = 0;
        #pragma unroll
        for (uint32_t slot = 0; slot < GROUP; ++slot) {
            if (base + slot < count) {
                const uint32_t key = pair_key(input[base + slot]);
                greater |= uint32_t(key > pivot) << slot;
                equal |= uint32_t(key == pivot) << slot;
            }
        }
        uint32_t total;
        const uint32_t prefix = block_prefix((__popc(greater) << 16) | __popc(equal), scratch, &total);
        const uint32_t equal_before = prefix & 65535;
        uint32_t available = quota > equal_before ? quota - equal_before : 0;
        uint32_t output = written + (prefix >> 16) + min(quota, equal_before);
        #pragma unroll
        for (uint32_t slot = 0; slot < GROUP; ++slot) {
            const bool take_equal = available && (equal & (1u << slot));
            if ((greater & (1u << slot)) || take_equal) {
                write_result(args, index64, row, output++, input[base + slot]);
                available -= take_equal;
            }
        }
        const uint32_t taken = min(quota, total & 65535);
        quota -= taken;
        written += (total >> 16) + taken;
    }
}

__device__ __forceinline__ uint32_t partition_span(uint32_t length, uint32_t parts, uint32_t k) {
    // Both passes read the current row bound. Unused blocks clear their
    // metadata and the merge skips all of their candidate slots.
    if (parts > 4 && length <= 16384)
        parts = 4;
    // Every non-final live partition must contribute exactly K entries.
    // The final partition contributes min(K, remainder), with no gap.
    return max(k, ku::ceil_div(length, parts * 512u) * 512u);
}

template<bool HasEnd>
__global__ void dense_parts(TopkSelectArgs args, uint32_t parts, bool index64,
                            uint32_t* global, uint64_t* candidates) {
    const uint32_t row = blockIdx.x / parts;
    const uint32_t part = blockIdx.x % parts;
    const uint32_t length = HasEnd ? __ldg(args.end_ptr + row) : args.vocab_size;
    const uint32_t span = partition_span(length, parts, args.topk);
    const uint32_t begin = min(length, span * part);
    const uint32_t end = min(length, begin + span);
    auto* output = candidates + uint64_t(blockIdx.x) * args.topk;
    bool have_nan = false;
    if (length > args.topk && end - begin > args.topk) {
        have_nan = dense_partition<false>(args, index64, row, begin, end, output);
    } else if (length > args.topk && begin < end) {
        const auto* input = static_cast<const uint16_t*>(args.input) + row * args.stride_input_batch;
        for (uint32_t column = begin + threadIdx.x; column < end; column += THREADS) {
            const uint16_t raw = input[column];
            have_nan |= (raw & 0x7fff) > 0x7f80;
            output[column - begin] = (uint64_t(raw) << 32) | column;
        }
        have_nan = __syncthreads_or(have_nan) != 0;
    }
    if (threadIdx.x == 0)
        global[uint64_t(row) * ROW_WORDS + part] = have_nan;
}

// Top512, N <= 65536 and at most 8 partitions. Every lane caches its
// candidates once. The low 16 bits hold the original column, including 65535.
// The histogram storage doubles as a scan buffer once the pivot is known.
template<int Items>
__device__ __forceinline__ void merge_end_512(const TopkSelectArgs& args, bool index64, uint32_t row,
                                               const uint64_t* input, uint32_t count,
                                               FusedReductionStorage<512>& storage) {
    const uint32_t tid = threadIdx.x;
    uint32_t cached[Items];
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        const uint32_t pos = tid + i * THREADS;
        const uint64_t pair = pos < count ? input[pos] : 0;
        cached[i] = (pair_key(pair) << 16) | (uint32_t(pair) & 65535u);
    }
    auto* bins = storage.bins[tid / 64];
    uint32_t pivot = 0, quota = 512;
    #pragma unroll
    for (int shift = 8; shift >= 0; shift -= 8) {
        for (auto& histogram : storage.bins)
            histogram[tid] = 0;
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < Items; ++i) {
            uint32_t score = cached[i] >> 16;
            if (tid + i * THREADS < count && (shift || (score >> 8) == (pivot >> 8)))
                atomicAdd(bins + ((score >> shift) & 255), 1u);
        }
        __syncthreads();
        select_histogram_bin(storage, quota);
        pivot |= storage.selected_bin << shift;
        quota = storage.quota;
        __syncthreads();
    }

    // Prefix over up to 64 consecutive waves in logical column order.
    // Both counts fit in 16 bits, so they can share one integer scan.
    const unsigned lane = tid % 64, wave = tid / 64;
    auto* prefix = storage.bins[0];
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        bool valid = tid + i * THREADS < count;
        auto higher = __ballot(valid && (cached[i] >> 16) > pivot);
        auto equal = __ballot(valid && (cached[i] >> 16) == pivot);
        if (lane == 0)
            prefix[i * 4 + wave] = (unsigned(__popcll(higher)) << 16) | unsigned(__popcll(equal));
    }
    __syncthreads();
    if (wave == 0) {
        unsigned size = lane < Items * 4 ? prefix[lane] : 0;
        unsigned sum = size;
        #pragma unroll
        for (int step = 1; step < 64; step *= 2) {
            unsigned other = __shfl_up(sum, step, 64);
            if (lane >= step)
                sum += other;
        }
        prefix[lane] = sum - size;
    }
    __syncthreads();
    const int offset = args.output_idx_offset ? args.output_idx_offset[row] : 0;
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        bool valid = tid + i * THREADS < count;
        const bool high = valid && (cached[i] >> 16) > pivot;
        const bool same = valid && (cached[i] >> 16) == pivot;
        const auto higher = __ballot(high);
        const auto equal = __ballot(same);
        uint32_t h = __builtin_amdgcn_mbcnt_lo(unsigned(higher), 0);
        h = __builtin_amdgcn_mbcnt_hi(unsigned(higher >> 32), h);
        uint32_t e = __builtin_amdgcn_mbcnt_lo(unsigned(equal), 0);
        e = __builtin_amdgcn_mbcnt_hi(unsigned(equal >> 32), e);
        const uint32_t before = prefix[i * 4 + wave];
        e += before & 65535;
        if (high || (same && e < quota)) {
            const uint64_t dst = uint64_t(row) * args.stride_output_index_batch +
                                 (before >> 16) + h + min(quota, e);
            const int64_t col = int64_t(cached[i] & 65535) + offset;
            if (index64)
                static_cast<int64_t*>(args.output_index)[dst] = col;
            else
                static_cast<int32_t*>(args.output_index)[dst] = int32_t(col);
        }
    }
}

template<uint32_t MAX_TOPK, bool DENSE, bool PRESELECTED = false, bool HasEnd = false>
__global__ void scan_and_reduce(const TopkSelectArgs args, uint32_t parts, bool index64,
                                uint32_t* global, uint64_t* candidates) {
    using Types = ScanTypes<MAX_TOPK>;
    extern __shared__ __align__(1024) char shared_buffer[];
    const uint32_t row = PRESELECTED ? blockIdx.x : blockIdx.x / parts;
    Communication<false> communication{global, row};
    bool have_nan = false;
    auto& storage = *reinterpret_cast<FusedReductionStorage<MAX_TOPK>*>(shared_buffer);
    uint32_t prefix_count = 0;
    if constexpr (HasEnd) {
        static_assert(DENSE && PRESELECTED);
        const uint32_t length = HasEnd ? __ldg(args.end_ptr + row) : args.vocab_size;
        if (length <= args.topk) {
            if (index64)
                topk_select_bf16_end::copy_row<int64_t>(args, row, length);
            else
                topk_select_bf16_end::copy_row<int32_t>(args, row, length);
            return;
        }
        const uint32_t span = partition_span(length, parts, args.topk);
        prefix_count = length / span * args.topk + min(length % span, args.topk);
    }
    if constexpr (PRESELECTED) {
        if (__syncthreads_or(threadIdx.x < parts && global[row * ROW_WORDS + threadIdx.x] != 0)) {
            write_nan(args, index64, row);
            return;
        }
    } else {
        if constexpr (DENSE) {
            const uint32_t segments = ku::ceil_div(args.vocab_size, 512u);
            const uint32_t part = blockIdx.x % parts;
            const uint32_t begin = (segments * part / parts) * 512u;
            const uint32_t end = min((segments * (part + 1) / parts) * 512u, args.vocab_size);
            have_nan = dense_partition<false>(args, index64, row, begin, end,
                                             candidates + uint64_t(blockIdx.x) * args.topk);
        } else {
            auto& memory = *reinterpret_cast<typename Types::Memory*>(shared_buffer);
            typename Types::Survivors survivors;
            scan_part<false, false, MAX_TOPK>(args, parts, memory, survivors, communication, have_nan);
            #pragma unroll
            for (uint32_t slot = 0; slot < Types::Scanner::SURV_PER_THREAD; ++slot) {
                const uint32_t position = threadIdx.x * Types::Scanner::SURV_PER_THREAD + slot;
                if (position < args.topk)
                    candidates[uint64_t(blockIdx.x) * args.topk + position] = survivors.get(slot);
            }
        }
        if (threadIdx.x == 0 && have_nan)
            communication.add(NAN_FOUND, 1);
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0)
            storage.ticket = communication.add(BARRIER_COUNTERS, 1);
        __syncthreads();
        if (storage.ticket + 1 != parts)
            return;
        if (communication.load(NAN_FOUND)) {
            write_nan(args, index64, row);
            return;
        }
    }
    const uint64_t* input = candidates + uint64_t(row) * parts * args.topk;
    const uint32_t count = HasEnd ? prefix_count : parts * args.topk;
    if constexpr (HasEnd) {
        if (args.topk == 512 && parts <= 8 && args.vocab_size <= 65536 && !args.return_value) {
            if (count <= 2048)
                merge_end_512<8>(args, index64, row, input, count, storage);
            else
                merge_end_512<16>(args, index64, row, input, count, storage);
            return;
        }
    }
    auto* bins = storage.bins[threadIdx.x / 64];
    for (auto& histogram : storage.bins)
        histogram[threadIdx.x] = 0;
    __syncthreads();
    for (uint32_t position = threadIdx.x; position < count; position += THREADS)
        atomicAdd(bins + (pair_key(input[position]) >> 8), 1u);
    __syncthreads();
    select_histogram_bin(storage, args.topk);
    const uint32_t high = storage.selected_bin;
    const uint32_t rank = storage.quota;
    for (auto& histogram : storage.bins)
        histogram[threadIdx.x] = 0;
    __syncthreads();
    for (uint32_t position = threadIdx.x; position < count; position += THREADS) {
        const uint32_t key = pair_key(input[position]);
        if ((key >> 8) == high)
            atomicAdd(bins + (key & 255), 1u);
    }
    __syncthreads();
    select_histogram_bin(storage, rank);
    const uint32_t pivot = (high << 8) | storage.selected_bin;
    const uint32_t quota = storage.quota;
    if constexpr (DENSE) {
        write_natural_candidates(args, index64, row, count, input, pivot, quota, storage.scratch);
        return;
    }
    uint32_t greater = 0;
    uint32_t equal = 0;
    for (uint32_t position = threadIdx.x; position < count; position += THREADS) {
        const uint32_t key = pair_key(input[position]);
        greater += key > pivot;
        equal += key == pivot;
    }
    const uint32_t equal_prefix = block_prefix(equal, storage.scratch);
    uint32_t available = equal_prefix < quota ? min(equal, quota - equal_prefix) : 0;
    uint32_t output = block_prefix(greater + available, storage.scratch);
    for (uint32_t position = threadIdx.x; position < MAX_TOPK; position += THREADS) {
        storage.indices[position] = 0xffffffffu;
        storage.values[position] = 0;
    }
    __syncthreads();
    for (uint32_t position = threadIdx.x; position < count; position += THREADS) {
        const uint64_t pair = input[position];
        const uint32_t key = pair_key(pair);
        const bool take_equal = key == pivot && available;
        if (key > pivot || take_equal) {
            if (args.sorted_index) {
                storage.indices[output] = uint32_t(pair);
                storage.values[output] = uint16_t(pair >> 32);
            } else {
                write_result(args, index64, row, output, pair);
            }
            ++output;
            available -= take_equal;
        }
    }
    if (args.sorted_index) {
        __syncthreads();
        topk_select_common::sort_indices_wave<MAX_TOPK, THREADS>(storage.indices, storage.values, args.topk);
        for (uint32_t position = threadIdx.x; position < args.topk; position += THREADS)
            write_result(args, index64, row, position,
                         (uint64_t(storage.values[position]) << 32) | storage.indices[position]);
    }
}

template<uint32_t MAX_TOPK>
static void launch_fused(const TopkSelectArgs& args, const Options& options, bool index64,
                         uint32_t* global, uint64_t* candidates) {
    if (args.topk <= 128) {
        small_parts<<<args.batch_size * options.parts, THREADS, 0, args.stream>>>(
            args, options.parts, global, candidates);
        check_hip(hipGetLastError(), "scan small capacity partitions");
        if (args.sorted_index) {
            launch_small_ordered_merge(args, options.parts, index64, global, candidates);
        } else {
            scan_and_reduce<512, false, true><<<args.batch_size, THREADS,
                                              sizeof(FusedReductionStorage<512>), args.stream>>>(
                args, options.parts, index64, global, candidates);
        }
        check_hip(hipGetLastError(), "reduce small capacity partitions");
        return;
    }
    initialize_communication<false><<<args.batch_size, THREADS, 0, args.stream>>>(global);
    check_hip(hipGetLastError(), "initialize fused reduction");
    const uint32_t segments = ku::ceil_div(args.vocab_size, 512u);
    const uint32_t minimum_length = (segments / options.parts) * 512u;
    const uint32_t maximum_length = ku::ceil_div(segments, options.parts) * 512u;
    if (minimum_length < 16384 || maximum_length <= 16384 ||
        maximum_length <= 32 * args.topk) {
        scan_and_reduce<MAX_TOPK, true><<<args.batch_size * options.parts, THREADS,
                                         sizeof(FusedReductionStorage<MAX_TOPK>), args.stream>>>(
            args, options.parts, index64, global, candidates);
    } else {
        const bool separate_ordering = args.sorted_index && args.topk > 256;
        TopkSelectArgs selection_args = args;
        if (separate_ordering) {
            selection_args.sorted_index = false;
            selection_args.return_value = false;
        }
        scan_and_reduce<MAX_TOPK, false><<<args.batch_size * options.parts, THREADS,
            std::max(sizeof(typename ScanTypes<MAX_TOPK>::Memory), sizeof(FusedReductionStorage<MAX_TOPK>)),
            args.stream>>>(selection_args, options.parts, index64, global, candidates);
        check_hip(hipGetLastError(), "launch fused selection");
        if (separate_ordering)
            launch_fused_output_sort(args, index64, global);
    }
    check_hip(hipGetLastError(), "launch fused reduction");
}

template<bool USE_GDS>
__device__ __forceinline__ void choose_global_pivot(Communication<USE_GDS> communication,
                                                   uint32_t histogram, uint32_t rank,
                                                   uint32_t output_slot, uint32_t high_bits,
                                                   uint32_t* scratch) {
    const uint32_t bucket = 255u - threadIdx.x;
    const uint32_t count = communication.load(histogram + bucket);
    const uint32_t prefix = block_prefix(count, scratch);
    if (prefix < rank && count >= rank - prefix) {
        communication.store(output_slot, high_bits | bucket);
        if (histogram == HIGH_HISTOGRAM)
            communication.store(RESIDUAL_RANK, rank - prefix);
    }
}

template<bool USE_GDS, bool SHARE_THRESHOLD, uint32_t MAX_TOPK = 512>
__global__ __launch_bounds__(THREADS, 2)
void scan_histogram(const TopkSelectArgs args, uint32_t parts, bool index64, uint32_t* global,
                    uint64_t* selected_pairs, uint32_t row_begin) {
    using Scanner = typename ScanTypes<MAX_TOPK>::Scanner;
    using Survivors = typename ScanTypes<MAX_TOPK>::Survivors;
    using ScanMemory = typename ScanTypes<MAX_TOPK>::Memory;
    extern __shared__ __align__(1024) char shared_buffer[];
    auto& memory = *reinterpret_cast<ScanMemory*>(shared_buffer);
    const uint32_t row = row_begin + blockIdx.x / parts;
    const uint32_t part = blockIdx.x % parts;
    Communication<USE_GDS> communication{global, row};
    Survivors survivors;
    bool have_nan = false;
    scan_part<SHARE_THRESHOLD, USE_GDS, MAX_TOPK>(args, parts, memory, survivors, communication, have_nan, row_begin);
    uint32_t* histogram = memory.reconstruct_bucket_counter[0];
    uint32_t* scratch = memory.reconstruct_bucket_counter[1];
    uint32_t keys[Scanner::SURV_PER_THREAD];
    const uint32_t thread_base = threadIdx.x * Scanner::SURV_PER_THREAD;
    histogram[threadIdx.x] = 0;
    __syncthreads();
    #pragma unroll
    for (uint32_t slot = 0; slot < Scanner::SURV_PER_THREAD; ++slot) {
        keys[slot] = pair_key(survivors.get(slot));
        if (thread_base + slot < args.topk)
            atomicAdd(histogram + (keys[slot] >> 8), 1u);
    }
    __syncthreads();
    if (histogram[threadIdx.x])
        communication.add(HIGH_HISTOGRAM + threadIdx.x, histogram[threadIdx.x]);
    if (threadIdx.x == 0 && have_nan)
        communication.add(NAN_FOUND, 1);
    communication.barrier(0, parts);
    if (communication.load(NAN_FOUND)) {
        if (part == 0)
            write_nan(args, index64, row);
        return;
    }
    if (part == 0)
        choose_global_pivot(communication, HIGH_HISTOGRAM, args.topk, HIGH_PIVOT, 0, scratch);
    communication.barrier(1, parts);
    const uint32_t high = communication.load(HIGH_PIVOT);
    histogram[threadIdx.x] = 0;
    __syncthreads();
    #pragma unroll
    for (uint32_t slot = 0; slot < Scanner::SURV_PER_THREAD; ++slot)
        if (thread_base + slot < args.topk && (keys[slot] >> 8) == high)
            atomicAdd(histogram + (keys[slot] & 255u), 1u);
    __syncthreads();
    if (histogram[threadIdx.x])
        communication.add(LOW_HISTOGRAM + threadIdx.x, histogram[threadIdx.x]);
    communication.barrier(2, parts);
    if (part == 0)
        choose_global_pivot(communication, LOW_HISTOGRAM, communication.load(RESIDUAL_RANK),
                            FINAL_PIVOT, high << 8, scratch);
    communication.barrier(3, parts);
    const uint32_t pivot = communication.load(FINAL_PIVOT);
    uint32_t greater = 0;
    uint32_t equal = 0;
    #pragma unroll
    for (uint32_t slot = 0; slot < Scanner::SURV_PER_THREAD; ++slot) {
        greater += thread_base + slot < args.topk && keys[slot] > pivot;
        equal += thread_base + slot < args.topk && keys[slot] == pivot;
    }
    const uint32_t greater_prefix = block_prefix(greater, scratch);
    if (threadIdx.x == THREADS - 1)
        communication.store(GREATER_COUNTS + part, greater_prefix + greater);
    const uint32_t equal_prefix = block_prefix(equal, scratch);
    if (threadIdx.x == THREADS - 1)
        communication.store(EQUAL_COUNTS + part, equal_prefix + equal);
    communication.barrier(4, parts);
    if (threadIdx.x == 0) {
        uint32_t total_greater = 0;
        uint32_t preceding_greater = 0;
        uint32_t preceding_equal = 0;
        for (uint32_t other = 0; other < parts; ++other) {
            const uint32_t other_greater = communication.load(GREATER_COUNTS + other);
            total_greater += other_greater;
            if (other < part) {
                preceding_greater += other_greater;
                preceding_equal += communication.load(EQUAL_COUNTS + other);
            }
        }
        const uint32_t row_quota = args.topk - total_greater;
        scratch[8] = preceding_equal < row_quota ? row_quota - preceding_equal : 0;
        scratch[9] = preceding_greater + min(preceding_equal, row_quota);
    }
    __syncthreads();
    const uint32_t equal_quota = scratch[8];
    const uint32_t output_base = scratch[9];
    const uint32_t selected = greater +
        (equal_prefix < equal_quota ? min(equal, equal_quota - equal_prefix) : 0u);
    uint32_t output = output_base + block_prefix(selected, scratch);
    uint32_t seen_equal = 0;
    #pragma unroll
    for (uint32_t slot = 0; slot < Scanner::SURV_PER_THREAD; ++slot) {
        if (thread_base + slot < args.topk) {
            const bool keep_equal = keys[slot] == pivot && equal_prefix + seen_equal < equal_quota;
            seen_equal += keys[slot] == pivot;
            if (keys[slot] > pivot || keep_equal) {
                if (selected_pairs)
                    selected_pairs[uint64_t(row) * args.topk + output++] = survivors.get(slot);
                else
                    write_result(args, index64, row, output++, survivors.get(slot));
            }
        }
    }
}

template<uint32_t MAX_TOPK>
__global__ void sort_selected_indices(const TopkSelectArgs args, bool index64,
                                      uint32_t* global, const uint64_t* selected_pairs) {
    __shared__ uint32_t indices[MAX_TOPK];
    __shared__ uint16_t values[MAX_TOPK];
    const uint32_t row = blockIdx.x;
    if (Communication<false>{global, row}.load(NAN_FOUND))
        return;
    for (uint32_t position = threadIdx.x; position < MAX_TOPK; position += THREADS) {
        const uint64_t pair = position < args.topk
            ? selected_pairs[uint64_t(row) * args.topk + position] : uint64_t(0xffffffffu);
        indices[position] = uint32_t(pair);
        values[position] = uint16_t(pair >> 32);
    }
    __syncthreads();
    topk_select_common::sort_indices_wave<MAX_TOPK, THREADS>(indices, values, args.topk);
    for (uint32_t position = threadIdx.x; position < args.topk; position += THREADS)
        write_result(args, index64, row, position, (uint64_t(values[position]) << 32) | indices[position]);
}

template<bool USE_GDS>
__global__ void merge_candidates(const TopkSelectArgs args, uint32_t parts, bool index64,
                                 uint32_t* global, const uint64_t* candidates) {
    __shared__ uint32_t histogram[256];
    __shared__ uint32_t scratch[12];
    const uint32_t row = blockIdx.x;
    Communication<USE_GDS> communication{global, row};
    if (communication.load(NAN_FOUND)) {
        write_nan(args, index64, row);
        return;
    }
    uint64_t pairs[2 * CANDIDATE_MAX_PARTS];
    uint32_t keys[2 * CANDIDATE_MAX_PARTS];
    const uint32_t count = parts * 2;
    histogram[threadIdx.x] = 0;
    __syncthreads();
    #pragma unroll
    for (uint32_t slot = 0; slot < 2 * CANDIDATE_MAX_PARTS; ++slot) {
        if (slot < count) {
            pairs[slot] = candidates[uint64_t(row) * parts * TOPK + threadIdx.x + slot * THREADS];
            keys[slot] = pair_key(pairs[slot]);
            atomicAdd(histogram + (keys[slot] >> 8), 1u);
        }
    }
    __syncthreads();
    uint32_t bucket_count = histogram[255 - threadIdx.x];
    uint32_t prefix = block_prefix(bucket_count, scratch);
    if (prefix < TOPK && bucket_count >= TOPK - prefix) {
        scratch[8] = 255 - threadIdx.x;
        scratch[9] = TOPK - prefix;
    }
    __syncthreads();
    const uint32_t high = scratch[8];
    const uint32_t rank = scratch[9];
    histogram[threadIdx.x] = 0;
    __syncthreads();
    #pragma unroll
    for (uint32_t slot = 0; slot < 2 * CANDIDATE_MAX_PARTS; ++slot)
        if (slot < count && (keys[slot] >> 8) == high)
            atomicAdd(histogram + (keys[slot] & 255), 1u);
    __syncthreads();
    bucket_count = histogram[255 - threadIdx.x];
    prefix = block_prefix(bucket_count, scratch);
    if (prefix < rank && bucket_count >= rank - prefix)
        scratch[8] = (high << 8) | (255 - threadIdx.x);
    __syncthreads();
    const uint32_t pivot = scratch[8];
    uint32_t greater = 0;
    uint32_t equal = 0;
    #pragma unroll
    for (uint32_t slot = 0; slot < 2 * CANDIDATE_MAX_PARTS; ++slot) {
        if (slot < count) {
            greater += keys[slot] > pivot;
            equal += keys[slot] == pivot;
        }
    }
    const uint32_t greater_prefix = block_prefix(greater, scratch);
    if (threadIdx.x == THREADS - 1)
        scratch[10] = greater_prefix + greater;
    const uint32_t equal_prefix = block_prefix(equal, scratch);
    const uint32_t equal_quota = TOPK - scratch[10];
    const uint32_t selected = greater +
        (equal_prefix < equal_quota ? min(equal, equal_quota - equal_prefix) : 0u);
    uint32_t output = block_prefix(selected, scratch);
    uint32_t seen_equal = 0;
    #pragma unroll
    for (uint32_t slot = 0; slot < 2 * CANDIDATE_MAX_PARTS; ++slot) {
        if (slot < count) {
            const bool keep_equal = keys[slot] == pivot && equal_prefix + seen_equal < equal_quota;
            seen_equal += keys[slot] == pivot;
            if (keys[slot] > pivot || keep_equal)
                write_result(args, index64, row, output++, pairs[slot]);
        }
    }
}

template<bool USE_GDS, bool SHARE_THRESHOLD, uint32_t MAX_TOPK = 512>
static void launch(const TopkSelectArgs& args, const Options& options, bool index64,
                   uint32_t* global, uint64_t* candidates, uint64_t* selected_pairs = nullptr) {
    if (uses_candidates(options.mode)) {
        if constexpr (USE_GDS) {
            TopkSelectArgs kernel_args = args;
            uint32_t parts = options.parts;
            void* initialize_parameters[] = {&global};
            launch_cooperative(reinterpret_cast<const void*>(initialize_communication<true>),
                               dim3(args.batch_size), dim3(THREADS), initialize_parameters, 0, args.stream);
            void* scan_parameters[] = {&kernel_args, &parts, &global, &candidates};
            launch_cooperative(reinterpret_cast<const void*>(scan_candidates<true, SHARE_THRESHOLD>),
                               dim3(args.batch_size * parts), dim3(THREADS), scan_parameters,
                               sizeof(ScanMemory), args.stream);
            void* merge_parameters[] = {&kernel_args, &parts, &index64, &global, &candidates};
            launch_cooperative(reinterpret_cast<const void*>(merge_candidates<true>),
                               dim3(args.batch_size), dim3(THREADS), merge_parameters, 0, args.stream);
            return;
        }
        initialize_communication<USE_GDS><<<args.batch_size, THREADS, 0, args.stream>>>(global);
        check_hip(hipGetLastError(), "initialize split communication");
        scan_candidates<USE_GDS, SHARE_THRESHOLD><<<args.batch_size * options.parts, THREADS, sizeof(ScanMemory), args.stream>>>(
            args, options.parts, global, candidates);
        check_hip(hipGetLastError(), "scan split candidates");
        merge_candidates<USE_GDS><<<args.batch_size, THREADS, 0, args.stream>>>(
            args, options.parts, index64, global, candidates);
        check_hip(hipGetLastError(), "merge split candidates");
        return;
    }
    using Memory = typename ScanTypes<MAX_TOPK>::Memory;
    auto kernel = scan_histogram<USE_GDS, SHARE_THRESHOLD, MAX_TOPK>;
    const uint32_t capacity = cooperative_capacity(reinterpret_cast<const void*>(kernel), dim3(THREADS), sizeof(Memory));
    const uint32_t rows_per_launch = capacity / options.parts;
    if (rows_per_launch == 0)
        throw std::runtime_error("split kernel cannot admit one row cooperatively");
    if constexpr (USE_GDS) {
        void* initialize_parameters[] = {&global};
        launch_cooperative(reinterpret_cast<const void*>(initialize_communication<true>),
                           dim3(args.batch_size), dim3(THREADS), initialize_parameters, 0, args.stream);
    } else {
        initialize_communication<false><<<args.batch_size, THREADS, 0, args.stream>>>(global);
        check_hip(hipGetLastError(), "initialize split histogram");
    }
    TopkSelectArgs kernel_args = args;
    uint32_t parts = options.parts;
    for (uint32_t row_begin = 0; row_begin < args.batch_size; row_begin += rows_per_launch) {
        const uint32_t rows = std::min(rows_per_launch, args.batch_size - row_begin);
        void* parameters[] = {&kernel_args, &parts, &index64, &global, &selected_pairs, &row_begin};
        launch_cooperative(reinterpret_cast<const void*>(kernel), dim3(rows * parts), dim3(THREADS),
                           parameters, sizeof(Memory), args.stream);
    }
    if (args.sorted_index) {
        if (args.topk > 1024 && args.vocab_size <= 262144) {
            launch_bitmap_indices(args, index64, global, selected_pairs);
        } else if (args.topk > 1024 && args.vocab_size > 262144 && !args.return_value) {
            launch_large_index_sort(args, index64, global, selected_pairs);
        } else if (args.topk > 1024 && args.vocab_size > 262144 && args.return_value) {
            launch_large_value_sort(args, index64, global, selected_pairs);
        } else {
            sort_selected_indices<MAX_TOPK><<<args.batch_size, THREADS, 0, args.stream>>>(
                args, index64, global, selected_pairs);
        }
        check_hip(hipGetLastError(), "sort split indices");
    }
}

template<bool SHARE_THRESHOLD>
static void launch_global_histogram(const TopkSelectArgs& args, const Options& options,
                                    bool index64, uint32_t* global, uint64_t* selected_pairs) {
    if (args.topk <= 512)
        launch<false, SHARE_THRESHOLD, 512>(args, options, index64, global, nullptr, selected_pairs);
    else if (args.topk <= 1024)
        launch<false, SHARE_THRESHOLD, 1024>(args, options, index64, global, nullptr, selected_pairs);
    else if (args.topk <= 2048)
        launch<false, SHARE_THRESHOLD, 2048>(args, options, index64, global, nullptr, selected_pairs);
    else
        launch<false, SHARE_THRESHOLD, 4096>(args, options, index64, global, nullptr, selected_pairs);
}

template<bool HasEnd>
static void launch_partitions(const TopkSelectArgs& args, uint32_t parts, bool index64, void* workspace) {
    auto* global = static_cast<uint32_t*>(workspace);
    auto* candidates = reinterpret_cast<uint64_t*>(global + size_t(args.batch_size) * ROW_WORDS);
    dense_parts<HasEnd><<<args.batch_size * parts, THREADS, 0, args.stream>>>(
        args, parts, index64, global, candidates);
    check_hip(hipGetLastError(), "scan dense partitions");
    // This preselected dense merge uses only the histogram and scratch.
    // Even for K > 512 it streams results directly, without staging K indices.
    scan_and_reduce<512, true, true, HasEnd><<<args.batch_size, THREADS,
                                               sizeof(FusedReductionStorage<512>), args.stream>>>(
        args, parts, index64, global, candidates);
    check_hip(hipGetLastError(), "merge dense partitions");
}

struct LocalRadix {
    uint32_t bins[4][257];
    uint32_t scratch[4];
    uint32_t selected_bin, quota;
};

// Two adjacent bins share a word. Even the sum over all replicas is
// <= 20480, so the low counter cannot carry into the high counter.
struct RowBins {
    uint32_t bins[16][129];
    uint32_t scratch[4];
    uint32_t selected_bin, quota;
};

template<typename Storage>
__device__ __forceinline__ void row_bin(Storage& sm, uint32_t rank) {
    const uint32_t bin = 255 - threadIdx.x;
    uint32_t count = 0;
    #pragma unroll
    for (auto& h : sm.bins) count += h[std::is_same_v<Storage, RowBins> ? bin/2 : bin];
    if constexpr (std::is_same_v<Storage, RowBins>)
        count = (count >> (16 * (bin & 1))) & 65535;
    const uint32_t above = block_prefix(count, sm.scratch);
    if (above < rank && rank <= above + count) {
        sm.selected_bin = bin;
        sm.quota = rank - above;
    }
    __syncthreads();
}

// Cache the actual prefix as packed BF16 values. Each load covers four
// consecutive columns. Neighboring threads issue adjacent 8-byte loads.
template<int Groups, typename Storage>
__device__ __forceinline__ void cached_select(const TopkSelectArgs& args, bool index64, uint32_t row,
                                              uint32_t n, Storage& sm) {
    const uint32_t tid = threadIdx.x;
    const auto* x = static_cast<const uint16_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
    uint64_t packed[Groups];
    #pragma unroll
    for (int i = 0; i < Groups; ++i) {
        const uint32_t start = (i * THREADS + tid) * 4;
        packed[i] = start + 4 <= n ? *reinterpret_cast<const uint64_t*>(x + start) : 0;
    }
    if constexpr (std::is_same_v<Storage, RowBins>) {
        #pragma unroll
        for (int i=0; i<8; ++i) sm.bins[2*i+tid/128][tid%128]=0;
    } else for (auto& h : sm.bins) h[tid] = 0;
    __syncthreads();
    auto* bins = sm.bins[tid & (sizeof(sm.bins) / sizeof(sm.bins[0]) - 1)];
    bool nan = false;
    #pragma unroll
    for (int i = 0; i < Groups; ++i) {
        const uint32_t start = (i * THREADS + tid) * 4;
        uint64_t v = packed[i];
        if (start < n && start + 4 > n) {
            #pragma unroll
            for (int j = 0; j < 3; ++j)
                if (start + j < n) v |= uint64_t(x[start + j]) << (16 * j);
        }
        uint64_t keys = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint16_t raw = v >> (16 * j);
            nan |= (raw & 0x7fff) > 0x7f80;
            const uint32_t key = start + j < n ? topk_select_common::distort(raw) : 0;
            keys |= uint64_t(key) << (16 * j);
            // Padding key zero is below every finite value and both infinities.
            if constexpr (std::is_same_v<Storage, RowBins>)
                atomicAdd(bins + (key >> 9), 1u << ((key >> 4) & 16));
            else atomicAdd(bins + (key >> 8), 1u);
        }
        packed[i] = keys;
    }
    if (__syncthreads_or(nan)) {
        write_nan(args, index64, row);
        return;
    }
    row_bin(sm, 512);
    const uint32_t high = sm.selected_bin;
    const uint32_t need = sm.quota;
    if constexpr (std::is_same_v<Storage, RowBins>) {
        #pragma unroll
        for (int i=0; i<8; ++i) sm.bins[2*i+tid/128][tid%128]=0;
    } else for (auto& h : sm.bins) h[tid] = 0;
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < Groups * 4; ++i) {
        const uint16_t key = packed[i / 4] >> (16 * (i % 4));
        if ((key >> 8) == high) {
            if constexpr (std::is_same_v<Storage, RowBins>)
                atomicAdd(bins + ((key & 255) >> 1), 1u << ((key & 1) * 16));
            else atomicAdd(bins + (key & 255), 1u);
        }
    }
    __syncthreads();
    row_bin(sm, need);
    const uint32_t pivot = (high << 8) | sm.selected_bin;
    uint32_t quota = sm.quota, written = 0;
    // The API does not impose a position order among equal scores.
    #pragma unroll
    for (int tile = 0; tile < Groups; tile += 16) {
        uint64_t gt = 0, eq = 0;
        #pragma unroll
        for (int j = 0; j < 64; ++j) {
            if (tile + j / 4 < Groups) {
                const uint16_t key = packed[tile + j / 4] >> (16 * (j % 4));
                gt |= uint64_t(key > pivot) << j;
                eq |= uint64_t(key == pivot) << j;
            }
        }
        uint32_t total;
        const uint32_t pre = block_prefix((__popcll(gt) << 16) | __popcll(eq), sm.scratch, &total);
        const uint32_t used = min(quota, pre & 65535u);
        uint32_t output = written + (pre >> 16) + used;
        for (uint32_t j = used; eq && j < quota; ++j) {
            gt |= eq & -eq;
            eq &= eq - 1;
        }
        for (; gt; gt &= gt - 1) {
            const uint32_t i = __builtin_ctzll(gt);
            write_result(args, index64, row, output++, ((tile + i / 4) * THREADS + tid) * 4 + i % 4);
        }
        const uint32_t taken = min(quota, total & 65535u);
        written += (total >> 16) + taken;
        quota -= taken;
    }
}

// This path only handles unsorted index outputs with K exactly 512.
template<typename Index>
__device__ __forceinline__ void copy_prefix(const TopkSelectArgs& args, uint32_t row, uint32_t n) {
    const int64_t base = args.output_idx_offset ? args.output_idx_offset[row] : 0;
    auto* dst = static_cast<Index*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const uint32_t col = j * THREADS + threadIdx.x;
        dst[col] = col < n ? Index(base + col) : Index(args.idx_oob_fill_value);
    }
}

template<int Limit>
__global__ __launch_bounds__(256, 2) void local_radix(TopkSelectArgs args, bool index64) {
    const uint32_t row = blockIdx.x;
    const uint32_t n = __ldg(args.end_ptr + row);
    if (n > Limit) return;
    if (n <= 512) {
        if (index64) copy_prefix<int64_t>(args, row, n);
        else copy_prefix<int32_t>(args, row, n);
        return;
    }
    __shared__ RowBins sm;
    if (n <= 1024) cached_select<1>(args, index64, row, n, sm);
    else if (n <= 2048) cached_select<2>(args, index64, row, n, sm);
    else if (n <= 4096) cached_select<4>(args, index64, row, n, sm);
    else if (n <= 10240) cached_select<10>(args, index64, row, n, sm);
    else if (n <= 16384) cached_select<16>(args, index64, row, n, sm);
    else if constexpr (Limit > 16384) cached_select<20>(args, index64, row, n, sm);
}

template<typename Index>
using FullRow = topk_select_bf16_normal::TopkSelectKernelBF16Normal<
    TopkSelectConfig<nv_bfloat16, Index, false, false, false, 512, 256, 8, 2048, 2048, 2>>;

// The sampled histogram and the exact column list occupy the same LDS
// at disjoint times. No extra per-row workspace or host copy of end.
struct FilterBins {
    uint32_t bins[8][257];
    uint32_t scratch[4];
    uint32_t selected_bin, quota;
};
// A sampled pivot is only a filter. Exhaustively count strict and equal
// candidates, and reject the filter before writing output if the rank is unsafe.
struct CandidateList {
    uint32_t col[2048];
    uint32_t gt, eq;
};
static_assert(sizeof(CandidateList) <= sizeof(FilterBins));
static_assert(sizeof(FilterBins) <= sizeof(RowBins));

template<int Samples>
__device__ __forceinline__ bool try_filter(const TopkSelectArgs& args, bool index64,
                                           uint32_t row, uint32_t n, FilterBins& sm) {
    const uint32_t t = threadIdx.x;
    const auto* x = static_cast<const uint16_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
    auto* bins = sm.bins[t & 7];
    static_assert(Samples == 4096);
    // Keep at least one sample per 16 valid columns. The largest possible
    // product is (16384 - 1) * 262144, within unsigned 32-bit range.
    const uint32_t rounds = n <= 65536 ? 1u : n <= 131072 ? 2u : 4u;
    const uint32_t size_shift = rounds == 1 ? 12 : rounds == 2 ? 13 : 14;
    const uint32_t span = n >> size_shift;
    // Jitter within each stratum to avoid sampling periodic positions.
    // The final stratum is bounded by n even for a non-integral stride.
    auto sample_index = [&](uint32_t i) {
        uint32_t offset = (((i * 2654435769u) >> 16) * span) >> 16;
        return ((i * n) >> size_shift) + offset;
    };
    for (auto& h : sm.bins) h[t] = 0;
    __syncthreads();
    for (uint32_t r = 0; r < rounds; ++r) {
        uint16_t sample[16];
        #pragma unroll
        for (uint32_t j = 0; j < 16; ++j)
            sample[j] = topk_select_common::distort(x[sample_index((j * THREADS + t) * rounds + r)]);
        #pragma unroll
        for (uint16_t k : sample) atomicAdd(bins + (k >> 8), 1u);
    }
    __syncthreads();
    row_bin(sm, (rounds * Samples * 920u + n / 2) / n);
    uint32_t high = sm.selected_bin, rank = sm.quota;
    for (auto& h : sm.bins) h[t] = 0;
    __syncthreads();
    for (uint32_t r = 0; r < rounds; ++r) {
        uint16_t sample[16];
        #pragma unroll
        for (uint32_t j = 0; j < 16; ++j)
            sample[j] = topk_select_common::distort(x[sample_index((j * THREADS + t) * rounds + r)]);
        #pragma unroll
        for (uint16_t k : sample)
            if ((k >> 8) == high) atomicAdd(bins + (k & 255), 1u);
    }
    __syncthreads();
    row_bin(sm, rank);
    const uint32_t cut = (high << 8) | sm.selected_bin;
    __syncthreads();
    auto& list = *reinterpret_cast<CandidateList*>(&sm);
    if (!t) list.gt = list.eq = 0;
    __syncthreads();
    bool nan = false;
    // The regular tiles have no partially valid vector loads.
    for (uint32_t tile = 0; tile < n; tile += 16 * THREADS) {
        const bool tail = tile + 16 * THREADS > n;
        uint64_t vals[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t pos = tile + 4 * (t + THREADS * j);
            vals[j] = !tail || pos + 4 <= n ? *reinterpret_cast<const uint64_t*>(x + pos) : 0;
        }
        uint32_t gt = 0, eq = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t pos = tile + 4 * (t + THREADS * j);
            uint64_t bits = vals[j];
            if (tail && pos < n && pos + 4 > n) {
                #pragma unroll
                for (int i = 0; i < 3; ++i)
                    if (pos + i < n) bits |= uint64_t(x[pos + i]) << (16 * i);
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint16_t raw = bits >> (16 * i);
                nan |= (raw & 0x7fff) > 0x7f80;
                const uint32_t k = topk_select_common::distort(raw);
                gt |= uint32_t((!tail || pos + i < n) && k > cut) << (4 * j + i);
                eq |= uint32_t((!tail || pos + i < n) && k == cut) << (4 * j + i);
            }
        }
        if (gt) {
            uint32_t p = atomicAdd(&list.gt, __popc(gt));
            for (; gt && p < 1536; gt &= gt - 1) {
                uint32_t i = __builtin_ctz(gt);
                list.col[p++] = tile + 4 * (t + THREADS * (i / 4)) + i % 4;
            }
        }
        if (eq) {
            uint32_t p = atomicAdd(&list.eq, __popc(eq));
            for (; eq && p < 512; eq &= eq - 1) {
                uint32_t i = __builtin_ctz(eq);
                list.col[1536 + p++] = tile + 4 * (t + THREADS * (i / 4)) + i % 4;
            }
        }
    }
    if (__syncthreads_or(nan)) {
        write_nan(args, index64, row);
        return true;
    }
    // The list stores all strict winners up to capacity and up to 512
    // exact ties. Re-read only the strict candidates if there are too many
    // for direct output. Otherwise the equal group fills the remaining slots.
    const uint32_t size = list.gt;
    if (size > 1536 || size + list.eq < 512) return false;
    if (size <= 512) {
        for (uint32_t i = t; i < 512; i += THREADS)
            write_result(args, index64, row, i,list.col[i < size ? i : 1536 + i - size]);
        return true;
    }
    uint32_t col[6];
    uint16_t keys[6];
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        const uint32_t p = t + THREADS * j;
        col[j] = p < size ? list.col[p] : 0;
        keys[j] = p < size ? topk_select_common::distort(x[col[j]]) : 0;
    }
    __syncthreads();
    for (auto& h : sm.bins) h[t] = 0;
    __syncthreads();
    #pragma unroll
    for (uint16_t k : keys) atomicAdd(bins + (k >> 8), 1u);
    __syncthreads();
    row_bin(sm,512);
    high = sm.selected_bin;
    rank = sm.quota;
    for (auto& h : sm.bins) h[t] = 0;
    __syncthreads();
    #pragma unroll
    for (uint16_t k : keys)
        if ((k >> 8) == high) atomicAdd(bins + (k & 255), 1u);
    __syncthreads();
    row_bin(sm,rank);
    const uint32_t pivot = (high << 8) | sm.selected_bin;
    uint32_t gt = 0, eq = 0;
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        gt += keys[j] > pivot;
        eq += keys[j] == pivot;
    }
    const uint32_t pre = block_prefix((gt << 16) | eq, sm.scratch);
    uint32_t used = min(sm.quota, pre & 65535u), dest = (pre >> 16) + used;
    #pragma unroll
    for (int j = 0; j < 6; ++j)
        if (keys[j] > pivot || (keys[j] == pivot && used++ < sm.quota))
            write_result(args, index64, row, dest++,col[j]);
    return true;
}

template<typename Index>
__global__ __launch_bounds__(256, 2) void adaptive_row(TopkSelectArgs args) {
    constexpr bool index64 = sizeof(Index) == 8;
    const uint32_t row = blockIdx.x;
    const uint32_t n = __ldg(args.end_ptr + row);
    if (n <= 512) {
        copy_prefix<Index>(args, row, n);
        return;
    }
    extern __shared__ CUTE_ALIGNAS(1024) char row_memory[];
    static_assert(sizeof(RowBins) >= sizeof(typename FullRow<Index>::SharedMemoryPlan));
    RowBins& sm = *reinterpret_cast<RowBins*>(row_memory);
    if (n > 17408) {
        if (!try_filter<4096>(args, index64, row, n,*reinterpret_cast<FilterBins*>(row_memory))) {
            __syncthreads();
            FullRow<Index>::topk_select_kernel_devfunc(args);
        }
        return;
    }
    if (n <= 1024) cached_select<1>(args, index64, row, n, sm);
    else if (n <= 2048) cached_select<2>(args, index64, row, n, sm);
    else if (n <= 4096) cached_select<4>(args, index64, row, n, sm);
    else if (n <= 9216) cached_select<9>(args, index64, row, n, sm);
    else if (n <= 12288) cached_select<12>(args, index64, row, n, sm);
    else if (n <= 16384) cached_select<16>(args, index64, row, n, sm);
    else cached_select<17>(args, index64, row, n, sm);
}

template<int Limit>
static void launch_local(const TopkSelectArgs& args, bool index64) {
    if (args.vocab_size <= Limit)
        local_radix<Limit><<<args.batch_size, THREADS, 0, args.stream>>>(args, index64);
    else if (index64)
        adaptive_row<int64_t><<<args.batch_size, THREADS, sizeof(RowBins), args.stream>>>(args);
    else
        adaptive_row<int32_t><<<args.batch_size, THREADS, sizeof(RowBins), args.stream>>>(args);
    check_hip(hipGetLastError(), "adaptive row selection");
}

// Both digit passes use the same storage as the one-CTA short prefix.
struct RadixRow : LocalRadix {
    uint32_t higher_before, same_before;
};
template<int Step, int Parts>
__global__ void prefix_radix(TopkSelectArgs args, bool index64, uint32_t* workspace) {
    static_assert(Parts >= 2 && Parts <= 32);
    // Interleave medium batches during the first pass so one active CTA
    // per short prefix is not concentrated on every Nth CU.
    const bool interleave = Step == 0 && Parts <= 8;
    const uint32_t row = interleave ? blockIdx.x % args.batch_size : blockIdx.x / Parts;
    const uint32_t part = interleave ? blockIdx.x / args.batch_size : blockIdx.x % Parts;
    const uint32_t n = __ldg(args.end_ptr + row);
    __shared__ RadixRow sm;
    if (n <= 2048) {
        if constexpr (Step == 0) {
            if (n <= 512) {
                // Two independent 256-index stores. No score or workspace read.
                if (part < 2) {
                    const uint32_t col = part * THREADS + threadIdx.x;
                    const int offset = args.output_idx_offset ? args.output_idx_offset[row] : 0;
                    const int64_t idx = col < n ? int64_t(col) + offset : int64_t(args.idx_oob_fill_value);
                    const uint64_t pos = uint64_t(row) * args.stride_output_index_batch + col;
                    if (index64) static_cast<int64_t*>(args.output_index)[pos] = idx;
                    else static_cast<int32_t*>(args.output_index)[pos] = int32_t(idx);
                }
            } else if (!part) {
                if (n <= 1024) cached_select<1>(args, index64, row, n, sm);
                else cached_select<2>(args, index64, row, n, sm);
            }
        }
        return;
    }
    // Prefix rows need fewer active CTAs. Both the writers and the
    // readers use the current bound, so skipped slots need no clearing.
    const uint32_t active = n <= 8192 && Parts > 8 ? 8u : Parts;
    if (part >= active) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t span = (active == 8 ? ku::ceil_div(n, 64u) : ku::ceil_div(n, Parts * 8u)) * 8u;
    const uint32_t begin = min(n, span * part);
    const uint32_t len = min(span, n - begin);
    const auto* input = static_cast<const uint16_t*>(args.input) + row * args.stride_input_batch + begin;
    auto* high = workspace + uint64_t(row) * Parts * PREFIX_WORDS;
    auto* low = high + Parts * 256;
    auto* meta = low + Parts * 256 + part * 4;
    uint32_t pivot = 0, quota = 512, written = 0;
    if constexpr (Step == 2) {
        pivot = meta[0];
        if (pivot == 65536) {
            if (!part) write_nan(args, index64, row);
            return;
        }
        quota = meta[1];
        written = meta[2];
    }
    if constexpr (Step != 0) {
        const uint32_t bin = 255 - tid;
        auto* src = Step == 1 ? high : low;
        uint32_t count = 0, before = 0;
        // Also scan the histogram of all earlier partitions. At the
        // pivot its exclusive prefix counts their strictly greater keys.
        #pragma unroll
        for (uint32_t p = 0; p < (Parts < 8 ? Parts : 8); ++p) {
            const uint32_t c = src[p * 256 + bin];
            count += c;
            before += p < part ? c : 0;
        }
        if (active > 8) {
            #pragma unroll
            for (uint32_t p = 8; p < Parts; ++p) {
                const uint32_t c = src[p * 256 + bin];
                count += c;
                before += p < part ? c : 0;
            }
        }
        const uint32_t above = block_prefix(count, sm.scratch);
        const uint32_t prev = block_prefix(before, sm.scratch);
        if (above < quota && above + count >= quota) {
            // Each NaN flag adds 2^20 to bin 255, more than the row
            // bound. Even 32 flagged partitions fit in uint32_t.
            sm.selected_bin = (Step == 1 && count >= (1u << 20)) ? 256 : bin;
            sm.quota = quota - above;
            sm.higher_before = prev;
            sm.same_before = before;
        }
        __syncthreads();
        pivot |= sm.selected_bin << (Step == 1 ? 8 : 0);
        quota = sm.quota;
        written += sm.higher_before;
        if constexpr (Step == 1) {
            if (!tid) {
                meta[0] = pivot;
                meta[1] = quota;
                meta[2] = written;
            }
            if (pivot == 65536) return;
        } else {
            const uint32_t used = min(quota, sm.same_before);
            written += used;
            quota -= used;
        }
    }
    if constexpr (Step != 2) {
        for (auto& h : sm.bins) h[tid] = 0;
        __syncthreads();
        auto* bins = sm.bins[tid & 3];
        bool nan = false;
        for (uint32_t base = tid * 4; base < len; base += THREADS * 4) {
            uint64_t bits = 0;
            if (base + 4 <= len) bits = *reinterpret_cast<const uint64_t*>(input + base);
            else {
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (base + j < len) bits |= uint64_t(input[base + j]) << (16 * j);
            }
            #pragma unroll
            for (uint32_t j = 0; j < 4; ++j) {
                const uint16_t raw = bits >> (16 * j);
                const uint32_t key = topk_select_common::distort(raw);
                if (base + j < len) {
                    if constexpr (Step == 0) {
                        nan |= (raw & 0x7fff) > 0x7f80;
                        atomicAdd(bins + (key >> 8), 1u);
                    } else if ((key & 0xff00) == pivot) {
                        atomicAdd(bins + (key & 255), 1u);
                    }
                }
            }
        }
        const bool invalid = __syncthreads_or(nan);
        const uint32_t total = sm.bins[0][tid] + sm.bins[1][tid] + sm.bins[2][tid] + sm.bins[3][tid];
        (Step == 0 ? high : low)[part * 256 + tid] = total + ((invalid && tid == 255) ? 1u << 20 : 0);
    } else {
        const int offset = args.output_idx_offset ? args.output_idx_offset[row] : 0;
        // The smallest valid key is distorted -inf (127). Zero
        // therefore cannot win, even for a partial last tile.
        for (uint32_t tile = 0; tile < len; tile += THREADS * 16) {
            const uint32_t base = tile + tid * 16;
            uint32_t gt = 0, eq = 0;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint32_t key = base + j < len ? topk_select_common::distort(input[base + j]) : 0;
                gt |= uint32_t(key > pivot) << j;
                eq |= uint32_t(key == pivot) << j;
            }
            uint32_t total;
            const uint32_t pre = block_prefix((__popc(gt) << 16) | __popc(eq), sm.scratch, &total);
            const uint32_t used = min(quota, pre & 65535u);
            const uint32_t left = quota - used;
            uint32_t output = written + (pre >> 16) + used;
            for (uint32_t j = 0, bits = eq; bits && j < left; ++j) {
                gt |= bits & -bits;
                bits &= bits - 1;
            }
            for (; gt; gt &= gt - 1) {
                const int64_t col = int64_t(begin + base + (__ffs(gt) - 1)) + offset;
                const uint64_t dst = uint64_t(row) * args.stride_output_index_batch + output++;
                if (index64) static_cast<int64_t*>(args.output_index)[dst] = col;
                else static_cast<int32_t*>(args.output_index)[dst] = int32_t(col);
            }
            const uint32_t take = min(quota, total & 65535u);
            written += (total >> 16) + take;
            quota -= take;
        }
    }
}
template<int Parts>
static void launch_prefix(const TopkSelectArgs& args, bool index64, uint32_t* workspace) {
    prefix_radix<0, Parts><<<args.batch_size * Parts, THREADS, 0, args.stream>>>(args, index64, workspace);
    check_hip(hipGetLastError(), "end-aware prefix radix");
    prefix_radix<1, Parts><<<args.batch_size * Parts, THREADS, 0, args.stream>>>(args, index64, workspace);
    check_hip(hipGetLastError(), "end-aware prefix radix");
    prefix_radix<2, Parts><<<args.batch_size * Parts, THREADS, 0, args.stream>>>(args, index64, workspace);
    check_hip(hipGetLastError(), "end-aware prefix radix");
}

void run(const TopkSelectArgs& args, const Options& options, bool index64, void* workspace) {
    if (options.mode == Mode::PrefixRadix) {
        auto* words = static_cast<uint32_t*>(workspace);
        if (options.parts == 1) {
            if (args.vocab_size <= 16384) return launch_local<16384>(args, index64);
            return launch_local<20480>(args, index64);
        }
        switch (options.parts) {
            case 2: return launch_prefix<2>(args, index64, words);
            case 4: return launch_prefix<4>(args, index64, words);
            case 8: return launch_prefix<8>(args, index64, words);
            case 16: return launch_prefix<16>(args, index64, words);
            case 32: return launch_prefix<32>(args, index64, words);
            default: throw std::invalid_argument("unsupported prefix radix partition count");
        }
    }
    if (options.mode == Mode::EndPartitions) {
        launch_partitions<true>(args, options.parts, index64, workspace);
        return;
    }
    const char* parts_policy = std::getenv("DEEP_SELECT_SPLIT_PARTS");
    if (options.mode == Mode::GlobalHistogram && options.parts == 1 && args.topk > 2048 &&
        args.vocab_size < 32u * args.topk && parts_policy && std::strcmp(parts_policy, "inf") == 0) {
        auto* global = static_cast<uint32_t*>(workspace);
        auto* selected_pairs = args.sorted_index
            ? reinterpret_cast<uint64_t*>(global + size_t(args.batch_size) * ROW_WORDS) : nullptr;
        finalize_single_partition<<<args.batch_size, THREADS, sizeof(ScanTypes<4096>::Memory), args.stream>>>(
            args, index64, global, selected_pairs);
        check_hip(hipGetLastError(), "finalize single split partition");
        if (args.sorted_index) {
            launch_bitmap_indices(args, index64, global, selected_pairs);
            check_hip(hipGetLastError(), "sort single split partition");
        }
        return;
    }
    if (args.topk == 1 && extended_histogram(options.mode)) {
        auto* partials = static_cast<uint64_t*>(workspace);
        select_top1<false><<<args.batch_size * options.parts, THREADS, 0, args.stream>>>(
            args, index64, options.parts, partials);
        check_hip(hipGetLastError(), "scan split top1");
        merge_top1<<<args.batch_size, THREADS, 0, args.stream>>>(args, index64, options.parts, partials);
        check_hip(hipGetLastError(), "merge split top1");
        return;
    }
    if (fused_reduction(args, options)) {
        auto* global = static_cast<uint32_t*>(workspace);
        auto* candidates = reinterpret_cast<uint64_t*>(global + args.batch_size * ROW_WORDS);
        if (args.topk <= 512)
            launch_fused<512>(args, options, index64, global, candidates);
        else if (args.topk <= 1024)
            launch_fused<1024>(args, options, index64, global, candidates);
        else
            launch_fused<2048>(args, options, index64, global, candidates);
        return;
    }
    const bool gds = uses_gds(options.mode);
    uint32_t* global = gds ? nullptr : static_cast<uint32_t*>(workspace);
    const size_t metadata = gds ? 0 : size_t(args.batch_size) * ROW_WORDS * sizeof(uint32_t);
    auto* candidates = uses_candidates(options.mode)
        ? reinterpret_cast<uint64_t*>(static_cast<char*>(workspace) + metadata) : nullptr;
    auto* selected_pairs = args.sorted_index
        ? reinterpret_cast<uint64_t*>(static_cast<char*>(workspace) + metadata) : nullptr;
    if (gds)
        prepare_gds(args.stream);
    switch (options.mode) {
    case Mode::Candidates:
        launch<false, false>(args, options, index64, global, candidates);
        break;
    case Mode::GlobalHistogram:
        launch_global_histogram<false>(args, options, index64, global, selected_pairs);
        break;
    case Mode::CandidatesGlobal:
        launch<false, true>(args, options, index64, global, candidates);
        break;
    case Mode::GlobalBoth:
        launch_global_histogram<true>(args, options, index64, global, selected_pairs);
        break;
    case Mode::GdsHistogram:
        launch<true, false>(args, options, index64, global, candidates);
        break;
    case Mode::CandidatesGds:
    case Mode::GdsBoth:
        launch<true, true>(args, options, index64, global, candidates);
        break;
    default:
        throw std::invalid_argument("split mode is disabled");
    }
}

}
