// [GX938-PORT] wave64 instantiation for gx938 (Hygon DCU).
// Config: MAX_TOPK=512, NUM_THREADS=256, occ=8, b=2048,
//         reconstruct_threshold=2048, tma_buffer_depth=2, elements_per_segment=512, cluster_size=1
// b is wave64-forced: NUM_THREADS×8=2048.
// [GX938-PORT] Switched from 512t/occ1 to 256t/occ2: this toolchain's
// compiled max_flat_workgroup_size is pinned at 256 regardless of
// NUM_THREADS/launch_bounds, so a 512-thread launch always HSA-faults.
// occ=2 keeps 512 threads resident per CU (2 blocks x 256t), matching
// the old occupancy=1/512t. reconstruct_threshold bumped 512->2048:
// NUM_EXTRA_SLOTS (=reconstruct_threshold+b) must stay >= 4096 to hold
// the fixed 16384-element init window (common_parts.cuh:401); with b
// halved, threshold must grow to compensate.
// NOTE: this same 256t swap does NOT work for the 1024 tier -- its
// reconstruct() MAX_TOPK<=1024 path needs b>=4096 for tma_load_buf
// sizing (common_parts.cuh:1634), which conflicts with the hard
// NUM_SEGS_PER_ROUND==NUM_WARPS invariant (common_parts.cuh:430) that
// forces b=2048 at 256 threads. K=1024 is unchanged for now.
// reconstruct_threshold=MAX_TOPK reduces incoming smem; tma_buffer_depth=2 (no TMA on gx938).
#include "../topk_select.cuh"

namespace topk_select_bf16_normal {

template
void run_topk_select_kernel<
    TopkSelectConfig<nv_bfloat16, int64_t, false, false, false, 512, 256, 8, 2048, 2048, 2, 512, 1>
>(const TopkSelectArgs &args);

}   // topk_select_bf16_normal
