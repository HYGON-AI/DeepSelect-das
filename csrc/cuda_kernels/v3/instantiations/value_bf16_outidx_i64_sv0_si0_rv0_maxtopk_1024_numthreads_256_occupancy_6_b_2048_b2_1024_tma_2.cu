// [GX938-PORT] wave64 instantiation for gx938 (Hygon HCU).
// Config: MAX_TOPK=1024, NUM_THREADS=256, occ=6, b=2048,
//         reconstruct_threshold=1024, tma_buffer_depth=2, elements_per_segment=512, cluster_size=1
// b is wave64-forced: NUM_THREADS×8=2048 (register main-scan path requires 256t/4 waves).
// reconstruct_threshold=MAX_TOPK reduces incoming smem; tma_buffer_depth=2 (no TMA on gx938).
#include "../topk_select.cuh"

namespace topk_select_bf16_normal {

template
void run_topk_select_kernel<
    TopkSelectConfig<nv_bfloat16, int64_t, false, false, false, 1024, 256, 6, 2048, 1024, 2, 512, 1>
>(const TopkSelectArgs &args);

}   // topk_select_bf16_normal
