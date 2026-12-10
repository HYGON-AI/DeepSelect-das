// [GX938-PORT] wave64 instantiation for gx938 (Hygon DCU).
// Config: MAX_TOPK=4096, NUM_THREADS=256, occ=2, b=2048,
//         reconstruct_threshold=4096, tma_buffer_depth=2, elements_per_segment=512, cluster_size=1
// b is wave64-forced: NUM_THREADS×8=2048  (wave32 was NUM_THREADS×16).
// reconstruct_threshold=MAX_TOPK reduces incoming smem; tma_buffer_depth=2 (no TMA on gx938).
#include "../topk_select.cuh"

namespace topk_select_bf16_normal {

template
void run_topk_select_kernel<
    TopkSelectConfig<nv_bfloat16, int32_t, false, false, false, 4096, 256, 2, 2048, 4096, 2, 512, 1>
>(const TopkSelectArgs &args);

}   // topk_select_bf16_normal
