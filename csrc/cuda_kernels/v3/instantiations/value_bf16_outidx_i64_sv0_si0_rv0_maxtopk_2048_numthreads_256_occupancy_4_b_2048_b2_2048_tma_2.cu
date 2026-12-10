#include "../topk_select.cuh"
namespace topk_select_bf16_normal { template void run_topk_select_kernel<TopkSelectConfig<nv_bfloat16, int64_t, false, false, false, 2048, 256, 4, 2048, 2048, 2, 512, 1>>(const TopkSelectArgs &args); }
