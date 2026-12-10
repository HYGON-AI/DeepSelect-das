#pragma once

#include <cstdint>
// [GX938-PORT] cuda_runtime_api.h → hip/hip_runtime_api.h
// #include <cuda_runtime_api.h>  // ORIGINAL
#include <hip/hip_runtime_api.h>

#include "structs.h"

namespace topk_select_bf16_normal {

template<typename Config>
void run_topk_select_kernel(const TopkSelectArgs &args);

}   // topk_select_bf16_normal
