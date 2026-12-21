#pragma once

#include "structs.h"

namespace topk_select_bf16_streaming {

void run(const TopkSelectArgs& args, bool index64, uint32_t compute_units);

}
