#pragma once

#include <cstdint>

namespace topk_select_bf16_streaming {

template <class Word>
__device__ uint32_t order_key(Word bits) {
    constexpr uint32_t sign = uint32_t(1) << (8 * sizeof(Word) - 1);
    if ((bits & (sign - 1)) == 0) return sign;
    return Word(bits ^ ((bits & sign) ? Word(~0u) : Word(sign)));
}

}
