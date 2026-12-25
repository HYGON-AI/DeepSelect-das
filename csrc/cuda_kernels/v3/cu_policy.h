#pragma once

#include <cstdint>

namespace topk_select_bf16_split {

// Host scheduling limits. These are independent of kernel layout and capacity.
struct DispatchContext {
    uint32_t cu;

    constexpr uint32_t single_cutoff() const { return cu < 64 ? cu : 64; }
    constexpr uint32_t dense_limit() const { return cu < 48 ? 4 * cu : 192; }

    // Beyond this batch size, the extra candidate merge outweighs the scan gain.
    constexpr uint32_t split_limit() const { return single_cutoff() / 2; }

    // Physical width only. The valid lengths may change at every graph replay.
    // Keep the scan grid at or below three blocks/CU and limit the merge to 8 * K.
    constexpr uint32_t end_parts(uint32_t m, uint32_t n) const {
        if (n >= 49152 && m <= cu / 3)
            return 8;
        // For mid-size rows, six partitions help only when their scan grid
        // fits in one block per CU. Wider rows amortize extra scan blocks.
        if (n < 49152 && (n > 32768 || (n >= 24576 && m <= cu / 6)))
            return 6;
        return 4;
    }

    // For the fixed-length K512 fused scan, avoid reducing extra candidates
    // once a partition fits in 8192 columns. Retain the existing CU/batch cap.
    constexpr uint32_t fixed_parts(uint32_t n, bool ordered, uint32_t parts) const {
        if (n == 65536 || (n == 131072 && ordered)) {
            const uint32_t limit = n / 8192;
            return parts < limit ? parts : limit;
        }
        return parts;
    }

    // K512 with device lengths. More rows supply more independent work.
    // One partition means a local histogram and no cross-CTA workspace.
    constexpr uint32_t prefix_parts(uint32_t m, uint32_t n) const {
        if (!cu || !m || n < 16384 || n > 262144)
            return 0;
        if (m <= cu / 4) {
            if (n > 65536 && m <= 3 * cu / 32)
                return 32;
            if (n > 32768 && m <= 3 * cu / 16)
                return 16;
            return 8;
        }
        // One CTA per row avoids two extra grids for short prefixes.
        // Longer prefixes use an exact, bounded candidate filter.
        return 1;
    }

    // Only exact large K tiers use this policy. Zero preserves the existing
    // path. The scan grid and workspace are bounded independently of end.
    constexpr uint32_t large_end_parts(uint32_t m, uint32_t n, uint32_t k, bool ordered) const {
        if (!m || m > cu / 2 || n < 16384 || n > 262144)
            return 0;
        if (k == 1024) {
            if (!ordered && n <= 32768)
                return 0;
            if (n <= 65536)
                return 4;
            if (m > cu / (n <= 131072 ? 3 : 6))
                return 0;
            return m <= cu / 4 ? 8 : 6;
        }
        if (k == 2048) {
            if (!ordered && n <= 32768)
                return 0;
            if (n <= 16384)
                return 2;
            if (n <= 131072)
                return 4;
            return m <= cu / 4 ? 6 : 0;
        }
        if (k == 4096) {
            if (n <= 65536)
                return ordered && n >= 24576 ? (n <= 32768 ? 2 : 3) : 0;
            return n <= 131072 || m <= cu / 3 ? 4 : 0;
        }
        return 0;
    }

    // The fused path materializes P*K candidates. Cooperative histogram
    // reduction instead benefits from more scan blocks per CU. Its launcher
    // independently checks occupancy and splits the batch into safe grids.
    constexpr uint32_t large_fixed_parts(uint32_t m, uint32_t n, uint32_t k,
                                         bool ordered, bool fused, uint32_t parts) const {
        if (!m)
            return parts;
        if (fused) {
            if (k == 1024 && n == 65536 && m > 16 && m <= 64 && m <= 2 * cu / 3)
                return m <= cu / 2 ? 4 : 3;
            if (k == 1024 && (n == 65536 || (ordered && (n == 131072 || n == 262144)))) {
                const uint32_t cap = n <= 131072 ? 8 : 16;
                return parts < cap ? parts : cap;
            }
            if (k == 2048 && n == 65536)
                return parts < 4 ? parts : 4;
            return parts;
        }
        if (m > 16 || cu < 32)
            return parts;
        // A scan near 8K elements per partition can need an extra round.
        // Keep the old schedule where the larger grid loses on tied scores.
        const uint32_t target = 2 * cu / m;
        if (k == 1024 && !ordered) {
            if (n == 131072 && target >= 16 && target < 20)
                return 3 * cu / m;
            if (n == 262144 && target < 64 && (target < 18 || target > 28))
                return parts;
        }
        if (k == 2048 && n == 262144 && target < 16)
            return parts;
        uint32_t limit;
        if (k == 1024 && !ordered && (n == 131072 || n == 262144))
            limit = n == 131072 ? 48 : 64;
        else if (k == 2048 && (n == 131072 || n == 262144))
            limit = 64;
        else if (k == 4096 && (n == 131072 || n == 262144 || (n == 524288 && m <= cu / 12)))
            limit = n == 131072 ? 32 : 64;
        else
            return parts;
        return target < limit ? target : limit;
    }

    // The 16K cached instance has room for one resident block per CU.
    constexpr bool compact(uint32_t m, uint32_t n) const {
        return n <= 8192 && m > cu;
    }
};

} // namespace topk_select_bf16_split
