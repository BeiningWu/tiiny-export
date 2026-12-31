#pragma once

// 128-bit KV block bitset supporting up to 131072 tokens (128 x K1024 blocks).

namespace tiiny_attn {

// zeroMaskBlocks is also shipped as a standalone callback with a fixed mask input.
constexpr unsigned ZeroMaskSpace = 100003u;

struct BlockMask {
    uint64_t lo = 0, hi = 0;

    HDPL_KEYWORD_DEVICE constexpr BlockMask() = default;

    HDPL_KEYWORD_DEVICE constexpr BlockMask(uint64_t low, uint64_t high = 0) : lo(low), hi(high) {}

    HDPL_KEYWORD_DEVICE void set(unsigned b) {
        if (b < 64) {
            lo |= 1ULL << b;
        } else {
            hi |= 1ULL << (b - 64);
        }
    }

    HDPL_KEYWORD_DEVICE bool test(unsigned b) const {
        return b < 64 ? bool((lo >> b) & 1ULL) : bool((hi >> (b - 64)) & 1ULL);
    }

    HDPL_KEYWORD_DEVICE bool any() const {
        return (lo | hi) != 0;
    }
};

} // namespace tiiny_attn
