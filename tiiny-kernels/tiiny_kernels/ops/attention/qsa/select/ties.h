#pragma once
#include <cstdint>

namespace tiiny::qsa_select {
constexpr unsigned GROUPS = 2048;
constexpr unsigned BUDGET = 512;

// Reproduce the *set* selected by the pinned CPU topk over a padded 2048-key
// row. The order among equal elements depends on the partition history.
struct TieOrder {
    const uint32_t *scores;
    unsigned groups;

    // The raw FP32 scores are nonnegative. Rank zero is reserved for masked
    // positions, so a valid +0 or -0 always precedes every masked position.
    HDPL_KEYWORD_DEVICE uint32_t rank(unsigned id) const {
        return id < groups ? (scores[id] & 0x7fffffffU) + 1 : 0;
    }

    // Median of three in descending order. Break equalities by taking
    // the later of these three positions first, not by original group id.
    HDPL_KEYWORD_DEVICE unsigned pivot(const uint16_t *ids, unsigned n) const {
        const uint32_t a = rank(ids[1]);
        const uint32_t b = rank(ids[n / 2]);
        const uint32_t c = rank(ids[n - 1]);
        if ((a > b) != (a > c)) {
            return 1;
        }
        return ((b >= a) != (b > c)) ? n / 2 : n - 1;
    }

    // Refill a hole in a min-heap. Advance the smaller child (right on
    // equality) until a leaf, then bubble the replacement back into place.
    HDPL_KEYWORD_DEVICE void refill(uint16_t *ids, unsigned size, unsigned pos, uint16_t id) const {
        const unsigned root = pos;
        while (2 * pos + 1 < size) {
            unsigned child = 2 * pos + 1;
            if (child + 1 < size && rank(ids[child + 1]) <= rank(ids[child])) {
                ++child;
            }
            ids[pos] = ids[child];
            pos      = child;
        }
        while (pos > root && rank(ids[(pos - 1) / 2]) > rank(id)) {
            ids[pos] = ids[(pos - 1) / 2];
            pos      = (pos - 1) / 2;
        }
        ids[pos] = id;
    }

    HDPL_KEYWORD_DEVICE void heap_select(uint16_t *ids, unsigned size, unsigned keep) const {
        for (unsigned i = keep / 2; i > 0; --i) {
            refill(ids, keep, i - 1, ids[i - 1]);
        }
        for (unsigned i = keep; i < size; ++i) {
            if (rank(ids[i]) > rank(ids[0])) {
                const auto next = ids[i];
                ids[i]          = ids[0];
                refill(ids, keep, 0, next);
            }
        }
    }
};

// The first 512 ids are the selected set. The caller owns the 2048-id
// scratch and supplies 512..2048 active groups. No recursion, no score copies.
HDPL_KEYWORD_DEVICE inline void break_ties(uint32_t *scores, unsigned groups, uint16_t *ids) {
    constexpr unsigned PARTITIONS = 22; // 2 * log2(GROUPS)
    const TieOrder order{scores, groups};
    unsigned size   = GROUPS;
    unsigned keep   = BUDGET;
    unsigned budget = PARTITIONS;
    if (groups <= GROUPS / 2) {
        // The middle and last sentinel both rank zero. The first partition
        // moves id 0 to position groups. Further sentinel-only partitions
        // only swap masked entries. Retain the exact cut and depth budget.
        size = (GROUPS + groups) / 2;
        --budget;
        while (size / 2 > groups) {
            size = (size + groups + 1) / 2;
            --budget;
        }
    }
    for (unsigned i = 0; i < size; ++i) {
        ids[i] = static_cast<uint16_t>(i);
    }
    if (size != GROUPS) {
        ids[0]      = groups;
        ids[groups] = 0;
    }
    while (size > 3) {
        if (!budget) {
            order.heap_select(ids, size, keep);
            return;
        }
        --budget;
        const unsigned p = order.pivot(ids, size);
        const auto pivot = ids[p];
        const auto key   = order.rank(pivot);
        ids[p]           = ids[0];
        ids[0]           = pivot;
        // Hoare partition, stopping both cursors on ties. Median sampling
        // leaves a lower or equal element on the right as a scan sentinel.
        unsigned left = 1, right = size - 1;
        while (true) {
            while (order.rank(ids[left]) > key) {
                ++left;
            }
            while (order.rank(ids[right]) < key) {
                --right;
            }
            if (left >= right) {
                break;
            }
            const auto tmp = ids[left];
            ids[left++]    = ids[right];
            ids[right--]   = tmp;
        }
        if (left < keep) {
            ids += left;
            keep -= left;
            size -= left;
        } else {
            size = left;
        }
    }
    // Stable sort of the final two or three entries.
    for (unsigned end = size; end > 1; --end) {
        for (unsigned i = 1; i < end; ++i) {
            if (order.rank(ids[i]) > order.rank(ids[i - 1])) {
                const auto tmp = ids[i - 1];
                ids[i - 1]     = ids[i];
                ids[i]         = tmp;
            }
        }
    }
}
} // namespace tiiny::qsa_select
