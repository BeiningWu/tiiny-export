#pragma once
#include "routing_layout.h"

namespace tiiny::moe::small {
constexpr unsigned TOP_K = RoutingLayout::TOP_K;

// Each row is a T1 dispatch. Ignore underflowed probabilities and alternate
// cores by rank in ascending expert ID order, never by logit rank or ID parity.
HDPL_KEYWORD_DEVICE inline unsigned partial(unsigned i, const uint16_t *ids, const uint16_t *probs) {
    unsigned rank = 0;
    for (unsigned j = 0; j < TOP_K; ++j) {
        rank += unsigned(ids[j] < ids[i] && probs[j] != 0);
    }
    return rank % RoutingLayout::CORES;
}

// Sorting the retained hits across rows lets one weight load serve all uses
// on this core, while preserving every row's original FP16 addition order.
template<unsigned Rows, unsigned HitsPerRow = TOP_K / RoutingLayout::CORES>
struct Routes {
    static constexpr unsigned CORES    = RoutingLayout::CORES;
    static constexpr unsigned CAPACITY = Rows * HitsPerRow;
    static_assert(TOP_K % CORES == 0 && HitsPerRow >= TOP_K / CORES && HitsPerRow <= TOP_K);
    unsigned size = 0;
    uint16_t experts[CAPACITY], rows[CAPACITY], scores[CAPACITY];

    HDPL_KEYWORD_DEVICE inline void insert(unsigned row, uint16_t id, uint16_t prob) {
        unsigned pos = size++;
        while (pos && experts[pos - 1] > id) {
            experts[pos] = experts[pos - 1];
            rows[pos]    = rows[pos - 1];
            scores[pos]  = scores[pos - 1];
            --pos;
        }
        experts[pos] = id;
        rows[pos]    = row;
        scores[pos]  = prob;
    }

    HDPL_KEYWORD_DEVICE inline void append(unsigned core, unsigned row, const uint16_t *ids, const uint16_t *probs) {
        for (unsigned i = 0; i < TOP_K; ++i) {
            if (probs[i] && partial(i, ids, probs) == core) {
                insert(row, ids[i], probs[i]);
            }
        }
    }
};

// Each core independently tracks both assignments. Swapping a row's two
// complete partial sums preserves the FP16 reduction tree through the final
// W4 add. No individual expert changes partial or position within its sum.
template<unsigned Rows>
struct ReuseRoutes : Routes<Rows> {
    uint8_t owners[RoutingLayout::W4::EXPERTS]{};
    unsigned batches[2]{};

    HDPL_KEYWORD_DEVICE inline void append(unsigned core, unsigned row, const uint16_t *ids, const uint16_t *probs) {
        unsigned lane[TOP_K];
        unsigned direct[2]  = {batches[0], batches[1]};
        unsigned swapped[2] = {batches[0], batches[1]};
        for (unsigned i = 0; i < TOP_K; ++i) {
            if (!probs[i]) {
                continue;
            }
            const auto p    = partial(i, ids, probs);
            lane[i]         = p;
            const auto seen = owners[ids[i]];
            direct[p] += !(seen & (1u << p));
            swapped[1 - p] += !(seen & (1u << (1 - p)));
        }
        // Minimize the busier core's batch count, then total weight loads.
        const auto cost = [](const unsigned *counts) {
            const auto peak = counts[0] > counts[1] ? counts[0] : counts[1];
            return peak * (Rows * TOP_K + 1) + counts[0] + counts[1];
        };
        const bool flip = cost(swapped) < cost(direct);
        batches[0]      = flip ? swapped[0] : direct[0];
        batches[1]      = flip ? swapped[1] : direct[1];
        for (unsigned i = 0; i < TOP_K; ++i) {
            if (!probs[i]) {
                continue;
            }
            const unsigned owner = lane[i] ^ unsigned(flip);
            owners[ids[i]] |= 1u << owner;
            if (owner == core) {
                this->insert(row, ids[i], probs[i]);
            }
        }
    }
};

// Both cores assign each new expert once, alternating by first occurrence.
// Repeated hits stay with its owner. A core can therefore receive every
// active hit of a later row, while the two batch counts differ by at most one.
template<unsigned Rows>
struct UniqueRoutes : Routes<Rows, TOP_K> {
    static_assert(RoutingLayout::CORES == 2);
    uint8_t owners[RoutingLayout::W4::EXPERTS]{}; // Zero means unseen, otherwise core + 1.
    unsigned active = 0;

    HDPL_KEYWORD_DEVICE inline void append(unsigned core, unsigned row, const uint16_t *ids, const uint16_t *probs) {
        for (unsigned i = 0; i < TOP_K; ++i) {
            if (!probs[i]) {
                continue;
            }
            const unsigned id = ids[i];
            if (!owners[id]) {
                owners[id] = 1 + (active++ & 1);
            }
            if (owners[id] == 1 + core) {
                this->insert(row, id, probs[i]);
            }
        }
    }
};
} // namespace tiiny::moe::small
