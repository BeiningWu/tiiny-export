#pragma once
#include "selection.h"
#include "routes.h"
#include <tiiny/xh2/isa/gm_dma.h>

namespace tiiny::qsa_select {
static_assert(PART % (RVS * LANES) == 0);

// Each participating tile loads its contiguous key partition exactly once.
// Tile zero broadcasts the query block to the same set of active tiles.
template<unsigned Rows, unsigned Query, unsigned Key>
HDPL_KEYWORD_DEVICE inline void load_inputs(Context &ctx, uint64_t query, uint64_t keys,
                                            unsigned groups, unsigned base, unsigned count) {
    if (ctx.hartId % RVS == 0) {
        if (base == 0) {
            const auto mask          = query_targets(groups, ctx.corePhyId);
            constexpr unsigned bytes = Rows * HEADS * ROW_BYTES;
            const auto src           = cmd::GmLine::from_bytes(cmd::Bytes{query});
            constexpr auto dst       = cmd::SmWord::from_bytes(cmd::Bytes{Query});
            cmd::GmDmaCmd::load(ctx.chipId, mask, src, dst, signals::kInputLoadDone,
                                cmd::linearLayout(bytes / WORD), 0, cmd::gmExtent(bytes));
        }
        const unsigned bytes = count * ROW_BYTES;
        dma::loadLocal(ctx, keys + base * ROW_BYTES, Key / WORD, cmd::linearLayout(bytes / WORD), 0,
                       signals::kParamLoadDone, cmd::gmExtent(bytes));
        sync::wait(signals::kInputLoadDone);
        sync::wait(signals::kParamLoadDone);
        device::barrier::rvWaitForSyncCmdDone(ctx);
    }
    device::barrierForRVsInThisTile(ctx);
}

HDPL_KEYWORD_DEVICE inline vfloat16m4_t read_row(unsigned address) {
    return __riscv_vle16_v_f16m4(reinterpret_cast<const float16_t *>(address), WIDTH);
}

HDPL_KEYWORD_DEVICE inline float positive_dot(vfloat16m4_t q, vfloat16m4_t k) {
    const auto product = __riscv_vfmul(q, k, WIDTH);
    const auto sum     = __riscv_vfredusum(product, vec::splat(0.f), WIDTH);
    const float value  = vec::lane(sum, 0);
    return value > 0.f ? value : 0.f;
}

// Keep all four query heads in registers while stepping through local keys.
// A common positive scale on the resulting scores does not affect their rank.
HDPL_KEYWORD_DEVICE inline void score_keys(unsigned rv, unsigned count, unsigned query, unsigned key, unsigned scores) {
    const auto q0 = read_row(query);
    const auto q1 = read_row(query + ROW_BYTES);
    const auto q2 = read_row(query + 2 * ROW_BYTES);
    const auto q3 = read_row(query + 3 * ROW_BYTES);
    for (unsigned i = rv * LANES; i < count; i += LANES * RVS) {
        auto results = __riscv_vmv_v_x_u32m1(0, LANES);
#pragma clang loop unroll(disable)
        for (unsigned j = 0; j < LANES; ++j) {
            float score = 0.f;
            if (i + j < count) {
                const auto k = read_row(key + (i + j) * ROW_BYTES);
                score        = positive_dot(q0, k) + positive_dot(q1, k) + positive_dot(q2, k) + positive_dot(q3, k);
            }
            results = __riscv_vslide1down(results, tiiny::bit_cast<uint32_t>(score), LANES);
        }
        auto *dst = reinterpret_cast<uint16_t *>(scores + i * sizeof(float));
        __riscv_vse16_v_u16m1(dst, __riscv_vreinterpret_v_u32m1_u16m1(results), 2 * LANES);
    }
}
} // namespace tiiny::qsa_select
