#include <tiiny/kernel.h>
#include "generic_moe_config_gen.h"
#include "routed.h"

namespace tiiny::moe::generic {
inline namespace TIINY_ENTRY {

using Config = gen::Config;
using G      = W4Geom<Config>;
using Sm     = Config::Sm;
using Slots  = Config::PortSlots;

} // namespace TIINY_ENTRY
} // namespace tiiny::moe::generic

TK_KERNEL() {
    if (ctx.compatVersion < 2) {
        if (ctx.hartId % 4 == 0) {
            ctx.unsupported("Generic routed W4 MoE requires XH2 ECO2 or later");
        }
        return;
    }
    using namespace tiiny::moe::generic;
    const unsigned rv = ctx.hartId % 4;

    if constexpr (Config::Rows == 1) {
        if (rv == 0) {
            // Overlap NL table DMA with hidden load/pack, arena zeroing, and Top-K routing.
            tiiny::nl::loadTable(ctx);
            load_and_pack_hidden<Config>(ctx);
            zero_routed_arenas<Config>(ctx);
            run_topk_routing<Config>(ctx);

            LocalCsr<Config> csr;
            build_decode_csr<Config>(ctx, csr);
            wait(tiiny::signals::kNlTableDone);

            const auto *ports           = ctx.variableMemSpaces;
            constexpr uint64_t ONE      = tiiny::cmd::linearLayout(G::OUTPUT_WORDS);
            constexpr unsigned res_word = Sm::output / G::SM_WORD;
            constexpr unsigned acc_word = Sm::win_accum / G::SM_WORD;
            unsigned slot_cursor        = 0;
            unsigned gate_scale         = 0;
            bool gate_primed            = false;
            using VP                    = tiiny::cmd::VectorCmd;
            constexpr unsigned RED_SIG  = tiiny::signals::kVectorReduceBase;

            if (csr.num_experts == 0) {
                VP::clear_bytes<0>(acc_word, ONE, RED_SIG);
                wait(RED_SIG);
            }
            for (unsigned local_e = 0; local_e < csr.num_experts; ++local_e) {
                const unsigned expert_id = csr.expert_ids[local_e];
                const ExpertWeights weights{
                    gate_projection<Config>(ports[Slots::Gate], expert_id, ctx.tileId),
                    gate_projection<Config>(ports[Slots::Up], expert_id, ctx.tileId),
                    down_projection<Config>(ports[Slots::Down], expert_id, ctx.tileId),
                };
                const bool has_next = (local_e + 1 < csr.num_experts);
                ExpertWeights next_weights{};
                if (has_next) {
                    const unsigned next_id = csr.expert_ids[local_e + 1];
                    next_weights           = {
                        gate_projection<Config>(ports[Slots::Gate], next_id, ctx.tileId),
                        gate_projection<Config>(ports[Slots::Up], next_id, ctx.tileId),
                        down_projection<Config>(ports[Slots::Down], next_id, ctx.tileId),
                    };
                }
                slot_cursor = compute_expert<Config>(ctx, weights, 1, Sm::win_input / G::SM_WORD, res_word,
                                                     slot_cursor, gate_primed, gate_scale,
                                                     has_next ? &next_weights : nullptr);
                gate_scale  = 1U - gate_scale;
                gate_primed = has_next;

                const uint16_t prob = csr.probs[local_e];
                if (local_e == 0) {
                    VP::scaleScalar<0>(res_word, acc_word, prob, ONE, 0);
                    VP::saturate<0>(acc_word, ONE, RED_SIG, true);
                } else {
                    VP::scaleScalar<0>(res_word, res_word, prob, ONE, 0);
                    VP::saturate<0>(res_word, ONE, RED_SIG, false);
                    VP::binary<0>(VP::Add, acc_word, res_word, acc_word, ONE, ONE, VP::FP16, 0);
                    VP::saturate<0>(acc_word, ONE, RED_SIG, true);
                }
                wait(RED_SIG);
            }
        }
        reduce_and_store<Config>(ctx);
        return;
    }

    if (rv == 0) {
        tiiny::nl::loadTable(ctx);
        wait(tiiny::signals::kNlTableDone);
        load_and_pack_hidden<Config>(ctx);
        zero_routed_arenas<Config>(ctx);
        run_topk_routing<Config>(ctx);
    }
    device::barrierForRVsInThisTile(ctx);

    LocalCsr<Config> csr;
    build_local_csr<Config>(ctx, csr);
    device::barrierForRVsInThisTile(ctx);

    const auto *ports    = ctx.variableMemSpaces;
    unsigned slot_cursor = 0;
    unsigned gate_scale  = 0;
    bool gate_primed     = false;
    for (unsigned local_e = 0; local_e < csr.num_experts; ++local_e) {
        const unsigned start     = csr.offsets[local_e];
        const unsigned end       = csr.offsets[local_e + 1];
        const unsigned expert_id = csr.expert_ids[local_e];
        const ExpertWeights weights{
            gate_projection<Config>(ports[Slots::Gate], expert_id, ctx.tileId),
            gate_projection<Config>(ports[Slots::Up], expert_id, ctx.tileId),
            down_projection<Config>(ports[Slots::Down], expert_id, ctx.tileId),
        };
        const bool has_next_expert = (local_e + 1 < csr.num_experts);
        ExpertWeights next_weights{};
        if (has_next_expert) {
            const unsigned next_id = csr.expert_ids[local_e + 1];
            next_weights           = {
                gate_projection<Config>(ports[Slots::Gate], next_id, ctx.tileId),
                gate_projection<Config>(ports[Slots::Up], next_id, ctx.tileId),
                down_projection<Config>(ports[Slots::Down], next_id, ctx.tileId),
            };
        }
        for (unsigned pos = start; pos < end; pos += Config::Capacity) {
            const unsigned chunk     = (end - pos > Config::Capacity) ? Config::Capacity : (end - pos);
            const bool last_chunk    = (pos + chunk >= end);
            const ExpertWeights *nxt = last_chunk ? (has_next_expert ? &next_weights : nullptr) : &weights;
            gather_rows<Config>(ctx, csr.tokens + pos, chunk);
            device::barrierForRVsInThisTile(ctx);
            if (rv == 0) {
                slot_cursor = compute_expert<Config>(ctx, weights, chunk, Sm::input / G::SM_WORD,
                                                     Sm::output / G::SM_WORD, slot_cursor, gate_primed, gate_scale,
                                                     nxt);
                gate_scale  = 1U - gate_scale;
                gate_primed = (nxt != nullptr);
                device::barrier::rvWaitForSyncCmdDone(ctx);
            }
            device::barrierForRVsInThisTile(ctx);
            weighted_mac<Config>(ctx, csr.tokens + pos, csr.probs + pos, chunk);
            device::barrierForRVsInThisTile(ctx);
        }
    }
    reduce_and_store<Config>(ctx);
}
