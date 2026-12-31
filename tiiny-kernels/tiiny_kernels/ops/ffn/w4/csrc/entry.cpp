#include <tiiny/kernel.h>
#include "generic_w4_mlp_config_gen.h"
#include "rms_norm.h"
#include "w4_mlp.h"

namespace tiiny::ffn::w4 {
inline namespace TIINY_ENTRY {

using Config = gen::Config;
using M      = MlpGeom<Config>;
using Sm     = Config::Sm;
using Slots  = Config::PortSlots;

template<typename Cfg>
TK_DEVICE inline void load_norm_weight(Context &ctx) {
    if constexpr (Cfg::FuseNorm) {
        using M_     = MlpGeom<Cfg>;
        using A_     = StripeAdapter<Cfg, M_::STRIPE_B>;
        using NormW  = mg::TileShard<A_, 256, 1>;
        const auto p = ctx.variableMemSpaces[Cfg::PortSlots::NormWeight];
        cmd::LoadCmd<typename NormW::Transfer>::issue(ctx, p + ctx.tileId * NormW::FRAGMENT,
                                                      Cfg::Sm::norm_w / M_::SM_WORD, signals::kInputLoadDone);
        wait(signals::kInputLoadDone);
    }
}

template<typename Cfg>
TK_DEVICE inline void load_post_norm_weight(Context &ctx) {
    if constexpr (Cfg::PostNorm) {
        if (ctx.coreId == 0) {
            using M_     = MlpGeom<Cfg>;
            using A_     = StripeAdapter<Cfg, M_::STRIPE_B>;
            using NormW  = mg::TileShard<A_, 128, 1>;
            const auto p = ctx.variableMemSpaces[Cfg::PortSlots::PostNormWeight];
            cmd::LoadCmd<typename NormW::Transfer>::issue(ctx, p + ctx.tileId * NormW::FRAGMENT,
                                                          Cfg::Sm::post_norm_w / M_::SM_WORD, signals::kInputLoadDone);
            wait(signals::kInputLoadDone);
        }
    }
}

template<typename Cfg>
TK_DEVICE inline void save_residual_128c(Context &ctx) {
    if constexpr (Cfg::AddResidual) {
        using M_                  = MlpGeom<Cfg>;
        using Sm_                 = typename Cfg::Sm;
        constexpr bool SPLIT_RED  = (M_::ROWS >= 8 && M_::ROWS % 2 == 0 && !Cfg::PostNorm);
        constexpr unsigned SAVE_R = SPLIT_RED ? (M_::ROWS / 2) : M_::ROWS;
        const bool active         = SPLIT_RED || (ctx.coreId == 0);
        if (active) {
            constexpr unsigned N_BLK  = M_::DOWN_N_BLOCKS;
            constexpr unsigned T_BITS = cmd::channel_bits_for_width(SAVE_R * N_BLK);
            const unsigned tile       = ctx.tileId;
            const unsigned r0         = SPLIT_RED ? (ctx.coreId * SAVE_R) : 0;
            const uint64_t s_lay =
                cmd::VectorLayout<1, 1, 4, 8, 0, cmd::Consecutive::Channels, T_BITS>::with_width(SAVE_R * N_BLK);
            const uint64_t src_w = Sm_::raw / M_::SM_WORD + size_t(r0) * M_::OUTPUT_WORDS;
            const uint64_t dst_w = Sm_::residual / M_::SM_WORD;
            const unsigned sig   = mg::Signals::PACK_PAIR_BASE + (tile / 2);
            const unsigned slot  = (tile / 2) * 4;
            sync::command_barrier_4t(ctx);
            mg::sm_copy(ctx, (tile & 1U) * 2, sig, src_w, dst_w + slot, s_lay, s_lay);
            mg::sm_copy(ctx, (tile & 1U) * 2 + 1, sig, src_w + 4, dst_w + slot, s_lay, s_lay);
            wait(mg::Signals::PACK_PAIR_BASE);
            wait(mg::Signals::PACK_PAIR_BASE + 1);
            sync::command_barrier_4t(ctx);
        }
    }
}

template<typename Cfg>
TK_DEVICE inline void pack_raw_to_input(Context &ctx) {
    using M_  = MlpGeom<Cfg>;
    using Sm_ = typename Cfg::Sm;
    using VP  = cmd::VectorCmd;
    if constexpr (M_::ROWS >= 4 && M_::ROWS % 4 == 0) {
        constexpr unsigned N    = M_::ROWS / 4;
        constexpr unsigned BITS = cmd::channel_bits_for_width(N);
        const uint64_t out_l =
            cmd::VectorLayout<1, 1, M_::INPUT_WORDS, M_::INPUT_WORDS, 0, cmd::Consecutive::Channels, BITS>::with_width(
                N);
        const uint64_t in_l =
            cmd::VectorLayout<1, 1, M_::OUTPUT_WORDS, M_::OUTPUT_WORDS, 0, cmd::Consecutive::Channels, BITS>::
                with_width(N);
        auto pack_u = [&]<unsigned U>(std::integral_constant<unsigned, U>) {
            const uint64_t s = Sm_::raw / M_::SM_WORD + size_t(U * N) * M_::OUTPUT_WORDS;
            const uint64_t d = Sm_::input / M_::SM_WORD + size_t(U * N) * M_::INPUT_WORDS;
            vector::issueSplit<U>(
                VP::Pack, VP::Packed | VP::addresses(s, d) | VP::Sync | (signals::kVectorReduceBase + U), out_l, in_l,
                VP::buffers(s, d));
        };
        pack_u(std::integral_constant<unsigned, 0>{});
        pack_u(std::integral_constant<unsigned, 1>{});
        pack_u(std::integral_constant<unsigned, 2>{});
        pack_u(std::integral_constant<unsigned, 3>{});
        sync::waitAll<signals::kVectorReduceBase, 4>();
    } else {
        constexpr unsigned BITS = cmd::channel_bits_for_width(M_::ROWS);
        const uint64_t out_l =
            cmd::VectorLayout<1, 1, M_::INPUT_WORDS, M_::INPUT_WORDS, 0, cmd::Consecutive::Channels, BITS>::with_width(
                M_::ROWS);
        const uint64_t in_l =
            cmd::VectorLayout<1, 1, M_::OUTPUT_WORDS, M_::OUTPUT_WORDS, 0, cmd::Consecutive::Channels, BITS>::
                with_width(M_::ROWS);
        vector::issueSplit<0>(
            VP::Pack,
            VP::Packed | VP::addresses(Sm_::raw / M_::SM_WORD, Sm_::input / M_::SM_WORD) | VP::Sync |
                mg::Signals::PACK_DONE,
            out_l, in_l, VP::buffers(Sm_::raw / M_::SM_WORD, Sm_::input / M_::SM_WORD));
        wait(mg::Signals::PACK_DONE);
    }
    device::barrier::rvWaitForSyncCmdDone(ctx);
}

template<typename Cfg>
TK_DEVICE inline void run_input_norm(Context &ctx) {
    if constexpr (Cfg::FuseNorm) {
        using M_ = MlpGeom<Cfg>;
        tiiny::llm::rms_norm_128c<M_::ROWS, M_::HIDDEN>(ctx, M_::ROWS, Cfg::Sm::raw, Cfg::Sm::norm_w,
                                                        Cfg::Sm::norm_scratch, Cfg::RmsNormEps);
    }
}

} // namespace TIINY_ENTRY
} // namespace tiiny::ffn::w4

TK_KERNEL() {
    if (ctx.compatVersion < 2) {
        if (ctx.hartId % 4 == 0) {
            ctx.unsupported("Generic W4 MLP requires XH2 ECO2 or later");
        }
        return;
    }
    using namespace tiiny;
    using namespace tiiny::ffn::w4;
    using A            = StripeAdapter<Config, M::STRIPE_B>;
    const unsigned rv  = ctx.hartId % 4;
    const auto *ports  = ctx.variableMemSpaces;
    constexpr auto RAW = Sm::raw / M::SM_WORD;

    if constexpr (Config::FuseNorm || Config::AddResidual) {
        static_assert(M::ROWS * M::DOWN_N_BLOCKS <= 4096);
        if (rv == 0) {
            tiiny::nl::loadTable(ctx);
            using Input        = mg::TileShard<A, 256>;
            const uint64_t src = ports[Slots::Hidden] + ctx.tileId * Input::FRAGMENT;
            cmd::LoadCmd<typename Input::Transfer>::issue(ctx, src, RAW, signals::kInputLoadDone);
            wait(tiiny::signals::kNlTableDone);
            wait(signals::kInputLoadDone);
            save_residual_128c<Config>(ctx);
            load_norm_weight<Config>(ctx);
            load_post_norm_weight<Config>(ctx);
            device::barrier::rvWaitForSyncCmdDone(ctx);
        }
        device::barrierForRVsInThisTile(ctx);
        run_input_norm<Config>(ctx);
        if (rv == 0) {
            pack_raw_to_input<Config>(ctx);
        }
    } else if (rv == 0) {
        tiiny::nl::loadTable(ctx);
        wait(tiiny::signals::kNlTableDone);

        using Input        = mg::TileShard<A, 256>;
        const uint64_t src = ports[Slots::Hidden] + ctx.tileId * Input::FRAGMENT;
        cmd::LoadCmd<typename Input::Transfer>::issue(ctx, src, RAW, signals::kInputLoadDone);
        wait(signals::kInputLoadDone);
        load_post_norm_weight<Config>(ctx);
        pack_raw_to_input<Config>(ctx);
    }

    if (rv == 0) {
        // Drain any startup SM2SM reads from RAW before zeroing WB record prefixes that overlap RAW.
        device::barrier::rvWaitForAllCmd(ctx);
        zero_mlp_arenas<Config>(ctx);
        load_down_full_scales_once<Config>(ctx, ports[Slots::Down]);
        const unsigned start_b = ctx.coreId == 0 ? 0 : M::CORE0_B;
        const unsigned count_b = ctx.coreId == 0 ? M::CORE0_B : M::CORE1_B;
        unsigned slot_cursor   = 0;
        unsigned gate_scale    = 0;
        bool first_stripe      = true;
        bool gate_primed       = false;
        unsigned b             = 0;
        while (b + M::STRIPE_B <= count_b) {
            const unsigned nb = (b + M::STRIPE_B < count_b) ? (count_b - (b + M::STRIPE_B)) : 0;
            const unsigned np = nb >= M::STRIPE_B ? M::STRIPE_B : nb;
            slot_cursor       = run_stripe<Config, M::STRIPE_B>(ctx, ports[Slots::Gate], ports[Slots::Up],
                                                                ports[Slots::Down], start_b + b, slot_cursor, first_stripe,
                                                                gate_primed, gate_scale, start_b + b + M::STRIPE_B, np);
            first_stripe      = false;
            gate_primed       = (M::DOWN_K_GROUPS % 2 == 0) && (np > 0);
            if (gate_primed) {
                gate_scale = 1U - gate_scale;
            }
            b += M::STRIPE_B;
        }
        if (b < count_b) {
            const unsigned rem = count_b - b;
            if constexpr (M::STRIPE_B > 3 && M::DOWN_K_GROUPS >= 12) {
                if (rem == 3) {
                    slot_cursor =
                        run_stripe<Config, 3>(ctx, ports[Slots::Gate], ports[Slots::Up], ports[Slots::Down],
                                              start_b + b, slot_cursor, first_stripe, gate_primed, gate_scale);
                }
            }
            if constexpr (M::STRIPE_B > 2 && M::DOWN_K_GROUPS >= 8) {
                if (rem == 2) {
                    slot_cursor =
                        run_stripe<Config, 2>(ctx, ports[Slots::Gate], ports[Slots::Up], ports[Slots::Down],
                                              start_b + b, slot_cursor, first_stripe, gate_primed, gate_scale);
                }
            }
            if constexpr (M::STRIPE_B > 1 && M::DOWN_K_GROUPS >= 4) {
                if (rem == 1) {
                    slot_cursor =
                        run_stripe<Config, 1>(ctx, ports[Slots::Gate], ports[Slots::Up], ports[Slots::Down],
                                              start_b + b, slot_cursor, first_stripe, gate_primed, gate_scale);
                }
            }
            first_stripe = false;
        }
        if constexpr (M::TAIL_CH > 0) {
            if (ctx.coreId == 1) {
                slot_cursor = run_tail_64c<Config>(ctx, ports[Slots::Gate], ports[Slots::Up], ports[Slots::Down],
                                                   slot_cursor, first_stripe);
            }
        }
        (void)slot_cursor;
        (void)first_stripe;
    }
    device::barrierForRVsInThisTile(ctx);
    reduce_and_store<Config>(ctx);
}
