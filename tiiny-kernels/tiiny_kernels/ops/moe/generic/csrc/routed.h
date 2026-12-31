#pragma once
// Dual-core routed W4 MoE runtime: Top-K routing (VP0), RVV-only SM reads into an RV-stack CSR,
// 4-RV gather, expert compute, 4-RV weighted MAC, and cross-core reduction.
#include "rms_norm.h"
#include "w4_project.h"
#include <tiiny/xh2/isa/vector_topk.h>

namespace tiiny::moe::generic {

struct RoutedSignals {
    static constexpr unsigned LOAD_PROBS   = 230;
    static constexpr unsigned LOAD_SCALE   = 231;
    static constexpr unsigned TOPK_DONE    = 232;
    static constexpr unsigned REDUCE_LOAD  = signals::kReduceLoadDone;
    static constexpr unsigned REDUCE_STORE = signals::kStoreDone;
};

// Lives strictly on RV stack. On XH2 silicon, scalar loads/stores never address Tile SM.
template<typename Config>
struct LocalCsr {
    static constexpr unsigned MAX_EXPERTS = Config::NumExperts / 2 + 1;
    static constexpr unsigned MAX_ROUTES  = Config::Rows * Config::TopK;
    unsigned num_experts;
    uint16_t expert_ids[MAX_EXPERTS];
    uint16_t offsets[MAX_EXPERTS + 1];
    uint16_t tokens[MAX_ROUTES];
    uint16_t probs[MAX_ROUTES];
};

TK_DEVICE_INLINE float fp16_bits_to_f32(uint16_t bits) {
    return static_cast<float>(tiiny::bit_cast<float16_t>(bits));
}

TK_DEVICE_INLINE uint16_t f32_to_fp16_bits(float val) {
    return tiiny::bit_cast<uint16_t>(static_cast<float16_t>(val));
}

template<typename Config>
TK_DEVICE inline void zero_routed_arenas(Context &ctx) {
    using G  = W4Geom<Config>;
    using Sm = typename Config::Sm;
    zero_weight_arena<Config>(ctx);
    if constexpr (Config::Rows > 1) {
        const auto zero                = vec::splat(0);
        constexpr unsigned ACCUM_BYTES = Config::Rows * G::OUTPUT_BYTES;
        for (unsigned off = 0; off < ACCUM_BYTES; off += 64) {
            vec::write(Sm::win_accum + off, zero);
        }
        device::barrier::rvWaitForRvvDone(ctx);
    }
}

template<typename Config>
TK_DEVICE inline void load_and_pack_hidden(Context &ctx) {
    using G                 = W4Geom<Config>;
    using Sm                = typename Config::Sm;
    using Slots             = typename Config::PortSlots;
    using Input             = TileShard<Config, 256>;
    constexpr unsigned RAW  = Sm::raw / G::SM_WORD;
    constexpr unsigned PACK = Sm::win_input / G::SM_WORD;
    const uint64_t src      = ctx.variableMemSpaces[Slots::Hidden] + ctx.tileId * Input::FRAGMENT;
    cmd::LoadCmd<typename Input::Transfer>::issue(ctx, src, RAW, signals::kInputLoadDone);
    wait(signals::kInputLoadDone);

    using VP                = cmd::VectorCmd;
    constexpr auto DONE     = Signals::PACK_DONE;
    constexpr unsigned BITS = cmd::channel_bits_for_width(Config::Rows);
    const uint64_t out_layout =
        cmd::VectorLayout<1, 1, G::INPUT_WORDS, G::INPUT_WORDS, 0, cmd::Consecutive::Channels, BITS>::with_width(
            Config::Rows);
    const uint64_t in_layout =
        cmd::VectorLayout<1, 1, G::OUTPUT_WORDS, G::OUTPUT_WORDS, 0, cmd::Consecutive::Channels, BITS>::with_width(
            Config::Rows);
    vector::issueSplit<0>(VP::Pack, VP::Packed | VP::addresses(RAW, PACK) | VP::Sync | DONE, out_layout, in_layout,
                          VP::buffers(RAW, PACK));
    wait(DONE);
    device::barrier::rvWaitForSyncCmdDone(ctx);
}

// RV0 only: loads Probs (and optional ExpertScale), then runs VP0 VectorTopK into Sm::routing
// (128 B/token: 64B FP16 values followed by 64B uint16 indices).
template<typename Config>
TK_DEVICE inline void run_topk_routing(Context &ctx) {
    using G      = W4Geom<Config>;
    using Sm     = typename Config::Sm;
    using Slots  = typename Config::PortSlots;
    using V      = cmd::VectorCmd;
    using TopVal = cmd::VectorTopK<Config::NumExperts, Config::TopK, cmd::TopKOutput::Values>;
    using TopIdx = cmd::VectorTopK<Config::NumExperts, Config::TopK, cmd::TopKOutput::Indices>;

    constexpr unsigned ROWS        = Config::Rows;
    constexpr unsigned E           = Config::NumExperts;
    constexpr unsigned K           = Config::TopK;
    constexpr unsigned PROBS_BYTES = ROWS * E * sizeof(uint16_t);
    static_assert(PROBS_BYTES % 64 == 0 && E * sizeof(uint16_t) % 64 == 0);
    static_assert(K <= TopVal::LANES);

    cmd::LoadCmd<cmd::LinearDma<PROBS_BYTES>>::issue(ctx, ctx.variableMemSpaces[Slots::Probs], Sm::probs / G::SM_WORD,
                                                     RoutedSignals::LOAD_PROBS);
    if constexpr (Config::HasExpertScale) {
        cmd::LoadCmd<cmd::LinearDma<E * sizeof(uint16_t)>>::issue(
            ctx, ctx.variableMemSpaces[Slots::ExpertScale], Sm::expert_scale / G::SM_WORD, RoutedSignals::LOAD_SCALE);
        wait(RoutedSignals::LOAD_SCALE);
    }
    wait(RoutedSignals::LOAD_PROBS);

    constexpr auto SIG = V::Sync | RoutedSignals::TOPK_DONE;
    for (unsigned t = 0; t < ROWS; ++t) {
        const unsigned src_word = Sm::probs / G::SM_WORD + t * TopVal::INPUT_WORDS;
        const unsigned vword    = (Sm::routing + t * 128) / G::SM_WORD;
        const unsigned iword    = (Sm::routing + t * 128 + 64) / G::SM_WORD;
        vector::issue<0>(TopVal::COMMAND, V::Input | V::addresses(src_word, vword) | SIG, TopVal::OUTPUT,
                         TopVal::INPUT, V::buffers(src_word, vword));
        wait(RoutedSignals::TOPK_DONE);
        vector::issue<0>(V::AddZero, V::FP16 | V::addresses(vword, vword) | SIG, TopVal::OUTPUT, TopVal::OUTPUT,
                         V::buffers(vword, vword));
        wait(RoutedSignals::TOPK_DONE);

        vector::issue<0>(TopIdx::COMMAND, V::Input | V::addresses(src_word, iword) | SIG, TopIdx::OUTPUT,
                         TopIdx::INPUT, V::buffers(src_word, iword));
        wait(RoutedSignals::TOPK_DONE);
        vector::issue<0>(V::AddZero, V::Select | V::addresses(iword, iword) | SIG, TopIdx::OUTPUT, TopIdx::OUTPUT,
                         V::buffers(iword, iword));
        wait(RoutedSignals::TOPK_DONE);
    }
    device::barrier::rvWaitForSyncCmdDone(ctx);
}

// RV0-only decode CSR builder (Rows == 1): reads only the single row of TopK values/indices,
// normalizes/scales, sorts by ascending expert ID, and keeps entries where rank % 2 == ctx.coreId.
template<typename Config>
TK_DEVICE inline void build_decode_csr(Context &ctx, LocalCsr<Config> &csr) {
    using Sm             = typename Config::Sm;
    constexpr unsigned E = Config::NumExperts;
    constexpr unsigned K = Config::TopK;
    static_assert(Config::Rows == 1);

    const auto v_vec = vec::read(Sm::routing);
    const auto i_vec = vec::read(Sm::routing + 64);
    uint16_t ids[K];
    float vals[K];
    float sum = 0.0f;
    for (unsigned k = 0; k < K; ++k) {
        ids[k]  = vec::lane_bits(i_vec, k);
        vals[k] = fp16_bits_to_f32(vec::lane_bits(v_vec, k));
        sum += vals[k];
    }
    uint16_t es_bits[Config::HasExpertScale ? E : 1];
    if constexpr (Config::HasExpertScale) {
        static_assert(E % vec::lanes == 0);
        for (unsigned g = 0; g < E / vec::lanes; ++g) {
            const auto v = vec::read(Sm::expert_scale + g * 64);
            for (unsigned l = 0; l < vec::lanes; ++l) {
                es_bits[g * vec::lanes + l] = vec::lane_bits(v, l);
            }
        }
    }
    const float inv_sum = (Config::NormTopkProb && sum > 0.0f) ? (1.0f / sum) : 1.0f;

    uint16_t sel_ids[K];
    uint16_t sel_probs[K];
    unsigned n_sel = 0;
    for (unsigned k = 0; k < K; ++k) {
        if (ids[k] >= E) {
            continue;
        }
        float w = Config::NormTopkProb ? (vals[k] * inv_sum) : vals[k];
        if constexpr (Config::HasExpertScale) {
            w *= fp16_bits_to_f32(es_bits[ids[k]]);
        }
        const uint16_t pb = f32_to_fp16_bits(w);
        unsigned pos      = n_sel++;
        while (pos > 0 && sel_ids[pos - 1] > ids[k]) {
            sel_ids[pos]   = sel_ids[pos - 1];
            sel_probs[pos] = sel_probs[pos - 1];
            --pos;
        }
        sel_ids[pos]   = ids[k];
        sel_probs[pos] = pb;
    }

    unsigned n_local = 0;
    csr.offsets[0]   = 0;
    for (unsigned r = 0; r < n_sel; ++r) {
        if ((r & 1U) == ctx.coreId) {
            csr.expert_ids[n_local]  = sel_ids[r];
            csr.tokens[n_local]      = 0;
            csr.probs[n_local]       = sel_probs[r];
            csr.offsets[n_local + 1] = static_cast<uint16_t>(n_local + 1);
            ++n_local;
        }
    }
    csr.num_experts = n_local;
    device::barrier::rvWaitForRvvDone(ctx);
}

// Collective on all 4 RVs: each RV builds an identical CSR on its own RV stack using only RVV SM reads.
// Active experts are balanced greedily across the two cores (expert count first, token count second).
template<typename Config>
TK_DEVICE inline void build_local_csr(Context &ctx, LocalCsr<Config> &csr) {
    using Sm                = typename Config::Sm;
    constexpr unsigned ROWS = Config::Rows;
    constexpr unsigned E    = Config::NumExperts;
    constexpr unsigned K    = Config::TopK;

    uint16_t es_bits[Config::HasExpertScale ? E : 1];
    if constexpr (Config::HasExpertScale) {
        static_assert(E % vec::lanes == 0);
        for (unsigned g = 0; g < E / vec::lanes; ++g) {
            const auto v = vec::read(Sm::expert_scale + g * 64);
            for (unsigned l = 0; l < vec::lanes; ++l) {
                es_bits[g * vec::lanes + l] = vec::lane_bits(v, l);
            }
        }
    }

    // Pass 1: count assignments per global expert.
    uint16_t global_counts[E];
    for (unsigned e = 0; e < E; ++e) {
        global_counts[e] = 0;
    }
    for (unsigned t = 0; t < ROWS; ++t) {
        const auto i_vec = vec::read(Sm::routing + t * 128 + 64);
        for (unsigned k = 0; k < K; ++k) {
            const uint16_t id = vec::lane_bits(i_vec, k);
            if (id < E) {
                global_counts[id] += 1;
            }
        }
    }

    // Deterministic greedy load balance across the 2 cores using identical counts on all 4 RVs.
    int16_t local_idx[E];
    unsigned core_exp[2] = {0, 0};
    unsigned core_tok[2] = {0, 0};
    unsigned n_local     = 0;
    for (unsigned e = 0; e < E; ++e) {
        local_idx[e] = -1;
        if (global_counts[e] == 0) {
            continue;
        }
        unsigned owner = 0;
        if (core_exp[1] < core_exp[0] || (core_exp[1] == core_exp[0] && core_tok[1] < core_tok[0])) {
            owner = 1;
        }
        core_exp[owner] += 1;
        core_tok[owner] += global_counts[e];
        if (owner == ctx.coreId) {
            local_idx[e]              = static_cast<int16_t>(n_local);
            csr.expert_ids[n_local++] = static_cast<uint16_t>(e);
        }
    }
    csr.num_experts = n_local;

    uint16_t cursor[LocalCsr<Config>::MAX_EXPERTS];
    csr.offsets[0] = 0;
    for (unsigned i = 0; i < n_local; ++i) {
        cursor[i]          = csr.offsets[i];
        csr.offsets[i + 1] = csr.offsets[i] + global_counts[csr.expert_ids[i]];
    }

    // Pass 2: normalize/scale probabilities and scatter into compact CSR in ascending token order.
    for (unsigned t = 0; t < ROWS; ++t) {
        const auto v_vec = vec::read(Sm::routing + t * 128);
        const auto i_vec = vec::read(Sm::routing + t * 128 + 64);
        float vals[K];
        uint16_t ids[K];
        float sum = 0.0f;
        for (unsigned k = 0; k < K; ++k) {
            ids[k]  = vec::lane_bits(i_vec, k);
            vals[k] = fp16_bits_to_f32(vec::lane_bits(v_vec, k));
            sum += vals[k];
        }
        const float inv_sum = (Config::NormTopkProb && sum > 0.0f) ? (1.0f / sum) : 1.0f;
        for (unsigned k = 0; k < K; ++k) {
            const uint16_t id = ids[k];
            const int16_t li  = id < E ? local_idx[id] : int16_t(-1);
            if (li >= 0) {
                float w = Config::NormTopkProb ? (vals[k] * inv_sum) : vals[k];
                if constexpr (Config::HasExpertScale) {
                    w *= fp16_bits_to_f32(es_bits[id]);
                }
                const unsigned pos = cursor[li]++;
                csr.tokens[pos]    = static_cast<uint16_t>(t);
                csr.probs[pos]     = f32_to_fp16_bits(w);
            }
        }
    }
    device::barrier::rvWaitForRvvDone(ctx);
}

template<typename Config>
TK_DEVICE_INLINE void gather_rows(Context &ctx, const uint16_t *tokens, unsigned count) {
    using G           = W4Geom<Config>;
    using Sm          = typename Config::Sm;
    const unsigned rv = ctx.hartId % 4;
    for (unsigned i = rv; i < count; i += 4) {
        const size_t src = Sm::win_input + size_t(tokens[i]) * G::INPUT_BYTES;
        const size_t dst = Sm::input + size_t(i) * G::INPUT_BYTES;
        for (unsigned off = 0; off < G::INPUT_BYTES; off += 64) {
            vec::write(dst + off, vec::read(src + off));
        }
    }
    device::barrier::rvWaitForRvvDone(ctx);
}

template<typename Config, unsigned Unit>
TK_DEVICE_INLINE void mac_shard(unsigned result_word, unsigned accum_word, const uint16_t *tokens,
                                const uint16_t *probs, unsigned count) {
    using G                 = W4Geom<Config>;
    using VP                = cmd::VectorCmd;
    constexpr unsigned DONE = signals::kVectorReduceBase + Unit;
    constexpr uint64_t ONE  = cmd::linearLayout(G::OUTPUT_WORDS);
    for (unsigned i = 0; i < count; ++i) {
        const unsigned src = result_word + i * G::OUTPUT_WORDS;
        const unsigned dst = accum_word + unsigned(tokens[i]) * G::OUTPUT_WORDS;
        VP::scaleScalar<Unit>(src, src, probs[i], ONE, 0);
        VP::saturate<Unit>(src, ONE, DONE, false);
        VP::binary<Unit>(VP::Add, dst, src, dst, ONE, ONE, VP::FP16, 0);
        VP::saturate<Unit>(dst, ONE, DONE, i + 1 == count);
    }
}

template<typename Config>
TK_DEVICE inline void weighted_mac(Context &ctx, const uint16_t *tokens, const uint16_t *probs, unsigned count) {
    using G                 = W4Geom<Config>;
    using Sm                = typename Config::Sm;
    const unsigned rv       = ctx.hartId % 4;
    const unsigned res_word = Sm::output / G::SM_WORD;
    const unsigned acc_word = Sm::win_accum / G::SM_WORD;

    if (count < 4) {
        if (rv == 0) {
            mac_shard<Config, 0>(res_word, acc_word, tokens, probs, count);
            wait(signals::kVectorReduceBase);
            device::barrier::rvWaitForSyncCmdDone(ctx);
        }
        return;
    }

    const unsigned begin = count * rv / 4;
    const unsigned n     = count * (rv + 1) / 4 - begin;
    switch (rv) {
    case 0:
        mac_shard<Config, 0>(res_word + begin * G::OUTPUT_WORDS, acc_word, tokens + begin, probs + begin, n);
        break;
    case 1:
        mac_shard<Config, 1>(res_word + begin * G::OUTPUT_WORDS, acc_word, tokens + begin, probs + begin, n);
        break;
    case 2:
        mac_shard<Config, 2>(res_word + begin * G::OUTPUT_WORDS, acc_word, tokens + begin, probs + begin, n);
        break;
    case 3:
        mac_shard<Config, 3>(res_word + begin * G::OUTPUT_WORDS, acc_word, tokens + begin, probs + begin, n);
        break;
    }
    device::barrierForRVsInThisTile(ctx);
    if (rv == 0) {
        sync::waitAll<signals::kVectorReduceBase, 4>();
        device::barrier::rvWaitForSyncCmdDone(ctx);
    }
}

template<typename Config>
TK_DEVICE inline void load_workspace_to_sm(Context &ctx, unsigned sm_word, uint64_t gm_base, unsigned signal) {
    using G = W4Geom<Config>;
    if constexpr (Config::Rows == 1) {
        cmd::LoadCmd<cmd::LinearDma<G::OUTPUT_BYTES>>::issue(ctx, gm_base + ctx.tileId * G::OUTPUT_BYTES, sm_word,
                                                             signal);
        wait(signal);
    } else {
        transfer_128c<Config, false>(ctx, sm_word, gm_base, signal);
    }
}

template<typename Config>
TK_DEVICE inline void add_128c_inplace(Context &ctx, unsigned dst_word, unsigned src_word) {
    using G  = W4Geom<Config>;
    using VP = cmd::VectorCmd;
    if constexpr (Config::Rows >= 4) {
        auto add_slice = [&]<unsigned U>(std::integral_constant<unsigned, U>) {
            const unsigned b    = Config::Rows * U / 4;
            const unsigned n    = Config::Rows * (U + 1) / 4 - b;
            const unsigned off  = b * G::OUTPUT_WORDS;
            const uint64_t span = cmd::linearLayout(n * G::OUTPUT_WORDS);
            VP::binary<U>(VP::Add, dst_word + off, src_word + off, dst_word + off, span, span, VP::FP16, 0);
            VP::saturate<U>(dst_word + off, span, signals::kVectorReduceBase + U, true);
        };
        add_slice(std::integral_constant<unsigned, 0>{});
        add_slice(std::integral_constant<unsigned, 1>{});
        add_slice(std::integral_constant<unsigned, 2>{});
        add_slice(std::integral_constant<unsigned, 3>{});
        sync::waitAll<signals::kVectorReduceBase, 4>();
    } else {
        constexpr uint64_t SPAN = cmd::linearLayout(Config::Rows * G::OUTPUT_WORDS);
        VP::binary<0>(VP::Add, dst_word, src_word, dst_word, SPAN, SPAN, VP::FP16, 0);
        VP::saturate<0>(dst_word, SPAN, signals::kVectorReduceBase, true);
        wait(signals::kVectorReduceBase);
    }
}

template<typename Config>
TK_DEVICE inline void scale_128c_inplace(unsigned dst_word, uint16_t scalar_bits) {
    using G  = W4Geom<Config>;
    using VP = cmd::VectorCmd;
    if constexpr (Config::Rows >= 4) {
        auto scale_slice = [&]<unsigned U>(std::integral_constant<unsigned, U>) {
            const unsigned b    = Config::Rows * U / 4;
            const unsigned n    = Config::Rows * (U + 1) / 4 - b;
            const unsigned off  = b * G::OUTPUT_WORDS;
            const uint64_t span = cmd::linearLayout(n * G::OUTPUT_WORDS);
            VP::scaleScalar<U>(dst_word + off, dst_word + off, scalar_bits, span, 0);
            VP::saturate<U>(dst_word + off, span, signals::kVectorReduceBase + U, true);
        };
        scale_slice(std::integral_constant<unsigned, 0>{});
        scale_slice(std::integral_constant<unsigned, 1>{});
        scale_slice(std::integral_constant<unsigned, 2>{});
        scale_slice(std::integral_constant<unsigned, 3>{});
        sync::waitAll<signals::kVectorReduceBase, 4>();
    } else {
        constexpr uint64_t SPAN = cmd::linearLayout(Config::Rows * G::OUTPUT_WORDS);
        VP::scaleScalar<0>(dst_word, dst_word, scalar_bits, SPAN, 0);
        VP::saturate<0>(dst_word, SPAN, signals::kVectorReduceBase, true);
        wait(signals::kVectorReduceBase);
    }
}

template<typename Config>
TK_DEVICE inline void reduce_and_store(Context &ctx) {
    using G              = W4Geom<Config>;
    using Sm             = typename Config::Sm;
    using Slots          = typename Config::PortSlots;
    const unsigned rv    = ctx.hartId % 4;
    const auto *ports    = ctx.variableMemSpaces;
    const unsigned accum = Sm::win_accum / G::SM_WORD;
    const unsigned peer  = Sm::peer / G::SM_WORD;

    if (ctx.coreId == 1 && rv == 0) {
        if constexpr (Config::Rows == 1) {
            cmd::StoreCmd<cmd::LinearDma<G::OUTPUT_BYTES>>::issue(
                ctx, accum, ports[Slots::Workspace] + ctx.tileId * G::OUTPUT_BYTES, RoutedSignals::REDUCE_STORE);
            wait(RoutedSignals::REDUCE_STORE);
        } else {
            transfer_128c<Config, true>(ctx, accum, ports[Slots::Workspace], RoutedSignals::REDUCE_STORE);
        }
        device::barrier::rvWaitForAllCmd(ctx);
    }
    device::barrierForTilesInAllCores(ctx);

    if constexpr (Config::Gemma4PostMoe) {
        if (ctx.coreId == 0) {
            using NormW = TileShard<Config, 128, 1>;
            if (rv == 0) {
                load_workspace_to_sm<Config>(ctx, peer, ports[Slots::Workspace], RoutedSignals::REDUCE_LOAD);
                add_128c_inplace<Config>(ctx, accum, peer);
                cmd::LoadCmd<typename NormW::Transfer>::issue(
                    ctx, ports[Slots::PostNorm2Weight] + ctx.tileId * NormW::FRAGMENT,
                    Sm::post_norm2_w / G::SM_WORD, RoutedSignals::REDUCE_LOAD);
                cmd::LoadCmd<typename NormW::Transfer>::issue(
                    ctx, ports[Slots::PostNormWeight] + ctx.tileId * NormW::FRAGMENT,
                    Sm::post_norm_w / G::SM_WORD, RoutedSignals::REDUCE_LOAD + 1);
                cmd::LoadCmd<cmd::LinearDma<64>>::issue(ctx, ports[Slots::LayerScalar],
                                                        Sm::layer_scalar_buf / G::SM_WORD,
                                                        RoutedSignals::REDUCE_LOAD + 2);
                wait(RoutedSignals::REDUCE_LOAD);
                wait(RoutedSignals::REDUCE_LOAD + 1);
                wait(RoutedSignals::REDUCE_LOAD + 2);
                device::barrier::rvWaitForAllCmd(ctx);
            }
            device::barrierForRVsInThisTile(ctx);

            tiiny::llm::rms_norm_128c<Config::Rows, G::HIDDEN>(ctx, Config::Rows, Sm::win_accum, Sm::post_norm2_w,
                                                               Sm::norm_scratch, Config::RmsNormEps);
            if (rv == 0) {
                transfer_128c<Config, false>(ctx, peer, ports[Slots::Dense], RoutedSignals::REDUCE_LOAD);
                add_128c_inplace<Config>(ctx, accum, peer);
                device::barrier::rvWaitForSyncCmdDone(ctx);
            }
            device::barrierForRVsInThisTile(ctx);

            tiiny::llm::rms_norm_128c<Config::Rows, G::HIDDEN>(ctx, Config::Rows, Sm::win_accum, Sm::post_norm_w,
                                                               Sm::norm_scratch, Config::RmsNormEps);
            if (rv == 0) {
                transfer_128c<Config, false>(ctx, peer, ports[Slots::Attended], RoutedSignals::REDUCE_LOAD);
                add_128c_inplace<Config>(ctx, accum, peer);
                device::barrier::rvWaitForSyncCmdDone(ctx);
                const uint16_t scalar_bits = vec::lane_bits(vec::read(Sm::layer_scalar_buf), 0);
                device::barrier::rvWaitForRvvDone(ctx);
                scale_128c_inplace<Config>(accum, scalar_bits);
                transfer_128c<Config, true>(ctx, accum, ports[Slots::Output], RoutedSignals::REDUCE_STORE);
                device::barrier::rvWaitForAllCmd(ctx);
            }
        }
        return;
    }

    if (ctx.coreId == 0 && rv == 0) {
        load_workspace_to_sm<Config>(ctx, peer, ports[Slots::Workspace], RoutedSignals::REDUCE_LOAD);
        add_128c_inplace<Config>(ctx, accum, peer);
        if constexpr (Config::AddResidual) {
            transfer_128c<Config, false>(ctx, peer, ports[Slots::Residual], RoutedSignals::REDUCE_LOAD);
            add_128c_inplace<Config>(ctx, accum, peer);
        }
        transfer_128c<Config, true>(ctx, accum, ports[Slots::Output], RoutedSignals::REDUCE_STORE);
        device::barrier::rvWaitForAllCmd(ctx);
    }
}

} // namespace tiiny::moe::generic
