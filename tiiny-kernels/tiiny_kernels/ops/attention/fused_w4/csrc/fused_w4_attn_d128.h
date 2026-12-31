#pragma once
// D=128 causal GQA FlashAttention (unified C64C K=4 engine shared with D=256).
// Supports both FP16 128C and G32E8 CacheSpec KV with an FP16 tail for the open value group:
//   - Tiles 0..1 hold channels [0..63] and [64..127] (4+4 SM words packed).
//   - Tiles 2..3 zero-pad Q_PACK / K_TRANS[512..1023] / V_LANES so TE<16, C64C, C32x16> is exact.
#include "fused_w4_attn_kernels.h"

namespace tiiny::attn::fused_w4 {

// Gather D=128 Q from 128C Sm::q_buf (4 words/row/tile) -> C64C Q_PACK (tiles 0..1 hold 64ch packed, 2..3 zero).
template<typename Config>
TK_DEVICE inline void d128_pack_q_from_sm(Context &ctx, unsigned h_local_kv, unsigned q0,
                                          unsigned q_pack_dst = Config::Sm::attn_q_pack / 16) {
    using namespace cmd;
    using A                    = AttnGeom<Config>;
    using Sm                   = typename Config::Sm;
    constexpr unsigned Q_SRC   = Sm::q_buf / 16;
    constexpr unsigned SC_TMP  = Sm::attn_scores / 16;
    constexpr unsigned ROW_TMP = Sm::attn_rows / 16;
    const unsigned tile        = ctx.tileId;

    constexpr unsigned BITS = channel_bits_for_width(A::Q_TILE);
    const uint64_t src_lay  = VectorLayout<1, 1, 4, A::Q_ROW_W, 0, Consecutive::Channels, BITS>::with_width(A::Q_TILE);
    const uint64_t dst_lay  = VectorLayout<1, 1, 4, 4, 0, Consecutive::Channels, BITS>::with_width(A::Q_TILE);
    static_assert(A::GROUP_SIZE <= 24);
    for (unsigned g = 0; g < A::GROUP_SIZE; ++g) {
        const unsigned h_q_loc = h_local_kv * A::GROUP_SIZE + g;
        mg::sm_copy(ctx, tile, done::WEIGHT + g, Q_SRC + size_t(q0) * A::Q_ROW_W + h_q_loc * 4,
                    SC_TMP + g * A::Q_TILE * 4, dst_lay, src_lay, 0);
    }
    sync::waitAll<done::WEIGHT, A::GROUP_SIZE>();
    fence4(ctx);

    d128_gather_pair_fp16<A::REAL_Q_ROWS>(ctx, SC_TMP, ROW_TMP, 4);
    if (tile < 2) {
        if constexpr (A::REAL_Q_ROWS < A::Q_ROWS) {
            VectorCmd::clear_bytes<0>(ROW_TMP + A::REAL_Q_ROWS * 8, linearLayout((A::Q_ROWS - A::REAL_Q_ROWS) * 8),
                                      done::RESULT);
            sync::wait(done::RESULT);
        }
        if constexpr (A::Q_ROWS >= 4 && A::Q_ROWS % 4 == 0) {
            constexpr unsigned N = A::Q_ROWS / 4;
            auto pack_q          = [&]<unsigned VP>(std::integral_constant<unsigned, VP>) {
                const unsigned s = ROW_TMP + VP * (N * 8);
                const unsigned d = q_pack_dst + VP * (N * 4);
                vector::issueSplit<VP>(
                    VectorCmd::Pack, VectorCmd::Packed | VectorCmd::Sync | VectorCmd::addresses(s, d) | (done::ROW0 + VP),
                    linearLayout(N * 4), linearLayout(N * 8), VectorCmd::buffers(s, d));
            };
            pack_q(std::integral_constant<unsigned, 0>{});
            pack_q(std::integral_constant<unsigned, 1>{});
            pack_q(std::integral_constant<unsigned, 2>{});
            pack_q(std::integral_constant<unsigned, 3>{});
            sync::waitAll<done::ROW0, 4>();
        } else {
            vector::issueSplit<0>(VectorCmd::Pack,
                                  VectorCmd::Packed | VectorCmd::Sync | VectorCmd::addresses(ROW_TMP, q_pack_dst) |
                                      done::QUERY,
                                  linearLayout(A::Q_ROWS * 4), linearLayout(A::Q_ROWS * 8),
                                  VectorCmd::buffers(ROW_TMP, q_pack_dst));
            sync::wait(done::QUERY);
        }
    } else {
        VectorCmd::clear_bytes<0>(q_pack_dst, linearLayout(A::Q_ROWS * 4), done::QUERY);
        sync::wait(done::QUERY);
    }
}

// Store D=128 attention output directly from OUT (C32x16 already emits 128C: words 0..3 hold ch [32t..32t+31]
// on every tile t=0..3) into Sm::q_buf (4 words/row/tile).
template<typename Config>
TK_DEVICE inline void d128_store_ctx_to_sm(Context &ctx, unsigned h_local_kv, unsigned q0,
                                           unsigned out_src = Config::Sm::attn_out_tile / 16) {
    using namespace cmd;
    using A                 = AttnGeom<Config>;
    using Sm                = typename Config::Sm;
    constexpr unsigned DST  = Sm::q_buf / 16;
    const unsigned tile     = ctx.tileId;
    constexpr unsigned BITS = channel_bits_for_width(A::Q_TILE);
    const uint64_t src_lay  = VectorLayout<1, 1, 4, 8, 0, Consecutive::Channels, BITS>::with_width(A::Q_TILE);
    const uint64_t dst_lay  = VectorLayout<1, 1, 4, A::Q_ROW_W, 0, Consecutive::Channels, BITS>::with_width(A::Q_TILE);
    static_assert(A::GROUP_SIZE <= 24);
    for (unsigned g = 0; g < A::GROUP_SIZE; ++g) {
        const unsigned h_q_loc = h_local_kv * A::GROUP_SIZE + g;
        mg::sm_copy(ctx, tile, done::WEIGHT + g, out_src + g * A::Q_TILE * 8,
                    DST + size_t(q0) * A::Q_ROW_W + h_q_loc * 4, dst_lay, src_lay, 0);
    }
    sync::waitAll<done::WEIGHT, A::GROUP_SIZE>();
}

template<typename Config>
TK_DEVICE inline void d128_load_and_prep_kv(Context &ctx, uint64_t k_base, uint64_t v_base, unsigned h_kv_g,
                                            unsigned k0, unsigned kv_valid_total) {
    using namespace cmd;
    using A                    = AttnGeom<Config>;
    using Sm                   = typename Config::Sm;
    constexpr unsigned K_RAW   = Sm::attn_key_raw / 16;
    constexpr unsigned V_RAW   = Sm::attn_val_raw / 16;
    constexpr unsigned KEYS    = Sm::attn_keys / 16;
    constexpr unsigned K_TRANS = Sm::attn_keys_t / 16;
    constexpr unsigned K_LANES = Sm::attn_k_lanes / 16;
    constexpr unsigned VALUES  = Sm::attn_values / 16;
    constexpr unsigned V_LANES = Sm::attn_v_lanes / 16;
    const unsigned tile        = ctx.tileId;
    const unsigned valid_k     = (k0 < kv_valid_total) ? (kv_valid_total - k0) : 0;
    const unsigned load_rows   = valid_k < 256 ? valid_k : 256;

    // 1. K: each tile loads its 64 keys x 128ch (8 SM words/key in G32E8, 16 words in FP16).
    const unsigned k_off_t = tile * 64;
    if (k_off_t + 64 > load_rows) {
        VectorCmd::clear_bytes<0>(KEYS, linearLayout(64 * 8), done::KEYS);
        sync::wait(done::KEYS);
    }
    if (k_off_t < load_rows) {
        const unsigned kr = (load_rows - k_off_t < 64) ? (load_rows - k_off_t) : 64;
        if constexpr (Config::CacheHmfp) {
            const uint64_t kg = k_base + (uint64_t(h_kv_g) * A::CTX_LEN + k0 + k_off_t) * 128;
            if (kr == 64) {
                LoadCmd<LinearDma<64 * 128>>::issue(ctx, kg, KEYS, done::KEYS);
            } else {
                dma::loadLocal(ctx, kg, KEYS, linearLayout(kr * 8), gm_rows(kr, 128), done::KEYS, gmExtent(128));
            }
            sync::wait(done::KEYS);
        } else {
            const uint64_t kg = k_base + (uint64_t(h_kv_g) * A::CTX_LEN + k0 + k_off_t) * 256;
            if (kr == 64) {
                LoadCmd<LinearDma<64 * 256>>::issue(ctx, kg, K_RAW, done::KEYS);
            } else {
                dma::loadLocal(ctx, kg, K_RAW, linearLayout(kr * 16), gm_rows(kr, 256), done::KEYS, gmExtent(256));
            }
            sync::wait(done::KEYS);
            vector::issueSplit<0>(VectorCmd::Pack,
                                  VectorCmd::Packed | VectorCmd::Sync | VectorCmd::addresses(K_RAW, KEYS) | done::KEYS,
                                  linearLayout(kr * 8), linearLayout(kr * 16), VectorCmd::buffers(K_RAW, KEYS));
            sync::wait(done::KEYS);
        }
    }
    // Transpose only the 2 active channel groups (K_TRANS + 512..1023 was zeroed once in run_attn_d128).
    transpose_keys_groups<8, 2>(KEYS, K_TRANS);
    d256_split_lanes<Config>(ctx, K_TRANS, K_LANES, done::KEY_LANES);

    // 2. V: tiles 0..1 own channels [0..63] and [64..127] (tiles 2..3 V_LANES zeroed once in run_attn_d128).
    if (tile < 2) {
        if constexpr (Config::CacheHmfp) {
            const unsigned load_g = (load_rows + 63) / 64 * 64;
            if (load_g < 256) {
                VectorCmd::clear_bytes<0>(VALUES + load_g * 4, linearLayout((256 - load_g) * 4), done::VALUES);
                sync::wait(done::VALUES);
            }
            if (load_g > 0) {
                const uint64_t vg = v_base + (uint64_t(h_kv_g) * A::CTX_LEN + k0) * 128 + tile * 64;
                if (load_g == 256) {
                    using VLoad = LocalDma<{.rows = 256, .row_bytes = 64, .pitch_bytes = 128}>;
                    LoadCmd<VLoad>::issue(ctx, vg, VALUES, done::VALUES);
                } else {
                    const auto lay = VectorLayout<1, 1, 4, 4, 0, Consecutive::Channels, 8>::with_width(load_g);
                    dma::loadLocal(ctx, vg, VALUES, lay, gm_rows(load_g, 128), done::VALUES, gmExtent(64));
                }
                sync::wait(done::VALUES);
            }
        } else {
            if (load_rows < 256) {
                VectorCmd::clear_bytes<0>(V_RAW, linearLayout(256 * 8), done::VALUES);
                sync::wait(done::VALUES);
            }
            if (load_rows > 0) {
                const uint64_t vg = v_base + (uint64_t(h_kv_g) * A::CTX_LEN + k0) * 256 + tile * 128;
                if (load_rows == 256) {
                    using VLoad = LocalDma<{.rows = 256, .row_bytes = 128, .pitch_bytes = 256}>;
                    LoadCmd<VLoad>::issue(ctx, vg, V_RAW, done::VALUES);
                } else {
                    const auto lay = VectorLayout<1, 1, 8, 8, 0, Consecutive::Channels, 8>::with_width(load_rows);
                    dma::loadLocal(ctx, vg, V_RAW, lay, gm_rows(load_rows, 256), done::VALUES, gmExtent(128));
                }
                sync::wait(done::VALUES);
            }
            for (unsigned n = 0; n < 4; ++n) {
                pack_value_group<Config>(V_RAW + n * 512, VALUES + n * 256);
            }
        }
        d256_split_lanes<Config>(ctx, VALUES, V_LANES, done::VAL_LANES);
        sync::wait(done::VAL_LANES);
    }
    sync::wait(done::KEY_LANES);
}

template<typename Config>
TK_DEVICE inline void d128_issue_full_kv_gm_load(Context &ctx, uint64_t k_base, uint64_t v_base, unsigned h_kv_g,
                                                 unsigned k0) {
    using namespace cmd;
    using A                   = AttnGeom<Config>;
    using Sm                  = typename Config::Sm;
    constexpr unsigned K_RAW  = Sm::attn_key_raw / 16;
    constexpr unsigned V_RAW  = Sm::attn_val_raw / 16;
    constexpr unsigned KEYS   = Sm::attn_keys / 16;
    constexpr unsigned VALUES = Sm::attn_values / 16;
    const unsigned tile       = ctx.tileId;
    const unsigned k_off_t    = tile * 64;
    if constexpr (Config::CacheHmfp) {
        const uint64_t kg = k_base + (uint64_t(h_kv_g) * A::CTX_LEN + k0 + k_off_t) * 128;
        LoadCmd<LinearDma<64 * 128>>::issue(ctx, kg, KEYS, done::KEYS);
    } else {
        const uint64_t kg = k_base + (uint64_t(h_kv_g) * A::CTX_LEN + k0 + k_off_t) * 256;
        LoadCmd<LinearDma<64 * 256>>::issue(ctx, kg, K_RAW, done::KEYS);
    }
    if (tile < 2) {
        if constexpr (Config::CacheHmfp) {
            const uint64_t vg = v_base + (uint64_t(h_kv_g) * A::CTX_LEN + k0) * 128 + tile * 64;
            using VLoad       = LocalDma<{.rows = 256, .row_bytes = 64, .pitch_bytes = 128}>;
            LoadCmd<VLoad>::issue(ctx, vg, VALUES, done::VALUES);
        } else {
            const uint64_t vg = v_base + (uint64_t(h_kv_g) * A::CTX_LEN + k0) * 256 + tile * 128;
            using VLoad       = LocalDma<{.rows = 256, .row_bytes = 128, .pitch_bytes = 256}>;
            LoadCmd<VLoad>::issue(ctx, vg, V_RAW, done::VALUES);
        }
    }
}

template<typename Config>
TK_DEVICE inline void d128_finish_full_kv_prep(Context &ctx) {
    using namespace cmd;
    using Sm                   = typename Config::Sm;
    constexpr unsigned K_RAW   = Sm::attn_key_raw / 16;
    constexpr unsigned V_RAW   = Sm::attn_val_raw / 16;
    constexpr unsigned KEYS    = Sm::attn_keys / 16;
    constexpr unsigned K_TRANS = Sm::attn_keys_t / 16;
    constexpr unsigned K_LANES = Sm::attn_k_lanes / 16;
    constexpr unsigned VALUES  = Sm::attn_values / 16;
    constexpr unsigned V_LANES = Sm::attn_v_lanes / 16;
    const unsigned tile        = ctx.tileId;

    sync::wait(done::KEYS);
    if constexpr (!Config::CacheHmfp) {
        vector::issueSplit<0>(VectorCmd::Pack,
                              VectorCmd::Packed | VectorCmd::Sync | VectorCmd::addresses(K_RAW, KEYS) | done::KEYS,
                              linearLayout(64 * 8), linearLayout(64 * 16), VectorCmd::buffers(K_RAW, KEYS));
        sync::wait(done::KEYS);
    }
    transpose_keys_groups<8, 2>(KEYS, K_TRANS);
    d256_split_lanes<Config>(ctx, K_TRANS, K_LANES, done::KEY_LANES);
    if (tile < 2) {
        sync::wait(done::VALUES);
        if constexpr (!Config::CacheHmfp) {
            for (unsigned n = 0; n < 4; ++n) {
                pack_value_group<Config>(V_RAW + n * 512, VALUES + n * 256);
            }
        }
        d256_split_lanes<Config>(ctx, VALUES, V_LANES, done::VAL_LANES);
        sync::wait(done::VAL_LANES);
    }
    sync::wait(done::KEY_LANES);
}

template<unsigned LaneWords>
TK_DEVICE inline void d128_split_lanes_seg(Context &ctx, unsigned src, unsigned dst, unsigned rows, unsigned signal) {
    using namespace cmd;
    constexpr auto strides = TensorStrides<LaneWords, 2, Consecutive::Channels>::bits;
    const auto output      = tensor_layout(tensor_shape(rows, 2, 2, 8, 12), strides);
    const auto input       = VectorLayout<1, 1, 4, 4, 0, Consecutive::Channels, 8>::with_width(rows);
    dma::stageWeight(ctx, Copy::addresses(src, dst) | Copy::C16x16 | Copy::Local | signal, output, input,
                     Copy::buffers(src, dst));
}

template<typename Config>
TK_DEVICE inline void d128_load_and_prep_kv_seg(Context &ctx, uint64_t k_base, uint64_t v_base, unsigned h_kv_g,
                                                unsigned seg_start, unsigned seg_len, unsigned blocks,
                                                unsigned kv_valid_total) {
    using namespace cmd;
    using A                    = AttnGeom<Config>;
    using Sm                   = typename Config::Sm;
    constexpr unsigned K_RAW   = Sm::attn_key_raw / 16;
    constexpr unsigned V_RAW   = Sm::attn_val_raw / 16;
    constexpr unsigned KEYS    = Sm::attn_keys / 16;
    constexpr unsigned K_TRANS = Sm::attn_keys_t / 16;
    constexpr unsigned K_LANES = Sm::attn_k_lanes / 16;
    constexpr unsigned VALUES  = Sm::attn_values / 16;
    constexpr unsigned V_LANES = Sm::attn_v_lanes / 16;
    const unsigned tile        = ctx.tileId;
    const unsigned pv_len      = blocks * 256;

    // 1. Overlap V GM load with K load/transpose/split when CacheHmfp.
    bool v_issued = false;
    if constexpr (Config::CacheHmfp) {
        if (tile < 2) {
            const unsigned load_g = (seg_len + 63) / 64 * 64;
            if (load_g < pv_len) {
                VectorCmd::clear_bytes<0>(VALUES + load_g * 4, linearLayout((pv_len - load_g) * 4), done::VALUES);
                sync::wait(done::VALUES);
            }
            if (load_g > 0) {
                const uint64_t vg = v_base + (uint64_t(h_kv_g) * A::CTX_LEN + seg_start) * 128 + tile * 64;
                if (load_g == 1024) {
                    using VLoad = LocalDma<{.rows = 1024, .row_bytes = 64, .pitch_bytes = 128}>;
                    LoadCmd<VLoad>::issue(ctx, vg, VALUES, done::VALUES);
                } else {
                    const auto lay = VectorLayout<1, 1, 4, 4, 0, Consecutive::Channels, 8>::with_width(load_g);
                    dma::loadLocal(ctx, vg, VALUES, lay, gm_rows(load_g, 128), done::VALUES, gmExtent(64));
                }
                v_issued = true;
            }
        }
    }

    // 2. K: prepare each 256-key block into K_LANES + b * 512 (half stride = A::SEG_LANE_W).
    bool k_pipelined = false;
    if constexpr (Config::CacheHmfp) {
        if (blocks > 1 && seg_len == blocks * 256) {
            const uint64_t kg0 = k_base + (uint64_t(h_kv_g) * A::CTX_LEN + seg_start + tile * 64) * 128;
            LoadCmd<LinearDma<64 * 128>>::issue(ctx, kg0, KEYS, done::KEYS);
            for (unsigned b = 0; b < blocks; ++b) {
                sync::wait(done::KEYS);
                transpose_keys_groups<8, 2>(KEYS, K_TRANS);
                d128_split_lanes_seg<A::SEG_LANE_W>(ctx, K_TRANS, K_LANES + b * 512, 256, done::KEY_LANES);
                if (b + 1 < blocks) {
                    const uint64_t kg_next =
                        k_base + (uint64_t(h_kv_g) * A::CTX_LEN + seg_start + (b + 1) * 256 + tile * 64) * 128;
                    LoadCmd<LinearDma<64 * 128>>::issue(ctx, kg_next, KEYS, done::KEYS);
                }
                sync::wait(done::KEY_LANES);
            }
            k_pipelined = true;
        }
    }
    if (!k_pipelined) {
        for (unsigned b = 0; b < blocks; ++b) {
            const unsigned k0        = seg_start + b * 256;
            const unsigned valid_k   = (k0 < kv_valid_total) ? (kv_valid_total - k0) : 0;
            const unsigned load_rows = valid_k < 256 ? valid_k : 256;
            const unsigned k_off_t   = tile * 64;
            if (k_off_t + 64 > load_rows) {
                VectorCmd::clear_bytes<0>(KEYS, linearLayout(64 * 8), done::KEYS);
                sync::wait(done::KEYS);
            }
            if (k_off_t < load_rows) {
                const unsigned kr = (load_rows - k_off_t < 64) ? (load_rows - k_off_t) : 64;
                if constexpr (Config::CacheHmfp) {
                    const uint64_t kg = k_base + (uint64_t(h_kv_g) * A::CTX_LEN + k0 + k_off_t) * 128;
                    if (kr == 64) {
                        LoadCmd<LinearDma<64 * 128>>::issue(ctx, kg, KEYS, done::KEYS);
                    } else {
                        dma::loadLocal(ctx, kg, KEYS, linearLayout(kr * 8), gm_rows(kr, 128), done::KEYS,
                                       gmExtent(128));
                    }
                    sync::wait(done::KEYS);
                } else {
                    const uint64_t kg = k_base + (uint64_t(h_kv_g) * A::CTX_LEN + k0 + k_off_t) * 256;
                    if (kr == 64) {
                        LoadCmd<LinearDma<64 * 256>>::issue(ctx, kg, K_RAW, done::KEYS);
                    } else {
                        dma::loadLocal(ctx, kg, K_RAW, linearLayout(kr * 16), gm_rows(kr, 256), done::KEYS,
                                       gmExtent(256));
                    }
                    sync::wait(done::KEYS);
                    vector::issueSplit<0>(VectorCmd::Pack,
                                          VectorCmd::Packed | VectorCmd::Sync | VectorCmd::addresses(K_RAW, KEYS) |
                                              done::KEYS,
                                          linearLayout(kr * 8), linearLayout(kr * 16), VectorCmd::buffers(K_RAW, KEYS));
                    sync::wait(done::KEYS);
                }
            }
            transpose_keys_groups<8, 2>(KEYS, K_TRANS);
            d128_split_lanes_seg<A::SEG_LANE_W>(ctx, K_TRANS, K_LANES + b * 512, 256, done::KEY_LANES);
            sync::wait(done::KEY_LANES);
        }
    }

    // 3. V: tiles 0..1 own channels [0..63] and [64..127] (tiles 2..3 V_LANES zeroed once).
    if (tile < 2) {
        if constexpr (Config::CacheHmfp) {
            if (v_issued) {
                sync::wait(done::VALUES);
            }
        } else {
            for (unsigned b = 0; b < blocks; ++b) {
                const unsigned k0        = seg_start + b * 256;
                const unsigned valid_k   = (k0 < kv_valid_total) ? (kv_valid_total - k0) : 0;
                const unsigned load_rows = valid_k < 256 ? valid_k : 256;
                if (load_rows < 256) {
                    VectorCmd::clear_bytes<0>(V_RAW, linearLayout(256 * 8), done::VALUES);
                    sync::wait(done::VALUES);
                }
                if (load_rows > 0) {
                    const uint64_t vg = v_base + (uint64_t(h_kv_g) * A::CTX_LEN + k0) * 256 + tile * 128;
                    if (load_rows == 256) {
                        using VLoad = LocalDma<{.rows = 256, .row_bytes = 128, .pitch_bytes = 256}>;
                        LoadCmd<VLoad>::issue(ctx, vg, V_RAW, done::VALUES);
                    } else {
                        const auto lay = VectorLayout<1, 1, 8, 8, 0, Consecutive::Channels, 8>::with_width(load_rows);
                        dma::loadLocal(ctx, vg, V_RAW, lay, gm_rows(load_rows, 256), done::VALUES, gmExtent(128));
                    }
                    sync::wait(done::VALUES);
                }
                for (unsigned n = 0; n < 4; ++n) {
                    pack_value_group<Config>(V_RAW + n * 512, VALUES + b * 1024 + n * 256);
                }
            }
        }
        d128_split_lanes_seg<A::SEG_LANE_W>(ctx, VALUES, V_LANES, pv_len, done::VAL_LANES);
        sync::wait(done::VAL_LANES);
    }
}

template<typename Config>
TK_DEVICE inline void load_k_wb_block(Context &ctx, unsigned b, bool do_fence = true) {
    using A                    = AttnGeom<Config>;
    constexpr unsigned K_LANES = Config::Sm::attn_k_lanes / 16;
    const unsigned tile        = ctx.tileId;
#pragma unroll
    for (unsigned half = 0; half < 2; ++half) {
        const unsigned src = K_LANES + b * 512 + half * A::SEG_LANE_W;
        const unsigned sig = done::WEIGHT + tile * 4 + half * 2;
        broadcast_kv_wb(ctx, half, src, 0, 192, 2, sig, 0);
        broadcast_kv_wb(ctx, half, src + 384, 2, 64, 2, sig + 1, 0);
    }
    wait_kv_broadcast(tile);
    if (do_fence) {
        fence4(ctx);
    }
}

template<typename Config>
TK_DEVICE inline void load_v_wb_seg(Context &ctx, unsigned pv_len) {
    using A                    = AttnGeom<Config>;
    constexpr unsigned V_LANES = Config::Sm::attn_v_lanes / 16;
    const unsigned tile        = ctx.tileId;
    const unsigned chunks      = (pv_len + 191) / 192;
    const bool local           = chunks > 3;
    for (unsigned c = 0; c < chunks; ++c) {
        const unsigned remaining = pv_len - c * 192;
        const unsigned count     = remaining < 192 ? remaining : 192;
        for (unsigned half = 0; half < 2; ++half) {
            const unsigned src = V_LANES + c * 384 + half * A::SEG_LANE_W;
            if (local) {
                const unsigned lane = 2 * half + (c & 1U);
                load_wb_bank<0>(ctx, lane, src, ((c / 2) * 2) % 3, count, 2, done::WEIGHT + 2 * c + half, 1);
            } else {
                const unsigned signal = done::WEIGHT + (tile * 2 + half) * chunks + c;
                broadcast_kv_wb(ctx, half, src, (c * 2) % 3, count, 2, signal, 1);
            }
        }
    }
    if (local) {
        for (unsigned i = 0; i < chunks * 2; ++i) {
            sync::wait(done::WEIGHT + i);
        }
    } else {
        wait_kv_broadcast_chunks(tile, chunks);
    }
    fence4(ctx);
}

template<typename Config>
TK_DEVICE inline void issue_qk_te_seg(Context &ctx, unsigned q_pack_w, unsigned scores_w, unsigned b, unsigned blocks) {
    using namespace cmd;
    using A                 = AttnGeom<Config>;
    constexpr unsigned BITS = channel_bits_for_width(A::Q_ROWS <= 256 ? A::Q_ROWS : 256);
    const uint64_t qk_shape = TensorShape<4, 1, 1, BITS>::with_width(A::Q_ROWS);
    const uint64_t q_stride = TensorStrides<0, 4>::bits;
    const uint64_t s_stride = tensor_strides(0, blocks * 8, Consecutive::Height);
    auto command            = TensorCmd::encode<16, TensorInput::C64C, TensorOutput::C32x16>(
        qk_shape, {q_pack_w, q_stride}, {scores_w + b * 8, s_stride}, {0, 0}, false, 0);
    fence4(ctx);
    const auto target = Target::from(ctx);
    command.layout |= TensorCmd::mapping(target.auto_map(false));
    TensorCmd::issue(command.control, command.feature, command.layout, command.shape, command.residual,
                     command.buffers);
}

template<typename Config>
TK_DEVICE inline void issue_pv_te_seg(Context &ctx, unsigned pv_dst, unsigned blocks) {
    using namespace cmd;
    using A                  = AttnGeom<Config>;
    constexpr unsigned P_COL = Config::Sm::attn_p_cols / 16;
    constexpr unsigned BITS  = channel_bits_for_width(A::Q_ROWS <= 256 ? A::Q_ROWS : 256);
    const uint64_t pv_shape  = tensor_shape(blocks * 4, A::Q_ROWS, 1, BITS, 4);
    const uint64_t p_stride  = tensor_strides(0, blocks * 4, Consecutive::Height);
    const uint64_t s_stride  = TensorStrides<0, 8>::bits;
    auto command             = TensorCmd::encode<16, TensorInput::C64C, TensorOutput::C32x16>(
        pv_shape, {P_COL, p_stride}, {pv_dst, s_stride}, {0, 0}, false, 1);
    fence4(ctx);
    const auto target = Target::from(ctx);
    command.layout |= TensorCmd::mapping(target.auto_map(false));
    TensorCmd::issue(command.control, command.feature, command.layout, command.shape, command.residual,
                     command.buffers);
}

template<typename Config>
TK_DEVICE inline void exchange_scores_to_rows_seg(Context &ctx, unsigned scores_w, unsigned blocks,
                                                  bool do_fence = true) {
    using namespace cmd;
    using A               = AttnGeom<Config>;
    constexpr unsigned RW = Config::Sm::attn_rows / 16;
    const unsigned tile   = ctx.tileId;
    const auto ex_shape   = tensor_shape(2 * blocks, A::PER_TILE, 4, 8);
    const auto ex_in      = tensor_layout(ex_shape, tensor_strides(blocks * 8, 4, Consecutive::Channels));
    const auto ex_out     = tensor_layout(ex_shape, tensor_strides(blocks * 32, 16, Consecutive::Channels));
    for (unsigned head = 0; head < 4; ++head) {
        const auto target  = physical_mask(TileMask{1u << head}, tile, ctx.corePhyId);
        const unsigned src = scores_w + head * (blocks * 8 * A::PER_TILE);
        const unsigned dst = RW + tile * 4;
        const auto ctrl =
            Copy::addresses(src, dst) | (tile == head ? Copy::Local : Copy::Remote) | (done::EXCHANGE + tile);
        dma::issueCopy(Copy::route(target, 1ULL << ctx.chipId), ctrl, ex_out, ex_in, Copy::buffers(src, dst));
    }
    sync::waitAll<done::EXCHANGE, 4>();
    if (do_fence) {
        fence4(ctx);
    }
}

template<unsigned Rows>
TK_DEVICE_INLINE void scale_rows_broadcast_vp4_seg(uint64_t op, unsigned lhs, unsigned scalar_base, unsigned out,
                                                   unsigned blocks) {
    using namespace cmd;
    static_assert(Rows % 4 == 0);
    const unsigned cols_w = blocks * 32;
    const auto width_lay  = linearLayout(cols_w);
    for (unsigned r = 0; r < Rows; r += 4) {
        const bool last = (r + 4 >= Rows);
        auto issue_vp   = [&]<unsigned VP>(std::integral_constant<unsigned, VP>) {
            const unsigned rr = r + VP;
            VectorCmd::binary<VP>(op | VectorCmd::BroadcastScalar, lhs + rr * cols_w, scalar_base + rr * 4,
                                  out + rr * cols_w, width_lay, width_lay, VectorCmd::FP16,
                                  last ? (VectorCmd::Sync | (done::ROW0 + VP)) : 0);
        };
        issue_vp(std::integral_constant<unsigned, 0>{});
        issue_vp(std::integral_constant<unsigned, 1>{});
        issue_vp(std::integral_constant<unsigned, 2>{});
        issue_vp(std::integral_constant<unsigned, 3>{});
    }
    sync::waitAll<done::ROW0, 4>();
}

template<typename Config>
TK_DEVICE inline void exchange_probs_seg(Context &ctx, unsigned blocks) {
    using namespace cmd;
    using A                   = AttnGeom<Config>;
    using Sm                  = typename Config::Sm;
    constexpr unsigned P_ROWS = Sm::attn_p_rows / 16;
    constexpr unsigned P_COLS = Sm::attn_p_cols / 16;
    const unsigned tile       = ctx.tileId;
    const auto p_shape        = tensor_shape(blocks, A::PER_TILE, 4, 8);
    const auto p_in           = tensor_layout(p_shape, tensor_strides(blocks * 16, 16, Consecutive::Channels));
    const auto p_out          = tensor_layout(p_shape, tensor_strides(blocks * 4, 4, Consecutive::Channels));
    for (unsigned head = 0; head < 4; ++head) {
        const auto target = physical_mask(TileMask{1u << head}, tile, ctx.corePhyId);
        const unsigned s  = P_ROWS + head * 4;
        const unsigned d  = P_COLS + tile * (blocks * 4 * A::PER_TILE);
        const auto ctrl =
            Copy::addresses(s, d) | (tile == head ? Copy::Local : Copy::Remote) | (done::EXCHANGE + tile);
        dma::issueCopy(Copy::route(target, 1ULL << ctx.chipId), ctrl, p_out, p_in, Copy::buffers(s, d));
    }
    sync::waitAll<done::EXCHANGE, 4>();
    fence4(ctx);
}

template<typename Config>
TK_DEVICE inline void softmax_to_prows_seg(Context &ctx, unsigned q0, unsigned seg_start, unsigned blocks, bool second,
                                           unsigned valid, unsigned fmax_w, unsigned fsum_w) {
    using namespace cmd;
    using A                   = AttnGeom<Config>;
    using Sm                  = typename Config::Sm;
    constexpr unsigned ROWS   = Sm::attn_rows / 16;
    constexpr unsigned PROBS  = Sm::attn_probs / 16;
    constexpr unsigned P_ROWS = Sm::attn_p_rows / 16;
    constexpr unsigned N_MAX  = Sm::attn_nmax / 16;
    constexpr unsigned MAX_W  = Sm::attn_max / 16;
    constexpr unsigned EXP_D  = Sm::attn_expd / 16;
    constexpr unsigned N_SUM  = Sm::attn_nsum / 16;
    constexpr unsigned S_SUM  = Sm::attn_ssum / 16;
    constexpr unsigned TOT_W  = Sm::attn_tot / 16;
    constexpr unsigned INV_W  = Sm::attn_inv / 16;
    constexpr unsigned FAC_W  = Sm::attn_fac / 16;
    constexpr unsigned CMP_W  = Sm::attn_cmp / 16;
    constexpr auto SCALAR     = linearLayout(4);
    constexpr auto RED_L      = linearLayout(A::PER_TILE * 4);
    const unsigned tile       = ctx.tileId;
    const unsigned rv         = ctx.hartId % 4;
    const unsigned pv_len     = blocks * 256;
    const unsigned row_w      = blocks * 32;
    const auto width_lay      = linearLayout(row_w);

    // 1. Deterministic causal mask over [0..pv_len) (skips entire Segment 0 when strictly causal!).
    if (seg_start + pv_len - 1 > valid + q0) {
        if (rv == 0) {
            device::barrier::rvWaitForAllCmd(ctx);
        }
        device::barrierForRVsInThisTile(ctx);
        for (unsigned r = rv; r < A::PER_TILE; r += 4) {
            const unsigned row_id = tile * A::PER_TILE + r;
            const unsigned q_rel  = row_id < A::REAL_Q_ROWS ? (row_id % A::Q_TILE) : 0;
            const unsigned abs_q  = valid + q0 + q_rel;
            if (seg_start + pv_len - 1 > abs_q) {
                const unsigned hi_start = (abs_q + 1 > seg_start) ? (abs_q + 1 - seg_start) : 0;
                fill_mask_fp16(uint64_t(ROWS + r * row_w) * 16, hi_start, pv_len);
            }
        }
        device::barrier::rvWaitForRvvDone(ctx);
        device::barrierForRVsInThisTile(ctx);
    }

    if (rv != 0) {
        return;
    }

    // 2. Online softmax max reduction (no duplicate_rv0 / rvWaitForAllCmd drain!).
    const unsigned cur_max = second ? N_MAX : fmax_w;
    for (unsigned r = 0; r < A::PER_TILE; r += 4) {
        const bool last = (r + 4 >= A::PER_TILE);
        auto red_max    = [&]<unsigned VP>(std::integral_constant<unsigned, VP>) {
            const unsigned s = ROWS + (r + VP) * row_w;
            const unsigned d = cur_max + (r + VP) * 4;
            const auto ctrl =
                VectorCmd::Input | VectorCmd::addresses(s, d) | (last ? (VectorCmd::Sync | (done::ROW0 + VP)) : 0);
            vector::issueSplit<VP>(VectorCmd::whole_row_max(32), ctrl, width_lay, VectorCmd::buffers(s, d), 0);
        };
        red_max(std::integral_constant<unsigned, 0>{});
        red_max(std::integral_constant<unsigned, 1>{});
        red_max(std::integral_constant<unsigned, 2>{});
        red_max(std::integral_constant<unsigned, 3>{});
    }
    sync::waitAll<done::ROW0, 4>();

    // 3. Sub + Exp using 4-VP 1D BroadcastScalar (zero RVV).
    const unsigned use_max = second ? MAX_W : fmax_w;
    if (second) {
        VectorCmd::binary<0>(VectorCmd::CompareMax, fmax_w, N_MAX, CMP_W, RED_L, RED_L, VectorCmd::Compare);
        vector::issueSplit<0>(VectorCmd::Convert, VectorCmd::MaskToFp16 | VectorCmd::addresses(CMP_W, CMP_W), RED_L,
                              RED_L, VectorCmd::buffers(CMP_W, CMP_W));
        VectorCmd::binary<0>(VectorCmd::Mul, fmax_w, CMP_W, MAX_W, RED_L, RED_L);
        vector::issueSplit<0>(VectorCmd::OneMinus, VectorCmd::FP16 | VectorCmd::addresses(CMP_W, CMP_W), RED_L, RED_L,
                              VectorCmd::buffers(CMP_W, CMP_W));
        VectorCmd::binary<0>(VectorCmd::Mul, N_MAX, CMP_W, CMP_W, RED_L, RED_L);
        VectorCmd::binary<0>(VectorCmd::Add, MAX_W, CMP_W, MAX_W, RED_L, RED_L);
        VectorCmd::binary<0>(VectorCmd::Sub, fmax_w, MAX_W, EXP_D, RED_L, RED_L, VectorCmd::FP16,
                             VectorCmd::Sync | done::RESULT);
        sync::wait(done::RESULT);
        nl::applyInPlace(EXP_D, A::PER_TILE, done::RESULT);
        sync::wait(done::RESULT);
        VectorCmd::binary<0>(VectorCmd::Mul, fsum_w, EXP_D, S_SUM, RED_L, RED_L);
    }
    scale_rows_broadcast_vp4_seg<A::PER_TILE>(VectorCmd::Sub, ROWS, use_max, ROWS, blocks);
    nl::applyInPlace(ROWS, A::PER_TILE * blocks * 8, done::RESULT);
    sync::wait(done::RESULT);

    // 4. Sum + Reciprocal + FAC (no duplicate_rv0 / rvWaitForAllCmd drain!).
    const unsigned cur_sum = second ? N_SUM : fsum_w;
    for (unsigned r = 0; r < A::PER_TILE; r += 4) {
        const bool last = (r + 4 >= A::PER_TILE);
        auto red_sum    = [&]<unsigned VP>(std::integral_constant<unsigned, VP>) {
            const unsigned s = ROWS + (r + VP) * row_w;
            const unsigned d = cur_sum + (r + VP) * 4;
            const auto ctrl =
                VectorCmd::FP16 | VectorCmd::addresses(s, d) | (last ? (VectorCmd::Sync | (done::ROW0 + VP)) : 0);
            vector::issue<VP>(VectorCmd::whole_row_sum(32), ctrl, SCALAR, width_lay, VectorCmd::buffers(s, d));
        };
        red_sum(std::integral_constant<unsigned, 0>{});
        red_sum(std::integral_constant<unsigned, 1>{});
        red_sum(std::integral_constant<unsigned, 2>{});
        red_sum(std::integral_constant<unsigned, 3>{});
    }
    sync::waitAll<done::ROW0, 4>();
    if (second) {
        VectorCmd::binary<0>(VectorCmd::Add, N_SUM, S_SUM, TOT_W, RED_L, RED_L);
    }
    const unsigned sum_src = second ? TOT_W : fsum_w;
    vector::issueSplit<0>(VectorCmd::Reciprocal,
                          VectorCmd::FP16 | VectorCmd::addresses(sum_src, INV_W) | VectorCmd::Sync | done::RESULT,
                          RED_L, RED_L, VectorCmd::buffers(sum_src, INV_W));
    sync::wait(done::RESULT);
    if (second) {
        VectorCmd::binary<0>(VectorCmd::Mul, fsum_w, INV_W, FAC_W, RED_L, RED_L);
        VectorCmd::binary<0>(VectorCmd::Mul, FAC_W, EXP_D, FAC_W, RED_L, RED_L, VectorCmd::FP16,
                             VectorCmd::Sync | done::RESULT);
        sync::wait(done::RESULT);
    }

    // 5. Mul + 4-VP Pack + AddZero into P_ROWS (disjoint from P_COLS and PV_W!).
    scale_rows_broadcast_vp4_seg<A::PER_TILE>(VectorCmd::Mul, ROWS, INV_W, PROBS, blocks);
    constexpr unsigned BATCH = A::PER_TILE / 4;
    const unsigned in_count  = BATCH * blocks * 32;
    const unsigned out_count = BATCH * blocks * 16;
    auto pack_g              = [&]<unsigned VP>(std::integral_constant<unsigned, VP>) {
        const unsigned src = PROBS + VP * in_count;
        const unsigned dst = P_ROWS + VP * out_count;
        vector::issueSplit<VP>(VectorCmd::pack_channels(64),
                               VectorCmd::Packed | VectorCmd::addresses(src, dst) | VectorCmd::Sync | (done::ROW0 + VP),
                               linearLayout(out_count), linearLayout(in_count), VectorCmd::buffers(src, dst));
    };
    pack_g(std::integral_constant<unsigned, 0>{});
    pack_g(std::integral_constant<unsigned, 1>{});
    pack_g(std::integral_constant<unsigned, 2>{});
    pack_g(std::integral_constant<unsigned, 3>{});
    sync::waitAll<done::ROW0, 4>();
    vector::issueSplit<0>(VectorCmd::AddZero,
                          VectorCmd::Select | VectorCmd::addresses(P_ROWS, P_ROWS) | VectorCmd::Sync | done::RESULT,
                          SCALAR, SCALAR, VectorCmd::buffers(P_ROWS, P_ROWS));
    sync::wait(done::RESULT);
    if (second) {
        mg::sm_copy(ctx, tile, done::RESULT, MAX_W, fmax_w, RED_L, RED_L, 0);
        sync::wait(done::RESULT);
        mg::sm_copy(ctx, tile, done::RESULT, TOT_W, fsum_w, RED_L, RED_L, 0);
        sync::wait(done::RESULT);
    }
}

template<typename Config>
TK_DEVICE inline void run_attn_d128_seg1024(Context &ctx, uint64_t k_cache, uint64_t v_cache, unsigned valid, unsigned current) {
    using namespace cmd;
    using A                    = AttnGeom<Config>;
    using Sm                   = typename Config::Sm;
    constexpr unsigned NUM_QT  = A::ROWS / A::Q_TILE;
    constexpr unsigned K_TRANS = Sm::attn_keys_t / 16;
    constexpr unsigned V_LANES = Sm::attn_v_lanes / 16;
    constexpr unsigned SCORES0 = Sm::attn_scores / 16;
    constexpr unsigned SCORES1 = Sm::attn_scores1 / 16;
    constexpr unsigned SCORES2 = Sm::attn_scores2 / 16;
    constexpr unsigned SCORES3 = Sm::attn_scores3 / 16;
    constexpr unsigned PV_W    = Sm::attn_pv_out / 16;
    constexpr unsigned SEG_LEN = A::SEG_BLOCKS * 256;
    const unsigned score_w[4]  = {SCORES0, SCORES1, SCORES2, SCORES3};
    const unsigned total_valid = valid + current;
    const unsigned rv          = ctx.hartId % 4;

    if (rv == 0) {
        clear_attn_bias<Config>(ctx);
        // Zero upper-half K_TRANS [128..255] on all tiles and V_LANES on tiles 2..3 once for the entire call.
        VectorCmd::clear_bytes<0>(K_TRANS + 512, linearLayout(512), done::KEYS);
        if (ctx.tileId >= 2) {
            VectorCmd::clear_bytes<1>(V_LANES, linearLayout(2 * A::SEG_LANE_W), done::VALUES);
            sync::wait(done::VALUES);
        }
        sync::wait(done::KEYS);
    }

    for (unsigned h_loc = 0; h_loc < A::CORE_HKV; ++h_loc) {
        const unsigned h_kv_g = ctx.coreId * A::CORE_HKV + h_loc;
        if (rv == 0) {
            for (unsigned qt = 0; qt < NUM_QT; ++qt) {
                d128_pack_q_from_sm<Config>(ctx, h_loc, qt * A::Q_TILE, qt_pack_word<Config>(qt));
            }
        }
        bool seen_qt[NUM_QT] = {};
        for (unsigned seg_start = 0; seg_start < total_valid; seg_start += SEG_LEN) {
            const unsigned seg_len = (total_valid - seg_start < SEG_LEN) ? (total_valid - seg_start) : SEG_LEN;
            const unsigned blocks  = (seg_len + 255) / 256;
            const unsigned pv_len  = blocks * 256;
            unsigned active_qts[NUM_QT];
            unsigned n_act = 0;
            for (unsigned qt = 0; qt < NUM_QT; ++qt) {
                const unsigned q0 = qt * A::Q_TILE;
                if (seg_start <= valid + q0 + A::Q_TILE - 1) {
                    active_qts[n_act++] = qt;
                }
            }
            if (n_act == 0) {
                continue;
            }
            if (rv == 0) {
                d128_load_and_prep_kv_seg<Config>(ctx, k_cache, v_cache, h_kv_g, seg_start, seg_len, blocks,
                                                  total_valid);
            }
            for (unsigned qb = 0; qb < n_act; qb += 4) {
                const unsigned batch_n = (n_act - qb < 4) ? (n_act - qb) : 4;
                // 4-score-buffer K-outer loop: load each K block WB ONCE across up to 4 Q-tiles (no WB contention!).
                if (rv == 0) {
                    for (unsigned b = 0; b < blocks; ++b) {
                        load_k_wb_block<Config>(ctx, b, false);
                        for (unsigned j = 0; j < batch_n; ++j) {
                            issue_qk_te_seg<Config>(ctx, qt_pack_word<Config>(active_qts[qb + j]), score_w[j], b,
                                                    blocks);
                            wait_te<Config>(ctx);
                        }
                    }
                    if (qb == 0) {
                        load_v_wb_seg<Config>(ctx, pv_len);
                    }
                    exchange_scores_to_rows_seg<Config>(ctx, score_w[0], blocks, true);
                }
                {
                    const unsigned qt0 = active_qts[qb];
                    softmax_to_prows_seg<Config>(ctx, qt0 * A::Q_TILE, seg_start, blocks, seen_qt[qt0], valid,
                                                 qt_fmax_word<Config>(qt0), qt_fsum_word<Config>(qt0));
                    if (rv == 0) {
                        exchange_probs_seg<Config>(ctx, blocks);
                    }
                }
                for (unsigned j = 0; j < batch_n; ++j) {
                    const unsigned qt      = active_qts[qb + j];
                    const bool has_next    = (j + 1 < batch_n);
                    const unsigned next_qt = has_next ? active_qts[qb + j + 1] : 0;
                    const unsigned next_q0 = next_qt * A::Q_TILE;
                    const bool next_mask   = has_next && (seg_start + pv_len - 1 > valid + next_q0);
                    const bool overlap_nxt = has_next && !next_mask && !seen_qt[next_qt];
                    if (rv == 0) {
                        if (seen_qt[qt]) {
                            prepare_fac_broadcast<Config>(ctx);
                        }
                        issue_pv_te_seg<Config>(ctx, seen_qt[qt] ? PV_W : qt_out_word<Config>(qt), blocks);
                        if (seen_qt[qt]) {
                            rescale_out_tile<Config>(qt_out_word<Config>(qt));
                        }
                        if (overlap_nxt) {
                            exchange_scores_to_rows_seg<Config>(ctx, score_w[j + 1], blocks, false);
                            softmax_to_prows_seg<Config>(ctx, next_q0, seg_start, blocks, false, valid,
                                                         qt_fmax_word<Config>(next_qt), qt_fsum_word<Config>(next_qt));
                        }
                        wait_te<Config>(ctx);
                        if (seen_qt[qt]) {
                            add_pv_to_out<Config>(qt_out_word<Config>(qt));
                        }
                        if (has_next && !overlap_nxt) {
                            exchange_scores_to_rows_seg<Config>(ctx, score_w[j + 1], blocks, true);
                        }
                    }
                    if (has_next && !overlap_nxt) {
                        softmax_to_prows_seg<Config>(ctx, next_q0, seg_start, blocks, seen_qt[next_qt], valid,
                                                     qt_fmax_word<Config>(next_qt), qt_fsum_word<Config>(next_qt));
                    }
                    if (has_next && rv == 0) {
                        exchange_probs_seg<Config>(ctx, blocks);
                    }
                    seen_qt[qt] = true;
                }
            }
        }
        if (rv == 0) {
            for (unsigned qt = 0; qt < NUM_QT; ++qt) {
                d128_store_ctx_to_sm<Config>(ctx, h_loc, qt * A::Q_TILE, qt_out_word<Config>(qt));
            }
        }
    }
    device::barrierForRVsInThisTile(ctx);
}

template<typename Config>
TK_DEVICE inline void run_attn_d128(Context &ctx, uint64_t k_cache, uint64_t v_cache, unsigned valid, unsigned current) {
    if constexpr (AttnGeom<Config>::SEG_BLOCKS > 1) {
        run_attn_d128_seg1024<Config>(ctx, k_cache, v_cache, valid, current);
        return;
    }
    using namespace cmd;
    using A                    = AttnGeom<Config>;
    using Sm                   = typename Config::Sm;
    constexpr unsigned NUM_QT  = A::ROWS / A::Q_TILE;
    constexpr unsigned K_TRANS = Sm::attn_keys_t / 16;
    constexpr unsigned V_LANES = Sm::attn_v_lanes / 16;
    constexpr unsigned SCORES0 = Sm::attn_scores / 16;
    constexpr unsigned SCORES1 = Sm::attn_scores1 / 16;
    constexpr unsigned PV_W    = Sm::attn_pv_out / 16;
    const unsigned total_valid = valid + current;
    const unsigned k_blocks    = (total_valid + 255) / 256;
    const unsigned rv          = ctx.hartId % 4;

    if (rv == 0) {
        clear_attn_bias<Config>(ctx);
        // Zero upper-half K_TRANS [128..255] on all tiles and V_LANES on tiles 2..3 once for the entire call.
        VectorCmd::clear_bytes<0>(K_TRANS + 512, linearLayout(512), done::KEYS);
        if (ctx.tileId >= 2) {
            VectorCmd::clear_bytes<1>(V_LANES, linearLayout(1024), done::VALUES);
            sync::wait(done::VALUES);
        }
        sync::wait(done::KEYS);
    }

    for (unsigned h_loc = 0; h_loc < A::CORE_HKV; ++h_loc) {
        const unsigned h_kv_g = ctx.coreId * A::CORE_HKV + h_loc;
        if (rv == 0) {
            for (unsigned qt = 0; qt < NUM_QT; ++qt) {
                d128_pack_q_from_sm<Config>(ctx, h_loc, qt * A::Q_TILE, qt_pack_word<Config>(qt));
            }
        }
        bool seen_qt[NUM_QT] = {};
        for (unsigned kb = 0; kb < k_blocks; ++kb) {
            const unsigned k0 = kb * 256;
            unsigned active_qts[NUM_QT];
            unsigned n_act = 0;
            for (unsigned qt = 0; qt < NUM_QT; ++qt) {
                const unsigned q0 = qt * A::Q_TILE;
                if (k0 <= valid + q0 + A::Q_TILE - 1) {
                    active_qts[n_act++] = qt;
                }
            }
            if (n_act == 0) {
                continue;
            }
            if (rv == 0) {
                if (k0 + 256 <= total_valid) {
                    d128_issue_full_kv_gm_load<Config>(ctx, k_cache, v_cache, h_kv_g, k0);
                    d128_finish_full_kv_prep<Config>(ctx);
                } else {
                    d128_load_and_prep_kv<Config>(ctx, k_cache, v_cache, h_kv_g, k0, total_valid);
                }
                broadcast_kv_pair_wb<Config>(ctx);
                issue_qk_te<Config>(ctx, qt_pack_word<Config>(active_qts[0]), SCORES0);
                wait_te<Config>(ctx);
            }
            for (unsigned i = 0; i < n_act; ++i) {
                const unsigned qt     = active_qts[i];
                const unsigned q0     = qt * A::Q_TILE;
                const unsigned cur_sc = (i & 1U) ? SCORES1 : SCORES0;
                const unsigned nxt_sc = (i & 1U) ? SCORES0 : SCORES1;
                const bool has_next   = (i + 1 < n_act);
                if (rv == 0) {
                    exchange_scores_to_rows<Config>(ctx, cur_sc);
                }
                softmax_and_exchange_probs<Config, true>(ctx, q0, k0, seen_qt[qt], valid, qt_fmax_word<Config>(qt),
                                                         qt_fsum_word<Config>(qt), has_next,
                                                         has_next ? qt_pack_word<Config>(active_qts[i + 1]) : 0,
                                                         nxt_sc);
                if (seen_qt[qt]) {
                    prepare_fac_broadcast<Config>(ctx);
                }
                if (rv == 0) {
                    issue_pv_te<Config>(ctx, seen_qt[qt] ? PV_W : qt_out_word<Config>(qt));
                    if (seen_qt[qt]) {
                        rescale_out_tile<Config>(qt_out_word<Config>(qt));
                    }
                    wait_te<Config>(ctx);
                    if (seen_qt[qt]) {
                        add_pv_to_out<Config>(qt_out_word<Config>(qt));
                    }
                }
                seen_qt[qt] = true;
            }
        }
        if (rv == 0) {
            for (unsigned qt = 0; qt < NUM_QT; ++qt) {
                d128_store_ctx_to_sm<Config>(ctx, h_loc, qt * A::Q_TILE, qt_out_word<Config>(qt));
            }
        }
    }
    device::barrierForRVsInThisTile(ctx);
}

} // namespace tiiny::attn::fused_w4
