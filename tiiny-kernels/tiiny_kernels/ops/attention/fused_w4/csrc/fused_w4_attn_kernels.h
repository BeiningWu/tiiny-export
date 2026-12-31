#pragma once
// Unified C64C (K=4) FlashAttention compute phase for FusedW4AttentionOp.
// Supports both D=256 FP16 sliding-window/causal and D=128 FP16/G32E8 causal GQA.
// All buffers live strictly inside Sm::attn_* (disjoint from Sm::slot0..slot2 + scales).
#include "kv_cache.h"

namespace tiiny::attn::fused_w4 {

// ---------------------------------------------------------------------------
// Shared C64C (K=4) KV staging / transpose / pack helpers
// ---------------------------------------------------------------------------
template<typename Config>
TK_DEVICE inline void d256_split_lanes(Context &ctx, unsigned src, unsigned dst, unsigned signal) {
    using namespace cmd;
    using A                = AttnGeom<Config>;
    constexpr unsigned LW  = 256 * 2;
    constexpr auto strides = TensorStrides<LW, 2, Consecutive::Channels>::bits;
    const auto output      = tensor_layout(tensor_shape(A::K_TILE, 2, 2, 8, 12), strides);
    const auto input       = VectorLayout<1, 1, 4, 4, 0, Consecutive::Channels, 8>::with_width(A::K_TILE);
    dma::stageWeight(ctx, Copy::addresses(src, dst) | Copy::C16x16 | Copy::Local | signal, output, input,
                     Copy::buffers(src, dst));
}

template<unsigned RowWords, unsigned Groups>
TK_DEVICE inline void transpose_keys_groups(unsigned src, unsigned dst) {
    using namespace cmd;
    constexpr unsigned block_words = 4 * 256;
    const auto shape               = tensor_shape(1, 64, 4, 8, 8);
    const auto input               = tensor_layout(shape, TensorStrides<RowWords, block_words, Consecutive::Channels>::bits);
    const auto output              = tensor_layout(shape, TensorStrides<4, block_words, Consecutive::Channels>::bits);
    for (unsigned i = 0; i < Groups; ++i) {
        const unsigned s = src + i * 4;
        const unsigned d = dst + i * 256;
        dma::issueTranspose(Copy::Transpose, Copy::Local | Copy::addresses(s, d) | (done::TRANSPOSE + i), output, input,
                            0, 0, 0, Copy::buffers(s, d));
    }
    sync::waitAll<done::TRANSPOSE, Groups>();
}

template<typename Config>
TK_DEVICE inline void d256_project_te(Context &ctx, cmd::TensorCmd command) {
    fence4(ctx);
    const auto target = cmd::Target::from(ctx);
    command.layout |= cmd::TensorCmd::mapping(target.auto_map(false));
    cmd::TensorCmd::issue(command.control, command.feature, command.layout, command.shape, command.residual,
                          command.buffers);
    sync::wait(signals::kTensorDone);
    fence4(ctx);
}

// ---------------------------------------------------------------------------
// D=256 Q pack / context store with 128C <-> contiguous-64ch 4-tile shuffle
// 128C (D=256):    tile t holds (ch t, ch t+4)
// Native64 (D=256): tile 0=(0,1), 1=(2,3), 2=(4,5), 3=(6,7)
// ---------------------------------------------------------------------------
template<typename Config>
TK_DEVICE inline void d256_pack_q_from_sm(Context &ctx, unsigned h_local_kv, unsigned q0,
                                          unsigned q_pack_dst = Config::Sm::attn_q_pack / 16) {
    using namespace cmd;
    using A                    = AttnGeom<Config>;
    using Sm                   = typename Config::Sm;
    constexpr unsigned Q_SRC   = Sm::q_buf / 16;
    constexpr unsigned SC_TMP  = Sm::attn_scores / 16;
    constexpr unsigned ROW_TMP = Sm::attn_rows / 16;
    const unsigned tile        = ctx.tileId;

    // 1. Gather local Q rows [GROUP_SIZE, Q_TILE, 8 words] from Sm::q_buf (128C) into attn_scores.
    constexpr unsigned BITS = channel_bits_for_width(A::Q_TILE);
    const uint64_t src_lay  = VectorLayout<1, 1, 8, A::Q_ROW_W, 0, Consecutive::Channels, BITS>::with_width(A::Q_TILE);
    const uint64_t dst_lay  = VectorLayout<1, 1, 8, 8, 0, Consecutive::Channels, BITS>::with_width(A::Q_TILE);
    for (unsigned g = 0; g < A::GROUP_SIZE; ++g) {
        const unsigned h_q_loc = h_local_kv * A::GROUP_SIZE + g;
        const uint64_t src_w   = Q_SRC + size_t(q0) * A::Q_ROW_W + h_q_loc * 8;
        const uint64_t dst_w   = SC_TMP + g * A::Q_TILE * 8;
        mg::sm_copy(ctx, tile, done::QUERY, src_w, dst_w, dst_lay, src_lay, 0);
        sync::wait(done::QUERY);
    }
    fence4(ctx);

    // 2. 4-tile shuffle 128C -> Native64 into attn_rows (zero indicator collisions: 160 from even, 161 from odd).
    constexpr unsigned SBITS = channel_bits_for_width(A::REAL_Q_ROWS);
    const uint64_t h_lay     = VectorLayout<1, 1, 4, 8, 0, Consecutive::Channels, SBITS>::with_width(A::REAL_Q_ROWS);
    const unsigned sig       = done::KV_IO + (tile & 1U);
    const unsigned slot      = (tile & 1U) * 4;
    mg::sm_copy(ctx, tile / 2, sig, SC_TMP, ROW_TMP + slot, h_lay, h_lay, 0);
    mg::sm_copy(ctx, tile / 2 + 2, sig, SC_TMP + 4, ROW_TMP + slot, h_lay, h_lay, 0);
    sync::wait(done::KV_IO);
    sync::wait(done::KV_IO + 1);
    fence4(ctx);

    if constexpr (A::REAL_Q_ROWS < A::Q_ROWS) {
        VectorCmd::clear_bytes<0>(ROW_TMP + A::REAL_Q_ROWS * 8, linearLayout((A::Q_ROWS - A::REAL_Q_ROWS) * 8),
                                  done::RESULT);
        sync::wait(done::RESULT);
    }
    vector::issueSplit<0>(VectorCmd::Pack,
                          VectorCmd::Packed | VectorCmd::Sync | VectorCmd::addresses(ROW_TMP, q_pack_dst) | done::QUERY,
                          linearLayout(A::Q_ROWS * 4), linearLayout(A::Q_ROWS * 8),
                          VectorCmd::buffers(ROW_TMP, q_pack_dst));
    sync::wait(done::QUERY);
}

// Writes attention output [GROUP_SIZE, Q_TILE, 256] directly to Sm::q_buf (128C).
// TE C32x16 already emits OUT_W in 128C order (tile t holds ch [32t..32t+31] and [128+32t..159+32t]).
template<typename Config>
TK_DEVICE inline void d256_store_ctx_to_sm(Context &ctx, unsigned h_local_kv, unsigned q0,
                                           unsigned out_src = Config::Sm::attn_out_tile / 16) {
    using namespace cmd;
    using A                 = AttnGeom<Config>;
    using Sm                = typename Config::Sm;
    constexpr unsigned DST  = Sm::q_buf / 16;
    const unsigned tile     = ctx.tileId;
    constexpr unsigned BITS = channel_bits_for_width(A::Q_TILE);
    const uint64_t src_lay  = VectorLayout<1, 1, 8, 8, 0, Consecutive::Channels, BITS>::with_width(A::Q_TILE);
    const uint64_t dst_lay  = VectorLayout<1, 1, 8, A::Q_ROW_W, 0, Consecutive::Channels, BITS>::with_width(A::Q_TILE);
    for (unsigned g = 0; g < A::GROUP_SIZE; ++g) {
        const unsigned h_q_loc = h_local_kv * A::GROUP_SIZE + g;
        const uint64_t src_w   = out_src + g * A::Q_TILE * 8;
        const uint64_t dst_w   = DST + size_t(q0) * A::Q_ROW_W + h_q_loc * 8;
        mg::sm_copy(ctx, tile, done::KV_IO, src_w, dst_w, dst_lay, src_lay, 0);
        sync::wait(done::KV_IO);
    }
}

template<typename Config>
TK_DEVICE inline void d256_load_and_prep_kv(Context &ctx, uint64_t k_base, uint64_t v_base, unsigned h_kv_g,
                                            unsigned kv_start, unsigned k0, unsigned kv_valid_total) {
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

    const unsigned tile      = ctx.tileId;
    const unsigned abs_k0    = kv_start + k0;
    const unsigned valid_k   = (abs_k0 < kv_valid_total) ? (kv_valid_total - abs_k0) : 0;
    const unsigned load_rows = valid_k < A::K_TILE ? valid_k : A::K_TILE;

    if (load_rows < A::K_TILE) {
        VectorCmd::clear_bytes<0>(K_RAW, linearLayout(64 * 32), done::KEYS);
        VectorCmd::clear_bytes<1>(V_RAW, linearLayout(256 * 8), done::VALUES);
        sync::wait(done::KEYS);
        sync::wait(done::VALUES);
    }

    const unsigned k_tile_off = tile * 64;
    if (k_tile_off < load_rows) {
        const unsigned kr = (load_rows - k_tile_off < 64) ? (load_rows - k_tile_off) : 64;
        const uint64_t kg = k_base + (uint64_t(h_kv_g) * A::CTX_LEN + abs_k0 + k_tile_off) * 512;
        if (kr == 64) {
            LoadCmd<LinearDma<64 * 512>>::issue(ctx, kg, K_RAW, done::KEYS);
        } else {
            const auto lay = linearLayout(kr * 32);
            dma::loadLocal(ctx, kg, K_RAW, lay, gm_rows(kr, 512), done::KEYS, gmExtent(512));
        }
    }

    if (load_rows > 0) {
        const uint64_t vg = v_base + (uint64_t(h_kv_g) * A::CTX_LEN + abs_k0) * 512 + tile * 128;
        if (load_rows == 256) {
            using VLoad = LocalDma<{.rows = 256, .row_bytes = 128, .pitch_bytes = 512}>;
            LoadCmd<VLoad>::issue(ctx, vg, V_RAW, done::VALUES);
        } else {
            const auto lay = VectorLayout<1, 1, 8, 8, 0, Consecutive::Channels, 8>::with_width(load_rows);
            dma::loadLocal(ctx, vg, V_RAW, lay, gm_rows(load_rows, 512), done::VALUES, gmExtent(128));
        }
    }

    if (k_tile_off < load_rows) {
        sync::wait(done::KEYS);
    }

    auto pack_k = [&]<unsigned VP>(std::integral_constant<unsigned, VP>) {
        const unsigned s = K_RAW + VP * (16 * 32);
        const unsigned d = KEYS + VP * (16 * 16);
        vector::issueSplit<VP>(VectorCmd::Pack,
                               VectorCmd::Packed | VectorCmd::Sync | VectorCmd::addresses(s, d) | (done::ROW0 + VP),
                               linearLayout(16 * 16), linearLayout(16 * 32), VectorCmd::buffers(s, d));
    };
    pack_k(std::integral_constant<unsigned, 0>{});
    pack_k(std::integral_constant<unsigned, 1>{});
    pack_k(std::integral_constant<unsigned, 2>{});
    pack_k(std::integral_constant<unsigned, 3>{});
    sync::waitAll<done::ROW0, 4>();
    transpose_keys_groups<16, 4>(KEYS, K_TRANS);
    d256_split_lanes<Config>(ctx, K_TRANS, K_LANES, done::KEY_LANES);

    if (load_rows > 0) {
        sync::wait(done::VALUES);
    }
    for (unsigned n = 0; n < 4; ++n) {
        pack_value_group<Config>(V_RAW + n * 512, VALUES + n * 256);
    }
    d256_split_lanes<Config>(ctx, VALUES, V_LANES, done::VAL_LANES);
    sync::wait(done::KEY_LANES);
    sync::wait(done::VAL_LANES);
}

// Broadcast K -> WB bank 0 and V -> WB bank 1 once per (h_loc, kb).
template<typename Config>
TK_DEVICE inline void broadcast_kv_pair_wb(Context &ctx) {
    using Sm                   = typename Config::Sm;
    constexpr unsigned K_LANES = Sm::attn_k_lanes / 16;
    constexpr unsigned V_LANES = Sm::attn_v_lanes / 16;
    constexpr unsigned LW      = 512;
    const unsigned tile        = ctx.tileId;
#pragma unroll
    for (unsigned half = 0; half < 2; ++half) {
        const unsigned src = K_LANES + half * LW;
        const unsigned sig = done::WEIGHT + tile * 4 + half * 2;
        broadcast_kv_wb(ctx, half, src, 0, 192, 2, sig, 0);
        broadcast_kv_wb(ctx, half, src + 384, 2, 64, 2, sig + 1, 0);
    }
    wait_kv_broadcast(tile);
    fence4(ctx);
#pragma unroll
    for (unsigned half = 0; half < 2; ++half) {
        const unsigned src = V_LANES + half * LW;
        const unsigned sig = done::WEIGHT + tile * 4 + half * 2;
        broadcast_kv_wb(ctx, half, src, 0, 192, 2, sig, 1);
        broadcast_kv_wb(ctx, half, src + 384, 2, 64, 2, sig + 1, 1);
    }
    wait_kv_broadcast(tile);
    fence4(ctx);
}

// 4-VP 1D BroadcastScalar applying per-row lane-0 scalar (4 SM words/row) without RVV drains.
template<unsigned Rows, unsigned ColsWords>
TK_DEVICE_INLINE void scale_rows_broadcast_vp4(uint64_t op, unsigned lhs, unsigned scalar_base, unsigned out) {
    using namespace cmd;
    static_assert(Rows % 4 == 0);
    constexpr auto width_lay = linearLayout(ColsWords);
    for (unsigned r = 0; r < Rows; r += 4) {
        const bool last = (r + 4 >= Rows);
        auto issue_vp   = [&]<unsigned VP>(std::integral_constant<unsigned, VP>) {
            const unsigned rr = r + VP;
            VectorCmd::binary<VP>(op | VectorCmd::BroadcastScalar, lhs + rr * ColsWords, scalar_base + rr * 4,
                                  out + rr * ColsWords, width_lay, width_lay, VectorCmd::FP16,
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
TK_DEVICE inline void issue_qk_te(Context &ctx, unsigned q_pack_w, unsigned scores_w) {
    using namespace cmd;
    using A                 = AttnGeom<Config>;
    constexpr unsigned BITS = channel_bits_for_width(A::Q_ROWS <= 256 ? A::Q_ROWS : 256);
    const uint64_t qk_shape = (A::Q_ROWS <= 256) ? TensorShape<4, 1, 1, BITS>::with_width(A::Q_ROWS)
                                                 : TensorShape<4, A::GROUP_SIZE, A::Q_TILE, 8>::bits;
    const uint64_t q_stride =
        (A::Q_ROWS <= 256) ? TensorStrides<0, 4>::bits : TensorStrides<4, 4 * A::Q_TILE>::bits;
    const uint64_t s_stride =
        (A::Q_ROWS <= 256) ? TensorStrides<0, 8>::bits : TensorStrides<8, 8 * A::Q_TILE>::bits;
    auto command = TensorCmd::encode<16, TensorInput::C64C, TensorOutput::C32x16>(
        qk_shape, {q_pack_w, q_stride}, {scores_w, s_stride}, {0, 0}, false, 0);
    fence4(ctx);
    const auto target = Target::from(ctx);
    command.layout |= TensorCmd::mapping(target.auto_map(false));
    TensorCmd::issue(command.control, command.feature, command.layout, command.shape, command.residual,
                     command.buffers);
}

template<typename Config>
TK_DEVICE inline void issue_pv_te(Context &ctx, unsigned pv_dst) {
    using namespace cmd;
    using A                  = AttnGeom<Config>;
    constexpr unsigned P_COL = Config::Sm::attn_p_cols / 16;
    constexpr unsigned BITS  = channel_bits_for_width(A::Q_ROWS <= 256 ? A::Q_ROWS : 256);
    const uint64_t qk_shape  = (A::Q_ROWS <= 256) ? TensorShape<4, 1, 1, BITS>::with_width(A::Q_ROWS)
                                                  : TensorShape<4, A::GROUP_SIZE, A::Q_TILE, 8>::bits;
    const uint64_t p_stride =
        (A::Q_ROWS <= 256) ? TensorStrides<0, 4>::bits : TensorStrides<4, 4 * A::Q_TILE>::bits;
    const uint64_t s_stride =
        (A::Q_ROWS <= 256) ? TensorStrides<0, 8>::bits : TensorStrides<8, 8 * A::Q_TILE>::bits;
    auto command = TensorCmd::encode<16, TensorInput::C64C, TensorOutput::C32x16>(
        qk_shape, {P_COL, p_stride}, {pv_dst, s_stride}, {0, 0}, false, 1);
    fence4(ctx);
    const auto target = Target::from(ctx);
    command.layout |= TensorCmd::mapping(target.auto_map(false));
    TensorCmd::issue(command.control, command.feature, command.layout, command.shape, command.residual,
                     command.buffers);
}

template<typename Config>
TK_DEVICE_INLINE void wait_te(Context &ctx) {
    sync::wait(signals::kTensorDone);
    fence4(ctx);
}

template<typename Config>
TK_DEVICE inline void exchange_scores_to_rows(Context &ctx, unsigned scores_w) {
    using namespace cmd;
    using A               = AttnGeom<Config>;
    constexpr unsigned RW = Config::Sm::attn_rows / 16;
    const unsigned tile   = ctx.tileId;
    const auto ex_shape   = tensor_shape(2, A::PER_TILE, 4, 8);
    const auto ex_in      = tensor_layout(ex_shape, tensor_strides(8, 4, Consecutive::Channels));
    const auto ex_out     = tensor_layout(ex_shape, tensor_strides(32, 16, Consecutive::Channels));
    for (unsigned head = 0; head < 4; ++head) {
        const auto target  = physical_mask(TileMask{1u << head}, tile, ctx.corePhyId);
        const unsigned src = scores_w + head * (8 * A::PER_TILE);
        const unsigned dst = RW + tile * 4;
        const auto ctrl =
            Copy::addresses(src, dst) | (tile == head ? Copy::Local : Copy::Remote) | (done::EXCHANGE + tile);
        dma::issueCopy(Copy::route(target, 1ULL << ctx.chipId), ctrl, ex_out, ex_in, Copy::buffers(src, dst));
    }
    sync::waitAll<done::EXCHANGE, 4>();
    fence4(ctx);
}

// Collective on all 4 RVs! Overlaps `next_q_pack_w @ K^T` (if has_next_qk) with Sub + Exp + reduce_sum.
// Expects caller already exchanged `scores_w -> ROWS` and `fence4` completed.
template<typename Config, bool CausalOnly>
TK_DEVICE inline void softmax_and_exchange_probs(Context &ctx, unsigned q0, unsigned abs_k0, bool second,
                                                 unsigned valid, unsigned fmax_w, unsigned fsum_w, bool has_next_qk,
                                                 unsigned next_q_pack_w, unsigned next_scores_w) {
    using namespace cmd;
    using A                   = AttnGeom<Config>;
    using Sm                  = typename Config::Sm;
    constexpr unsigned ROWS   = Sm::attn_rows / 16;
    constexpr unsigned PROBS  = Sm::attn_probs / 16;
    constexpr unsigned P_ROWS = Sm::attn_p_rows / 16;
    constexpr unsigned P_COLS = Sm::attn_p_cols / 16;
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

    // 1. Deterministic causal / sliding-window masking in-place (ZERO GM mask loads!).
    const unsigned abs_q_min  = valid + q0;
    const unsigned abs_q_max  = valid + q0 + A::Q_TILE - 1;
    const unsigned win_lo_max = CausalOnly ? 0U : ((abs_q_max + 1 > A::WIN_LEN) ? (abs_q_max + 1 - A::WIN_LEN) : 0U);
    const bool need_mask      = (abs_k0 + 255 > abs_q_min) || (!CausalOnly && abs_k0 < win_lo_max);
    if (need_mask) {
        if (rv == 0) {
            device::barrier::rvWaitForAllCmd(ctx);
        }
        device::barrierForRVsInThisTile(ctx);
        for (unsigned r = rv; r < A::PER_TILE; r += 4) {
            const unsigned row_id = tile * A::PER_TILE + r;
            const unsigned q_rel  = row_id < A::REAL_Q_ROWS ? (row_id % A::Q_TILE) : 0;
            const unsigned abs_q  = valid + q0 + q_rel;
            const size_t row_addr = uint64_t(ROWS + r * 32) * 16;
            if constexpr (!CausalOnly) {
                if (abs_q + 1 > A::WIN_LEN) {
                    const unsigned win_lo = abs_q + 1 - A::WIN_LEN;
                    if (win_lo > abs_k0) {
                        const unsigned lo_end = (win_lo - abs_k0 < 256) ? (win_lo - abs_k0) : 256;
                        fill_mask_fp16(row_addr, 0, lo_end);
                    }
                }
            }
            if (abs_k0 + 255 > abs_q) {
                const unsigned hi_start = (abs_q + 1 > abs_k0) ? (abs_q + 1 - abs_k0) : 0;
                fill_mask_fp16(row_addr, hi_start, 256);
            }
        }
        device::barrier::rvWaitForRvvDone(ctx);
        device::barrierForRVsInThisTile(ctx);
    }

    // 2. Online softmax max reduction.
    const unsigned cur_max = second ? N_MAX : fmax_w;
    if (rv == 0) {
        if constexpr (A::PER_TILE % 4 == 0) {
            for (unsigned r = 0; r < A::PER_TILE; r += 4) {
                const bool last = (r + 4 >= A::PER_TILE);
                auto red_max    = [&]<unsigned VP>(std::integral_constant<unsigned, VP>) {
                    const unsigned s = ROWS + (r + VP) * 32;
                    const unsigned d = cur_max + (r + VP) * 4;
                    const auto ctrl  = VectorCmd::Input | VectorCmd::addresses(s, d) |
                                       (last ? (VectorCmd::Sync | (done::ROW0 + VP)) : 0);
                    vector::issueSplit<VP>(VectorCmd::whole_row_max(32), ctrl, linearLayout(32),
                                           VectorCmd::buffers(s, d), 0);
                };
                red_max(std::integral_constant<unsigned, 0>{});
                red_max(std::integral_constant<unsigned, 1>{});
                red_max(std::integral_constant<unsigned, 2>{});
                red_max(std::integral_constant<unsigned, 3>{});
            }
            sync::waitAll<done::ROW0, 4>();
        } else {
            for (unsigned r = 0; r < A::PER_TILE; ++r) {
                const unsigned s = ROWS + r * 32;
                const unsigned d = cur_max + r * 4;
                vector::issueSplit<0>(VectorCmd::whole_row_max(32),
                                      VectorCmd::Input | VectorCmd::addresses(s, d) | VectorCmd::Sync | done::RESULT,
                                      linearLayout(32), VectorCmd::buffers(s, d), 0);
                sync::wait(done::RESULT);
            }
        }
    }

    // 3. Overlap next Q[i+1] @ K^T on TE with Sub + Exp + reduce_sum (1D BroadcastScalar reads lane 0 directly).
    const unsigned use_max = second ? MAX_W : fmax_w;
    if (rv == 0) {
        if (has_next_qk) {
            issue_qk_te<Config>(ctx, next_q_pack_w, next_scores_w);
        }
        if (second) {
            VectorCmd::binary<0>(VectorCmd::CompareMax, fmax_w, N_MAX, CMP_W, RED_L, RED_L, VectorCmd::Compare);
            vector::issueSplit<0>(VectorCmd::Convert, VectorCmd::MaskToFp16 | VectorCmd::addresses(CMP_W, CMP_W), RED_L,
                                  RED_L, VectorCmd::buffers(CMP_W, CMP_W));
            VectorCmd::binary<0>(VectorCmd::Mul, fmax_w, CMP_W, MAX_W, RED_L, RED_L);
            vector::issueSplit<0>(VectorCmd::OneMinus, VectorCmd::FP16 | VectorCmd::addresses(CMP_W, CMP_W), RED_L,
                                  RED_L, VectorCmd::buffers(CMP_W, CMP_W));
            VectorCmd::binary<0>(VectorCmd::Mul, N_MAX, CMP_W, CMP_W, RED_L, RED_L);
            VectorCmd::binary<0>(VectorCmd::Add, MAX_W, CMP_W, MAX_W, RED_L, RED_L);
            VectorCmd::binary<0>(VectorCmd::Sub, fmax_w, MAX_W, EXP_D, RED_L, RED_L, VectorCmd::FP16,
                                 VectorCmd::Sync | done::RESULT);
            sync::wait(done::RESULT);
            nl::applyInPlace(EXP_D, A::PER_TILE, done::RESULT);
            sync::wait(done::RESULT);
            VectorCmd::binary<0>(VectorCmd::Mul, fsum_w, EXP_D, S_SUM, RED_L, RED_L);
        }
        if constexpr (A::PER_TILE % 4 == 0) {
            scale_rows_broadcast_vp4<A::PER_TILE, 32>(VectorCmd::Sub, ROWS, use_max, ROWS);
        } else {
            for (unsigned r = 0; r < A::PER_TILE; ++r) {
                VectorCmd::binary<0>(VectorCmd::Sub | VectorCmd::BroadcastScalar, ROWS + r * 32, use_max + r * 4,
                                     ROWS + r * 32, linearLayout(32), linearLayout(32), VectorCmd::FP16,
                                     VectorCmd::Sync | done::RESULT);
                sync::wait(done::RESULT);
            }
        }
        nl::applyInPlace(ROWS, A::PER_TILE * 8, done::RESULT);
        sync::wait(done::RESULT);
        const unsigned cur_sum = second ? N_SUM : fsum_w;
        if constexpr (A::PER_TILE % 4 == 0) {
            for (unsigned r = 0; r < A::PER_TILE; r += 4) {
                const bool last = (r + 4 >= A::PER_TILE);
                auto red_sum    = [&]<unsigned VP>(std::integral_constant<unsigned, VP>) {
                    const unsigned s = ROWS + (r + VP) * 32;
                    const unsigned d = cur_sum + (r + VP) * 4;
                    const auto ctrl  = VectorCmd::FP16 | VectorCmd::addresses(s, d) |
                                       (last ? (VectorCmd::Sync | (done::ROW0 + VP)) : 0);
                    vector::issue<VP>(VectorCmd::whole_row_sum(32), ctrl, SCALAR, linearLayout(32),
                                      VectorCmd::buffers(s, d));
                };
                red_sum(std::integral_constant<unsigned, 0>{});
                red_sum(std::integral_constant<unsigned, 1>{});
                red_sum(std::integral_constant<unsigned, 2>{});
                red_sum(std::integral_constant<unsigned, 3>{});
            }
            sync::waitAll<done::ROW0, 4>();
        } else {
            for (unsigned r = 0; r < A::PER_TILE; ++r) {
                const unsigned s = ROWS + r * 32;
                const unsigned d = cur_sum + r * 4;
                vector::issue<0>(VectorCmd::whole_row_sum(32),
                                 VectorCmd::FP16 | VectorCmd::addresses(s, d) | VectorCmd::Sync | done::RESULT, SCALAR,
                                 linearLayout(32), VectorCmd::buffers(s, d));
                sync::wait(done::RESULT);
            }
        }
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
        // Finish next QK TE before packing probabilities.
        if (has_next_qk) {
            wait_te<Config>(ctx);
        }
    }

    if (rv == 0) {
        if constexpr (A::PER_TILE % 4 == 0) {
            scale_rows_broadcast_vp4<A::PER_TILE, 32>(VectorCmd::Mul, ROWS, INV_W, PROBS);
            constexpr unsigned BATCH = A::PER_TILE / 4;
            auto pack_g              = [&]<unsigned VP>(std::integral_constant<unsigned, VP>) {
                constexpr unsigned COUNT = BATCH * 256;
                const unsigned src       = PROBS + VP * (COUNT / 8);
                const unsigned dst       = P_ROWS + VP * (COUNT / 16);
                vector::issueSplit<VP>(VectorCmd::pack_channels(64),
                                       VectorCmd::Packed | VectorCmd::addresses(src, dst) | VectorCmd::Sync |
                                           (done::ROW0 + VP),
                                       linearLayout(COUNT / 16), linearLayout(COUNT / 8), VectorCmd::buffers(src, dst));
            };
            pack_g(std::integral_constant<unsigned, 0>{});
            pack_g(std::integral_constant<unsigned, 1>{});
            pack_g(std::integral_constant<unsigned, 2>{});
            pack_g(std::integral_constant<unsigned, 3>{});
            sync::waitAll<done::ROW0, 4>();
        } else {
            for (unsigned r = 0; r < A::PER_TILE; ++r) {
                VectorCmd::binary<0>(VectorCmd::Mul | VectorCmd::BroadcastScalar, ROWS + r * 32, INV_W + r * 4,
                                     PROBS + r * 32, linearLayout(32), linearLayout(32), VectorCmd::FP16,
                                     VectorCmd::Sync | done::RESULT);
                sync::wait(done::RESULT);
            }
            vector::issueSplit<0>(
                VectorCmd::pack_channels(64),
                VectorCmd::Packed | VectorCmd::addresses(PROBS, P_ROWS) | VectorCmd::Sync | done::RESULT,
                linearLayout(A::PER_TILE * 16), linearLayout(A::PER_TILE * 32), VectorCmd::buffers(PROBS, P_ROWS));
            sync::wait(done::RESULT);
        }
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

        // Exchange packed probabilities -> P_COLS.
        const auto p_shape = tensor_shape(1, A::PER_TILE, 4, 8);
        const auto p_in    = tensor_layout(p_shape, tensor_strides(16, 0, Consecutive::Channels));
        const auto p_out   = tensor_layout(p_shape, tensor_strides(4, 0, Consecutive::Channels));
        for (unsigned head = 0; head < 4; ++head) {
            const auto target = physical_mask(TileMask{1u << head}, tile, ctx.corePhyId);
            const unsigned s  = P_ROWS + head * 4;
            const unsigned d  = P_COLS + tile * (4 * A::PER_TILE);
            const auto ctrl =
                Copy::addresses(s, d) | (tile == head ? Copy::Local : Copy::Remote) | (done::EXCHANGE + tile);
            dma::issueCopy(Copy::route(target, 1ULL << ctx.chipId), ctrl, p_out, p_in, Copy::buffers(s, d));
        }
        sync::waitAll<done::EXCHANGE, 4>();
        fence4(ctx);
    }
}

template<typename Config>
TK_DEVICE inline void prepare_fac_broadcast(Context &ctx) {
    using namespace cmd;
    using A                  = AttnGeom<Config>;
    using Sm                 = typename Config::Sm;
    constexpr unsigned FAC_W = Sm::attn_fac / 16;
    constexpr unsigned ALL_F = Sm::attn_all_f / 16;
    constexpr auto RED_L     = linearLayout(A::PER_TILE * 4);
    const unsigned tile      = ctx.tileId;
    if (ctx.hartId % 4 == 0) {
        const auto target = physical_mask(TileMask{0b1111U}, tile, ctx.corePhyId);
        const unsigned d  = ALL_F + tile * (A::PER_TILE * 4);
        dma::issueCopy(Copy::route(target, 1ULL << ctx.chipId),
                       Copy::addresses(FAC_W, d) | Copy::Remote | (done::EXCHANGE + tile), RED_L, RED_L,
                       Copy::buffers(FAC_W, d));
        sync::waitAll<done::EXCHANGE, 4>();
        fence4(ctx);
    }
}

template<typename Config>
TK_DEVICE_INLINE void rescale_out_tile(unsigned out_w) {
    using namespace cmd;
    using A                  = AttnGeom<Config>;
    constexpr unsigned ALL_F = Config::Sm::attn_all_f / 16;
    if constexpr (A::Q_ROWS % 4 == 0 && A::Q_ROWS >= 16) {
        scale_rows_broadcast_vp4<A::Q_ROWS, 8>(VectorCmd::Mul, out_w, ALL_F, out_w);
    } else {
        for (unsigned r = 0; r < A::Q_ROWS; ++r) {
            VectorCmd::binary<0>(VectorCmd::Mul | VectorCmd::BroadcastScalar, out_w + r * 8, ALL_F + r * 4,
                                 out_w + r * 8, linearLayout(8), linearLayout(8), VectorCmd::FP16, 0);
        }
    }
}

template<typename Config>
TK_DEVICE_INLINE void add_pv_to_out(unsigned out_w) {
    using namespace cmd;
    using A                 = AttnGeom<Config>;
    constexpr unsigned PV_W = Config::Sm::attn_pv_out / 16;
    if constexpr (A::Q_ROWS % 4 == 0 && A::Q_ROWS >= 16) {
        constexpr unsigned BATCH_W = (A::Q_ROWS / 4) * 8;
        constexpr auto L           = linearLayout(BATCH_W);
        auto add_vp                = [&]<unsigned VP>(std::integral_constant<unsigned, VP>) {
            const unsigned off = VP * BATCH_W;
            VectorCmd::binary<VP>(VectorCmd::Add, out_w + off, PV_W + off, out_w + off, L, L, VectorCmd::FP16, 0);
            VectorCmd::saturate<VP>(out_w + off, L, done::ROW0 + VP, true);
        };
        add_vp(std::integral_constant<unsigned, 0>{});
        add_vp(std::integral_constant<unsigned, 1>{});
        add_vp(std::integral_constant<unsigned, 2>{});
        add_vp(std::integral_constant<unsigned, 3>{});
        sync::waitAll<done::ROW0, 4>();
    } else {
        constexpr auto OUT_L = linearLayout(A::Q_ROWS * 8);
        VectorCmd::binary<0>(VectorCmd::Add, out_w, PV_W, out_w, OUT_L, OUT_L, VectorCmd::FP16, 0);
        VectorCmd::saturate<0>(out_w, OUT_L, done::RESULT, true);
        sync::wait(done::RESULT);
    }
}

template<typename Config>
TK_DEVICE inline void run_attn_d256_fp16(Context &ctx, uint64_t k_cache, uint64_t v_cache, uint64_t mask_base,
                                         unsigned valid, unsigned current) {
    using A                    = AttnGeom<Config>;
    constexpr unsigned NUM_QT  = A::ROWS / A::Q_TILE;
    constexpr unsigned SCORES0 = Config::Sm::attn_scores / 16;
    constexpr unsigned SCORES1 = Config::Sm::attn_scores1 / 16;
    constexpr unsigned PV_W    = Config::Sm::attn_pv_out / 16;
    const unsigned total_valid = valid + current;
    const unsigned win_span    = A::WIN_LEN + current - 1;
    const unsigned kv_start    = (total_valid > win_span) ? (total_valid - win_span) : 0;
    const unsigned active_len  = total_valid - kv_start;
    const unsigned k_blocks    = (active_len + A::K_TILE - 1) / A::K_TILE;
    const unsigned rv          = ctx.hartId % 4;
    (void)mask_base;

    if (rv == 0) {
        clear_attn_bias<Config>(ctx);
    }
    for (unsigned h_loc = 0; h_loc < A::CORE_HKV; ++h_loc) {
        const unsigned h_kv_g = ctx.coreId * A::CORE_HKV + h_loc;
        if (rv == 0) {
            for (unsigned qt = 0; qt < NUM_QT; ++qt) {
                d256_pack_q_from_sm<Config>(ctx, h_loc, qt * A::Q_TILE, qt_pack_word<Config>(qt));
            }
        }
        bool seen_qt[NUM_QT] = {};
        for (unsigned kb = 0; kb < k_blocks; ++kb) {
            const unsigned k0     = kb * A::K_TILE;
            const unsigned abs_k0 = kv_start + k0;
            unsigned active_qts[NUM_QT];
            unsigned n_act = 0;
            for (unsigned qt = 0; qt < NUM_QT; ++qt) {
                const unsigned q0     = qt * A::Q_TILE;
                const unsigned q_lo   = valid + q0;
                const unsigned q_hi   = q_lo + A::Q_TILE - 1;
                const unsigned win_lo = (q_lo + 1 > A::WIN_LEN) ? (q_lo + 1 - A::WIN_LEN) : 0U;
                if (abs_k0 + 255 >= win_lo && abs_k0 <= q_hi) {
                    active_qts[n_act++] = qt;
                }
            }
            if (n_act == 0) {
                continue;
            }
            if (rv == 0) {
                d256_load_and_prep_kv<Config>(ctx, k_cache, v_cache, h_kv_g, kv_start, k0, total_valid);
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
                softmax_and_exchange_probs<Config, false>(ctx, q0, abs_k0, seen_qt[qt], valid, qt_fmax_word<Config>(qt),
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
                d256_store_ctx_to_sm<Config>(ctx, h_loc, qt * A::Q_TILE, qt_out_word<Config>(qt));
            }
        }
    }
    device::barrierForRVsInThisTile(ctx);
}

} // namespace tiiny::attn::fused_w4
