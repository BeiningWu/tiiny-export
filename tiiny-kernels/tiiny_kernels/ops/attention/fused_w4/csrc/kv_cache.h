#pragma once
#include "fused_w4_attn.h"
#include <tiiny/xh2/tile/value_group.h>

namespace tiiny::attn::fused_w4 {
template<typename Config>
TK_DEVICE_INLINE void pack_value_group(unsigned src, unsigned dst) {
    using Sm = typename Config::Sm;
    tile::pack_value_group<Sm::attn_val_trans / 16, Sm::attn_val_pack / 16>(src, dst);
}

// Store [ROWS, CORE_HKV, D] 128C FP16 from SM directly into FP16 KV cache at [valid, valid + current).
template<typename Config>
TK_DEVICE inline void append_kv_fp16(Context &ctx, size_t sm_heads, uint64_t cache_gm, unsigned valid, unsigned current) {
    using A                 = AttnGeom<Config>;
    constexpr unsigned D_CH = A::D / 128;
    using Rows              = cmd::VectorLayout<1, 1, A::D_TILE_W, A::KV_ROW_W, 0, cmd::Consecutive::Channels, 8>;
    for (unsigned h = 0; h < A::CORE_HKV; ++h) {
        const unsigned hg   = ctx.coreId * A::CORE_HKV + h;
        const uint64_t dst  = cache_gm + (uint64_t(hg) * A::CTX_LEN + valid) * A::D_STRIDE_B + ctx.tileId * 64;
        const unsigned sm_w = static_cast<unsigned>(sm_heads / 16) + h * A::D_TILE_W;
        dma::storeLocal(ctx, sm_w, dst, Rows::with_width(current), cmd::gm_rows(current * D_CH, 256),
                        done::KV_IO, cmd::gmExtent(64));
        wait(done::KV_IO);
    }
    device::barrier::rvWaitForAllCmd(ctx);
}

// Gather [rows, 64] FP16 pairs across tiles (0+1 -> tile 0, 2+3 -> tile 1).
// Each receiver waits for both senders using the two consecutive KV_IO indicators.
template<unsigned Rows>
TK_DEVICE inline void d128_gather_pair_fp16(Context &ctx, uint64_t src_w, uint64_t dst_w, unsigned src_row_w, unsigned rows = Rows) {
    using namespace cmd;
    const unsigned tile  = ctx.tileId;
    const unsigned owner = tile / 2;        // tile 0 owns ch [0..63], tile 1 owns ch [64..127]
    const unsigned slot  = (tile & 1U) * 4; // 0 or 4 SM words (64B)
    const unsigned sig   = done::KV_IO + (tile & 1U);
    constexpr unsigned B = channel_bits_for_width(Rows);
    const uint64_t d_lay = VectorLayout<1, 1, 4, 8, 0, Consecutive::Channels, B>::with_width(rows);
    const uint64_t s_p   = tensor_layout(tensor_shape(1, rows, 4, B), tensor_strides(src_row_w, 0, Consecutive::Channels));
    mg::sm_copy(ctx, owner, sig, src_w, dst_w + slot, d_lay, s_p, 0);
    if (tile < 2) {
        sync::wait(done::KV_IO);
        sync::wait(done::KV_IO + 1);
    }
    fence4(ctx);
}

// K is packed independently per row. A partial prefill must leave all subsequent rows untouched.
template<typename Config>
TK_DEVICE inline void append_k_d128(Context &ctx, uint64_t cache, unsigned valid, unsigned current) {
    using namespace cmd;
    using A                = AttnGeom<Config>;
    using Sm               = typename Config::Sm;
    using Store            = LocalDma64<64, 128, 64>;
    constexpr unsigned TMP = Sm::attn_key_raw / 16;
    constexpr unsigned PK  = Sm::attn_keys / 16;
    for (unsigned h = 0; h < A::CORE_HKV; ++h) {
        const unsigned hg = ctx.coreId * A::CORE_HKV + h;
        for (unsigned row = 0; row < current; row += 64) {
            const unsigned rows = current - row < 64 ? current - row : 64;
            const unsigned src  = Sm::k_buf / 16 + row * A::KV_ROW_W + h * 4;
            d128_gather_pair_fp16<64>(ctx, src, TMP, A::KV_ROW_W, rows);
            if (ctx.tileId < 2) {
                if (rows == 64) {
                    auto pack_k = [&]<unsigned VP>(std::integral_constant<unsigned, VP>) {
                        const unsigned s = TMP + VP * (16 * 8);
                        const unsigned d = PK + VP * (16 * 4);
                        vector::issueSplit<VP>(
                            VectorCmd::Pack, VectorCmd::Packed | VectorCmd::Sync | VectorCmd::addresses(s, d) | (done::ROW0 + VP),
                            linearLayout(16 * 4), linearLayout(16 * 8), VectorCmd::buffers(s, d));
                    };
                    pack_k(std::integral_constant<unsigned, 0>{});
                    pack_k(std::integral_constant<unsigned, 1>{});
                    pack_k(std::integral_constant<unsigned, 2>{});
                    pack_k(std::integral_constant<unsigned, 3>{});
                    sync::waitAll<done::ROW0, 4>();
                } else {
                    vector::issueSplit<0>(VectorCmd::Pack,
                                          VectorCmd::Packed | VectorCmd::Sync | VectorCmd::addresses(TMP, PK) | done::KV_IO,
                                          linearLayout(rows * 4), linearLayout(rows * 8), VectorCmd::buffers(TMP, PK));
                    sync::wait(done::KV_IO);
                }
                const uint64_t dst = cache + (uint64_t(hg) * A::CTX_LEN + valid + row) * 128 + ctx.tileId * 64;
                const auto desc    = Store::with_rows(rows);
                dma::storeLocal(ctx, PK, dst, desc.sm, desc.gm, done::KV_IO, Store::Extent);
                sync::wait(done::KV_IO);
            }
            fence4(ctx);
        }
    }
}

// V is packed over absolute 64-row groups. The packed last group serves attention immediately.
// The next append reads its live prefix only from the original FP16 tail.
template<typename Config>
TK_DEVICE inline void append_v_d128(Context &ctx, uint64_t cache, uint64_t tail, unsigned valid, unsigned current) {
    using namespace cmd;
    using A                = AttnGeom<Config>;
    using Sm               = typename Config::Sm;
    using GroupStore       = LocalDma<{.rows = 64, .row_bytes = 64, .pitch_bytes = 128}>;
    using TailRows         = VectorLayout<1, 1, 8, 8, 0, Consecutive::Channels, 12>;
    constexpr unsigned VT  = Sm::attn_val_raw / 16;
    constexpr unsigned VPK = Sm::attn_values / 16;
    for (unsigned h = 0; h < A::CORE_HKV; ++h) {
        const unsigned hg = ctx.coreId * A::CORE_HKV + h;
        const uint64_t fp = tail + uint64_t(hg) * 64 * 256 + ctx.tileId * 128;
        for (unsigned row = 0; row < current;) {
            const unsigned pos    = valid + row;
            const unsigned prefix = pos % 64;
            const unsigned rows   = current - row < 64 - prefix ? current - row : 64 - prefix;
            const unsigned live   = prefix + rows;
            if (rows != 64) {
                if (ctx.tileId < 2) {
                    if (live < 64) {
                        VectorCmd::clear_bytes<0>(VT + live * 8, linearLayout((64 - live) * 8), done::KV_IO);
                        sync::wait(done::KV_IO);
                    }
                    if (prefix) {
                        dma::loadLocal(ctx, fp, VT, TailRows::with_width(prefix), gm_rows(prefix, 256), done::KV_IO,
                                       gmExtent(128));
                        sync::wait(done::KV_IO);
                    }
                }
                // Other tiles must not signal KV_IO before both receivers finish their local commands.
                fence4(ctx);
            }
            const unsigned src = Sm::v_buf / 16 + row * A::KV_ROW_W + h * 4;
            d128_gather_pair_fp16<64>(ctx, src, VT + prefix * 8, A::KV_ROW_W, rows);
            if (ctx.tileId < 2) {
                if (live < 64) {
                    dma::storeLocal(ctx, VT + prefix * 8, fp + prefix * 256, TailRows::with_width(rows),
                                    gm_rows(rows, 256), done::KV_IO, gmExtent(128));
                    sync::wait(done::KV_IO);
                }
                pack_value_group<Config>(VT, VPK);
                const uint64_t dst = cache + (uint64_t(hg) * A::CTX_LEN + pos - prefix) * 128 + ctx.tileId * 64;
                StoreCmd<GroupStore>::issue(ctx, VPK, dst, done::KV_IO);
                sync::wait(done::KV_IO);
            }
            fence4(ctx);
            row += rows;
        }
    }
}

template<typename Cfg>
TK_DEVICE inline void append_kv_dispatch(Context &ctx, uint64_t k_cache, uint64_t v_cache, unsigned valid,
                                         unsigned current) {
    if constexpr (Cfg::CacheHmfp) {
        static_assert(AttnGeom<Cfg>::D == 128);
        append_k_d128<Cfg>(ctx, k_cache, valid, current);
        append_v_d128<Cfg>(ctx, v_cache, ctx.variableMemSpaces[Cfg::PortSlots::VTail], valid, current);
    } else {
        append_kv_fp16<Cfg>(ctx, Cfg::Sm::k_buf, k_cache, valid, current);
        append_kv_fp16<Cfg>(ctx, Cfg::Sm::v_buf, v_cache, valid, current);
    }
}
} // namespace tiiny::attn::fused_w4
