#pragma once
#include <cstdint>
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/signals.h>
#include <tiiny/xh2/isa/local_dma.h>
#include <tiiny/xh2/isa/sm_dma.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include <tiiny/xh2/mem/sm_copy.h>
#include <tiiny/xh2/mem/sm_layout.h>
#include <tiiny/xh2/mem/transpose_issue.h>
#include <tiiny/xh2/te/projection.h>
#include <tiiny/xh2/tile/linear.h>
#include <tiiny/xh2/tile/norm.h>
#include <tiiny/xh2/tile/pack.h>
#include <tiiny/xh2/tile/rope.h>

namespace tiiny::qkv {
namespace detail {
#ifdef TIINY_HOST_MOCK
inline void transpose_k_64x512_hart(uint64_t, uint64_t, unsigned) {}

inline void transpose_v_32x1024_hart(uint64_t, uint64_t, unsigned) {}
#else
// Transpose 4 tile slices of 128 x 64 packed int8 K -> [64 dims, 512 tokens], split across 4 harts.
HDPL_KEYWORD_DEVICE inline void transpose_k_64x512_hart(uint64_t recv_base, uint64_t out_base, unsigned hart) {
    const unsigned d0 = hart * 16;
    for (unsigned d = d0; d < d0 + 16; ++d) {
        for (unsigned src = 0; src < 4; ++src) {
            const auto v = __riscv_vlse8_v_i8m2(reinterpret_cast<const int8_t *>(recv_base + src * 8192ULL + d), 64, 128);
            __riscv_vsse8_v_i8m2(reinterpret_cast<int8_t *>(out_base + d * 512ULL + src), 4, v, 128);
        }
    }
}

// Transpose 4 tile slices of 256 x 32 FP16 V -> [32 dims, 1024 tokens], split across 4 harts.
HDPL_KEYWORD_DEVICE inline void transpose_v_32x1024_hart(uint64_t recv_base, uint64_t out_base, unsigned hart) {
    const unsigned d0 = hart * 8;
    for (unsigned d = d0; d < d0 + 8; ++d) {
        for (unsigned src = 0; src < 4; ++src) {
            const uint64_t in = recv_base + src * 16384ULL + d * 2ULL;
            const auto v0     = __riscv_vlse16_v_u16m4(reinterpret_cast<const uint16_t *>(in), 64, 128);
            const auto v1 =
                __riscv_vlse16_v_u16m4(reinterpret_cast<const uint16_t *>(in + 128ULL * 64ULL), 64, 128);
            __riscv_vsse16_v_u16m4(reinterpret_cast<uint16_t *>(out_base + d * 2048ULL + src * 2ULL), 8, v0, 128);
            __riscv_vsse16_v_u16m4(reinterpret_cast<uint16_t *>(out_base + d * 2048ULL + 1024ULL + src * 2ULL), 8, v1,
                                   128);
        }
    }
}
#endif
} // namespace detail

// Full 1024-row PackedQKV subgraph with an in-kernel active-window loop:
//   x_mod = RMSNorm1(hidden) * scale1[rows] + shift1[rows]  (packed ONCE, shared by Q, K, V)
//   Q = RoPE(QKNorm(x_mod @ Wq), cos, sin) * (head_dim ** -0.5)            [16W32C FP16]
//   K = pack_hmfp8(RoPE(QKNorm(x_mod @ Wk), cos, sin) * keep, axis=3)      [256W G32E8]
//   V = pack_hmfp8((x_mod @ Wv) * keep, axis=2)                            [256W G32E8]
template<class Schedule>
struct PackedQKV {
    using Cmd   = cmd::VectorCmd;
    using SmCmd = cmd::SmDmaCmd;

    static constexpr unsigned Rows        = Schedule::Rows;
    static constexpr unsigned Capacity    = Schedule::Capacity;
    static constexpr unsigned MaxWindows  = Capacity / Rows;
    static constexpr unsigned Hidden      = Schedule::Hidden;
    static constexpr unsigned Heads       = Schedule::Heads;
    static constexpr unsigned HeadDim     = Schedule::HeadDim;
    static constexpr unsigned Inner       = Heads * HeadDim;
    static constexpr unsigned Shard       = Inner / 2;
    static constexpr unsigned ModRows     = Schedule::ModRows;
    static constexpr unsigned GroupTokens = Schedule::GroupTokens;
    static constexpr unsigned Groups      = Rows / GroupTokens;
    static constexpr unsigned BatchRows   = 256;
    static constexpr uint16_t QScaleBits  = Schedule::QScaleBits;
    static constexpr bool EmitMeans       = Schedule::EmitMeans;

    static_assert(Rows == 1024 && Capacity > 0 && Capacity % Rows == 0);
    static_assert(HeadDim == 128 && Heads > 0 && Heads % 4 == 0);
    static_assert(Hidden > 1024 && Hidden <= 8192 && (Hidden % 1024 == 0 || Hidden % 1024 == 256));
    static_assert(Groups <= 16 && GroupTokens == 64);

    static constexpr unsigned TILE_HIDDEN    = Hidden / 4;
    static constexpr unsigned TILE_ROW_BYTES = TILE_HIDDEN * sizeof(uint16_t);
    static constexpr unsigned FULL_ROW_BYTES = Hidden * sizeof(uint16_t);
    static constexpr unsigned TILE_UNITS     = TILE_HIDDEN / 8;
    static constexpr unsigned PARTIAL_TILE   = BatchRows * 64;
    static constexpr unsigned PARTIAL_WORDS  = PARTIAL_TILE / 16;

    // Shared GEMM layout across Q, K, and V projections (sourced from generated Schedule::Sm).
    using Sm                               = typename Schedule::Sm;
    using PortSlots                        = typename Schedule::PortSlots;
    using ProjShape                        = tiiny::te::GemmShape<{.rows = Rows, .columns = Shard, .depth = Hidden}>;
    static constexpr unsigned PACKED_INPUT = Sm::PackedInput;
    static constexpr unsigned QKV_SLOTS    = Sm::QkvSlots;
    static constexpr unsigned QKV_TEMP     = Sm::QkvTemp;
    static constexpr unsigned QKV_FIELDS   = Sm::QkvFields;
    static_assert(QKV_SLOTS == PACKED_INPUT + ProjShape::InputBytes);
    static_assert(QKV_TEMP == QKV_SLOTS + ProjShape::RingBytes);
    static_assert(QKV_FIELDS == QKV_TEMP + ProjShape::TempBytes);
    using ProjPlan = tiiny::te::GemmPlan<
        ProjShape,
        {.input = PACKED_INPUT, .temp = QKV_TEMP, .slots = QKV_SLOTS, .metadata = QKV_FIELDS}>;

    // Phase 1 (RMSNorm1 + AdaLN + Pack256C) scratch lives inside the epilogue arena so
    // QKV_SLOTS ring padding survives across windows and only needs one initialize per layer.
    static constexpr unsigned EP_BASE       = Sm::EpBase;
    static constexpr unsigned BLOCK_BYTES   = (Rows / 4) * 256 * sizeof(uint16_t);
    static constexpr unsigned HEAD_BYTES    = (Rows / 4) * HeadDim * sizeof(uint16_t);
    static constexpr unsigned BLOCK_OUT_0   = Sm::BlockOut0;
    static constexpr unsigned BLOCK_OUT_1   = Sm::BlockOut1;
    static constexpr unsigned HEAD_CONTIG_0 = Sm::HeadContig0;
    static constexpr unsigned HEAD_CONTIG_1 = Sm::HeadContig1;
    static constexpr unsigned ROPE_TMP_0    = Sm::RopeTmp0;
    static constexpr unsigned ROPE_TMP_1    = Sm::RopeTmp1;
    static constexpr unsigned KV_PACK_0     = Sm::KvPack0;
    static constexpr unsigned KV_PACK_1     = Sm::KvPack1;
    static constexpr unsigned KV_RECV       = Sm::KvRecv;
    static constexpr unsigned KV_TRANS      = Sm::KvTrans;
    static constexpr unsigned QK_STRIPE     = Sm::QkStripe;
    static constexpr unsigned QK_TRANS      = Sm::QkTrans;
    static constexpr unsigned QK_SQ         = Sm::QkSq;
    static constexpr unsigned QK_INV        = Sm::QkInv;
    static constexpr unsigned MEAN_LOCAL    = Sm::MeanLocal;
    static constexpr unsigned MEAN_RECV     = Sm::MeanRecv;
    static constexpr unsigned MEAN_OUT_0    = Sm::MeanOut0;
    static constexpr unsigned MEAN_OUT_1    = Sm::MeanOut1;

    static constexpr unsigned NORM1_SCRATCH = Sm::Norm1Scratch;
    static constexpr unsigned NORM1_PARTIAL = Sm::Norm1Partial;
    static constexpr unsigned NORM1_END     = Sm::Norm1End;

    // Window & layer persistent arena.
    static constexpr unsigned ARENA_BASE   = Sm::ArenaBase;
    static constexpr unsigned COS_ADDR     = Sm::CosAddr;
    static constexpr unsigned SIN_ADDR     = Sm::SinAddr;
    static constexpr unsigned KEEP_ADDR    = Sm::KeepAddr;
    static constexpr unsigned ROWS_ADDR    = Sm::RowsAddr;
    static constexpr unsigned NORM1_W_ADDR = Sm::Norm1WAddr;
    static constexpr unsigned SCALE1_ADDR  = Sm::Scale1Addr;
    static constexpr unsigned SHIFT1_ADDR  = Sm::Shift1Addr;
    static constexpr unsigned NORM_Q_ADDR  = Sm::NormQAddr;
    static constexpr unsigned NORM_K_ADDR  = Sm::NormKAddr;
    static constexpr unsigned ARENA_END    = Sm::ArenaEnd;

    static_assert(EP_BASE == QKV_FIELDS + ProjShape::FieldBytes);
    static_assert(NORM1_PARTIAL == NORM1_SCRATCH + BatchRows * TILE_ROW_BYTES);
    static_assert(NORM1_END == NORM1_PARTIAL + 4 * PARTIAL_TILE);
    static_assert(ARENA_BASE == MEAN_OUT_1 + 2048);
    static_assert(ARENA_END == NORM_K_ADDR + 256);

    static_assert((PACKED_INPUT | QKV_SLOTS | QKV_TEMP | QKV_FIELDS | NORM1_SCRATCH | NORM1_PARTIAL | EP_BASE |
                   BLOCK_OUT_0 | BLOCK_OUT_1 | HEAD_CONTIG_0 | HEAD_CONTIG_1 | ROPE_TMP_0 | ROPE_TMP_1 | KV_PACK_0 |
                   KV_PACK_1 | KV_RECV | KV_TRANS | QK_STRIPE | QK_TRANS | QK_SQ | QK_INV | MEAN_LOCAL | MEAN_RECV |
                   MEAN_OUT_0 | MEAN_OUT_1 | COS_ADDR | SIN_ADDR | KEEP_ADDR | ROWS_ADDR | NORM1_W_ADDR | SCALE1_ADDR |
                   SHIFT1_ADDR | NORM_Q_ADDR | NORM_K_ADDR) %
                      64 ==
                  0);
    static_assert(ProjShape::Steps == 6 && ProjShape::Blocks >= 2, "Overlapped schedule expects 6 steps and >=2 blocks");
    static_assert(NORM1_END <= ARENA_BASE, "PackedQKV norm1 scratch overlaps persistent arena");
    static_assert(ARENA_END <= mem::kSmLimitBytes, "PackedQKV SM layout exceeds 4 MiB");

    using Norm1Input = te::PackInput<Hidden, PACKED_INPUT, NORM1_SCRATCH>;
    using ActiveLoad = cmd::LinearDma<64>;
    using RowsLoad   = cmd::LinearDma<256>;
    using NormQLoad  = cmd::LinearDma<256>;
    using Norm1Load  = cmd::LocalDma<{.rows = Hidden / 256, .row_bytes = 128, .pitch_bytes = 512}>;
    using ModLoad    = cmd::LocalDma<{.rows = ModRows * (Hidden / 256), .row_bytes = 128, .pitch_bytes = 512}>;
    using HeadDma    = cmd::LocalDma<{.rows = 256, .row_bytes = 256, .pitch_bytes = 1024}>;
    using KStore     = cmd::LocalDma<{.rows = 64, .row_bytes = 512, .pitch_bytes = Capacity}>;
    using VStore     = cmd::LocalDma<{.rows = 32, .row_bytes = 1024, .pitch_bytes = Capacity}>;
    using QMeanStore = cmd::LocalDma<{.rows = 8, .row_bytes = 256, .pitch_bytes = Heads * 256}>;
    using KMeanStore = cmd::LinearDma<256>;

    static constexpr uint64_t ROW_SHAPE  = cmd::VectorLayout<1, 1, TILE_UNITS>::bits;
    static constexpr uint64_t HEAD_FULL  = cmd::VectorLayout<1, 64, 16, 16>::bits;
    static constexpr uint64_t BLOCK_HEAD = cmd::VectorLayout<1, 64, 16, 32>::bits;
    static constexpr uint64_t K_PACK_OUT = cmd::VectorLayout<1, 64, 8, 8>::bits;
    static constexpr uint64_t V_PACK_IN  = cmd::VectorLayout<1, 8, 128, 128>::bits;
    static constexpr uint64_t V_PACK_OUT = cmd::VectorLayout<1, 8, 64, 64>::bits;

    static constexpr uint64_t KExIn =
        cmd::TensorShape<1, 128, 4>::bits | (cmd::TensorStrides<8, 0, cmd::Consecutive::Channels>::bits << 28);
    static constexpr uint64_t KExOut =
        cmd::TensorShape<1, 1, 512>::bits | (cmd::TensorStrides<0, 0, cmd::Consecutive::Channels>::bits << 28);

    struct EpilogueContext {
        uint64_t out_gm;
        uint64_t mean_gm;
        unsigned row_origin;
        unsigned win_idx;
        uint16_t qk_eps_bits;
    };

    using Norm1Tile = tiiny::tile::RmsNormAdaLn<{
        .rows              = Rows,
        .hidden            = Hidden,
        .group_tokens      = GroupTokens,
        .scratch_addr      = NORM1_SCRATCH,
        .partial_addr      = NORM1_PARTIAL,
        .packed_input_addr = PACKED_INPUT,
        .norm_w_addr       = NORM1_W_ADDR,
        .scale_addr        = SCALE1_ADDR,
        .shift_addr        = SHIFT1_ADDR,
        .mod_rows          = ModRows,
    }>;

    static HDPL_KEYWORD_DEVICE void load_static_metadata(Context &ctx, uint64_t norm1_w_gm, uint64_t shift1_gm,
                                                         uint64_t scale1_gm, uint64_t norm_q_gm, uint64_t norm_k_gm) {
        cmd::LoadCmd<Norm1Load>::issue(ctx, norm1_w_gm + ctx.tileId * 128, NORM1_W_ADDR / 16,
                                       signals::kPipelineLoadBase + 0);
        cmd::LoadCmd<ModLoad>::issue(ctx, scale1_gm + ctx.tileId * 128, SCALE1_ADDR / 16,
                                     signals::kPipelineLoadBase + 1);
        cmd::LoadCmd<ModLoad>::issue(ctx, shift1_gm + ctx.tileId * 128, SHIFT1_ADDR / 16,
                                     signals::kPipelineLoadBase + 2);
        cmd::LoadCmd<NormQLoad>::issue(ctx, norm_q_gm, NORM_Q_ADDR / 16, signals::kPipelineLoadBase + 3);
        cmd::LoadCmd<NormQLoad>::issue(ctx, norm_k_gm, NORM_K_ADDR / 16, signals::kPipelineLoadBase + 4);
        sync::waitAll<signals::kPipelineLoadBase, 5>();
    }

    static HDPL_KEYWORD_DEVICE void normalize_and_pack(Context &ctx, uint64_t hidden_gm, const uint32_t *group_ids,
                                                       float eps) {
        Norm1Tile::normalize_and_pack(ctx, hidden_gm, group_ids, eps);
    }

    using QkRopeTile = tiiny::tile::HeadQkNormRope<{
        .head_dim        = HeadDim,
        .q_scale_bits    = QScaleBits,
        .qk_stripe_addr  = QK_STRIPE,
        .qk_trans_addr   = QK_TRANS,
        .qk_sq_addr      = QK_SQ,
        .qk_inv_addr     = QK_INV,
        .rope_tmp_0_addr = ROPE_TMP_0,
        .rope_tmp_1_addr = ROPE_TMP_1,
        .cos_addr        = COS_ADDR,
        .sin_addr        = SIN_ADDR,
        .keep_addr       = KEEP_ADDR,
    }>;

    template<bool ScaleQ>
    static HDPL_KEYWORD_DEVICE void qk_norm_part_a(Context &ctx, uint64_t block_out_addr, unsigned h_local,
                                                   uint16_t qk_eps_bits) {
        QkRopeTile::template part_a<ScaleQ>(ctx, block_out_addr, h_local, qk_eps_bits);
    }

    template<bool ApplyKeep>
    static HDPL_KEYWORD_DEVICE void qk_norm_part_b(uint64_t norm_w_addr, uint64_t dst_contig_addr) {
        QkRopeTile::template part_b<ApplyKeep>(norm_w_addr, dst_contig_addr);
    }

    static HDPL_KEYWORD_DEVICE void transfer_block(Context &ctx, uint64_t out_addr) {
        tiiny::tile::transfer_block_256<Rows, ProjPlan::Temp>(ctx, out_addr);
    }

    template<unsigned VP>
    static TK_DEVICE_INLINE void mean_sum8_vp() {
        constexpr uint64_t sumIn  = cmd::VectorLayout<1, 32, 4, 4>::bits;
        constexpr uint64_t sumOut = cmd::VectorLayout<1, 1, 4>::bits;
#pragma unroll
        for (unsigned b = 0; b < 8; ++b) {
            const uint64_t src  = QK_STRIPE / 16 + VP * 1024 + b * 128;
            const uint64_t dst  = MEAN_LOCAL / 16 + b * 16 + VP * 4;
            const uint64_t done = (b == 7) ? (Cmd::Sync | (signals::kVectorReduceBase + VP)) : 0ULL;
            Cmd::sumMean64<VP>(src, dst, sumIn, sumOut, done);
        }
    }

    template<unsigned VP>
    static TK_DEVICE_INLINE void mean_reduce_q_vp(uint64_t out_sm) {
        constexpr uint64_t ly_q = cmd::VectorLayout<1, 8, 4, 16>::bits;
        constexpr uint16_t HALF = 0x3800u;
        const uint64_t r0       = MEAN_RECV / 16 + 0 * 128 + VP * 4;
        const uint64_t r1       = MEAN_RECV / 16 + 1 * 128 + VP * 4;
        const uint64_t r2       = MEAN_RECV / 16 + 2 * 128 + VP * 4;
        const uint64_t r3       = MEAN_RECV / 16 + 3 * 128 + VP * 4;
        const uint64_t dst      = out_sm + VP * 4;
        Cmd::binary<VP>(Cmd::Add, r0, r1, dst, ly_q, ly_q);
        Cmd::binary<VP>(Cmd::Add, r2, r3, r2, ly_q, ly_q);
        Cmd::binary<VP>(Cmd::Add, dst, r2, dst, ly_q, ly_q);
        // sumMean64 divides by 64; multiplying by 0.5 yields the exact 128-token mean.
        Cmd::scaleScalar<VP>(dst, dst, HALF, ly_q, Cmd::Sync | (signals::kVectorReduceBase + VP));
    }

    template<unsigned VP>
    static TK_DEVICE_INLINE void mean_reduce_k_local_vp() {
        constexpr uint64_t sumIn   = cmd::VectorLayout<1, 32, 4, 4>::bits;
        constexpr uint64_t sumOut  = cmd::VectorLayout<1, 1, 4>::bits;
        constexpr uint16_t INV_16H = 0x2c00u;
#pragma unroll
        for (unsigned b = 0; b < 8; ++b) {
            Cmd::sumMean64<VP>(QK_STRIPE / 16 + VP * 1024 + b * 128, MEAN_LOCAL / 16 + b * 16 + VP * 4, sumIn, sumOut);
        }
        const uint64_t b0 = MEAN_LOCAL / 16 + 0 * 16 + VP * 4;
        const uint64_t b1 = MEAN_LOCAL / 16 + 1 * 16 + VP * 4;
        const uint64_t b2 = MEAN_LOCAL / 16 + 2 * 16 + VP * 4;
        const uint64_t b3 = MEAN_LOCAL / 16 + 3 * 16 + VP * 4;
        const uint64_t b4 = MEAN_LOCAL / 16 + 4 * 16 + VP * 4;
        const uint64_t b5 = MEAN_LOCAL / 16 + 5 * 16 + VP * 4;
        const uint64_t b6 = MEAN_LOCAL / 16 + 6 * 16 + VP * 4;
        const uint64_t b7 = MEAN_LOCAL / 16 + 7 * 16 + VP * 4;
        Cmd::binary<VP>(Cmd::Add, b0, b1, b0, sumOut, sumOut);
        Cmd::binary<VP>(Cmd::Add, b2, b3, b2, sumOut, sumOut);
        Cmd::binary<VP>(Cmd::Add, b4, b5, b4, sumOut, sumOut);
        Cmd::binary<VP>(Cmd::Add, b6, b7, b6, sumOut, sumOut);
        Cmd::binary<VP>(Cmd::Add, b0, b2, b0, sumOut, sumOut);
        Cmd::binary<VP>(Cmd::Add, b4, b6, b4, sumOut, sumOut);
        Cmd::binary<VP>(Cmd::Add, b0, b4, b0, sumOut, sumOut);
        // sumMean64 divides by 64; multiplying by 1/16 yields sum_256 / 1024.
        Cmd::scaleScalar<VP>(b0, b0, INV_16H, sumOut, Cmd::Sync | (signals::kVectorReduceBase + VP));
    }

    template<unsigned VP>
    static TK_DEVICE_INLINE void mean_reduce_k_vp(uint64_t out_sm) {
        constexpr uint64_t ly4 = cmd::VectorLayout<1, 1, 4>::bits;
        const uint64_t r0      = MEAN_RECV / 16 + 0 * 16 + VP * 4;
        const uint64_t r1      = MEAN_RECV / 16 + 1 * 16 + VP * 4;
        const uint64_t r2      = MEAN_RECV / 16 + 2 * 16 + VP * 4;
        const uint64_t r3      = MEAN_RECV / 16 + 3 * 16 + VP * 4;
        const uint64_t dst     = out_sm + VP * 4;
        Cmd::binary<VP>(Cmd::Add, r0, r1, dst, ly4, ly4);
        Cmd::binary<VP>(Cmd::Add, r2, r3, r2, ly4, ly4);
        Cmd::binary<VP>(Cmd::Add, dst, r2, dst, ly4, ly4, Cmd::FP16, Cmd::Sync | (signals::kVectorReduceBase + VP));
    }

    static HDPL_KEYWORD_DEVICE void extract_contig_head_stripes(Context &ctx, uint64_t head_addr) {
        constexpr uint64_t STRIPE_IN =
            cmd::TensorShape<1, 256, 4>::bits | (cmd::TensorStrides<16, 0, cmd::Consecutive::Channels>::bits << 28);
        constexpr uint64_t STRIPE_OUT =
            cmd::TensorShape<1, 1, 1024>::bits | (cmd::TensorStrides<0, 0, cmd::Consecutive::Channels>::bits << 28);
        const uint64_t target = device::xh2::getOutTidCmdFieldFromDstTileMask(ctx.tileId, ctx.corePhyId, 0);
        const uint64_t route  = SmCmd::route(target, 1ULL << ctx.chipId);
        const uint64_t base   = head_addr / 16;
#pragma unroll
        for (unsigned c = 0; c < 4; ++c) {
            const uint64_t s = base + c * 4;
            const uint64_t d = QK_STRIPE / 16 + c * 1024;
            dma::issueCopy(route, SmCmd::addresses(s, d) | SmCmd::Local | (signals::kRowTransferBase + c), STRIPE_OUT,
                           STRIPE_IN, SmCmd::buffers(s, d));
        }
        sync::waitAll<signals::kRowTransferBase, 4>();
    }

    static HDPL_KEYWORD_DEVICE void emit_q_mean(Context &ctx, uint64_t head_addr, unsigned block, unsigned h_local,
                                                unsigned h, const EpilogueContext &ep) {
        extract_contig_head_stripes(ctx, head_addr);
        mean_sum8_vp<0>();
        mean_sum8_vp<1>();
        mean_sum8_vp<2>();
        mean_sum8_vp<3>();
        sync::waitAll<signals::kVectorReduceBase, 4>();
        barrier::alignCmdInThisCore(ctx);

        constexpr uint64_t ly = cmd::linearLayout(128);
        const uint64_t src    = MEAN_LOCAL / 16;
        const uint64_t dst    = MEAN_RECV / 16 + ctx.tileId * 128;
        const uint64_t route  = SmCmd::route(1ULL << ctx.corePhyId, 1ULL << ctx.chipId);
        const uint64_t sig    = ctx.tileId == 0 ? SmCmd::Local : (SmCmd::Local | SmCmd::Remote);
        const uint64_t ctrl   = (signals::kGatherBase + ctx.tileId) | sig | SmCmd::addresses(src, dst) | (5ULL << 30);
        dma::issueRowCopy(route, ctrl, ly, ly, SmCmd::buffers(src, dst));

        if (ctx.tileId == 0) {
            sync::waitAll<signals::kGatherBase, 4>();
            const unsigned idx  = block * 2 + h_local;
            const unsigned mcur = idx & 1;
            if (idx >= 2) {
                sync::wait(signals::kPipelineStoreBase + mcur);
            }
            const uint64_t out_sm = (mcur ? MEAN_OUT_1 : MEAN_OUT_0) / 16;
            mean_reduce_q_vp<0>(out_sm);
            mean_reduce_q_vp<1>(out_sm);
            mean_reduce_q_vp<2>(out_sm);
            mean_reduce_q_vp<3>(out_sm);
            sync::waitAll<signals::kVectorReduceBase, 4>();
            const uint64_t gm = ep.mean_gm + (uint64_t(ep.win_idx * 8) * Heads + h) * 256ULL;
            cmd::StoreCmd<QMeanStore>::issue(ctx, out_sm, gm, signals::kPipelineStoreBase + mcur);
        } else {
            sync::wait(signals::kGatherBase + ctx.tileId);
        }
        barrier::alignCmdInThisCore(ctx);
    }

    static HDPL_KEYWORD_DEVICE void emit_k_mean(Context &ctx, uint64_t head_addr, unsigned block, unsigned h_local,
                                                unsigned h, const EpilogueContext &ep) {
        extract_contig_head_stripes(ctx, head_addr);
        mean_reduce_k_local_vp<0>();
        mean_reduce_k_local_vp<1>();
        mean_reduce_k_local_vp<2>();
        mean_reduce_k_local_vp<3>();
        sync::waitAll<signals::kVectorReduceBase, 4>();
        barrier::alignCmdInThisCore(ctx);

        constexpr uint64_t ly = cmd::linearLayout(16);
        const uint64_t src    = MEAN_LOCAL / 16;
        const uint64_t dst    = MEAN_RECV / 16 + ctx.tileId * 16;
        const uint64_t route  = SmCmd::route(1ULL << ctx.corePhyId, 1ULL << ctx.chipId);
        const uint64_t sig    = ctx.tileId == 0 ? SmCmd::Local : (SmCmd::Local | SmCmd::Remote);
        const uint64_t ctrl   = (signals::kGatherBase + ctx.tileId) | sig | SmCmd::addresses(src, dst) | (5ULL << 30);
        dma::issueRowCopy(route, ctrl, ly, ly, SmCmd::buffers(src, dst));

        if (ctx.tileId == 0) {
            sync::waitAll<signals::kGatherBase, 4>();
            const unsigned idx  = block * 2 + h_local;
            const unsigned mcur = idx & 1;
            if (idx >= 2) {
                sync::wait(signals::kPipelineStoreBase + mcur);
            }
            const uint64_t out_sm = (mcur ? MEAN_OUT_1 : MEAN_OUT_0) / 16;
            mean_reduce_k_vp<0>(out_sm);
            mean_reduce_k_vp<1>(out_sm);
            mean_reduce_k_vp<2>(out_sm);
            mean_reduce_k_vp<3>(out_sm);
            sync::waitAll<signals::kVectorReduceBase, 4>();
            const uint64_t gm = ep.mean_gm + (uint64_t(ep.win_idx) * Heads + h) * 256ULL;
            cmd::StoreCmd<KMeanStore>::issue(ctx, out_sm, gm, signals::kPipelineStoreBase + mcur);
        } else {
            sync::wait(signals::kGatherBase + ctx.tileId);
        }
        barrier::alignCmdInThisCore(ctx);
    }

    static HDPL_KEYWORD_DEVICE void zero_tail_means(Context &ctx, uint64_t q_mean_gm, uint64_t k_mean_gm,
                                                    unsigned start_window) {
        if constexpr (EmitMeans) {
            if (start_window < MaxWindows && ctx.tileId == 0) {
                constexpr uint64_t zero_sm = MEAN_OUT_0 / 16;
                Cmd::clear_bytes<0>(zero_sm, cmd::VectorLayout<1, 1, 128>::bits, signals::kVectorReduceBase);
                sync::wait(signals::kVectorReduceBase);
                const unsigned h_begin = ctx.coreId * (Heads / 2);
                for (unsigned w = start_window; w < MaxWindows; ++w) {
                    for (unsigned h = h_begin; h < h_begin + Heads / 2; ++h) {
                        const uint64_t q_gm = q_mean_gm + (uint64_t(w * 8) * Heads + h) * 256ULL;
                        const uint64_t k_gm = k_mean_gm + (uint64_t(w) * Heads + h) * 256ULL;
                        cmd::StoreCmd<QMeanStore>::issue(ctx, zero_sm, q_gm, signals::kPipelineStoreBase + 0);
                        cmd::StoreCmd<KMeanStore>::issue(ctx, zero_sm, k_gm, signals::kPipelineStoreBase + 1);
                        sync::waitAll<signals::kPipelineStoreBase, 2>();
                    }
                }
            }
        }
    }

    struct QOutput {
        static constexpr bool HasMean = EmitMeans;

        static HDPL_KEYWORD_DEVICE void finish_head_a(Context &ctx, unsigned block, unsigned h_local,
                                                      const EpilogueContext &ep) {
            const uint64_t out_addr = (block & 1) ? BLOCK_OUT_1 : BLOCK_OUT_0;
            qk_norm_part_a<true>(ctx, out_addr, h_local, ep.qk_eps_bits);
        }

        static HDPL_KEYWORD_DEVICE void finish_head_b(Context &ctx, unsigned block, unsigned h_local,
                                                      const EpilogueContext &ep) {
            const unsigned cur      = block & 1;
            const uint64_t dst_addr = (cur ? HEAD_CONTIG_1 : HEAD_CONTIG_0) + h_local * HEAD_BYTES;
            if (block >= 2) {
                sync::wait(signals::kPipelineLoadBase + cur * 2 + h_local);
            }
            qk_norm_part_b<false>(NORM_Q_ADDR, dst_addr);
            const unsigned h  = ctx.coreId * (Heads / 2) + block * 2 + h_local;
            const uint64_t gm = ep.out_gm + (uint64_t(h) * Capacity + ep.row_origin + ctx.tileId) * 256ULL;
            cmd::StoreCmd<HeadDma>::issue(ctx, dst_addr / 16, gm, signals::kPipelineLoadBase + cur * 2 + h_local);
            if constexpr (EmitMeans) {
                emit_q_mean(ctx, dst_addr, block, h_local, h, ep);
            }
        }
    };

    template<unsigned VP>
    static TK_DEVICE_INLINE void pack_k_vp(uint64_t hc, uint64_t kt) {
        const uint64_t s    = hc + VP * 1024;
        const uint64_t d    = kt + VP * 512;
        const uint64_t ctrl = Cmd::Packed | Cmd::addresses(s, d) | Cmd::Sync | (signals::kPack256CBase + VP);
        tiiny::vector::issueSplit<VP>(Cmd::Pack, ctrl, K_PACK_OUT, HEAD_FULL, Cmd::buffers(s, d));
    }

    template<unsigned VP>
    static TK_DEVICE_INLINE void pack_v_vp(uint64_t kt, uint64_t pd) {
        const uint64_t s    = kt + VP * 1024;
        const uint64_t d    = pd + VP * 512;
        const uint64_t ctrl = Cmd::Packed | Cmd::addresses(s, d) | Cmd::Sync | (signals::kPack256CBase + VP);
        tiiny::vector::issueSplit<VP>(Cmd::Pack, ctrl, V_PACK_OUT, V_PACK_IN, Cmd::buffers(s, d));
    }

    struct KOutput {
        static constexpr bool HasMean = EmitMeans;

        static HDPL_KEYWORD_DEVICE void finish_head_a(Context &ctx, unsigned block, unsigned h_local,
                                                      const EpilogueContext &ep) {
            const uint64_t out_addr = (block & 1) ? BLOCK_OUT_1 : BLOCK_OUT_0;
            qk_norm_part_a<false>(ctx, out_addr, h_local, ep.qk_eps_bits);
            qk_norm_part_b<true>(NORM_K_ADDR, HEAD_CONTIG_0);
            constexpr uint64_t hc = HEAD_CONTIG_0 / 16;
            constexpr uint64_t kt = KV_TRANS / 16;
            pack_k_vp<0>(hc, kt);
            pack_k_vp<1>(hc, kt);
            pack_k_vp<2>(hc, kt);
            pack_k_vp<3>(hc, kt);
            sync::waitAll<signals::kPack256CBase, 4>();
            barrier::alignCmdInThisCore(ctx);
            if constexpr (EmitMeans) {
                const unsigned h = ctx.coreId * (Heads / 2) + block * 2 + h_local;
                emit_k_mean(ctx, HEAD_CONTIG_0, block, h_local, h, ep);
            }
        }

        static HDPL_KEYWORD_DEVICE void finish_head_b(Context &ctx, unsigned block, unsigned h_local,
                                                      const EpilogueContext &ep) {
            const unsigned cur    = block & 1;
            const uint64_t p_base = cur ? KV_PACK_1 : KV_PACK_0;
            constexpr uint64_t kt = KV_TRANS / 16;
#pragma unroll
            for (unsigned step = 1; step <= 4; ++step) {
                const unsigned target = (ctx.tileId + step) & 3U;
                const uint64_t src    = kt + (target >> 1) * 1024 + (target & 1) * 4;
                const uint64_t dst    = KV_RECV / 16 + ctx.tileId * 512;
                const uint64_t route  = SmCmd::route(1ULL << (2 * target + ctx.corePhyId), 1ULL << ctx.chipId);
                const uint64_t sig    = target == ctx.tileId ? SmCmd::Local : SmCmd::Remote;
                const uint64_t ctrl =
                    (signals::kGatherBase + ctx.tileId) | sig | SmCmd::addresses(src, dst) | (5ULL << 30);
                dma::issueRowCopy(route, ctrl, KExOut, KExIn, SmCmd::buffers(src, dst));
            }
            sync::waitAll<signals::kGatherBase, 4>();
            if (block >= 2) {
                sync::wait(signals::kPipelineLoadBase + cur * 2 + h_local);
            }
            barrier::alignCmdInThisCore(ctx);
            barrier::rvWaitForSyncCmdDone(ctx);

            const uint64_t pack_dst = p_base + h_local * 32768;
            barrier::alignRvInThisTile(ctx);
            detail::transpose_k_64x512_hart(KV_RECV, pack_dst, 0);
            barrier::rvWaitForRvvDone(ctx);
            barrier::alignRvInThisTile(ctx);

            const unsigned h = ctx.coreId * (Heads / 2) + block * 2 + h_local;
            const uint64_t gm =
                ep.out_gm + (uint64_t(h) * 128ULL + (ctx.tileId & 1) * 64ULL) * Capacity + ep.row_origin +
                (ctx.tileId >> 1) * 512ULL;
            cmd::StoreCmd<KStore>::issue(ctx, pack_dst / 16, gm, signals::kPipelineLoadBase + cur * 2 + h_local);
        }
    };

    struct VOutput {
        static constexpr bool HasMean = false;

        static HDPL_KEYWORD_DEVICE void finish_head_a(Context &ctx, unsigned block, unsigned h_local,
                                                      const EpilogueContext &) {
            const uint64_t out_addr = (block & 1) ? BLOCK_OUT_1 : BLOCK_OUT_0;
            const uint64_t src_b    = out_addr / 16 + h_local * 16;
            constexpr uint64_t hc   = HEAD_CONTIG_0 / 16;
            constexpr uint64_t kp   = KEEP_ADDR / 16;
            Cmd::binary_strided<0>(Cmd::MaskMul, src_b + 0 * 2048, kp + 0 * 1024, hc + 0 * 1024, HEAD_FULL, BLOCK_HEAD,
                                   HEAD_FULL, Cmd::FP16, Cmd::Sync | (signals::kVectorReduceBase + 0));
            Cmd::binary_strided<1>(Cmd::MaskMul, src_b + 1 * 2048, kp + 1 * 1024, hc + 1 * 1024, HEAD_FULL, BLOCK_HEAD,
                                   HEAD_FULL, Cmd::FP16, Cmd::Sync | (signals::kVectorReduceBase + 1));
            Cmd::binary_strided<2>(Cmd::MaskMul, src_b + 2 * 2048, kp + 2 * 1024, hc + 2 * 1024, HEAD_FULL, BLOCK_HEAD,
                                   HEAD_FULL, Cmd::FP16, Cmd::Sync | (signals::kVectorReduceBase + 2));
            Cmd::binary_strided<3>(Cmd::MaskMul, src_b + 3 * 2048, kp + 3 * 1024, hc + 3 * 1024, HEAD_FULL, BLOCK_HEAD,
                                   HEAD_FULL, Cmd::FP16, Cmd::Sync | (signals::kVectorReduceBase + 3));
            sync::waitAll<signals::kVectorReduceBase, 4>();
            barrier::alignCmdInThisCore(ctx);

            using SC = cmd::StripeCopy<256>;
#pragma unroll
            for (unsigned step = 1; step <= 4; ++step) {
                const unsigned target = (ctx.tileId + step) & 3U;
                const uint64_t src    = hc + target * 4;
                const uint64_t dst    = KV_RECV / 16 + ctx.tileId * 1024;
                const uint64_t route  = SmCmd::route(1ULL << (2 * target + ctx.corePhyId), 1ULL << ctx.chipId);
                const uint64_t sig    = target == ctx.tileId ? SmCmd::Local : SmCmd::Remote;
                const uint64_t ctrl =
                    (signals::kGatherBase + ctx.tileId) | sig | SmCmd::addresses(src, dst) | (5ULL << 30);
                dma::issueRowCopy(route, ctrl, SC::output, SC::input, SmCmd::buffers(src, dst));
            }
            sync::waitAll<signals::kGatherBase, 4>();
            barrier::alignCmdInThisCore(ctx);
        }

        static HDPL_KEYWORD_DEVICE void finish_head_b(Context &ctx, unsigned block, unsigned h_local,
                                                      const EpilogueContext &ep) {
            const unsigned cur    = block & 1;
            const uint64_t p_base = cur ? KV_PACK_1 : KV_PACK_0;
            if (block >= 2) {
                sync::wait(signals::kPipelineLoadBase + cur * 2 + h_local);
            }
            barrier::rvWaitForSyncCmdDone(ctx);

            barrier::alignRvInThisTile(ctx);
            detail::transpose_v_32x1024_hart(KV_RECV, KV_TRANS, 0);
            barrier::rvWaitForRvvDone(ctx);
            barrier::alignRvInThisTile(ctx);

            const uint64_t pack_dst = p_base + h_local * 32768;
            constexpr uint64_t kt   = KV_TRANS / 16;
            const uint64_t pd       = pack_dst / 16;
            pack_v_vp<0>(kt, pd);
            pack_v_vp<1>(kt, pd);
            pack_v_vp<2>(kt, pd);
            pack_v_vp<3>(kt, pd);
            sync::waitAll<signals::kPack256CBase, 4>();

            const unsigned h  = ctx.coreId * (Heads / 2) + block * 2 + h_local;
            const uint64_t gm = ep.out_gm + (uint64_t(h) * 128ULL + ctx.tileId * 32ULL) * Capacity + ep.row_origin;
            cmd::StoreCmd<VStore>::issue(ctx, pd, gm, signals::kPipelineLoadBase + cur * 2 + h_local);
        }
    };

    using QProj      = tiiny::te::StreamGemm<ProjPlan, QOutput>;
    using KProj      = tiiny::te::StreamGemm<ProjPlan, KOutput>;
    using VProj      = tiiny::te::StreamGemm<ProjPlan, VOutput>;
    using QkvWeights = tiiny::te::PackedWeights<QProj>;
    using KWeights   = tiiny::te::PackedWeights<KProj>;
    using VWeights   = tiiny::te::PackedWeights<VProj>;

    template<typename Proj, unsigned Step>
    static TK_DEVICE_INLINE void issue_step(Context &ctx, uint64_t mantissa,
                                            unsigned block) {
        tiiny::tile::issue_gemm_step<Proj, Step>(ctx, mantissa, block);
    }

    // Overlaps block (b-1) head epilogues across block b's TE steps 1..4, and primes the next
    // projection immediately after the final TE issue.
    template<typename Proj, typename Epilogue, bool FirstBatch, typename PrimeNext>
    static HDPL_KEYWORD_DEVICE void project_overlapped(Context &ctx, typename Proj::Weights weights,
                                                       const EpilogueContext &ep, PrimeNext &&prime_next) {
        sync::wait(signals::kParamLoadDone);
        if constexpr (!FirstBatch) {
            barrier::alignCmdInThisCore(ctx);
            Proj::template Batch<0>::fetch(ctx, weights.mantissa, 0);
        }
        for (unsigned block = 0; block < ProjShape::Blocks; ++block) {
            barrier::alignCmdInThisCore(ctx);
            Proj::template Batch<1>::fetch(ctx, weights.mantissa, block);
            Proj::template Batch<0>::stage(ctx, block);
            if (block) {
                sync::wait(signals::kTensorDone);
                transfer_block(ctx, ((block - 1) & 1) ? BLOCK_OUT_1 : BLOCK_OUT_0);
            }
            constexpr tiiny::te::ProjectionConfig PROJECTION{
                .rows         = ProjShape::Rows,
                .groups       = ProjShape::Groups,
                .input        = ProjPlan::Input,
                .temp         = ProjPlan::Temp,
                .single_macro = Proj::SingleMacro,
            };
            tiiny::te::issueProjection<PROJECTION, 0>(block);

            issue_step<Proj, 1>(ctx, weights.mantissa, block);
            if (block) {
                Epilogue::finish_head_a(ctx, block - 1, 0, ep);
            }
            issue_step<Proj, 2>(ctx, weights.mantissa, block);
            if (block) {
                Epilogue::finish_head_b(ctx, block - 1, 0, ep);
            }
            issue_step<Proj, 3>(ctx, weights.mantissa, block);
            if (block) {
                Epilogue::finish_head_a(ctx, block - 1, 1, ep);
            }
            issue_step<Proj, 4>(ctx, weights.mantissa, block);
            if (block) {
                Epilogue::finish_head_b(ctx, block - 1, 1, ep);
            }
            issue_step<Proj, 5>(ctx, weights.mantissa, block);
        }

        prime_next();
        sync::wait(signals::kTensorDone);
        const unsigned last = ProjShape::Blocks - 1;
        transfer_block(ctx, (last & 1) ? BLOCK_OUT_1 : BLOCK_OUT_0);
        Epilogue::finish_head_a(ctx, last, 0, ep);
        Epilogue::finish_head_b(ctx, last, 0, ep);
        Epilogue::finish_head_a(ctx, last, 1, ep);
        Epilogue::finish_head_b(ctx, last, 1, ep);
        sync::waitAll<signals::kPipelineLoadBase, 4>();
        if constexpr (Epilogue::HasMean) {
            if (ctx.tileId == 0) {
                sync::waitAll<signals::kPipelineStoreBase, 2>();
            }
        }
    }

    static HDPL_KEYWORD_DEVICE void run(Context &ctx, float norm_eps, float qk_eps) {
        if (!tiiny::feature::packSupported(ctx)) {
            return;
        }
        const unsigned hart         = ctx.hartId % 4;
        const uint64_t hidden_gm    = ctx.variableMemSpaces[PortSlots::Hidden];
        const uint64_t cos_gm       = ctx.variableMemSpaces[PortSlots::Cos];
        const uint64_t sin_gm       = ctx.variableMemSpaces[PortSlots::Sin];
        const uint64_t keep_gm      = ctx.variableMemSpaces[PortSlots::Keep];
        const uint64_t rows_gm      = ctx.variableMemSpaces[PortSlots::Rows];
        const uint64_t shift1_gm    = ctx.variableMemSpaces[PortSlots::Shift1];
        const uint64_t scale1_gm    = ctx.variableMemSpaces[PortSlots::Scale1];
        const uint64_t active_gm    = ctx.variableMemSpaces[PortSlots::Active];
        const uint64_t norm1_w_gm   = ctx.variableMemSpaces[PortSlots::Norm1Weight];
        const uint64_t norm_q_gm    = ctx.variableMemSpaces[PortSlots::NormQWeight];
        const uint64_t norm_k_gm    = ctx.variableMemSpaces[PortSlots::NormKWeight];
        const uint64_t to_q_weights = ctx.variableMemSpaces[PortSlots::ToQ];
        const uint64_t to_k_weights = ctx.variableMemSpaces[PortSlots::ToK];
        const uint64_t to_v_weights = ctx.variableMemSpaces[PortSlots::ToV];
        const uint64_t q_out_gm     = ctx.variableMemSpaces[PortSlots::QOut];
        const uint64_t k_out_gm     = ctx.variableMemSpaces[PortSlots::KOut];
        const uint64_t v_out_gm     = ctx.variableMemSpaces[PortSlots::VOut];
        uint64_t q_mean_gm          = 0ULL;
        uint64_t k_mean_gm          = 0ULL;
        if constexpr (EmitMeans) {
            q_mean_gm = ctx.variableMemSpaces[PortSlots::QMeanOut];
            k_mean_gm = ctx.variableMemSpaces[PortSlots::KMeanOut];
        }

        if (hart == 0) {
            cmd::LoadCmd<ActiveLoad>::issue(ctx, active_gm, ROWS_ADDR / 16, signals::kParamLoadDone);
            sync::wait(signals::kParamLoadDone);
            barrier::rvWaitForSyncCmdDone(ctx);
        }
        barrier::alignRvInThisTile(ctx);
        uint32_t active_val = 0;
        tiiny::tile::scalar::read_groups(ROWS_ADDR, &active_val, 1);
        barrier::rvWaitForRvvDone(ctx);
        barrier::alignRvInThisTile(ctx);

        const int32_t signed_active = static_cast<int32_t>(active_val);
        const unsigned windows      = signed_active > 0 ? ((static_cast<unsigned>(signed_active) - 1) / Rows + 1) : 0;
        const unsigned num_windows  = windows < MaxWindows ? windows : MaxWindows;
        if (num_windows == 0) {
            if (hart == 0) {
                zero_tail_means(ctx, q_mean_gm, k_mean_gm, 0);
            }
            return;
        }

        if (hart != 0) {
            for (unsigned w = 0; w < num_windows; ++w) {
                for (unsigned block = 0; block < ProjShape::Blocks; ++block) {
                    const uint64_t p_base = (block & 1) ? KV_PACK_1 : KV_PACK_0;
                    for (unsigned h_local = 0; h_local < 2; ++h_local) {
                        barrier::alignRvInThisTile(ctx);
                        detail::transpose_k_64x512_hart(KV_RECV, p_base + h_local * 32768, hart);
                        barrier::rvWaitForRvvDone(ctx);
                        barrier::alignRvInThisTile(ctx);
                    }
                }
                for (unsigned block = 0; block < ProjShape::Blocks; ++block) {
                    for (unsigned h_local = 0; h_local < 2; ++h_local) {
                        barrier::alignRvInThisTile(ctx);
                        detail::transpose_v_32x1024_hart(KV_RECV, KV_TRANS, hart);
                        barrier::rvWaitForRvvDone(ctx);
                        barrier::alignRvInThisTile(ctx);
                    }
                }
            }
            return;
        }

        const uint16_t qk_eps_bits = tiiny::tile::scalar::f32_to_f16_bits(qk_eps);
        load_static_metadata(ctx, norm1_w_gm, shift1_gm, scale1_gm, norm_q_gm, norm_k_gm);
        // Phase 1 scratch lives in EP_BASE, so zero-page padding survives across all windows.
        QProj::initialize(ctx, QkvWeights::zeros(to_q_weights));

        uint32_t group_ids[Groups];
        for (unsigned w = 0; w < num_windows; ++w) {
            const unsigned row_origin = w * Rows;
            const uint64_t hidden_win = hidden_gm + uint64_t(row_origin) * FULL_ROW_BYTES;
            cmd::LoadCmd<RowsLoad>::issue(ctx, rows_gm + uint64_t(w) * 256ULL, ROWS_ADDR / 16, signals::kParamLoadDone);
            sync::wait(signals::kParamLoadDone);
            barrier::rvWaitForSyncCmdDone(ctx);
            tiiny::tile::scalar::read_groups(ROWS_ADDR, group_ids, Groups);
            barrier::rvWaitForRvvDone(ctx);

            const uint64_t win_off = (uint64_t(row_origin) + ctx.tileId) * 256ULL;
            cmd::LoadCmd<HeadDma>::issue(ctx, cos_gm + win_off, COS_ADDR / 16, signals::kPipelineLoadBase + 0);
            cmd::LoadCmd<HeadDma>::issue(ctx, sin_gm + win_off, SIN_ADDR / 16, signals::kPipelineLoadBase + 1);
            cmd::LoadCmd<HeadDma>::issue(ctx, keep_gm + win_off, KEEP_ADDR / 16, signals::kPipelineLoadBase + 2);
            sync::waitAll<signals::kPipelineLoadBase, 3>();

            normalize_and_pack(ctx, hidden_win, group_ids, norm_eps);

            QProj::template prime<false>(ctx, QkvWeights::at(ctx, to_q_weights));

            EpilogueContext q_ep{q_out_gm, q_mean_gm, row_origin, w, qk_eps_bits};
            project_overlapped<QProj, QOutput, false>(
                ctx, QkvWeights::at(ctx, to_q_weights), q_ep,
                [&]() { KProj::template prime<true>(ctx, KWeights::at(ctx, to_k_weights)); });

            EpilogueContext k_ep{k_out_gm, k_mean_gm, row_origin, w, qk_eps_bits};
            project_overlapped<KProj, KOutput, true>(
                ctx, KWeights::at(ctx, to_k_weights), k_ep,
                [&]() { VProj::template prime<true>(ctx, VWeights::at(ctx, to_v_weights)); });

            EpilogueContext v_ep{v_out_gm, 0ULL, row_origin, w, qk_eps_bits};
            project_overlapped<VProj, VOutput, true>(ctx, VWeights::at(ctx, to_v_weights), v_ep, []() {});

            barrier::rvWaitForAllCmd(ctx);
            if (w + 1 < num_windows) {
                barrier::alignCmdInThisCore(ctx);
            }
        }
        zero_tail_means(ctx, q_mean_gm, k_mean_gm, num_windows);
    }
};
} // namespace tiiny::qkv