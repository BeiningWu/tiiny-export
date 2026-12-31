#pragma once
// Dual-core KV-head-sharded mask-aware GQA FlashAttention (D=256, K_TILE=256).
// Reuses XH2 HMFP8 WB broadcast, score exchange, and online softmax patterns from causal/.
#include <cstdint>
#include <tiiny/kernel.h>
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/lookup.h>
#include <tiiny/xh2/core/nl_table.h>
#include <tiiny/xh2/core/signals.h>
#include <tiiny/xh2/isa/local_dma.h>
#include <tiiny/xh2/isa/route.h>
#include <tiiny/xh2/isa/sm_dma.h>
#include <tiiny/xh2/isa/target.h>
#include <tiiny/xh2/isa/tensor_cmd.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include <tiiny/xh2/mem/transpose_issue.h>
#include <tiiny/xh2/mem/weight_dma.h>
#include <tiiny/xh2/tile/value_group.h>

namespace tiiny::gqa_sliding {
using Copy   = cmd::SmDmaCmd;
using Vector = cmd::VectorCmd;

namespace done {
constexpr unsigned KEYS      = 96;
constexpr unsigned VALUES    = 97;
constexpr unsigned KEY_LANES = 98;
constexpr unsigned VAL_LANES = 99;
constexpr unsigned QUERY     = 100;
constexpr unsigned MASK      = 101;
constexpr unsigned RESULT    = 102;
constexpr unsigned TRANSPOSE = 112; // 4: 112..115
constexpr unsigned EXCHANGE  = 120; // 4: 120..123
constexpr unsigned BIAS      = 128; // 4: 128..131
constexpr unsigned WEIGHT    = 136; // 16: 136..151
constexpr unsigned LOAD_K0   = 152;
constexpr unsigned LOAD_V0   = 153;
constexpr unsigned LOAD_K1   = 154;
constexpr unsigned LOAD_V1   = 155;
constexpr unsigned ROW0      = 156; // 4: 156..159
} // namespace done

template<typename Config>
struct Geom {
    static constexpr unsigned SEQ_LEN     = Config::SeqLen;
    static constexpr unsigned KV_LEN      = Config::KvLen;
    static constexpr unsigned HEADS_Q     = Config::NumHeads;
    static constexpr unsigned HEADS_KV    = Config::NumKvHeads;
    static constexpr unsigned CORE_HKV    = HEADS_KV / 2;
    static constexpr unsigned GROUP_SIZE  = Config::GroupSize;
    static constexpr unsigned D           = Config::HeadDim;
    static constexpr unsigned Q_TILE      = Config::QTile;
    static constexpr unsigned REAL_Q_ROWS = Config::RealQRows;
    static constexpr unsigned Q_ROWS      = Config::QRows;
    static constexpr unsigned PER_TILE    = Q_ROWS / 4;
    static constexpr unsigned K_TILE      = 256;
    static constexpr unsigned GROUP       = 64;
    static constexpr unsigned TILES       = 4;
    static constexpr unsigned WORD_BYTES  = 16;
    static constexpr unsigned FP16_ROW    = D * 2;     // 512 B
    static constexpr unsigned TILE_BYTES  = D / TILES; // 64 B (64 G32E8 elements)
    static constexpr unsigned TILE_WORDS  = 4;         // 64 B = 4 SM words
    static constexpr unsigned GROUP_WORDS = GROUP * 4; // 256 words
    static constexpr unsigned LANE_WORDS  = 256 * 2;   // 512 words per half (256 keys * 2 words)
    static constexpr unsigned HALF_WORDS  = 2;
    static constexpr unsigned BANK_ROWS   = 3;
    static constexpr unsigned BANK_HEIGHT = 192;
    static constexpr unsigned BANK_WORDS  = BANK_HEIGHT * HALF_WORDS; // 384 words
    static constexpr unsigned SCALAR_W    = PER_TILE * 4;
    static constexpr unsigned ROW_WORDS   = K_TILE / 8; // 32 words = 256 FP16

    static_assert(D == 256 && Q_ROWS % 4 == 0 && KV_LEN % K_TILE == 0);
    static_assert(BANK_ROWS * BANK_WORDS == cmd::WbLayout::BIAS.value);
};

TK_DEVICE_INLINE void fence(Context &ctx) {
    sync::command_barrier_4t(ctx);
}

template<typename Config>
TK_DEVICE_INLINE void clear_bias(Context &ctx) {
    using namespace cmd;
    using G                   = Geom<Config>;
    constexpr unsigned ZERO_W = Config::Sm::zero / G::WORD_BYTES;
    constexpr unsigned WORDS  = 2 * G::TILE_WORDS; // 8 words = 128 B = 64 FP16 biases per tile.
    Vector::clear_bytes<0>(ZERO_W, linearLayout(WORDS), done::RESULT);
    sync::wait(done::RESULT);
    constexpr auto bias = WbLayout::BIAS;
    for (unsigned lane = 0; lane < 4; ++lane) {
        const auto control = WeightBufferCmd::control(SmWord{ZERO_W}, bias, done::BIAS + lane);
        dma::loadWeight<0>(ctx, WeightBufferCmd::target(0, lane), control, linearLayout(WORDS),
                           WeightBufferCmd::buffer(ZERO_W));
    }
    sync::waitAll<done::BIAS, 4>();
}

template<unsigned Mask>
TK_DEVICE_INLINE void load_bank(Context &ctx, unsigned lane, unsigned src, unsigned row, unsigned count,
                                unsigned signal) {
    using namespace cmd;
    const bool outside = Mask && !(Mask & (1u << ctx.tileId));
    const auto control =
        WeightBufferCmd::control(SmWord{src}, WbWord{384 * row}, signal, WeightFormat::HMFP8, outside);
    dma::loadWeight<Mask>(ctx, WeightBufferCmd::target(0, lane), control, linearLayout(count * 2),
                          WeightBufferCmd::buffer(src));
}

TK_DEVICE_INLINE void broadcast_wb(Context &ctx, unsigned half, unsigned src, unsigned row, unsigned count,
                                   unsigned signal) {
    const unsigned lane = (ctx.tileId % 2) * 2 + half;
    if (ctx.tileId < 2) {
        load_bank<0b0101>(ctx, lane, src, row, count, signal);
    } else {
        load_bank<0b1010>(ctx, lane, src, row, count, signal);
    }
}

TK_DEVICE_INLINE void wait_broadcast(unsigned tile) {
    for (unsigned owner = 0; owner < 4; ++owner) {
        if (owner == tile || owner / 2 == tile % 2) {
            for (unsigned i = 0; i < 4; ++i) {
                sync::wait(done::WEIGHT + owner * 4 + i);
            }
        }
    }
}

template<typename Config>
TK_DEVICE inline void project_te(Context &ctx, cmd::TensorCmd command) {
    using cmd::TensorCmd;
    fence(ctx);
    const auto target = cmd::Target::from(ctx);
    command.layout |= TensorCmd::mapping(target.auto_map(false));
    TensorCmd::issue(command.control, command.feature, command.layout, command.shape, command.residual,
                     command.buffers);
    sync::wait(signals::kTensorDone);
    fence(ctx);
}

template<typename Config>
TK_DEVICE inline void split_lanes(Context &ctx, unsigned src, unsigned dst, unsigned signal) {
    using namespace cmd;
    using G                = Geom<Config>;
    constexpr auto strides = TensorStrides<G::LANE_WORDS, G::HALF_WORDS, Consecutive::Channels>::bits;
    const auto output      = tensor_layout(tensor_shape(G::K_TILE, 2, G::HALF_WORDS, 8, 12), strides);
    const auto input       = VectorLayout<1, 1, G::TILE_WORDS, G::TILE_WORDS, 0, Consecutive::Channels, 8>::with_width(G::K_TILE);
    dma::stageWeight(ctx, Copy::addresses(src, dst) | Copy::C16x16 | Copy::Local | signal, output, input,
                     Copy::buffers(src, dst));
}

template<typename Config>
TK_DEVICE inline void transpose_keys(unsigned src, unsigned dst) {
    using namespace cmd;
    using G                        = Geom<Config>;
    constexpr unsigned block_words = G::TILES * G::GROUP_WORDS;
    const auto shape               = tensor_shape(1, G::GROUP, G::TILE_WORDS, 8, 8);
    const auto input               = tensor_layout(shape, TensorStrides<G::TILES * G::TILE_WORDS, block_words, Consecutive::Channels>::bits);
    const auto output              = tensor_layout(shape, TensorStrides<G::TILE_WORDS, block_words, Consecutive::Channels>::bits);
    for (unsigned i = 0; i < G::TILES; ++i) {
        const unsigned s = src + i * G::TILE_WORDS;
        const unsigned d = dst + i * G::GROUP_WORDS;
        dma::issueTranspose(Copy::Transpose, Copy::Local | Copy::addresses(s, d) | (done::TRANSPOSE + i), output, input,
                            0, 0, 0, Copy::buffers(s, d));
    }
    sync::waitAll<done::TRANSPOSE, G::TILES>();
}

template<typename Config>
TK_DEVICE inline void load_and_pack_q(Context &ctx, uint64_t q_base, unsigned h_kv_g, unsigned q0) {
    using namespace cmd;
    using G                   = Geom<Config>;
    using Sm                  = typename Config::Sm;
    constexpr unsigned Q_FP16 = Sm::query_fp16 / 16;
    constexpr unsigned Q_PACK = Sm::packed_query / 16;
    if constexpr (G::REAL_Q_ROWS < G::Q_ROWS) {
        Vector::clear_bytes<0>(Q_FP16, linearLayout(G::Q_ROWS * 8), done::RESULT);
        sync::wait(done::RESULT);
    }
    using QLoad = LocalDma<{.rows = G::Q_TILE, .row_bytes = 128, .pitch_bytes = 512}>;
    for (unsigned g = 0; g < G::GROUP_SIZE; ++g) {
        const unsigned h_q = h_kv_g * G::GROUP_SIZE + g;
        const uint64_t src = q_base + (uint64_t(h_q) * G::SEQ_LEN + q0) * G::FP16_ROW + ctx.tileId * 128;
        LoadCmd<QLoad>::issue(ctx, src, Q_FP16 + g * G::Q_TILE * 8, done::QUERY);
        sync::wait(done::QUERY);
    }
    vector::issueSplit<0>(Vector::Pack, Vector::Packed | Vector::Sync | Vector::addresses(Q_FP16, Q_PACK) | done::QUERY,
                          linearLayout(G::Q_ROWS * 4), linearLayout(G::Q_ROWS * 8), Vector::buffers(Q_FP16, Q_PACK));
    sync::wait(done::QUERY);
}

template<typename Config>
TK_DEVICE inline void issue_kv_load(Context &ctx, uint64_t k_base, uint64_t v_base, unsigned h_kv_g, unsigned k0,
                                    unsigned buf) {
    using namespace cmd;
    using G                 = Geom<Config>;
    using Sm                = typename Config::Sm;
    const unsigned k_dst    = (buf == 0 ? Sm::key_fp16 : Sm::key_fp16_1) / 16;
    const unsigned v_dst    = (buf == 0 ? Sm::val_fp16 : Sm::val_fp16_1) / 16;
    const unsigned k_sig    = buf == 0 ? done::LOAD_K0 : done::LOAD_K1;
    const unsigned v_sig    = buf == 0 ? done::LOAD_V0 : done::LOAD_V1;
    const uint64_t head_off = uint64_t(h_kv_g) * G::KV_LEN * G::FP16_ROW + uint64_t(k0) * G::FP16_ROW;
    LoadCmd<LinearDma<G::GROUP * G::FP16_ROW>>::issue(ctx, k_base + head_off + ctx.tileId * G::GROUP * G::FP16_ROW,
                                                      k_dst, k_sig);
    using VLoad = LocalDma<{.rows = G::K_TILE, .row_bytes = 128, .pitch_bytes = 512}>;
    LoadCmd<VLoad>::issue(ctx, v_base + head_off + ctx.tileId * 128, v_dst, v_sig);
}

template<typename Config>
TK_DEVICE inline void prepare_kv_from_buf(Context &ctx, unsigned buf) {
    using namespace cmd;
    using G                    = Geom<Config>;
    using Sm                   = typename Config::Sm;
    const unsigned k_src       = (buf == 0 ? Sm::key_fp16 : Sm::key_fp16_1) / 16;
    const unsigned v_src       = (buf == 0 ? Sm::val_fp16 : Sm::val_fp16_1) / 16;
    const unsigned k_sig       = buf == 0 ? done::LOAD_K0 : done::LOAD_K1;
    const unsigned v_sig       = buf == 0 ? done::LOAD_V0 : done::LOAD_V1;
    constexpr unsigned KEYS    = Sm::keys / 16;
    constexpr unsigned K_TRANS = Sm::keys_transposed / 16;
    constexpr unsigned K_LANES = Sm::key_lanes / 16;
    constexpr unsigned VALUES  = Sm::values / 16;
    constexpr unsigned V_LANES = Sm::value_lanes / 16;

    sync::wait(k_sig);
    vector::issueSplit<0>(Vector::Pack, Vector::Packed | Vector::Sync | Vector::addresses(k_src, KEYS) | done::KEY_LANES,
                          linearLayout(G::GROUP * 16), linearLayout(G::GROUP * 32), Vector::buffers(k_src, KEYS));
    sync::wait(done::KEY_LANES);
    transpose_keys<Config>(KEYS, K_TRANS);
    split_lanes<Config>(ctx, K_TRANS, K_LANES, done::KEY_LANES);

    sync::wait(v_sig);
    for (unsigned n = 0; n < 4; ++n) {
        tile::pack_value_group<Sm::val_trans / 16, Sm::val_pack / 16>(v_src + n * 512, VALUES + n * 256);
    }
    split_lanes<Config>(ctx, VALUES, V_LANES, done::VAL_LANES);
    sync::wait(done::KEY_LANES);
    sync::wait(done::VAL_LANES);
}

template<typename Config>
TK_DEVICE inline void load_kv_tile(Context &ctx, uint64_t k_base, uint64_t v_base, unsigned h_kv_g, unsigned k0) {
    issue_kv_load<Config>(ctx, k_base, v_base, h_kv_g, k0, 0);
    prepare_kv_from_buf<Config>(ctx, 0);
}

template<typename Config>
TK_DEVICE inline void store_output_tile(Context &ctx, uint64_t out_base, unsigned h_kv_g, unsigned q0) {
    using namespace cmd;
    using G                  = Geom<Config>;
    using Sm                 = typename Config::Sm;
    constexpr unsigned OUT_W = Sm::output / 16;
    device::barrier::rvWaitForAllCmd(ctx);
    using OutHalf = LocalDma<{.rows = G::Q_TILE, .row_bytes = 64, .pitch_bytes = G::HEADS_Q * G::FP16_ROW},
                             {.rows = G::Q_TILE, .row_bytes = 64, .pitch_bytes = 128}>;
    for (unsigned g = 0; g < G::GROUP_SIZE; ++g) {
        const unsigned h_q = h_kv_g * G::GROUP_SIZE + g;
        const uint64_t dst = out_base + (uint64_t(q0) * G::HEADS_Q + h_q) * G::FP16_ROW + ctx.tileId * 64;
        const unsigned sm  = OUT_W + g * G::Q_TILE * 8;
        StoreCmd<OutHalf>::issue(ctx, sm, dst, signals::kStoreDone);
        sync::wait(signals::kStoreDone);
        StoreCmd<OutHalf>::issue(ctx, sm + 4, dst + 256, signals::kStoreDone);
        sync::wait(signals::kStoreDone);
    }
    device::barrier::rvWaitForAllCmd(ctx);
}

template<unsigned Rows>
TK_DEVICE inline void duplicate_scalars(Context &ctx, unsigned base) {
    device::barrier::rvWaitForAllCmd(ctx);
    for (unsigned i = 0; i < Rows; ++i) {
        auto *line      = reinterpret_cast<uint16_t *>(uint64_t(base) * 16 + i * 64);
        const auto row  = __riscv_vle16_v_u16m1(line, 32);
        const auto bits = tiiny::vec::lane_bits(__riscv_vreinterpret_v_u16m1_f16m1(row), 0);
        __riscv_vse16_v_u16m1(line, __riscv_vmv_v_x_u16m1(bits, 32), 32);
    }
    device::barrier::rvWaitForRvvDone(ctx);
}

template<typename Config>
TK_DEVICE inline void compute_k_step(Context &ctx, uint64_t mask_base, unsigned q0, unsigned k0) {
    using namespace cmd;
    using G                    = Geom<Config>;
    using Sm                   = typename Config::Sm;
    constexpr unsigned Q_PACK  = Sm::packed_query / 16;
    constexpr unsigned K_LANES = Sm::key_lanes / 16;
    constexpr unsigned V_LANES = Sm::value_lanes / 16;
    constexpr unsigned SCORES  = Sm::scores / 16;
    constexpr unsigned ROWS    = Sm::rows / 16;
    constexpr unsigned MASK_B  = Sm::mask_buf / 16;
    constexpr unsigned PROBS   = Sm::probs / 16;
    constexpr unsigned P_ROWS  = Sm::packed_rows / 16;
    constexpr unsigned P_COLS  = Sm::packed_cols / 16;
    constexpr unsigned OUT_W   = Sm::output / 16;
    constexpr unsigned PV_W    = Sm::pv_out / 16;
    constexpr unsigned F_MAX   = Sm::first_max / 16;
    constexpr unsigned N_MAX   = Sm::next_max / 16;
    constexpr unsigned MAX_W   = Sm::maximum / 16;
    constexpr unsigned EXP_D   = Sm::exp_delta / 16;
    constexpr unsigned F_SUM   = Sm::first_sum / 16;
    constexpr unsigned N_SUM   = Sm::next_sum / 16;
    constexpr unsigned S_SUM   = Sm::scaled_sum / 16;
    constexpr unsigned TOT_W   = Sm::total / 16;
    constexpr unsigned INV_W   = Sm::inverse / 16;
    constexpr unsigned FAC_W   = Sm::factor / 16;
    constexpr unsigned CMP_W   = Sm::mask_cmp / 16;
    constexpr unsigned ALL_F   = Sm::all_factors / 16;
    constexpr unsigned BITS    = channel_bits_for_width(G::Q_ROWS <= 256 ? G::Q_ROWS : 256);
    constexpr auto SCALAR      = linearLayout(4);
    constexpr auto RED_L       = linearLayout(G::SCALAR_W);
    const unsigned tile        = ctx.tileId;
    const bool second          = (k0 != 0);

    // 1. Q @ K^T -> SCORES [Q_ROWS, 256] (C32x16 across 4 tiles).
#pragma unroll
    for (unsigned half = 0; half < 2; ++half) {
        const unsigned src = K_LANES + half * G::LANE_WORDS;
        const unsigned sig = done::WEIGHT + tile * 4 + half * 2;
        broadcast_wb(ctx, half, src, 0, G::BANK_HEIGHT, sig);
        broadcast_wb(ctx, half, src + G::BANK_WORDS, 2, G::K_TILE - G::BANK_HEIGHT, sig + 1);
    }
    wait_broadcast(tile);
    const uint64_t qk_shape = (G::Q_ROWS <= 256)
                                  ? TensorShape<4, 1, 1, BITS>::with_width(G::Q_ROWS)
                                  : TensorShape<4, G::GROUP_SIZE, G::Q_TILE, 8>::bits;
    const uint64_t q_stride =
        (G::Q_ROWS <= 256) ? TensorStrides<0, 4>::bits : TensorStrides<4, 4 * G::Q_TILE>::bits;
    const uint64_t s_stride =
        (G::Q_ROWS <= 256) ? TensorStrides<0, 8>::bits : TensorStrides<8, 8 * G::Q_TILE>::bits;
    project_te<Config>(ctx, TensorCmd::encode<16, TensorInput::C64C, TensorOutput::C32x16>(
                                qk_shape, {Q_PACK, q_stride}, {SCORES, s_stride}));

    // 2. Exchange SCORES (C32x16) -> ROWS (PER_TILE rows x 256 keys contiguous).
    const auto ex_shape = tensor_shape(2, G::PER_TILE, 4, 8);
    const auto ex_in    = tensor_layout(ex_shape, tensor_strides(8, 4, Consecutive::Channels));
    const auto ex_out   = tensor_layout(ex_shape, tensor_strides(32, 16, Consecutive::Channels));
    for (unsigned head = 0; head < 4; ++head) {
        const auto target  = physical_mask(TileMask{1u << head}, tile, ctx.corePhyId);
        const unsigned src = SCORES + head * (8 * G::PER_TILE);
        const unsigned dst = ROWS + tile * 4;
        const auto ctrl =
            Copy::addresses(src, dst) | (tile == head ? Copy::Local : Copy::Remote) | (done::EXCHANGE + tile);
        dma::issueCopy(Copy::route(target, 1ULL << ctx.chipId), ctrl, ex_out, ex_in, Copy::buffers(src, dst));
    }
    sync::waitAll<done::EXCHANGE, 4>();
    fence(ctx);

    // 3. Load attention_mask rows, add, and saturate BEFORE whole_row_max (prevents -inf/NaN).
    if constexpr (G::REAL_Q_ROWS == G::Q_ROWS && G::PER_TILE <= G::Q_TILE && G::Q_TILE % G::PER_TILE == 0) {
        const unsigned q_local = (tile * G::PER_TILE) % G::Q_TILE;
        const uint64_t m_src   = mask_base + (uint64_t(q0 + q_local) * G::KV_LEN + k0) * 2;
        using MaskDma          = LocalDma<{.rows = G::PER_TILE, .row_bytes = 512, .pitch_bytes = G::KV_LEN * 2}>;
        LoadCmd<MaskDma>::issue(ctx, m_src, MASK_B, done::MASK);
        sync::wait(done::MASK);
    } else {
        for (unsigned r = 0; r < G::PER_TILE; ++r) {
            const unsigned row_id = tile * G::PER_TILE + r;
            const unsigned q_idx  = q0 + (row_id < G::REAL_Q_ROWS ? (row_id % G::Q_TILE) : 0);
            const uint64_t m_src  = mask_base + (uint64_t(q_idx) * G::KV_LEN + k0) * 2;
            LoadCmd<LinearDma<512>>::issue(ctx, m_src, MASK_B + r * 32, done::MASK);
            sync::wait(done::MASK);
        }
    }
    constexpr auto MAT_L = linearLayout(G::PER_TILE * 32);
    Vector::binary<0>(Vector::Add, ROWS, MASK_B, ROWS, MAT_L, MAT_L, Vector::FP16, 0);
    Vector::saturate<0>(ROWS, MAT_L, done::RESULT, true);
    sync::wait(done::RESULT);

    // 4. Online FlashAttention softmax (VP4 parallel when PER_TILE % 4 == 0).
    const unsigned cur_max = second ? N_MAX : F_MAX;
    if constexpr (G::PER_TILE % 4 == 0) {
        for (unsigned r = 0; r < G::PER_TILE; r += 4) {
            const bool last = (r + 4 >= G::PER_TILE);
            auto red_max    = [&]<unsigned VP>(std::integral_constant<unsigned, VP>) {
                const unsigned s = ROWS + (r + VP) * 32;
                const unsigned d = cur_max + (r + VP) * 4;
                const auto ctrl  = Vector::Input | Vector::addresses(s, d) | (last ? (Vector::Sync | (done::ROW0 + VP)) : 0);
                vector::issueSplit<VP>(Vector::whole_row_max(32), ctrl, linearLayout(32), Vector::buffers(s, d), 0);
            };
            red_max(std::integral_constant<unsigned, 0>{});
            red_max(std::integral_constant<unsigned, 1>{});
            red_max(std::integral_constant<unsigned, 2>{});
            red_max(std::integral_constant<unsigned, 3>{});
        }
        sync::waitAll<done::ROW0, 4>();
        duplicate_scalars<G::PER_TILE>(ctx, cur_max);
    } else {
        for (unsigned r = 0; r < G::PER_TILE; ++r) {
            const unsigned s = ROWS + r * 32;
            const unsigned d = cur_max + r * 4;
            vector::issueSplit<0>(Vector::whole_row_max(32),
                                  Vector::Input | Vector::addresses(s, d) | Vector::Sync | done::RESULT,
                                  linearLayout(32), Vector::buffers(s, d), 0);
            sync::wait(done::RESULT);
        }
    }
    if (second) {
        Vector::binary<0>(Vector::CompareMax, F_MAX, N_MAX, CMP_W, RED_L, RED_L, Vector::Compare);
        vector::issueSplit<0>(Vector::Convert, Vector::MaskToFp16 | Vector::addresses(CMP_W, CMP_W), RED_L, RED_L,
                              Vector::buffers(CMP_W, CMP_W));
        Vector::binary<0>(Vector::Mul, F_MAX, CMP_W, MAX_W, RED_L, RED_L);
        vector::issueSplit<0>(Vector::OneMinus, Vector::FP16 | Vector::addresses(CMP_W, CMP_W), RED_L, RED_L,
                              Vector::buffers(CMP_W, CMP_W));
        Vector::binary<0>(Vector::Mul, N_MAX, CMP_W, CMP_W, RED_L, RED_L);
        Vector::binary<0>(Vector::Add, MAX_W, CMP_W, MAX_W, RED_L, RED_L);
        Vector::binary<0>(Vector::Sub, F_MAX, MAX_W, EXP_D, RED_L, RED_L, Vector::FP16, Vector::Sync | done::RESULT);
        sync::wait(done::RESULT);
        nl::applyInPlace(EXP_D, G::PER_TILE, done::RESULT);
        sync::wait(done::RESULT);
        Vector::binary<0>(Vector::Mul, F_SUM, EXP_D, S_SUM, RED_L, RED_L);
    }
    const unsigned use_max = second ? MAX_W : F_MAX;
    if constexpr (G::PER_TILE % 4 == 0) {
        constexpr unsigned BATCH = G::PER_TILE / 4;
        const auto shape         = tensor_shape(BATCH, G::K_TILE / 32, 4, 8, 8);
        const auto data          = tensor_layout(shape, tensor_strides(4, 32, Consecutive::Channels));
        const auto scal          = tensor_layout(shape, tensor_strides(0, 4, Consecutive::Channels));
        auto sub_g               = [&]<unsigned VP>(std::integral_constant<unsigned, VP>) {
            Vector::binary<VP>(Vector::Sub, ROWS + VP * BATCH * 32, use_max + VP * BATCH * 4, ROWS + VP * BATCH * 32,
                               data, scal, Vector::FP16, Vector::Sync | (done::ROW0 + VP));
        };
        sub_g(std::integral_constant<unsigned, 0>{});
        sub_g(std::integral_constant<unsigned, 1>{});
        sub_g(std::integral_constant<unsigned, 2>{});
        sub_g(std::integral_constant<unsigned, 3>{});
        sync::waitAll<done::ROW0, 4>();
    } else {
        for (unsigned r = 0; r < G::PER_TILE; ++r) {
            const unsigned s = ROWS + r * 32;
            Vector::binary<0>(Vector::Sub | Vector::BroadcastScalar, s, use_max + r * 4, s, linearLayout(32),
                              linearLayout(32), Vector::FP16, Vector::Sync | done::RESULT);
            sync::wait(done::RESULT);
        }
    }
    nl::applyInPlace(ROWS, G::PER_TILE * 8, done::RESULT);
    sync::wait(done::RESULT);
    const unsigned cur_sum = second ? N_SUM : F_SUM;
    if constexpr (G::PER_TILE % 4 == 0) {
        for (unsigned r = 0; r < G::PER_TILE; r += 4) {
            const bool last = (r + 4 >= G::PER_TILE);
            auto red_sum    = [&]<unsigned VP>(std::integral_constant<unsigned, VP>) {
                const unsigned s = ROWS + (r + VP) * 32;
                const unsigned d = cur_sum + (r + VP) * 4;
                const auto ctrl  = Vector::FP16 | Vector::addresses(s, d) | (last ? (Vector::Sync | (done::ROW0 + VP)) : 0);
                vector::issue<VP>(Vector::whole_row_sum(32), ctrl, SCALAR, linearLayout(32), Vector::buffers(s, d));
            };
            red_sum(std::integral_constant<unsigned, 0>{});
            red_sum(std::integral_constant<unsigned, 1>{});
            red_sum(std::integral_constant<unsigned, 2>{});
            red_sum(std::integral_constant<unsigned, 3>{});
        }
        sync::waitAll<done::ROW0, 4>();
        duplicate_scalars<G::PER_TILE>(ctx, cur_sum);
    } else {
        for (unsigned r = 0; r < G::PER_TILE; ++r) {
            const unsigned s = ROWS + r * 32;
            const unsigned d = cur_sum + r * 4;
            vector::issue<0>(Vector::whole_row_sum(32),
                             Vector::FP16 | Vector::addresses(s, d) | Vector::Sync | done::RESULT, SCALAR,
                             linearLayout(32), Vector::buffers(s, d));
            sync::wait(done::RESULT);
        }
    }
    if (second) {
        Vector::binary<0>(Vector::Add, N_SUM, S_SUM, TOT_W, RED_L, RED_L);
    }
    const unsigned sum_src = second ? TOT_W : F_SUM;
    vector::issueSplit<0>(Vector::Reciprocal,
                          Vector::FP16 | Vector::addresses(sum_src, INV_W) | Vector::Sync | done::RESULT, RED_L, RED_L,
                          Vector::buffers(sum_src, INV_W));
    sync::wait(done::RESULT);
    if (second) {
        Vector::binary<0>(Vector::Mul, F_SUM, INV_W, FAC_W, RED_L, RED_L);
        Vector::binary<0>(Vector::Mul, FAC_W, EXP_D, FAC_W, RED_L, RED_L, Vector::FP16, Vector::Sync | done::RESULT);
        sync::wait(done::RESULT);
    }
    if constexpr (G::PER_TILE % 4 == 0) {
        duplicate_scalars<G::PER_TILE>(ctx, INV_W);
        constexpr unsigned BATCH = G::PER_TILE / 4;
        const auto shape         = tensor_shape(BATCH, G::K_TILE / 32, 4, 8, 8);
        const auto data          = tensor_layout(shape, tensor_strides(4, 32, Consecutive::Channels));
        const auto scal          = tensor_layout(shape, tensor_strides(0, 4, Consecutive::Channels));
        auto mul_g               = [&]<unsigned VP>(std::integral_constant<unsigned, VP>) {
            Vector::binary<VP>(Vector::Mul, ROWS + VP * BATCH * 32, INV_W + VP * BATCH * 4, PROBS + VP * BATCH * 32,
                               data, scal, Vector::FP16, Vector::Sync | (done::ROW0 + VP));
        };
        mul_g(std::integral_constant<unsigned, 0>{});
        mul_g(std::integral_constant<unsigned, 1>{});
        mul_g(std::integral_constant<unsigned, 2>{});
        mul_g(std::integral_constant<unsigned, 3>{});
        sync::waitAll<done::ROW0, 4>();

        // Pack probabilities FP16 -> G32E8 across 4 VPs in parallel.
        auto pack_g = [&]<unsigned VP>(std::integral_constant<unsigned, VP>) {
            constexpr unsigned COUNT = BATCH * G::K_TILE;
            const unsigned src       = PROBS + VP * (COUNT / 8);
            const unsigned dst       = P_ROWS + VP * (COUNT / 16);
            vector::issueSplit<VP>(Vector::pack_channels(64),
                                   Vector::Packed | Vector::addresses(src, dst) | Vector::Sync | (done::ROW0 + VP),
                                   linearLayout(COUNT / 16), linearLayout(COUNT / 8), Vector::buffers(src, dst));
        };
        pack_g(std::integral_constant<unsigned, 0>{});
        pack_g(std::integral_constant<unsigned, 1>{});
        pack_g(std::integral_constant<unsigned, 2>{});
        pack_g(std::integral_constant<unsigned, 3>{});
        sync::waitAll<done::ROW0, 4>();
    } else {
        for (unsigned r = 0; r < G::PER_TILE; ++r) {
            Vector::binary<0>(Vector::Mul | Vector::BroadcastScalar, ROWS + r * 32, INV_W + r * 4, PROBS + r * 32,
                              linearLayout(32), linearLayout(32), Vector::FP16, Vector::Sync | done::RESULT);
            sync::wait(done::RESULT);
        }
        // Pack probabilities FP16 -> G32E8 (per row 256 elements -> 16 words).
        vector::issueSplit<0>(Vector::pack_channels(64),
                              Vector::Packed | Vector::addresses(PROBS, P_ROWS) | Vector::Sync | done::RESULT,
                              linearLayout(G::PER_TILE * 16), linearLayout(G::PER_TILE * 32),
                              Vector::buffers(PROBS, P_ROWS));
        sync::wait(done::RESULT);
    }
    vector::issueSplit<0>(Vector::AddZero, Vector::Select | Vector::addresses(P_ROWS, P_ROWS) | Vector::Sync | done::RESULT,
                          SCALAR, SCALAR, Vector::buffers(P_ROWS, P_ROWS));
    sync::wait(done::RESULT);

    if (second) {
        const auto in_adv  = VectorLayout<1, 2, G::SCALAR_W, TOT_W - MAX_W>::bits;
        const auto out_adv = VectorLayout<1, 2, G::SCALAR_W, F_SUM - F_MAX>::bits;
        dma::stageWeight(ctx, Copy::Local | Copy::addresses(MAX_W, F_MAX) | done::RESULT, out_adv, in_adv,
                         Copy::buffers(MAX_W, F_MAX));
        sync::wait(done::RESULT);
    }

    // 5. Exchange packed probabilities (PER_TILE x 256 keys) -> P_COLS (Q_ROWS x 64 keys per tile, C64C).
    {
        const auto p_shape = tensor_shape(1, G::PER_TILE, 4, 8);
        const auto p_in    = tensor_layout(p_shape, tensor_strides(16, 0, Consecutive::Channels));
        const auto p_out   = tensor_layout(p_shape, tensor_strides(4, 0, Consecutive::Channels));
        for (unsigned head = 0; head < 4; ++head) {
            const auto target = physical_mask(TileMask{1u << head}, tile, ctx.corePhyId);
            const unsigned s  = P_ROWS + head * 4;
            const unsigned d  = P_COLS + tile * (4 * G::PER_TILE);
            const auto ctrl =
                Copy::addresses(s, d) | (tile == head ? Copy::Local : Copy::Remote) | (done::EXCHANGE + tile);
            dma::issueCopy(Copy::route(target, 1ULL << ctx.chipId), ctrl, p_out, p_in, Copy::buffers(s, d));
        }
        sync::waitAll<done::EXCHANGE, 4>();
        fence(ctx);
    }

    // 6. P @ V -> OUTPUT (k0==0) or PV_OUT (k0>0).
#pragma unroll
    for (unsigned half = 0; half < 2; ++half) {
        const unsigned src = V_LANES + half * G::LANE_WORDS;
        const unsigned sig = done::WEIGHT + tile * 4 + half * 2;
        broadcast_wb(ctx, half, src, 0, G::BANK_HEIGHT, sig);
        broadcast_wb(ctx, half, src + G::BANK_WORDS, 2, G::K_TILE - G::BANK_HEIGHT, sig + 1);
    }
    wait_broadcast(tile);
    const unsigned pv_dst = second ? PV_W : OUT_W;
    const uint64_t p_stride =
        (G::Q_ROWS <= 256) ? TensorStrides<0, 4>::bits : TensorStrides<4, 4 * G::Q_TILE>::bits;
    project_te<Config>(ctx, TensorCmd::encode<16, TensorInput::C64C, TensorOutput::C32x16>(
                                qk_shape, {P_COLS, p_stride}, {pv_dst, s_stride}));

    // 7. Online rescale and accumulate into OUTPUT.
    if (second) {
        const auto target = physical_mask(TileMask{0b1111U}, tile, ctx.corePhyId);
        const unsigned d  = ALL_F + tile * G::SCALAR_W;
        dma::issueCopy(Copy::route(target, 1ULL << ctx.chipId),
                       Copy::addresses(FAC_W, d) | Copy::Remote | (done::EXCHANGE + tile), RED_L, RED_L,
                       Copy::buffers(FAC_W, d));
        sync::waitAll<done::EXCHANGE, 4>();
        fence(ctx);
        if constexpr (G::Q_ROWS % 4 == 0 && G::Q_ROWS >= 16) {
            duplicate_scalars<G::Q_ROWS>(ctx, ALL_F);
            constexpr unsigned BATCH = G::Q_ROWS / 4;
            const auto shape         = tensor_shape(BATCH, 2, 4, 8, 8);
            const auto data          = tensor_layout(shape, tensor_strides(4, 8, Consecutive::Channels));
            const auto scal          = tensor_layout(shape, tensor_strides(0, 4, Consecutive::Channels));
            auto res_g               = [&]<unsigned VP>(std::integral_constant<unsigned, VP>) {
                Vector::binary<VP>(Vector::Mul, OUT_W + VP * BATCH * 8, ALL_F + VP * BATCH * 4, OUT_W + VP * BATCH * 8,
                                   data, scal, Vector::FP16, Vector::Sync | (done::ROW0 + VP));
            };
            res_g(std::integral_constant<unsigned, 0>{});
            res_g(std::integral_constant<unsigned, 1>{});
            res_g(std::integral_constant<unsigned, 2>{});
            res_g(std::integral_constant<unsigned, 3>{});
            sync::waitAll<done::ROW0, 4>();
        } else {
            for (unsigned r = 0; r < G::Q_ROWS; ++r) {
                Vector::binary<0>(Vector::Mul | Vector::BroadcastScalar, OUT_W + r * 8, ALL_F + r * 4, OUT_W + r * 8,
                                  linearLayout(8), linearLayout(8), Vector::FP16, 0);
            }
        }
        constexpr auto OUT_L = linearLayout(G::Q_ROWS * 8);
        Vector::binary<0>(Vector::Add, OUT_W, PV_W, OUT_W, OUT_L, OUT_L, Vector::FP16, 0);
        Vector::saturate<0>(OUT_W, OUT_L, done::RESULT, true);
        sync::wait(done::RESULT);
    }
}

} // namespace tiiny::gqa_sliding
