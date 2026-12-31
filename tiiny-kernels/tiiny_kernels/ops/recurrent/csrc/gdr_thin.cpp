#include <tiiny/row.h>
#include "gdr_thin_config_gen.h"
#include "gdr_step.h"

namespace {
using namespace tiiny;
using namespace tiiny::cmd;
using Slots = Config::PortSlots;

// Each tile owns Q[2,128], K[2,128] and V[4,128]. The three history rows
// use the same disjoint GM stripes as the current QKV row.
constexpr unsigned QK_BYTES   = TILE_ROW_BYTES / 2;
constexpr unsigned STRIPE     = 2 * TILE_ROW_BYTES;
constexpr unsigned QKV_BYTES  = 8192 * 2;
constexpr unsigned Z_BYTES    = 4096 * 2;
constexpr unsigned STATE_PAIR = 2 * STATE_BYTES;
constexpr float QK_GAIN       = 32.f;
constexpr auto LINE           = VectorLayout<1, 1, 4>::bits;
constexpr auto ROW            = Head<0>::ROW;
constexpr unsigned EXP = 0, SIGMOID = Config::TableBytes, SILU = 2 * Config::TableBytes, SOFTPLUS = 3 * Config::TableBytes;
constexpr unsigned AB_LOAD    = signals::kPipelineLoadBase;
constexpr unsigned STATE_LOAD = signals::kPipelineLoadBase + 3;
constexpr unsigned CONV_DONE = 220, QK_SUM_DONE = 224, ACT_DONE = 228, HISTORY_STORE = 229;
constexpr unsigned HISTORY_LOAD = 232, FILTER_LOAD = 235, CURRENT_LOAD = 238;
constexpr unsigned QK_READY = 241, SOFT_DONE = 245, GATE_DONE = 246, BETA_DONE = 247;
constexpr unsigned Z_DONE = 248, NORM_DONE = 249, OUTPUT_DONE = 250;
static_assert(TIINY_NCORE == 2 && PAIRED && STEPS == 1 && Sm::activated_qk + TILE_ROW_BYTES == VALUE);

template<unsigned Rows, unsigned Bytes>
using Span = LocalDma<{.rows = Rows, .row_bytes = Bytes, .pitch_bytes = QKV_BYTES},
                      {.rows = Rows, .row_bytes = Bytes, .pitch_bytes = STRIPE}>;

template<unsigned Rows>
TK_DEVICE_INLINE void gather(Context &ctx, uint64_t src, unsigned first, unsigned dst, unsigned done) {
    const unsigned qk = first / GROUP * ROW_BYTES;
    LoadCmd<Span<Rows, QK_BYTES>>::issue(ctx, src + qk, dst / 16, done);
    LoadCmd<Span<Rows, QK_BYTES>>::issue(ctx, src + QKV_BYTES / 4 + qk, (dst + QK_BYTES) / 16, done + 1);
    LoadCmd<Span<Rows, TILE_ROW_BYTES>>::issue(ctx, src + QKV_BYTES / 2 + first * ROW_BYTES, (dst + TILE_ROW_BYTES) / 16, done + 2);
}

TK_DEVICE_INLINE void advance(Context &ctx, uint64_t dst, unsigned first) {
    const unsigned qk      = first / GROUP * ROW_BYTES;
    constexpr unsigned src = Sm::stream + STRIPE;
    StoreCmd<Span<3, QK_BYTES>>::issue(ctx, src / 16, dst + qk, HISTORY_STORE);
    StoreCmd<Span<3, QK_BYTES>>::issue(ctx, (src + QK_BYTES) / 16, dst + QKV_BYTES / 4 + qk, HISTORY_STORE + 1);
    StoreCmd<Span<3, TILE_ROW_BYTES>>::issue(ctx, (src + TILE_ROW_BYTES) / 16, dst + QKV_BYTES / 2 + first * ROW_BYTES, HISTORY_STORE + 2);
}

// Match the native graph's FP16 conversion after each multiply and add.
// In particular, overflow must be clamped before the next tap cancels it.
template<unsigned VP>
TK_DEVICE_INLINE void convolve() {
    constexpr unsigned off = VP * QK_BYTES / 16;
    constexpr unsigned src = Sm::stream / 16 + off, weight = Sm::filter / 16 + off;
    constexpr unsigned dst = Sm::mixed / 16 + off, tmp = Sm::tap / 16 + off;
    constexpr auto row = VectorLayout<1, 1, QK_BYTES / 16>::bits;
    Cmd::binary<VP>(Cmd::Mul, src, weight, dst, row, row);
    Cmd::saturate<VP>(dst, row, 0, false);
    for (unsigned i = 1; i < 4; ++i) {
        const unsigned k = i * (STRIPE / 16);
        Cmd::binary<VP>(Cmd::Mul, src + k, weight + k, tmp, row, row);
        Cmd::saturate<VP>(tmp, row, 0, false);
        Cmd::binary<VP>(Cmd::Add, dst, tmp, dst, row, row);
        Cmd::saturate<VP>(dst, row, CONV_DONE + VP, i == 3);
    }
}

template<unsigned VP>
TK_DEVICE_INLINE void square_input() {
    constexpr unsigned p = (Sm::activated_qk + VP * ROW_BYTES) / 16;
    // The VP dot returns FP32, but tiny products lose precision before accumulation.
    // Reuse the normalization destination and the later readout totals as scratch.
    constexpr unsigned tmp = (QUERY + VP * ROW_BYTES) / 16;
    constexpr auto gain    = tiiny::bit_cast<uint16_t>(static_cast<_Float16>(QK_GAIN));
    Cmd::scaleScalar<VP>(p, tmp, gain, ROW);
    Cmd::dotFP32<VP>(tmp, tmp, (Sm::sum + VP * 64) / 16, ROW);
    Cmd::dotFP32<VP>(p, p, (Sm::qk_sum + VP * 64) / 16, ROW, Cmd::Sync | (QK_SUM_DONE + VP));
}

TK_DEVICE_INLINE void prepare_inputs(Context &ctx, unsigned first) {
    const auto *ports = ctx.variableMemSpaces;
    const auto raw    = ports[Slots::Projected];
    const auto tables = ctx.getMemSpaceBuffer(nl::kLutMemSpace, 0);
    nl::loadTable(ctx, tables + SOFTPLUS);
    LoadCmd<LinearDma<128>>::issue(ctx, raw + QKV_BYTES + Z_BYTES, Sm::ab / 16, AB_LOAD);
    LoadCmd<LinearDma<64>>::issue(ctx, ports[Slots::Rate], Sm::rate / 16, AB_LOAD + 1);
    LoadCmd<LinearDma<64>>::issue(ctx, ports[Slots::Bias], Sm::bias / 16, AB_LOAD + 2);
    sync::wait(signals::kNlTableDone);
    nl::loadTable<LutSlot::LUT1>(ctx, tables + SIGMOID);
    LoadCmd<LinearDma<TILE_ROW_BYTES>>::issue(ctx, raw + QKV_BYTES + first * ROW_BYTES, Sm::z / 16, Z_DONE);
    LoadCmd<LinearDma<ROW_BYTES>>::issue(ctx, ports[Slots::Norm], Sm::norm / 16, NORM_DONE);

    // Compute exp(-exp(A_log) * softplus(A + bias)), sigmoid(B) and sigmoid(Z).
    // Refill one LUT only after its final consumer, leaving the other live.
    sync::waitAll<AB_LOAD, 3>();
    Cmd::binary<0>(Cmd::Add, Sm::ab / 16, Sm::bias / 16, GATE / 16, LINE, LINE);
    Cmd::saturate<0>(GATE / 16, LINE, GATE_DONE);
    sync::wait(GATE_DONE);
    nl::applyInPlace(GATE / 16, 1, SOFT_DONE);
    sync::wait(signals::kNlTableDone);
    nl::apply<LutSlot::LUT1>((Sm::ab + 64) / 16, BETA / 16, 1, BETA_DONE);
    sync::wait(Z_DONE);
    nl::applyInPlace<LutSlot::LUT1>(Sm::z / 16, TILE_ROW_BYTES / 64, signals::kNlActivateDone);
    sync::wait(SOFT_DONE);
    nl::loadTable(ctx, tables + EXP);
    Cmd::binary<0>(Cmd::Mul, GATE / 16, Sm::rate / 16, GATE / 16, LINE, LINE);
    Cmd::saturate<0>(GATE / 16, LINE, GATE_DONE);
    gather<3>(ctx, ports[Slots::History], first, Sm::stream, HISTORY_LOAD);
    gather<4>(ctx, ports[Slots::Conv], first, Sm::filter, FILTER_LOAD);
    gather<1>(ctx, raw, first, Sm::stream + 3 * STRIPE, CURRENT_LOAD);
    sync::wait(signals::kNlTableDone);
    sync::wait(GATE_DONE);
    nl::applyInPlace(GATE / 16, 1, SOFT_DONE);
    sync::wait(BETA_DONE);
    sync::wait(signals::kNlActivateDone);
    nl::loadTable<LutSlot::LUT1>(ctx, tables + SILU);
    for (unsigned pair = 0; pair < 2; ++pair) {
        LoadCmd<LinearDma<STATE_PAIR>>::issue(ctx, ports[Slots::State] + first * STATE_BYTES + pair * STATE_PAIR, (STATE + pair * STATE_PAIR) / 16, STATE_LOAD + pair);
    }

    sync::waitAll<HISTORY_LOAD, 9>();
    advance(ctx, ports[Slots::History], first);
    convolve<0>();
    convolve<1>();
    convolve<2>();
    convolve<3>();
    sync::wait(signals::kNlTableDone);
    sync::wait(SOFT_DONE);
    sync::waitAll<CONV_DONE, 4>();
    nl::apply<LutSlot::LUT1>(Sm::mixed / 16, Sm::activated_qk / 16, STRIPE / 64, ACT_DONE);
    sync::wait(ACT_DONE);
    square_input<0>();
    square_input<1>();
    square_input<2>();
    square_input<3>();
    sync::waitAll<QK_SUM_DONE, 4>();
    device::barrier::rvWaitForSyncCmdDone(ctx);
}

TK_DEVICE_INLINE uint16_t factor(float square, float eps) {
    return tiiny::bit_cast<uint16_t>(static_cast<_Float16>(row::inverse_root(square / 128 + eps)));
}

template<unsigned VP>
TK_DEVICE_INLINE void scale_input(uint16_t norm) {
    constexpr unsigned src = (Sm::activated_qk + VP * ROW_BYTES) / 16;
    constexpr unsigned dst = (QUERY + VP * ROW_BYTES) / 16;
    // The two Q heads carry one extra factor of 1/sqrt(128).
    constexpr auto w = tiiny::bit_cast<uint16_t>(static_cast<_Float16>(VP < 2 ? 1.f / 128 : 0.0883883476f));
    Cmd::scaleScalar<VP>(src, dst, norm, ROW);
    Cmd::scaleScalar<VP>(dst, dst, w, ROW, Cmd::Sync | (QK_READY + VP));
}

template<unsigned VP>
TK_DEVICE_INLINE void readout() {
    Head<VP>::template readout<false>(0);
    constexpr auto src = Head<VP>::OUT;
    Cmd::dotFP32<VP>(src, src, (Sm::sum + VP * 64) / 16, ROW, Cmd::Sync | (signals::kVectorReduceBase + VP));
}

template<unsigned First>
TK_DEVICE_INLINE void issue_pair(
    Context &ctx, const uint64_t *ports, unsigned tile_first, const uint16_t (&decay)[HEADS], const uint16_t (&beta)[HEADS]) {
    static_assert(First == 0 || First == 2);
    sync::wait(STATE_LOAD + First / 2);
    update_heads<true, First, First + 1>(decay, beta, 0);
    readout<First>();
    readout<First + 1>();

    // Both the readout and the store only read NEXT. Start writeback before waiting for the next pair.
    sync::waitAll<signals::kRowTransferBase + First, 2>();
    const uint64_t dst = ports[Slots::State] + tile_first * STATE_BYTES + First * STATE_BYTES;
    StoreCmd<LinearDma<STATE_PAIR>>::issue(ctx, (NEXT + First * STATE_BYTES) / 16, dst, signals::kPipelineStoreBase + First / 2);
}

template<unsigned VP>
TK_DEVICE_INLINE void gate_output(uint16_t norm) {
    constexpr unsigned src = Head<VP>::OUT;
    Cmd::scaleScalar<VP>(src, src, norm, ROW);
    Cmd::binary<VP>(Cmd::MaskMul, src, Sm::norm / 16, src, ROW, ROW);
    // Saturate the weighted RMSNorm before applying the sigmoid gate, which is bounded by one.
    Cmd::saturate<VP>(src, ROW, 0, false);
    Cmd::binary<VP>(Cmd::Mul, src, (Sm::z + VP * ROW_BYTES) / 16, src, ROW, ROW, Cmd::FP16, Cmd::Sync | (OUTPUT_DONE + VP));
}
} // namespace

TK_KERNEL() {
    if (ctx.hartId % 4 != 0) {
        return;
    }
    const unsigned first = (ctx.coreId * 4 + ctx.tileId) * HEADS;
    prepare_inputs(ctx, first);
    uint16_t decay[HEADS], beta[HEADS], scales[HEADS];
    const auto d = vec::read(GATE), b = vec::read(BETA);
    for (unsigned i = 0; i < HEADS; ++i) {
        decay[i] = vec::lane_bits(d, first + i);
        beta[i]  = vec::lane_bits(b, first + i);
        // Use the same RMS threshold of 1/64 as row::detail::normalization_factor.
        // Selecting by the original sum also excludes overflow from prescaling.
        float square = row::detail::read_float(Sm::qk_sum + i * 64);
        if (square < 128 * 0x1p-12f) {
            square = row::detail::read_float(Sm::sum + i * 64) / (QK_GAIN * QK_GAIN);
        }
        scales[i] = factor(square, 1.e-6f / 128);
    }
    device::barrier::rvWaitForRvvDone(ctx);
    scale_input<0>(scales[0]);
    scale_input<1>(scales[1]);
    scale_input<2>(scales[2]);
    scale_input<3>(scales[3]);
    sync::waitAll<QK_READY, 4>();
    expand_columns(QUERY, QUERY_COL);

    const auto *ports = ctx.variableMemSpaces;
    issue_pair<0>(ctx, ports, first, decay, beta);
    issue_pair<2>(ctx, ports, first, decay, beta);
    sync::waitAll<signals::kVectorReduceBase, HEADS>();
    device::barrier::rvWaitForSyncCmdDone(ctx);
    for (unsigned i = 0; i < HEADS; ++i) {
        scales[i] = factor(row::detail::read_float(Sm::sum + i * 64), 1.e-6f);
    }
    device::barrier::rvWaitForRvvDone(ctx);
    sync::wait(NORM_DONE);
    gate_output<0>(scales[0]);
    gate_output<1>(scales[1]);
    gate_output<2>(scales[2]);
    gate_output<3>(scales[3]);
    sync::waitAll<OUTPUT_DONE, 4>();
    StoreCmd<LinearDma<TILE_ROW_BYTES>>::issue(ctx, CORE / 16, ports[Slots::Output] + first * ROW_BYTES, signals::kStoreDone);
    sync::waitAll<HISTORY_STORE, 3>();
    sync::waitAll<signals::kPipelineStoreBase, 2>();
    sync::wait(signals::kStoreDone);
    device::barrier::rvWaitForSyncCmdDone(ctx);
}
