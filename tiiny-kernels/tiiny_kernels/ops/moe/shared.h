#pragma once
#include "expert.h"
#include "shared_weights.h"

namespace tiiny::moe::shared {
template<bool Down>
HDPL_KEYWORD_DEVICE inline void stage(Context &ctx, unsigned first, unsigned block) {
    const unsigned base = first + block * expert::Slot;
    expert::stage_from_sm<Down, !Down>(ctx, block, base, base + expert::Fields);
}

enum class Half { Upper,
                  Lower };

// Keep the baseline ABI free of empty callback arguments. A decode schedule
// may overlap one routing step with the selected half of the split-K projection.
template<unsigned Rows, unsigned Input = Layout::INPUT, Half During = Half::Upper, typename... Action>
TK_DEVICE inline void projection(Context &ctx, unsigned weights, uint64_t output, Action... action) {
    static_assert(sizeof...(Action) <= 1);
    using namespace cmd;
    constexpr unsigned HALF = W::INPUT_WORDS / 2, ROW = Layout::PARTIAL_WORDS;
    constexpr TensorOperand PART = {Layout::PARTIAL, TensorStrides<ROW, ROW>::bits};
    constexpr uint64_t SHAPE     = TensorShape<HALF, Rows, 1>::bits;
    constexpr uint64_t PITCH     = TensorStrides<0, W::INPUT_WORDS>::bits;
    // Upper K first. Preserve the FP32 partial until the lower K half completes.
    constexpr auto HIGH = TensorCmd::encode<16, TensorInput::C64C, TensorOutput::C16x32, true>(
        SHAPE, {Input + HALF, PITCH}, PART);
    constexpr auto LOW = TensorCmd::encode<16, TensorInput::C64C, TensorOutput::C16x16, true>(
        SHAPE, {Input, PITCH}, PART, PART, true, 1);
    const unsigned tile = ctx.tileId;
    stage<false>(ctx, weights, 0);
    TensorCmd::issue<true>(HIGH.control, HIGH.feature, HIGH.layout, HIGH.shape, HIGH.residual, HIGH.buffers);
    if constexpr (During == Half::Upper) {
        (action(), ...);
    }
    stage<false>(ctx, weights, 1);
    wait(signals::kTensorDone);
    TensorCmd::issue<true>(LOW.control, LOW.feature, LOW.layout, LOW.shape, LOW.residual, LOW.buffers);
    if constexpr (During == Half::Lower) {
        (action(), ...);
    }
    wait(signals::kTensorDone);
    device::barrier::alignCmdInThisCore(ctx);

    // Each sender contributes 16 channels to each 64-channel pack group.
    // Issue the local copy last to drain the sender FIFO before reusing PARTIAL.
    constexpr unsigned DONE  = signals::kRowTransferBase;
    constexpr unsigned WORDS = Layout::PAIR_WORDS / W::TILES;
    constexpr auto SRC       = VectorLayout<1, Rows, WORDS, ROW>::bits;
    constexpr auto DST       = VectorLayout<1, Rows, WORDS, Layout::PAIR_WORDS>::bits;
    for (unsigned step = 1; step <= W::TILES; ++step) {
        const unsigned target = (tile + step) % W::TILES;
        expert::copy(ctx, target, DONE + tile, Layout::PARTIAL + 2 * WORDS * target, output + WORDS * tile,
                     DST, SRC, expert::Copy::C16x16);
    }
    sync::waitAll<DONE, W::TILES>();
    device::barrier::alignCmdInThisCore(ctx);
}

template<unsigned Rows>
TK_DEVICE inline void finish_product() {
    using namespace cmd;
    using L  = Layout;
    using VP = VectorCmd;
    static_assert(Rows > 0 && Rows <= L::ROWS);
    constexpr auto SHAPE = linearLayout(Rows * L::PAIR_WORDS);
    VP::binary<0>(VP::Mul, L::GATE, L::UP, L::GATE, SHAPE, SHAPE);
    VP::saturate<0>(L::GATE, SHAPE, signals::kVectorReduceBase);
    sync::wait(signals::kVectorReduceBase);

    constexpr unsigned PACKED = L::SHARD / L::WORD, DONE = signals::kPack256CBase;
    vector::issueSplit<0>(VP::Pack, VP::Packed | VP::addresses(L::GATE, L::DOWN) | VP::Sync | DONE,
                          VectorLayout<1, Rows, PACKED, PACKED>::bits,
                          VectorLayout<1, Rows, L::PAIR_WORDS, L::PAIR_WORDS>::bits, VP::buffers(L::GATE, L::DOWN));
    sync::wait(DONE);
}

template<unsigned Rows, unsigned Input = Layout::INPUT>
TK_DEVICE inline void activate(Context &ctx) {
    using L = Layout;
    projection<Rows, Input>(ctx, L::GATE_WEIGHTS, L::GATE);
    nl::applyInPlace(L::GATE, Rows * L::PAIR_WORDS * L::WORD / 64, signals::kNlActivateDone);
    sync::wait(signals::kNlActivateDone);
    projection<Rows, Input>(ctx, L::UP_WEIGHTS, L::UP);
    finish_product<Rows>();
}

template<unsigned Rows, unsigned Input = Layout::INPUT, bool Paired = false>
TK_DEVICE inline void project_down(Context &ctx) {
    using namespace cmd;
    using L = Layout;
    static_assert(Rows > 0 && Rows <= L::ROWS);
    constexpr auto INPUT = TensorOperand{Input, TensorStrides<0, W::PRODUCT_WORDS>::bits};
    constexpr auto PITCH = TensorStrides<0, W::OUTPUT_WORDS>::bits;
    // T1 and paired T256 split output channels. The second bank may stage
    // while TE reads the first, then the caller joins the two halves.
    static_assert(!Paired || Rows == 1 || Rows == L::ROWS);
    constexpr unsigned BLOCKS = Paired ? L::BLOCKS / 2 : L::BLOCKS;
#pragma unroll
    for (unsigned block = 0; block < BLOCKS; ++block) {
        stage<true>(ctx, L::DOWN_WEIGHTS, block);
        if (Paired && block) {
            sync::wait(signals::kTensorDone);
        }
        const unsigned first = Paired ? ctx.coreId * BLOCKS : 0;
        const TensorOperand dst{L::DOWN + (first + block) * W::OUTPUT_WORDS / L::BLOCKS, PITCH};
        const auto op = TensorCmd::encode<32, TensorInput::C64C, TensorOutput::C32x16, true>(
            TensorShape<W::PRODUCT_WORDS, Rows, 1>::bits, INPUT, dst, {}, false, block & 1);
        TensorCmd::issue<true>(op.control, op.feature, op.layout, op.shape, op.residual, op.buffers);
        if constexpr (!Paired) {
            sync::wait(signals::kTensorDone);
        }
    }
    if constexpr (Paired) {
        sync::wait(signals::kTensorDone);
    }
}

template<unsigned Lane, unsigned Rows = Layout::ROWS / Layout::VPS>
HDPL_KEYWORD_DEVICE inline void merge(const uint16_t *sigmoid) {
    using VP                = cmd::VectorCmd;
    constexpr unsigned ROWS = Rows, COLS = W::OUTPUT_WORDS;
    constexpr unsigned FIRST = ROWS * Lane;
    constexpr unsigned SRC = Layout::DOWN + FIRST * COLS, DST = Layout::ROUTED + FIRST * COLS;
    constexpr auto SHAPE    = cmd::linearLayout(ROWS * COLS);
    constexpr unsigned DONE = signals::kVectorReduceBase + Lane;
    // VP FIFO order preserves both saturating FP16 roundings, including the multiply before the add.
    for (unsigned i = 0; i < ROWS; ++i) {
        const unsigned row = SRC + i * COLS;
        VP::scaleScalar<Lane>(row, row, sigmoid[FIRST + i], cmd::linearLayout(COLS));
    }
    VP::saturate<Lane>(SRC, SHAPE, DONE, false);
    VP::binary<Lane>(VP::Add, DST, SRC, DST, SHAPE, SHAPE);
    VP::saturate<Lane>(DST, SHAPE, DONE);
}
} // namespace tiiny::moe::shared

namespace tiiny::moe {
// RV0 on both cores. The caller checks ECO2 and joins the two 64-byte
// shards before Down reads the former probability matrix.
HDPL_KEYWORD_DEVICE inline void shared_pair(Context &ctx, uint64_t work, uint64_t silu_lut) {
    using namespace cmd;
    using L              = shared::Layout;
    const uint64_t input = work + PrefillLayout::PACKED_OFFSET + ctx.tileId * PrefillLayout::PACKED_TILE_BYTES;
    LoadCmd<LinearDma<PrefillLayout::PACKED_TILE_BYTES>>::issue(ctx, input, L::INPUT, signals::kInputLoadDone);
    nl::loadTable(ctx, silu_lut);
    sync::wait(signals::kInputLoadDone);
    sync::wait(signals::kNlTableDone);
    device::barrier::alignCmdInThisCore(ctx);

    shared::activate<L::ROWS>(ctx);
    using Product      = LocalDma<{.rows = L::ROWS, .row_bytes = L::SHARD, .pitch_bytes = L::PRODUCT_ROW}>;
    const uint64_t dst = work + PrefillLayout::PROB_OFFSET + ctx.tileId * L::ROWS * L::PRODUCT_ROW + ctx.coreId * L::SHARD;
    StoreCmd<Product>::issue(ctx, L::DOWN, dst, signals::kStoreDone);
    sync::wait(signals::kStoreDone);
}

// RV0 on one core per stripe. The four tiles each own 32 channels of every 128C output group.
HDPL_KEYWORD_DEVICE inline void shared_down(Context &ctx, uint64_t work, uint64_t output) {
    using namespace cmd;
    using L                          = shared::Layout;
    using W                          = shared::W;
    constexpr unsigned PRODUCT_BYTES = L::ROWS * L::PRODUCT_ROW;
    constexpr unsigned TILE_BYTES    = PrefillLayout::OUTPUT_TILE_BYTES;
    const unsigned tile              = ctx.tileId;
    const uint64_t input             = work + PrefillLayout::PROB_OFFSET + tile * PRODUCT_BYTES;
    LoadCmd<LinearDma<PRODUCT_BYTES>>::issue(ctx, input, L::INPUT, signals::kInputLoadDone);
    LoadCmd<LinearDma<TILE_BYTES>>::issue(ctx, work + tile * TILE_BYTES, L::ROUTED, signals::kReduceLoadDone);
    LoadCmd<LinearDma<L::SIGMOID_BYTES>>::issue(ctx, work + PrefillLayout::SHARED_GATE_OFFSET, L::SIGMOID, signals::kReducePeerDone);
    sync::wait(signals::kInputLoadDone);
    device::barrier::alignCmdInThisCore(ctx);
    shared::project_down<L::ROWS>(ctx);

    // Deinterleave 4N32W into a private row scalar array before issuing any VP operation.
    sync::wait(signals::kReduceLoadDone);
    sync::wait(signals::kReducePeerDone);
    device::barrier::rvWaitForSyncCmdDone(ctx);
    const auto *data = reinterpret_cast<const uint16_t *>(L::SIGMOID * L::WORD);
    alignas(64) uint16_t sigmoid[L::ROWS];
    constexpr unsigned GROUP = 32, TILES = W::TILES;
    for (unsigned i = 0; i < L::ROWS / GROUP; ++i) {
        const unsigned src = (i % TILES) * (L::ROWS / TILES) + (i / TILES) * GROUP;
        const auto values  = __riscv_vle16_v_u16m1(data + src, GROUP);
        __riscv_vse16_v_u16m1(sigmoid + i * GROUP, values, GROUP);
    }
    device::barrier::rvWaitForRvvDone(ctx);
    shared::merge<0>(sigmoid);
    shared::merge<1>(sigmoid);
    shared::merge<2>(sigmoid);
    shared::merge<3>(sigmoid);
    sync::waitAll<signals::kVectorReduceBase, L::VPS>();

    using Result = LocalDma<{.rows = L::ROWS * (W::INPUT_CHANNELS / 128), .row_bytes = 64, .pitch_bytes = 256}>;
    StoreCmd<Result>::issue(ctx, L::ROUTED, output + tile * 64, signals::kStoreDone);
    sync::wait(signals::kStoreDone);
}
} // namespace tiiny::moe
