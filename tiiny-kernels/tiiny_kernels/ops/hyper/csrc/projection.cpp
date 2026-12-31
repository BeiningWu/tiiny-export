#include <tiiny/kernel.h>
#include <tiiny/xh2/core/lookup.h>
#include <tiiny/xh2/core/nl_table.h>
#include <tiiny/xh2/core/vector512.h>
#include <tiiny/xh2/isa/local_dma.h>
#include <tiiny/xh2/isa/tensor_cmd.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include <tiiny/xh2/te/weight_panel.h>
#include "hyper_projection_config_gen.h"

namespace {
using namespace tiiny;
using namespace tiiny::cmd;
using Panel = te::WeightPanel;
using Cfg   = tiiny::hyper::gen::Config;
using Sm    = Cfg::Sm;
using Port  = Cfg::PortSlots;
using V     = VectorCmd;
using C     = SmDmaCmd;
using sync::wait;
constexpr unsigned LOAD  = signals::kPipelineLoadBase;
constexpr unsigned DONE  = signals::kVectorReduceBase;
constexpr unsigned TAG   = signals::kRowTransferBase;
constexpr unsigned REC   = Panel::RECORD_WORDS;
constexpr unsigned INPUT = Sm::input / 16, UP = Sm::out / 16, SMALL = Sm::small / 16, PROD = Sm::prod / 16;
constexpr unsigned TILE = Sm::tile / 16, PEER = Sm::peer / 16, PART = Sm::partial / 16;

using Product = LocalDma<{.rows = 32, .row_bytes = 64, .pitch_bytes = 256}>;

constexpr unsigned GATE_BLOCKS    = 3;
constexpr unsigned UP_BLOCKS      = 8;
constexpr unsigned GATE_PANELS    = GATE_BLOCKS * 2;
constexpr unsigned CORE_ROW_BYTES = 4096 * sizeof(_Float16);
static_assert(TIINY_NCORE == 2 && Panel::MACROS == 4 && REC == 72);
static_assert(Sm::gate_fields - Sm::mantissa == GATE_PANELS * Panel::PAGE_WORDS * 16);
static_assert(Sm::gate_exp - Sm::gate_fields == GATE_PANELS * Panel::MACROS * REC * 16);
static_assert(Sm::up_exp - Sm::up_fields == UP_BLOCKS * Panel::MACROS * REC * 16);

template<typename Src, uint64_t Shape>
TK_DEVICE_INLINE void load_w4(Context &ctx, uint64_t addr, unsigned sm16, unsigned done) {
    dma::routeLoad<false, GmDmaCmd::W4>(ctx, Bytes{addr}, SmWord{sm16}, TileMask{0},
                                        GmDmaCmd::DestinationSync | done, Shape, Src::Gm, Src::Extent);
}

// Exponents and significands have identical group indices with 1-byte and 2-byte elements.
// Down splits K across cores. Up splits output columns and transposes [macro, block] directly in SM.
template<unsigned FieldBytes>
TK_DEVICE_INLINE void load_fields(Context &ctx, uint64_t gate, uint64_t up) {
    static_assert(FieldBytes == 1 || FieldBytes == 2);
    using Gate = LocalDma<{.rows = GATE_BLOCKS, .row_bytes = 2048 * FieldBytes, .pitch_bytes = 4096 * FieldBytes}>;
    using Up   = GmRows<{.rows = UP_BLOCKS, .row_bytes = 128 * FieldBytes, .pitch_bytes = 512 * FieldBytes, .planes = 4, .plane_pitch_bytes = 8192 * FieldBytes}>;

    constexpr unsigned GATE_OFFSET = FieldBytes == 1 ? Cfg::GateExponentOff : Cfg::GateSignificandOff;
    constexpr unsigned UP_OFFSET   = FieldBytes == 1 ? Cfg::UpExponentOff : Cfg::UpSignificandOff;
    constexpr unsigned GATE_SM16   = (FieldBytes == 1 ? Sm::gate_exp : Sm::gate_sig) / 16;
    constexpr unsigned UP_SM16     = (FieldBytes == 1 ? Sm::up_exp : Sm::up_sig) / 16;
    constexpr auto MAP             = VectorLayout<4, UP_BLOCKS, 8 * FieldBytes, 32 * FieldBytes, 8 * FieldBytes>::bits;

    const auto gate_index = ctx.tileId * (GATE_BLOCKS * 4096) + ctx.coreId * 2048;
    LoadCmd<Gate>::issue(ctx, gate + GATE_OFFSET + gate_index * FieldBytes, GATE_SM16, LOAD + FieldBytes - 1);
    const auto up_index = ctx.coreId * (UP_BLOCKS * 512) + ctx.tileId * 128;
    dma::loadLocal(ctx, up + UP_OFFSET + up_index * FieldBytes, UP_SM16, MAP, Up::Gm, LOAD + FieldBytes + 1, Up::Extent);
}

// Weight expansion, input packing and the final elementwise multiply each need a different
// row pitch. Gather from GM directly into those layouts to avoid a second tile exchange.
TK_DEVICE inline void prefetch(Context &ctx, const uint64_t *ports) {
    const unsigned core = ctx.coreId, tile = ctx.tileId;
    const auto gate = ports[Port::Gate];
    const auto up   = ports[Port::Up];
    const auto row  = ports[Port::Carrier] + CORE_ROW_BYTES * core;
    using Raw       = LocalDma<{.rows = 16, .row_bytes = 128, .pitch_bytes = 512}>;
    LoadCmd<Raw>::issue(ctx, row + tile * 128, Sm::raw / 16, signals::kInputLoadDone);
    LoadCmd<Product>::issue(ctx, row + tile * 64, PROD, signals::kReduceLoadDone);
    nl::loadTable(ctx);
    load_fields<1>(ctx, gate, up);
    load_fields<2>(ctx, gate, up);

    // Gate blocks are stored as [tile, core]. Up blocks are contiguous within each core.
    constexpr GmShape GATE{.rows = GATE_BLOCKS, .row_bytes = 64 * 1024, .pitch_bytes = 512 * 1024};
    constexpr GmShape UP_WEIGHTS{.rows = UP_BLOCKS, .row_bytes = 16 * 1024, .pitch_bytes = 64 * 1024};
    constexpr unsigned UP_CORE_BYTES = UP_WEIGHTS.rows * UP_WEIGHTS.pitch_bytes;
    static_assert(Cfg::GateExponentOff - Cfg::GateMantissaOff == GATE.rows * GATE.pitch_bytes);
    static_assert(Cfg::UpExponentOff - Cfg::UpMantissaOff == TIINY_NCORE * UP_CORE_BYTES);
    const auto gate_addr = gate + Cfg::GateMantissaOff + tile * (TIINY_NCORE * GATE.row_bytes) + core * GATE.row_bytes;
    const auto up_addr   = up + Cfg::UpMantissaOff + core * UP_CORE_BYTES + tile * UP_WEIGHTS.row_bytes;
    load_w4<GmRows<GATE>, VectorLayout<1, GATE_PANELS, 4096, Panel::PAGE_WORDS>::bits>(
        ctx, gate_addr, Sm::mantissa / 16, LOAD + 4);
    load_w4<GmRows<UP_WEIGHTS>, VectorLayout<1, UP_BLOCKS, 2048, 2048>::bits>(
        ctx, up_addr, Sm::up_pages / 16, LOAD + 5);
}

// WB records contain a zero bias, nine exponent slots and nine significands. The up
// projection uses four groups per macro, with the last group in the third WB band.
TK_DEVICE inline void prepare(Context &ctx) {
    V::clear_bytes<0>(Sm::gate_fields / 16, linearLayout(GATE_PANELS * Panel::MACROS * REC), DONE);
    V::clear_bytes<1>(Sm::up_fields / 16, linearLayout(UP_BLOCKS * Panel::MACROS * REC), DONE + 1);
    wait(signals::kInputLoadDone);
    constexpr unsigned SRC = Sm::raw / 16;
    vector::issueSplit<2>(V::Pack, V::Packed | V::addresses(SRC, INPUT) | V::Sync | (DONE + 2),
                          linearLayout(64), linearLayout(128), V::buffers(SRC, INPUT));
    wait(DONE);
    sync::waitAll<LOAD, 2>();
    const auto t = ctx.tileId;
    for (unsigned i = 0; i < GATE_PANELS; ++i) {
        const auto base = Sm::gate_fields / 16 + i * 4 * REC;
        dma::copyRows(ctx, t, TAG, Sm::gate_exp / 16 + i * 64, base + 16, VectorLayout<3, 4, 6, REC, 6>::bits,
                      VectorLayout<1, 3, 24, 48>::bits, C::C16x16, 72);
        dma::copyRows(ctx, t, TAG + 1, Sm::gate_sig / 16 + i * 128, base + 36, VectorLayout<3, 4, 12, REC, 12>::bits,
                      VectorLayout<1, 3, 48, 96>::bits, 0, 144);
        sync::waitAll<TAG, 2>();
    }
    wait(DONE + 1);
    sync::waitAll<LOAD + 2, 2>();
    constexpr auto EX = Sm::up_exp / 16, SG = Sm::up_sig / 16, DST = Sm::up_fields / 16;
    dma::copyRows(ctx, t, TAG, EX, DST + 16, VectorLayout<1, 32, 6, REC>::bits, VectorLayout<1, 32, 6, 8>::bits, C::C16x16);
    dma::copyRows(ctx, t, TAG + 1, EX + 6, DST + 28, VectorLayout<1, 32, 2, REC>::bits, VectorLayout<1, 32, 2, 8>::bits, C::C16x16);
    dma::copyRows(ctx, t, TAG + 2, SG, DST + 36, VectorLayout<1, 32, 12, REC>::bits, VectorLayout<1, 32, 12, 16>::bits);
    dma::copyRows(ctx, t, TAG + 3, SG + 12, DST + 60, VectorLayout<1, 32, 4, REC>::bits, VectorLayout<1, 32, 4, 16>::bits);
    sync::waitAll<TAG, 4>();
    wait(DONE + 2);
}

template<bool Finish>
TK_DEVICE_INLINE void gate_part(unsigned block) {
    constexpr auto SHAPE = TensorShape<32, 1, 1, 12, 8>::bits;
    constexpr auto OUT   = Finish ? TensorOutput::C16x16 : TensorOutput::C16x32;
    const TensorOperand dst{PART + block * 8, TensorStrides<8, 8>::bits};
    const auto op = TensorCmd::encode<8, TensorInput::C64C, OUT, true>(
        SHAPE, {INPUT + (Finish ? 0 : 32), TensorStrides<0, 0>::bits}, dst, Finish ? dst : TensorOperand{}, Finish, Finish);
    TensorCmd::issue<true>(op.control, op.feature, op.layout, op.shape, op.residual, op.buffers);
}

// Preserve the joined projection's rounding order. Each core computes the high 2048
// channels first, accumulates the low half in FP32, then emits its own FP16 partial.
TK_DEVICE inline void project_gate(Context &ctx) {
    // Drain both weight loads before launching the first TE command.
    wait(signals::kReduceLoadDone);
    wait(signals::kNlTableDone);
    wait(LOAD + 4);
    wait(LOAD + 5);
    for (unsigned b = 0; b < GATE_BLOCKS; ++b) {
        const auto base   = Sm::mantissa / 16 + b * 2 * Panel::PAGE_WORDS;
        const auto fields = Sm::gate_fields / 16 + b * 8 * REC;
        Panel::stage<Panel::Order::Interleaved4>(ctx, 0, SmWord{base + Panel::PAGE_WORDS},
                                                 SmWord{fields + Panel::MACROS * REC});
        if (b) {
            wait(signals::kTensorDone);
        }
        gate_part<false>(b);
        Panel::stage<Panel::Order::Interleaved4>(ctx, 1, SmWord{base}, SmWord{fields});
        wait(signals::kTensorDone);
        gate_part<true>(b);
    }
    wait(signals::kTensorDone);
}

// Fold two 16C fragments into one 32C strip per tile, then exchange FP16 partials.
// Incoming copies own both destination slots before either is sent to the other core.
TK_DEVICE inline void reduce_gate(Context &ctx) {
    const auto tile = ctx.tileId;
    sync::command_barrier_4t(ctx);
#pragma unroll
    for (unsigned j = 0; j < 2; j++) {
        dma::copyRows(ctx, tile / 2 + 2 * j, TAG + tile % 2, PART + 4 * j, TILE + 2 * (tile % 2),
                      VectorLayout<1, 3, 2, 4>::bits, VectorLayout<1, 3, 2, 8>::bits, C::C16x16);
    }
    sync::waitAll<TAG, 2>();
    constexpr auto SHAPE = linearLayout(12);
    const auto route     = C::route(1ULL << (2 * tile + 1 - ctx.corePhyId), 1ULL << ctx.chipId);
    const auto ctrl      = C::addresses(TILE, PEER) | C::Local | C::Remote | (signals::kReducePeerBase + ctx.coreId);
    dma::issueRowCopy(route, ctrl, SHAPE, SHAPE, C::row_buffers(TILE, PEER));
    sync::waitAll<signals::kReducePeerBase, 2>();
    V::binary<0>(V::MaskAdd, TILE, PEER, TILE, SHAPE, SHAPE, V::FP16);
    constexpr uint16_t QUARTER = 0x3400;
    V::scaleScalar<0>(TILE, TILE, QUARTER, SHAPE, V::Sync | DONE);
    wait(DONE);
}

// First 256 channels feed SiLU and G32E8 packing. Tile zero alone writes four
// sigmoid gates scaled by two, with zeros in the remaining 124 output lanes.
TK_DEVICE inline void activate(Context &ctx) {
    nl::applyInPlace(TILE, 2, signals::kNlActivateDone);
    wait(signals::kNlActivateDone);
    nl::loadTable(ctx, ctx.getMemSpaceBuffer(nl::kLutMemSpace, 0) + Cfg::SigmoidOffset);
    const unsigned tile = ctx.tileId;
    constexpr auto TMP  = Sm::temp / 16;
    constexpr auto MAP  = linearLayout(4);
    sync::command_barrier_4t(ctx);
    dma::copyRows(ctx, tile / 2, TAG + tile % 2, TILE, TMP + tile % 2 * 4, MAP, MAP);
    dma::copyRows(ctx, tile / 2 + 2, TAG + tile % 2, TILE + 4, TMP + tile % 2 * 4, MAP, MAP);
    sync::waitAll<TAG, 2>();
    vector::issueSplit<0>(V::Pack, V::Packed | V::addresses(TMP, SMALL) | V::Sync | DONE,
                          linearLayout(4), linearLayout(8), V::buffers(TMP, SMALL));
    wait(signals::kNlTableDone);
    if (tile == 0 && ctx.coreId == 0) {
        constexpr auto DEST = Sm::gates / 16;
        V::clear_bytes<1>(DEST, linearLayout(16), DONE + 1);
        nl::applyInPlace(TILE + 8, 1, signals::kNlActivateDone);
        wait(DONE + 1);
        wait(signals::kNlActivateDone);
        V::binary<1>(V::Mul, TILE + 8, Sm::mask / 16, DEST, MAP, MAP, V::FP16, V::Sync | (DONE + 1));
        wait(DONE + 1);
        dma::store(ctx, Port::Gates, 0, Sm::gates, 256, signals::kPipelineStoreBase);
    }
    wait(DONE);
    sync::command_barrier_4t(ctx);
}

// Per macro, move three weight groups to band 0 and the last group to band 2.
// The unused groups have zero scales. Alternate WB banks across output blocks.
TK_DEVICE_INLINE void stage_up(Context &ctx, unsigned block) {
    using W               = WeightBufferCmd;
    constexpr auto WEIGHT = WbLayout::WEIGHT;
    constexpr unsigned WB = signals::kPanelStageBase;
    const unsigned bank   = block & 1;
#pragma unroll
    for (unsigned i = 0; i < 4; i++) {
        const SmWord src{Sm::up_pages / 16 + (4 * block + i) * 512};
        const SmWord tail{src.value + Panel::BAND_WORDS};
        const auto target = W::target(bank, i);
        dma::loadWeight<0>(ctx, target, W::control(src, WEIGHT, WB + i), linearLayout(Panel::BAND_WORDS), W::buffer(src));
        dma::loadWeight<0>(ctx, target, W::control(tail, WbWord{2 * Panel::BAND_WORDS}, WB + i + 4), linearLayout(128), W::buffer(tail));
    }
    Panel::records<WB + 8>(ctx, bank, SmWord{Sm::up_fields / 16 + 4 * block * REC});
    sync::waitAll<WB, 12>();
}

TK_DEVICE inline void project_up(Context &ctx) {
    for (unsigned b = 0; b < UP_BLOCKS; ++b) {
        stage_up(ctx, b);
        const auto op = TensorCmd::encode<32, TensorInput::C64C, TensorOutput::C32x16, true>(
            TensorShape<4, 1, 1>::bits, {SMALL, TensorStrides<0, 0>::bits},
            {UP + b * 16, TensorStrides<0, 0>::bits}, {}, false, b & 1);
        if (b) {
            wait(signals::kTensorDone);
        }
        TensorCmd::issue<true>(op.control, op.feature, op.layout, op.shape, op.residual, op.buffers);
    }
    wait(signals::kTensorDone);
    nl::applyInPlace(UP, 32, signals::kNlActivateDone);
    wait(signals::kNlActivateDone);

    constexpr auto SHAPE = linearLayout(128);
    V::binary<0>(V::Mul, UP, PROD, UP, SHAPE, SHAPE, V::FP16, V::Sync | DONE);
    wait(DONE);
    StoreCmd<Product>::issue(ctx, UP, ctx.variableMemSpaces[Port::Output] + ctx.coreId * CORE_ROW_BYTES + ctx.tileId * 64,
                             signals::kStoreDone);
    wait(signals::kStoreDone);
    if (ctx.tileId == 0 && ctx.coreId == 0) {
        wait(signals::kPipelineStoreBase);
    }
}
} // namespace

TK_KERNEL() {
    if (ctx.hartId % 4) {
        return;
    }
    if (ctx.tileId == 0 && ctx.coreId == 0) {
        const auto ids                 = __riscv_vid_v_u16m1(32);
        const auto mask                = __riscv_vmsltu(ids, 4, 32);
        const auto z                   = __riscv_vmv_v_x_u16m1(0, 32);
        constexpr uint16_t DOUBLE_GATE = 0x4000;
        const auto g                   = __riscv_vmerge_vxm_u16m1(z, DOUBLE_GATE, mask, 32);
        __riscv_vse16_v_u16m1(reinterpret_cast<uint16_t *>(Sm::mask), g, 32);
        device::barrier::rvWaitForRvvDone(ctx);
    }
    prefetch(ctx, ctx.variableMemSpaces);
    prepare(ctx);
    project_gate(ctx);
    reduce_gate(ctx);
    activate(ctx);
    project_up(ctx);
    device::barrier::rvWaitForSyncCmdDone(ctx);
}
