#pragma once
// One 64-row chunk per tile. Repartition four local products into the height-split
// TE layout, then return the columns to their owners. Addresses count 16-byte words.
#include <tiiny/entry.h>
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/isa/local_dma.h>
#include <tiiny/xh2/isa/route.h>
#include <tiiny/xh2/isa/target.h>
#include <tiiny/xh2/isa/tensor_cmd.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include <tiiny/xh2/mem/transpose_issue.h>
#include <tiiny/xh2/mem/weight_dma.h>

namespace tiiny::gdr::prefill {
using namespace tiiny::cmd;
using V     = VectorCmd;
using C     = SmDmaCmd;
using W     = WeightBufferCmd;
using Sm    = gen::Config::Sm;
using Slots = gen::Config::PortSlots;

constexpr unsigned ZERO  = Sm::zero / 16;
constexpr unsigned LEFT  = Sm::packed_lhs / 16;
constexpr unsigned STAGE = Sm::distributed / 16;
constexpr unsigned RIGHT = Sm::rhs / 16;
constexpr unsigned OUT   = Sm::product / 16;

namespace done {
constexpr unsigned UPDATE         = 65; // Four VP or local DMA completions.
constexpr unsigned PACK_TRANSPOSE = 70;
constexpr unsigned TRANSPOSE      = 73;
constexpr unsigned MACRO_ORDER    = 77;
constexpr unsigned PACK           = 80; // VP0 packs RHS, VP1 and VP2 pack separate LHS row ranges.
constexpr unsigned WB             = signals::kWeightStageBase;
// A fast tile may start the next exchange before a peer has consumed its return signals.
constexpr unsigned DISTRIBUTE = signals::kPipelineLoadBase;
constexpr unsigned RETURN     = DISTRIBUTE + 4;
} // namespace done

template<unsigned Bank>
TK_DEVICE_INLINE void zero_bias(Context &ctx) {
    V::clear_bytes<0>(ZERO, linearLayout(16), done::PACK);
    sync::wait(done::PACK);
    for (unsigned i = 0; i < 4; ++i) {
        const auto ctl = W::control(SmWord{ZERO}, WbWord{WbLayout::BIAS.value}, done::WB + i);
        dma::loadWeight<0>(ctx, W::target(Bank, i), ctl, linearLayout(16), W::buffer(ZERO));
    }
    sync::waitAll<done::WB, 4>();
}

template<unsigned VP, unsigned Rows, unsigned K>
TK_DEVICE_INLINE void pack(unsigned src, unsigned dst) {
    constexpr auto IN     = TensorLayout<1, Rows, K / 8, K / 8>::bits;
    constexpr auto PACKED = TensorLayout<1, Rows, K / 16, K / 16>::bits;
    vector::issueSplit<VP>(V::Pack, V::Packed | V::addresses(src, dst), PACKED, IN, V::buffers(src, dst));
    // Complete on the add-zero following the conversion, before RVV can reuse the VP.
    constexpr unsigned LINE = ZERO + VP * 4;
    constexpr auto SHAPE    = linearLayout(4);
    vector::issueSplit<VP>(V::AddZero, V::FP16 | V::addresses(LINE, LINE) | V::Sync | (done::PACK + VP),
                           SHAPE, SHAPE, V::buffers(LINE, LINE));
}

template<unsigned N, unsigned K, unsigned Bank = 0>
TK_DEVICE_INLINE void stage_rhs(Context &ctx) {
    static_assert(Bank < 2 && (N == 64 || N == 128) && (K == 64 || K == 128));
    constexpr unsigned PACKED     = Sm::packed_rhs / 16;
    constexpr unsigned TRANSPOSED = Sm::transposed_rhs / 16;
    constexpr unsigned MACROS     = Sm::macro_weights / 16;
    sync::wait(done::PACK);
    // Transpose all 64x64 byte blocks in one command, swapping the two block strides.
    constexpr auto ROWS = TensorLayout<N / 64, K / 64, 256, K / 16, 4 * K, Consecutive::Width>::bits;
    constexpr auto COLS = TensorLayout<N / 64, K / 64, 256, N / 16, 4 * N, Consecutive::Height>::bits;
    dma::issueTranspose(C::Transpose, C::addresses(PACKED, TRANSPOSED) | C::Local | done::PACK_TRANSPOSE,
                        COLS, ROWS, 0, 0, 0, C::buffers(PACKED, TRANSPOSED));
    sync::wait(done::PACK_TRANSPOSE);
    constexpr auto MATRIX   = TensorLayout<1, K, N / 16, N / 16>::bits;
    constexpr auto BY_MACRO = TensorLayout<K, N / 32, 2, K * 2, 2>::bits;
    dma::stageWeight(ctx, C::addresses(TRANSPOSED, MACROS) | C::C16x16 | C::Local | done::MACRO_ORDER,
                     BY_MACRO, MATRIX, C::buffers(TRANSPOSED, MACROS));
    sync::wait(done::MACRO_ORDER);
#pragma unroll
    for (unsigned i = 0; i < N / 32; ++i) {
        const unsigned addr = MACROS + i * K * 2;
        const auto ctl      = W::control(SmWord{addr}, WbWord{WbLayout::WEIGHT.value}, done::WB + i, WeightFormat::HMFP8);
        auto target         = W::target(Bank, i);
        if constexpr (N == 64) {
            // Two 32-column macros share each K head across the paired value heads.
            target |= W::target(Bank, i + 2);
        }
        dma::loadWeight<0>(ctx, target, ctl, linearLayout(K * 2), W::buffer(addr));
    }
}

enum class Exchange { Distribute,
                      Diagonal,
                      Return };

template<unsigned M, unsigned N, Exchange Mode>
TK_DEVICE_INLINE void exchange(Context &ctx, unsigned src, unsigned dst) {
    constexpr bool RETURNING = Mode == Exchange::Return;
    constexpr bool DIAGONAL  = Mode == Exchange::Diagonal;
    static_assert(!DIAGONAL || (M == 64 && N == 64));
    constexpr unsigned GROUP = RETURNING ? 32 : 64;
    using Separate           = TensorLayout<M / 4, N / GROUP, 4, 4, N * 16 / GROUP>;
    using Joined             = TensorLayout<M / 4, N / GROUP, 4, 16, N * 16 / GROUP>;
    // A 64x64 inverse contributes 16 packed rows per tile. Read them twice
    // with zero plane stride and place the second copy 16 rows and 64 columns later.
    using Inverse           = TensorLayout<2, 16, 4, 16, 0>;
    using BlockDiagonal     = TensorLayout<2, 16, 4, 32, 16 * 32 + 16>;
    constexpr auto SEPARATE = DIAGONAL ? Inverse::bits : Separate::bits;
    constexpr auto JOINED   = DIAGONAL ? BlockDiagonal::bits : Joined::bits;
    constexpr unsigned DONE = RETURNING ? done::RETURN : done::DISTRIBUTE;
    const unsigned mine     = ctx.tileId;
    if constexpr (RETURNING) {
        sync::command_barrier_4t(ctx);
    }
    // Remote destinations signal receipt. The final local SMS also retires all preceding sends.
#pragma unroll
    for (unsigned d = 1; d <= 4; ++d) {
        const unsigned peer = (mine + d) & 3;
        const auto route    = C::route(1ULL << (peer * 2 + ctx.corePhyId), 1ULL << ctx.chipId);
        const unsigned s    = src + peer * (RETURNING ? 4 : N / 16);
        const unsigned t    = dst + mine * (RETURNING ? N / 8 : 4);
        const auto control  = C::addresses(s, t) | (RETURNING ? C::Fp16Layout : 0) |
                              (d == 4 ? C::Local : C::Remote) | (DONE + mine);
        dma::issueCopy(route, control, RETURNING ? SEPARATE : JOINED, RETURNING ? JOINED : SEPARATE, C::buffers(s, t));
    }
    sync::waitAll<DONE, 4>();
}

template<unsigned M, unsigned N>
TK_DEVICE_INLINE void transpose(unsigned src, unsigned dst) {
    constexpr auto IN        = TensorLayout<M / 32, N / 32, 128, N / 8, N * 4, Consecutive::Width>::bits;
    constexpr auto OUT_SHAPE = TensorLayout<M / 32, N / 32, 128, M / 8, M * 4, Consecutive::Height>::bits;
    dma::issueTranspose(C::Transpose, C::addresses(src, dst) | C::Fp16Layout | C::Local | done::TRANSPOSE,
                        OUT_SHAPE, IN, 0, 0, 0, C::buffers(src, dst));
    sync::wait(done::TRANSPOSE);
}

// The previous TE only reads WB and its distributed LHS. DMA and VP0 can prepare its successor in SM.
template<unsigned N, unsigned K>
TK_DEVICE_INLINE void pack_rhs(unsigned src) {
    if constexpr (N == 128) {
        transpose<K, N>(src, RIGHT);
        src = RIGHT;
    }
    pack<0, N, K>(src, Sm::packed_rhs / 16);
}

template<unsigned M, unsigned N, unsigned K, unsigned Bank, unsigned Source = STAGE>
TK_DEVICE_INLINE void launch_product(Context &ctx) {
    // These signals cover one transfer at a time. Reuse them for the other bank only after this wait.
    sync::waitAll<done::WB, N / 32>();
    auto t = TensorCmd::encode<N / 16, TensorInput::W64C, TensorOutput::W32x16>(
        TensorShape<K / 64, 4 * M / 32, 32>::bits,
        {Source, TensorStrides<16 * (K / 64), 32 * (K / 64), Consecutive::Height>::bits},
        {OUT, TensorStrides<16 * (N / 32), 32 * (N / 32), Consecutive::Height>::bits}, {0, 0}, false, Bank);
    sync::command_barrier_4t(ctx);
    t.layout |= TensorCmd::mapping(Target::from(ctx).auto_map(false));
    TensorCmd::issue<true>(t.control, t.feature, t.layout, t.shape, t.residual, t.buffers);
}

struct LeftRows {
    unsigned first, second;
};

template<unsigned M, unsigned K>
TK_DEVICE_INLINE void pack_lhs(LeftRows src) {
    // The last product joins 64 intra rows with 128 transposed key rows at pack time.
    constexpr unsigned FIRST_ROWS = M == 192 ? 64 : M / 2;
    pack<1, FIRST_ROWS, K>(src.first, LEFT);
    pack<2, M - FIRST_ROWS, K>(src.second, LEFT + FIRST_ROWS * K / 16);
}

// The RHS transfer to the selected WB has been issued. Overlap it with LHS distribution.
template<unsigned M, unsigned N, unsigned K, unsigned Bank = 0>
TK_DEVICE_INLINE void issue_product(Context &ctx) {
    static_assert((M == 128 && (N == 64 || N == 128) && K == 128) ||
                  (M == 192 && N == 128 && K == 64));
    sync::waitAll<done::PACK + 1, 2>();
    exchange<M, K, Exchange::Distribute>(ctx, LEFT, STAGE);
    launch_product<M, N, K, Bank>(ctx);
}

template<unsigned M, unsigned N>
TK_DEVICE_INLINE void read_product(Context &ctx, unsigned dst) {
    sync::wait(signals::kTensorDone);
    exchange<M, N, Exchange::Return>(ctx, OUT, dst);
}
} // namespace tiiny::gdr::prefill
