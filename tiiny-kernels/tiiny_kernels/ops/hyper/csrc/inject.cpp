#include <tiiny/row.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include "hyper_config_gen.h"

namespace {
using namespace tiiny;
using namespace tiiny::cmd;
using Cfg = tiiny::hyper::gen::Config;
using Cmd = VectorCmd;

constexpr unsigned ROWS   = Cfg::Rows;
constexpr unsigned STRIPE = Cfg::Stripe;
constexpr unsigned PARTS  = ROWS / STRIPE;
constexpr unsigned WIDTH  = Cfg::Width;
constexpr unsigned LINE   = WIDTH * 2;
constexpr unsigned LOAD   = signals::kPipelineLoadBase;
constexpr unsigned DONE   = signals::kVectorReduceBase;
constexpr unsigned WRITE  = signals::kGatherBase;
static_assert(TIINY_NCORE == 2 && STRIPE && ROWS % STRIPE == 0 && PARTS <= 8);
static_assert(ROWS == 32 && WIDTH == 2048);

template<typename Plan>
struct Inject {
    using Sm                        = typename Plan::Sm;
    using Slots                     = typename Plan::PortSlots;
    static constexpr bool NORMALIZE = TIINY_NUM_WEIGHTS == 1;
    static_assert(TIINY_NUM_OUTPUTS == 1 + NORMALIZE);

    template<unsigned VP>
    static TK_DEVICE_INLINE void mix(unsigned row) {
        constexpr auto CARRIER = VectorLayout<STRIPE, 64, 4, 4, 1024>::bits;
        constexpr auto DELTA   = VectorLayout<STRIPE, 64, 4, 4, 256>::bits;
        constexpr auto GATES   = VectorLayout<STRIPE, 64, 4, 0, 16>::bits;
        const unsigned off     = (row * 4 + VP) * LINE / 16;
        const unsigned delta   = (Sm::Delta + row * LINE) / 16;
        const unsigned gate    = (Sm::Scales + row * 256 + VP * 64) / 16;
        const unsigned value   = Sm::Buffer / 16 + off;
        const unsigned src     = Sm::Residual / 16 + off;
        Cmd::binary_strided<VP>(Cmd::Mul, delta, gate, value, CARRIER, DELTA, GATES);
        Cmd::binary<VP>(Cmd::Add, src, value, src, CARRIER, CARRIER, Cmd::FP16, Cmd::Sync | (DONE + VP));
    }

    template<unsigned VP>
    static TK_DEVICE_INLINE void dot(unsigned row) {
        constexpr auto SHAPE = VectorLayout<1, 1, WIDTH / 8>::bits;
        const unsigned idx   = row * 4 + VP;
        const unsigned src   = (Sm::Residual + idx * LINE) / 16;
        const unsigned dst   = (Sm::Sum + idx * 64) / 16;
        const uint64_t done  = row == ROWS - 1 ? Cmd::Sync | (signals::kWeightStageBase + VP) : 0;
        Cmd::dotFP32<VP>(src, src, dst, SHAPE, done);
    }

    template<unsigned VP>
    static TK_DEVICE_INLINE void normalize() {
        constexpr auto MATRIX     = VectorLayout<ROWS, 64, 4, 4, 1024>::bits;
        constexpr auto GAMMA      = VectorLayout<ROWS, 64, 4, 4, 0>::bits;
        constexpr auto SCALE      = VectorLayout<ROWS, 64, 4, 0, 16>::bits;
        constexpr unsigned SRC    = (Sm::Residual + VP * LINE) / 16;
        constexpr unsigned DST    = (Sm::Buffer + VP * LINE) / 16;
        constexpr unsigned WEIGHT = (Sm::Weight + VP * LINE) / 16;
        constexpr unsigned FACTOR = (Sm::Factors + VP * 64) / 16;
        Cmd::binary<VP>(Cmd::Mul, SRC, FACTOR, DST, MATRIX, SCALE);
        Cmd::binary<VP>(Cmd::Mul, DST, WEIGHT, DST, MATRIX, GAMMA, Cmd::FP16, Cmd::Sync | (DONE + VP));
    }

    static TK_DEVICE_INLINE void run(Context &ctx) {
        const unsigned rv   = ctx.hartId % 4;
        const unsigned base = (ctx.coreId * 4 + ctx.tileId) * ROWS;
        if (!rv) {
            dma::load(ctx, Slots::Gates, base * 256, Sm::Gates, ROWS * 256, signals::kReduceLoadDone);
            dma::load(ctx, Slots::Delta, base * LINE, Sm::Delta, ROWS * LINE, signals::kInputLoadDone);
            for (unsigned p = 0; p < PARTS; ++p) {
                const unsigned offset = p * STRIPE * LINE * 4;
                dma::load(ctx, Slots::Residual, base * LINE * 4 + offset, Sm::Residual + offset, STRIPE * LINE * 4, LOAD + p);
            }
            if constexpr (NORMALIZE) {
                dma::load(ctx, Slots::Weight, 0, Sm::Weight, LINE * 4, signals::kParamLoadDone);
            }
            sync::wait(signals::kReduceLoadDone);
            device::barrier::rvWaitForSyncCmdDone(ctx);
        }
        device::barrierForRVsInThisTile(ctx);
        // Each VP consumes one 64-byte broadcast vector for each row.
        for (unsigned i = rv; i < ROWS; i += 4) {
            const auto row = __riscv_vle16_v_u16m1(reinterpret_cast<const uint16_t *>(Sm::Gates + i * 256), 32);
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                auto *out = reinterpret_cast<uint16_t *>(Sm::Scales + i * 256 + j * 64);
                __riscv_vse16_v_u16m1(out, __riscv_vrgather_vx_u16m1(row, j, 32), 32);
            }
        }
        device::barrier::rvWaitForRvvDone(ctx);
        device::barrierForRVsInThisTile(ctx);
        if (rv == 0) {
            sync::wait(signals::kInputLoadDone);
            for (unsigned p = 0; p < PARTS; ++p) {
                sync::wait(LOAD + p);
                mix<0>(p * STRIPE);
                mix<1>(p * STRIPE);
                mix<2>(p * STRIPE);
                mix<3>(p * STRIPE);
                sync::waitAll<DONE, 4>();
                const unsigned offset = p * STRIPE * LINE * 4;
                dma::store(ctx, Slots::Output, base * LINE * 4 + offset, Sm::Residual + offset, STRIPE * LINE * 4, WRITE + p);
                if constexpr (NORMALIZE) {
                    // STORE and the four reductions only read the updated residual.
                    for (unsigned row = p * STRIPE; row < (p + 1) * STRIPE; ++row) {
                        dot<0>(row);
                        dot<1>(row);
                        dot<2>(row);
                        dot<3>(row);
                    }
                }
            }
            if constexpr (!NORMALIZE) {
                sync::waitAll<WRITE, PARTS>();
            } else {
                sync::waitAll<signals::kWeightStageBase, 4>();
                device::barrier::rvWaitForSyncCmdDone(ctx);
            }
        }
        if constexpr (NORMALIZE) {
            device::barrierForRVsInThisTile(ctx);
            for (unsigned i = rv * ROWS; i < (rv + 1) * ROWS; ++i) {
                const float sum = row::detail::read_float(Sm::Sum + i * 64);
                vec::write(Sm::Factors + i * 64, vec::splat(row::inverse_root(sum / WIDTH + 1.0e-6f)));
            }
            device::barrier::rvWaitForRvvDone(ctx);
            device::barrierForRVsInThisTile(ctx);
            if (rv == 0) {
                sync::wait(signals::kParamLoadDone);
                normalize<0>();
                normalize<1>();
                normalize<2>();
                normalize<3>();
                sync::waitAll<DONE, 4>();
                dma::store(ctx, Slots::Weighted, base * LINE * 4, Sm::Buffer, ROWS * LINE * 4, signals::kStoreDone);
                sync::waitAll<WRITE, PARTS>();
                sync::wait(signals::kStoreDone);
                device::barrier::rvWaitForSyncCmdDone(ctx);
            }
        }
    }
};
} // namespace

TK_KERNEL() {
    Inject<Cfg>::run(ctx);
}
