#pragma once
// Common normalization of 1024 rows of width 128 on one tile. Byte offsets
// come from the owning plan. All four RVs must enter finish().
#include <tiiny/row.h>
#include <tiiny/xh2/isa/sm_dma.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include <tiiny/xh2/mem/transpose_issue.h>

namespace tiiny::gdr {
template<typename Sm, unsigned Data, bool QueryKey>
struct HeadNorm {
    using V                          = cmd::VectorCmd;
    static constexpr unsigned WIDTH  = 128;
    static constexpr unsigned CHUNK  = 256;
    static constexpr unsigned ROWS   = CHUNK * 4;
    static constexpr unsigned DONE   = signals::kVectorReduceBase;
    static constexpr unsigned SUM    = Sm::sum / 16;
    static constexpr unsigned FACTOR = Sm::factor / 16;
    static constexpr unsigned PEAK   = Sm::maximum / 16;
    static constexpr float EPSILON   = QueryKey ? 1.0e-6f / WIDTH : 1.0e-6f;
    // Q/K: dot(16*x,16*x)/32 = 1024 * mean(x^2).
    // Readout: dot(x,x)/2 = 64 * mean(x^2).
    static constexpr unsigned GAIN = QueryKey ? 32 : 8;

    static consteval uint16_t fp16(float value) {
        return tiiny::bit_cast<uint16_t>(static_cast<_Float16>(value));
    }

    template<unsigned VP>
    static TK_DEVICE_INLINE void prescale() {
        if constexpr (QueryKey) {
            // Small convolved Q/K products can underflow before the dot accumulator.
            // Preserve the unscaled input for the final multiply and overflow fallback.
            constexpr unsigned OFFSET = VP * CHUNK * WIDTH / 8;
            constexpr auto DATA       = cmd::VectorLayout<1, CHUNK, 16, 16>::bits;
            V::scaleScalar<VP>(Data / 16 + OFFSET, Sm::scaled / 16 + OFFSET, fp16(16.f), DATA);
        }
    }

    template<unsigned VP, bool Fast>
    static TK_DEVICE_INLINE void square(unsigned i) {
        const unsigned row    = VP * CHUNK + i;
        const unsigned offset = row * WIDTH / 8;
        const auto done       = i == CHUNK - 1 ? V::Sync | (DONE + VP) : 0;
        constexpr auto SHAPE  = cmd::linearLayout(WIDTH / 8);
        const unsigned dst    = SUM + row * 4;
        if constexpr (Fast && QueryKey) {
            const unsigned src = Sm::scaled / 16 + offset;
            V::dotFP16<VP, 5>(src, src, dst, SHAPE, done);
        } else if constexpr (Fast) {
            const unsigned src = Data / 16 + offset;
            V::dotFP16<VP, 1>(src, src, dst, SHAPE, done);
        } else {
            const unsigned src = Data / 16 + offset;
            V::dotFP32<VP>(src, src, dst, SHAPE, done);
        }
    }

    template<bool Fast>
    static TK_DEVICE_INLINE void sum_squares() {
        if constexpr (Fast && QueryKey) {
            prescale<0>();
            prescale<1>();
            prescale<2>();
            prescale<3>();
        }
        for (unsigned i = 0; i < CHUNK; ++i) {
            square<0, Fast>(i);
            square<1, Fast>(i);
            square<2, Fast>(i);
            square<3, Fast>(i);
        }
        sync::waitAll<DONE, 4>();
    }

    // A dot writes lane zero of a line. Transpose to place 32 independent
    // rows in one vector. The return trip broadcasts their factors.
    template<bool Back>
    static TK_DEVICE_INLINE void transpose_factors() {
        using Trans = cmd::Fp16Transpose32x32<CHUNK / 32>;
#pragma unroll
        for (unsigned vp = 0; vp < 4; ++vp) {
            const unsigned src = SUM + vp * CHUNK * 4;
            const unsigned dst = FACTOR + vp * CHUNK * 4;
            dma::issueTranspose(Trans::op, V::addresses(src, dst) | Trans::control | (signals::kRowTransferBase + vp),
                                Back ? Trans::native : Trans::trans, Back ? Trans::trans : Trans::native,
                                0, 0, 0, V::buffers(src, dst));
        }
        sync::waitAll<signals::kRowTransferBase, 4>();
    }

    template<unsigned VP>
    static TK_DEVICE_INLINE void inverse_factors() {
        constexpr unsigned X = FACTOR + VP * CHUNK * 4;
        constexpr unsigned Y = X + 4, TMP = X + 8;
        constexpr unsigned DST = SUM + VP * CHUNK * 4;
        constexpr auto LINES   = cmd::VectorLayout<1, CHUNK / 32, 4, 128>::bits;
        constexpr auto REPEAT  = cmd::VectorLayout<CHUNK / 32, 32, 4, 0, 128>::bits;
        constexpr auto MATRIX  = cmd::VectorLayout<CHUNK / 32, 32, 4, 4, 128>::bits;
        V::shiftScalar<VP>(X, X, fp16(GAIN * GAIN * EPSILON), LINES);
        V::rsqrt<VP>(X, Y, LINES);
        // One Newton step. Multiply x*y first so y*y cannot overflow on small inputs.
        V::binary<VP>(V::Mul, X, Y, TMP, LINES, LINES);
        V::binary<VP>(V::Mul, TMP, Y, TMP, LINES, LINES);
        V::scaleScalar<VP>(TMP, TMP, fp16(-0.5f), LINES);
        V::shiftScalar<VP>(TMP, TMP, fp16(1.5f), LINES);
        V::binary<VP>(V::Mul, TMP, Y, X, LINES, LINES);
        vector::issueBinary<VP>(V::ScaleScalar, V::FP16 | V::addresses(X, DST) | V::Sync | (DONE + VP),
                                MATRIX, REPEAT, fp16(GAIN), V::buffers(X, DST), 0, 0);
    }

    static TK_DEVICE_INLINE void scalar_factors(Context &ctx, unsigned rv) {
        for (unsigned i = rv * CHUNK; i < (rv + 1) * CHUNK; ++i) {
            const float sum    = row::detail::read_float(Sm::sum + i * 64);
            const float factor = QueryKey
                                     ? row::detail::normalization_factor<WIDTH>(Data + i * WIDTH * 2, sum, EPSILON)
                                     : row::inverse_root(sum / WIDTH + EPSILON);
            vec::write(Sm::factor + i * 64, vec::splat(factor));
        }
        device::barrier::rvWaitForRvvDone(ctx);
        device::barrierForRVsInThisTile(ctx);
    }

    template<unsigned VP, unsigned Gate, unsigned Weight>
    static TK_DEVICE_INLINE void gated() {
        using namespace tiiny::cmd;
        constexpr unsigned ROW_BYTES     = WIDTH * 2;
        constexpr unsigned ROW           = VP * CHUNK;
        constexpr unsigned SRC           = (Data + ROW * ROW_BYTES) / 16;
        constexpr unsigned SCALE         = FACTOR + ROW * 4;
        constexpr unsigned Z             = (Gate + ROW * ROW_BYTES) / 16;
        constexpr uint64_t MATRIX        = VectorLayout<1, CHUNK, WIDTH / 8, WIDTH / 8>::bits;
        constexpr uint64_t REPEAT_WEIGHT = VectorLayout<1, CHUNK, WIDTH / 8, 0>::bits;
        // Repeat one 32C line of identical FP16 factors four times within each head.
        constexpr uint64_t REPEAT_FACTOR = TensorShape<CHUNK, WIDTH / 32, 4, 8, 8>::bits |
                                           (TensorStrides<0, 4, Consecutive::Channels>::bits << 28);
        V::binary<VP>(V::Mul, SRC, SCALE, SRC, MATRIX, REPEAT_FACTOR);
        V::binary<VP>(V::Mul, SRC, Weight / 16, SRC, MATRIX, REPEAT_WEIGHT);
        // Craft saturates the FP16 RMSNorm output before applying the sigmoid gate.
        V::saturate<VP>(SRC, MATRIX, 0, false);
        V::binary<VP>(V::Mul, SRC, Z, SRC, MATRIX, MATRIX, V::FP16, V::Sync | (DONE + VP));
    }

    template<unsigned Gate, unsigned Weight>
    static TK_DEVICE_INLINE void apply_gate() {
        static_assert(!QueryKey);
        gated<0, Gate, Weight>();
        gated<1, Gate, Weight>();
        gated<2, Gate, Weight>();
        gated<3, Gate, Weight>();
        sync::waitAll<DONE, 4>();
    }

    template<bool Fast>
    static TK_DEVICE_INLINE void finish(Context &ctx, unsigned rv) {
        if (rv == 0) {
            if constexpr (Fast) {
                vector::issueSplit<0>(V::whole_row_max(32), V::Input | V::addresses(SUM, PEAK) | V::Sync | DONE,
                                      cmd::linearLayout(ROWS * 4), V::buffers(SUM, PEAK), 0);
                sync::wait(DONE);
            }
            device::barrier::rvWaitForSyncCmdDone(ctx);
        }
        device::barrierForRVsInThisTile(ctx);
        if constexpr (Fast) {
            // All RVs read the same nonnegative maximum and leave RVV before VP issue resumes.
            const unsigned peak = vec::lane_bits(vec::read(Sm::maximum), 0);
            device::barrier::rvWaitForRvvDone(ctx);
            device::barrierForRVsInThisTile(ctx);
            if (peak < fp16(65504.f)) {
                if (rv == 0) {
                    transpose_factors<false>();
                    inverse_factors<0>();
                    inverse_factors<1>();
                    inverse_factors<2>();
                    inverse_factors<3>();
                    sync::waitAll<DONE, 4>();
                    transpose_factors<true>();
                }
                return;
            }
            if (rv == 0) {
                sum_squares<false>();
                device::barrier::rvWaitForSyncCmdDone(ctx);
            }
            device::barrierForRVsInThisTile(ctx);
        }
        scalar_factors(ctx, rv);
    }
};
} // namespace tiiny::gdr
