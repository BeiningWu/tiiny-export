#pragma once
#include <tiiny/tile.h>
#include <tiiny/xh2/isa/local_dma.h>
#include <tiiny/xh2/isa/sm_dma.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include <tiiny/xh2/mem/transpose_issue.h>

namespace {
using Cmd = tiiny::cmd::VectorCmd;
using tiiny::cmd::VectorLayout;

constexpr unsigned HEADS        = 4; // One head per VP on each of eight tiles.
constexpr unsigned ROW_BYTES    = 128 * 2;
constexpr unsigned STATE_BYTES  = 128 * ROW_BYTES;
constexpr unsigned COLUMN_BYTES = 128 * 64;

using Config                = tiiny::gdr::gen::Config;
using Sm                    = Config::Sm;
constexpr unsigned STEPS    = Config::Steps;
constexpr bool PAIRED       = Config::PairedQk;
constexpr unsigned GROUP    = PAIRED ? 2 : 1;
constexpr unsigned QK_HEADS = HEADS / GROUP;
constexpr unsigned QUERY = Sm::query, KEY = Sm::key, VALUE = Sm::value;
constexpr unsigned GATE = Sm::gate, BETA = Sm::beta;
constexpr unsigned STATE = Sm::state, DECAYED = Sm::decayed, PRODUCT = Sm::product;
constexpr unsigned QUERY_COL = Sm::query_col, KEY_COL = Sm::key_col, NEXT = Sm::next_state;
constexpr unsigned MEMORY = Sm::memory, DELTA = Sm::delta, CORE = Sm::readout;

constexpr unsigned TILE_ROW_BYTES = HEADS * ROW_BYTES;
constexpr unsigned SCALE_BYTES    = 32 * 2;
static_assert(STEPS == 1 || (PAIRED && (STEPS == 2 || STEPS == 4 || STEPS == 8)));
static_assert(!PAIRED || (KEY == QUERY + TILE_ROW_BYTES / 2 && QK_HEADS * 2 == HEADS));
static_assert(!PAIRED || KEY_COL == QUERY_COL + QK_HEADS * COLUMN_BYTES);

// A zero pitch replicates each group of 32 scalars. The transpose makes each scalar
// a contiguous FP16 line that a VP can reuse across all four blocks of a state row.
TK_DEVICE void expand_columns(unsigned src_bytes, unsigned dst_bytes) {
    using Dma              = tiiny::cmd::SmDmaCmd;
    const unsigned src     = src_bytes / 16;
    const unsigned dst     = dst_bytes / 16;
    const uint64_t control = Dma::Fp16Layout | Dma::addresses(src, dst) | Dma::Local | tiiny::signals::kTransposeDone;
    tiiny::dma::issueTranspose(Dma::Transpose, control, VectorLayout<16, 32, 4, 4, 128>::bits, VectorLayout<16, 32, 4, 0, 4>::bits,
                               0, 0, 0, Dma::buffers(src, dst));
    tiiny::sync::wait(tiiny::signals::kTransposeDone);
}

template<unsigned VP>
struct Head {
    // Command addresses and pitches are in 16-byte units.
    static constexpr uint64_t MATRIX     = VectorLayout<1, 128, 16, 16>::bits;
    static constexpr uint64_t ROW        = VectorLayout<1, 1, 16>::bits;
    static constexpr uint64_t REPEAT_ROW = VectorLayout<1, 128, 16, 0>::bits;
    static constexpr uint64_t COLUMN     = VectorLayout<1, 128, 16, 0, 0, tiiny::cmd::Consecutive::Width>::bits;
    static constexpr unsigned S          = (STATE + VP * STATE_BYTES) / 16;
    static constexpr unsigned D          = (DECAYED + VP * STATE_BYTES) / 16;
    static constexpr unsigned TMP        = (PRODUCT + VP * STATE_BYTES) / 16;
    static constexpr unsigned R          = (NEXT + VP * STATE_BYTES) / 16;
    static constexpr unsigned K          = (KEY_COL + (VP / GROUP) * COLUMN_BYTES) / 16;
    static constexpr unsigned Q          = (QUERY_COL + (VP / GROUP) * COLUMN_BYTES) / 16;
    static constexpr unsigned V          = (VALUE + VP * ROW_BYTES) / 16;
    static constexpr unsigned M          = (MEMORY + VP * ROW_BYTES) / 16;
    static constexpr unsigned DIFF       = (DELTA + VP * ROW_BYTES) / 16;
    static constexpr unsigned OUT        = (CORE + VP * ROW_BYTES) / 16;

    static TK_DEVICE void decay(uint16_t scale, unsigned step) {
        Cmd::scaleScalar<VP>(step == 0 ? S : R, D, scale, MATRIX);
        Cmd::binary<VP>(Cmd::Mul, D, K, TMP, MATRIX, COLUMN);
    }

    template<bool Final>
    static TK_DEVICE void sum_rows(unsigned dst) {
        for (unsigned block = 0; block < 4; ++block) {
            const unsigned src_line = TMP + block * 4;
            const unsigned dst_line = dst + block * 4;
            const uint64_t done     = Final && block == 3 ? Cmd::Sync | (tiiny::signals::kVectorReduceBase + VP) : 0;
            tiiny::vector::issue<VP>(Cmd::Sum, Cmd::FP16 | Cmd::addresses(src_line, dst_line) | done,
                                     VectorLayout<1, 1, 4>::bits, VectorLayout<1, 128, 4, 16>::bits,
                                     Cmd::buffers(src_line, dst_line));
        }
    }

    static TK_DEVICE void residual(uint16_t beta, unsigned offset) {
        Cmd::binary<VP>(Cmd::Sub, V + offset, M, DIFF, ROW, ROW);
        Cmd::scaleScalar<VP>(DIFF, DIFF, beta, ROW);
    }

    static TK_DEVICE void update(uint64_t done) {
        // The outer product has different input and output strides on both operands.
        Cmd::binary_strided<VP>(Cmd::Mul, DIFF, K, TMP, MATRIX, REPEAT_ROW, COLUMN);
        Cmd::binary<VP>(Cmd::Add, D, TMP, R, MATRIX, MATRIX, Cmd::FP16, done);
    }

    template<bool Final>
    static TK_DEVICE void readout(unsigned offset) {
        Cmd::binary<VP>(Cmd::Mul, R, Q, TMP, MATRIX, COLUMN);
        sum_rows<Final>(OUT + offset);
    }
};

// The gated T1 kernel may start returning the new state while the VP reads
// it for the final dot product. Other users only fence the last reduction.
template<bool NotifyState, unsigned... VP>
TK_DEVICE_INLINE void update_heads(const uint16_t (&decay)[HEADS], const uint16_t (&beta)[HEADS], unsigned step) {
    const unsigned offset = step * TILE_ROW_BYTES / 16;
    (Head<VP>::decay(decay[VP], step), ...);
    (Head<VP>::template sum_rows<false>(Head<VP>::M), ...);
    (Head<VP>::residual(beta[VP], offset), ...);
    (Head<VP>::update(NotifyState ? Cmd::Sync | (tiiny::signals::kRowTransferBase + VP) : 0), ...);
}

template<unsigned... VP>
TK_DEVICE void issue_heads(const uint16_t (&decay)[HEADS], const uint16_t (&beta)[HEADS], unsigned step = 0) {
    update_heads<false, VP...>(decay, beta, step);
    (Head<VP>::template readout<true>(step * TILE_ROW_BYTES / 16), ...);
}
} // namespace
