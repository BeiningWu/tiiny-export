#pragma once
#include "reduction.h"

namespace tiiny::causal {
static_assert(PAGE_ROWS % 4 == 0);

// A single reduction per row preserves the native FP16 order. In the last
// segment both max and sum stop at the causal diagonal, including the query.
template<unsigned VP, bool Maximum>
HDPL_KEYWORD_DEVICE inline void reduce_one(unsigned row, unsigned src, unsigned dst, unsigned length) {
    const auto control   = (Maximum ? Vector::Input : Vector::FP16) | Vector::addresses(src, dst) |
                           (row + 4 >= PAGE_ROWS ? Vector::Sync | (done::ROW + VP) : 0);
    const unsigned valid = tail_channels<32>(length);
    const auto width     = cmd::linearLayout(((length + 31) / 32) * 4);
    if constexpr (Maximum) {
        vector::issueSplit<VP>(Vector::whole_row_max(valid), control, width, Vector::buffers(src, dst), 0);
    } else {
        vector::issue<VP>(Vector::whole_row_sum(valid), control, SCALAR, width, Vector::buffers(src, dst));
    }
}

template<bool Maximum>
HDPL_KEYWORD_DEVICE inline void reduce(unsigned length, unsigned dst, bool masked) {
    const auto pitch = length / 8;
    for (unsigned row = 0; row < PAGE_ROWS; row += 4) {
        const auto valid = visible_columns(length, row, masked);
        const auto src   = sm::ROWS + row * pitch;
        const auto out   = dst + row * 4;
        reduce_one<0, Maximum>(row, src, out, valid);
        reduce_one<1, Maximum>(row + 1, src + pitch, out + 4, valid + masked);
        reduce_one<2, Maximum>(row + 2, src + 2 * pitch, out + 8, valid + 2 * masked);
        reduce_one<3, Maximum>(row + 3, src + 3 * pitch, out + 12, valid + 3 * masked);
    }
    sync::waitAll<done::ROW, 4>();
}

template<unsigned VP>
HDPL_KEYWORD_DEVICE inline void scale_group(uint64_t op, unsigned lhs, unsigned values, unsigned out, unsigned length) {
    using namespace cmd;
    constexpr unsigned batch = PAGE_ROWS / 4;
    const unsigned step      = length / 8;
    const auto shape         = tensor_shape(batch, length / 32, 4, 8, 8);
    const auto data          = tensor_layout(shape, tensor_strides(4, step, Consecutive::Channels));
    const auto scale         = tensor_layout(shape, tensor_strides(0, 4, Consecutive::Channels));
    Vector::binary<VP>(op, lhs + VP * batch * step, values + VP * batch * 4, out + VP * batch * step,
                       data, scale, Vector::FP16, Vector::Sync | (done::ROW + VP));
}

HDPL_KEYWORD_DEVICE inline void scale(uint64_t op, unsigned lhs, unsigned values, unsigned out, unsigned length) {
    scale_group<0>(op, lhs, values, out, length);
    scale_group<1>(op, lhs, values, out, length);
    scale_group<2>(op, lhs, values, out, length);
    scale_group<3>(op, lhs, values, out, length);
    sync::waitAll<done::ROW, 4>();
}

// Reduce exactly the visible prefix above. The packed PV still spans the whole
// segment, so zero later probabilities before sharing their G32E8 exponents.
HDPL_KEYWORD_DEVICE inline void causal_mask(Context &ctx, unsigned length) {
    for (unsigned i = ctx.hartId % 4; i < PAGE_ROWS; i += 4) {
        unsigned vl = QUERIES;
        // Keep the requested VL in a scalar register on XH2.
        asm volatile("" : "+r"(vl));
        const unsigned start = ((i + 1) * length - QUERIES) * 2;
        auto *data           = reinterpret_cast<uint16_t *>(uint64_t(sm::PROBABILITIES) * WORD_BYTES + start);

        const auto probabilities = __riscv_vle16_v_u16m8(data, vl);
        const auto zeros         = __riscv_vmv_v_x_u16m8(0, vl);
        const auto masked        = __riscv_vslideup(probabilities, zeros, visible_columns(QUERIES, i, true), vl);
        __riscv_vse16_v_u16m8(data, masked, vl);
    }
    device::barrier::rvWaitForRvvDone(ctx);
}

// VP reductions produce a scalar in lane zero. RV0 drains the VP writes before
// the harts expand disjoint rows. All RVV stores must finish before VP reuse.
template<unsigned Harts>
TK_DEVICE inline void duplicate(Context &ctx, unsigned base) {
    static_assert(Harts == 1 || Harts == 4);
    const unsigned hart = ctx.hartId % Harts;
    if (hart == 0) {
        device::barrier::rvWaitForAllCmd(ctx);
    }
    if constexpr (Harts == 4) {
        device::barrierForRVsInThisTile(ctx);
    }
    for (unsigned i = hart; i < PAGE_ROWS; i += Harts) {
        auto *line     = reinterpret_cast<uint16_t *>(uint64_t(base) * WORD_BYTES + i * TILE_BYTES);
        const auto row = __riscv_vle16_v_u16m1(line, 32);
        if constexpr (Harts == 4) {
            __riscv_vse16_v_u16m1(line, __riscv_vrgather_vx_u16m1(row, 0, 32), 32);
        } else {
            const auto bits = tiiny::vec::lane_bits(__riscv_vreinterpret_v_u16m1_f16m1(row), 0);
            __riscv_vse16_v_u16m1(line, __riscv_vmv_v_x_u16m1(bits, 32), 32);
        }
    }
    device::barrier::rvWaitForRvvDone(ctx);
    if constexpr (Harts == 4) {
        device::barrierForRVsInThisTile(ctx);
    }
}

// Dense prefill calls from RV0. QSA enters collectively on all four harts.
// If a next page is ready, pair its four QK blocks with max, exp, sum
// and final scaling. Launch TE first and wait before replacing its WB data.
template<unsigned Harts = 1, bool OverlapQk = false>
TK_DEVICE inline void normalize(Context &ctx, Segment span, bool last, unsigned next_blocks = 0) {
    static_assert(!OverlapQk || (QUERIES == WIDTH && Harts == 4));
    const unsigned ahead = OverlapQk ? next_blocks : 0;
    const bool leader    = ctx.hartId % Harts == 0;
    const bool next      = span.start != 0;
    const auto length    = span.length;
    if (leader) {
        if (ahead) {
            issue_query_key(ctx, 0, ahead);
        }
        reduce<true>(length, next ? sm::NEXT_MAX : sm::FIRST_MAX, last);
        if (ahead) {
            finish_project(ctx);
        }
    }
    duplicate<Harts>(ctx, next ? sm::NEXT_MAX : sm::FIRST_MAX);
    if (leader) {
        if (ahead > 1) {
            issue_query_key(ctx, 1, ahead);
        }
        if (next) {
            previous_segment<PAGE_BATCH>();
        }
        scale(Vector::Sub, sm::ROWS, next ? sm::MAXIMUM : sm::FIRST_MAX, sm::ROWS, length);
        nl::applyInPlace(sm::ROWS, PAGE_ROWS * length / 32, done::RESULT);
        sync::wait(done::RESULT);
        if (ahead > 1) {
            finish_project(ctx);
        }
        if (ahead > 2) {
            issue_query_key(ctx, 2, ahead);
        }
        reduce<false>(length, next ? sm::NEXT_SUM : sm::FIRST_SUM, last);
        if (ahead > 2) {
            finish_project(ctx);
        }
    }
    duplicate<Harts>(ctx, next ? sm::NEXT_SUM : sm::FIRST_SUM);
    if (leader) {
        if (ahead > 3) {
            issue_query_key(ctx, 3, ahead);
        }
        invert_sum<PAGE_BATCH>(next);
        scale(Vector::Mul, sm::ROWS, sm::INVERSE, sm::PROBABILITIES, length);
        if (ahead > 3) {
            finish_project(ctx);
        }
    }
}

HDPL_KEYWORD_DEVICE inline void pack_probabilities(unsigned length) {
    using namespace cmd;
    const auto count   = PAGE_ROWS * length;
    const auto control = Vector::Packed | Vector::Sync | Vector::addresses(sm::PROBABILITIES, sm::PACKED_ROWS) | done::RESULT;
    vector::issueSplit<0>(Vector::Pack, control, linearLayout(count / 16), linearLayout(count / 8),
                          Vector::buffers(sm::PROBABILITIES, sm::PACKED_ROWS));
    sync::wait(done::RESULT);
    finish_pack();
}

template<unsigned VP>
TK_DEVICE_INLINE void pack_group(unsigned length) {
    using namespace cmd;
    tiiny::ct_assert(length % GROUP == 0);
    const auto count   = PAGE_ROWS / 4 * length;
    const auto src     = sm::PROBABILITIES + VP * (count / 8);
    const auto dst     = sm::PACKED_ROWS + VP * (count / 16);
    const auto control = Vector::Packed | Vector::Sync | Vector::addresses(src, dst) | (done::ROW + VP);
    vector::issueSplit<VP>(Vector::Pack, control, linearLayout(count / 16), linearLayout(count / 8),
                           Vector::buffers(src, dst));
}

// ECO2 signals the conversion directly. Each VP owns entire G32E8 groups.
TK_DEVICE_INLINE void pack_probabilities_vp4(unsigned length) {
    pack_group<0>(length);
    pack_group<1>(length);
    pack_group<2>(length);
    pack_group<3>(length);
    sync::waitAll<done::ROW, 4>();
}

} // namespace tiiny::causal
