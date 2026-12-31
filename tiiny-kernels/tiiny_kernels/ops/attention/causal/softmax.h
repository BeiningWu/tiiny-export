#pragma once
#include "reduction.h"

namespace tiiny::causal {
HDPL_KEYWORD_DEVICE inline void pack_probabilities(Segment span) {
    using namespace cmd;
    const auto pack   = Vector::pack_channels(tail_channels<GROUP>(span.length));
    const auto layout = [](unsigned words, unsigned pitch) {
        return tensor_layout(tensor_shape(2, 1, words, 16), tensor_strides(pitch, pitch, Consecutive::Channels));
    };
    // The exchange transfers complete 256-column blocks, the final one may only have 64 active lanes.
    if (span.padded() % WIDTH) {
        Vector::clear_bytes<0>(sm::PACKED_ROWS, linearLayout(128), done::RESULT);
        sync::wait(done::RESULT);
    }
    constexpr auto control = Vector::Packed | Vector::addresses(sm::PROBABILITIES, sm::PACKED_ROWS);
    vector::issueSplit<0>(pack, control | Vector::Sync | done::RESULT, layout(span.padded() / 16, 64),
                          layout(span.padded() / 8, 128), Vector::buffers(sm::PROBABILITIES, sm::PACKED_ROWS));
    sync::wait(done::RESULT);
    finish_pack();
}

HDPL_KEYWORD_DEVICE inline void softmax(Segment span) {
    using namespace cmd;
    const bool second        = span.start != 0;
    const unsigned valid     = tail_channels<32>(span.length);
    const auto width         = linearLayout(((span.length + 31) / 32) * 4);
    const auto length        = linearLayout(span.padded() / 8);
    constexpr unsigned PITCH = SEGMENT / 8;

    // Exclude the padded suffix in both reductions and in the last 64-channel pack.
    for (unsigned i = 0; i < 2; ++i) {
        const unsigned src = sm::ROWS + i * PITCH;
        const unsigned dst = (second ? sm::NEXT_MAX : sm::FIRST_MAX) + 4 * i;
        const auto control = Vector::Input | Vector::addresses(src, dst) | Vector::Sync | (done::ROW + i);
        vector::issueSplit<0>(Vector::whole_row_max(valid), control, width, Vector::buffers(src, dst), 0);
    }
    sync::waitAll<done::ROW, 2>();
    if (second) {
        previous_segment();
    }
    for (unsigned i = 0; i < 2; ++i) {
        const unsigned src = sm::ROWS + i * PITCH;
        const unsigned max = (second ? sm::MAXIMUM : sm::FIRST_MAX) + 4 * i;
        Vector::binary<0>(Vector::Sub | Vector::BroadcastScalar, src, max, src, length, length,
                          Vector::FP16, Vector::Sync | (done::ROW + i));
    }
    sync::waitAll<done::ROW, 2>();
    for (unsigned i = 0; i < 2; ++i) {
        nl::applyInPlace(sm::ROWS + i * PITCH, span.padded() / 32, done::RESULT);
        sync::wait(done::RESULT);
    }
    for (unsigned i = 0; i < 2; ++i) {
        const unsigned src = sm::ROWS + i * PITCH;
        const unsigned dst = (second ? sm::NEXT_SUM : sm::FIRST_SUM) + 4 * i;
        const auto control = Vector::FP16 | Vector::addresses(src, dst) | Vector::Sync | (done::ROW + i);
        vector::issue<0>(Vector::whole_row_sum(valid), control, SCALAR, width, Vector::buffers(src, dst));
    }
    sync::waitAll<done::ROW, 2>();
    invert_sum(second);
    for (unsigned i = 0; i < 2; ++i) {
        Vector::binary<0>(Vector::Mul | Vector::BroadcastScalar, sm::ROWS + i * PITCH, sm::INVERSE + 4 * i,
                          sm::PROBABILITIES + i * PITCH, length, length, Vector::FP16, Vector::Sync | (done::ROW + i));
    }
    sync::waitAll<done::ROW, 2>();
    pack_probabilities(span);
}

} // namespace tiiny::causal
