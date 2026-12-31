#pragma once
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/isa/sm_dma.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include <tiiny/xh2/mem/sm_layout.h>
#include <tiiny/xh2/mem/transpose_issue.h>

namespace tiiny::tile {
// One tile owns 64 channels. Pack [64 tokens, 64 channels] along time and restore row order.
// All addresses are 16-byte SM words. The caller supplies a zero suffix for an open group.
// The two transposes and VP0 pack have completed on return.
template<unsigned TransposedSm16, unsigned PackedSm16>
TK_DEVICE_INLINE void pack_value_group(unsigned src_sm16, unsigned dst_sm16) {
    using namespace cmd;
    using Copy = SmDmaCmd;
    using V    = VectorCmd;
    static_assert(mem::isValidLayout({{TransposedSm16 * 16, 64 * 64 * 2}, {PackedSm16 * 16, 64 * 64}}));

    constexpr auto input  = VectorLayout<2, 2, 128, 8, 256, Consecutive::Width>::bits;
    constexpr auto output = VectorLayout<2, 2, 128, 128, 256>::bits;
    dma::issueTranspose(Copy::Transpose,
                        Copy::Local | Copy::Fp16Layout | Copy::addresses(src_sm16, TransposedSm16) | signals::kTransposeDone,
                        output, input, 0, 0, 0, Copy::buffers(src_sm16, TransposedSm16));
    sync::wait(signals::kTransposeDone);

    vector::issueSplit<0>(V::Pack, V::Packed | V::Sync | V::addresses(TransposedSm16, PackedSm16) | signals::kPack256CBase,
                          VectorLayout<1, 64, 4, 4>::bits, VectorLayout<1, 64, 8, 256, 0, Consecutive::Width>::bits,
                          V::buffers(TransposedSm16, PackedSm16));
    sync::wait(signals::kPack256CBase);

    constexpr auto packed = linearLayout(256);
    dma::issueTranspose(Copy::Transpose, Copy::Local | Copy::addresses(PackedSm16, dst_sm16) | signals::kTransposeDone,
                        packed, packed, 0, 0, 0, Copy::buffers(PackedSm16, dst_sm16));
    sync::wait(signals::kTransposeDone);
}
} // namespace tiiny::tile
