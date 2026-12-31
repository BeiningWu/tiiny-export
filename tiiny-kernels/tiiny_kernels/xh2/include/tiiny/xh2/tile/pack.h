#pragma once
#include <cstdint>
#ifndef TIINY_HOST_MOCK
#include <tiiny/xh2/core/device.h>
#endif
#include <tiiny/xh2/core/signals.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include <tiiny/xh2/mem/feature_sync.h>
#include <tiiny/xh2/mem/sm_layout.h>
#ifdef TIINY_PACK_VPS
#include <tiiny/xh2/mem/pack_256c.h>
#else
#include <tiiny/xh2/mem/packed_feature.h>
#endif

namespace tiiny::tile {
// Packs Rows x Width FP16 (4-tile sharded) into G32E8 256C using 4 VPs.
// Contract: hartId % 4 == 0, uses signals kPack256CBase..+3; caller ensures
// src_bytes and dst_bytes are 64-byte aligned and disjoint.
template<unsigned Rows, unsigned Width>
struct PackVp4 {
    static_assert(Rows > 0 && Rows % 4 == 0 && Rows / 4 <= 256 && Width > 0 && Width % 256 == 0);
    static constexpr uint64_t InputBytes  = uint64_t(Rows) * Width / 2;
    static constexpr uint64_t OutputBytes = uint64_t(Rows) * Width / 4;
    static_assert(InputBytes + OutputBytes <= mem::kSmLimitBytes,
                  "PackVp4 input and output exceed 4 MiB per-tile SM");
    static constexpr unsigned Height   = Rows / 4;
    static constexpr unsigned Pitch    = Width / 64;
    static constexpr uint64_t DstShape = cmd::VectorLayout<1, Height, Pitch, Pitch>::bits;
    static constexpr uint64_t SrcShape = cmd::VectorLayout<1, Height, Pitch * 2, Pitch * 2>::bits;

    template<unsigned VP>
    static TK_DEVICE_INLINE void issue_one(uint64_t src_base,
                                           uint64_t dst_base) {
        using namespace tiiny::cmd;
        const uint64_t s = src_base + VP * Height * Pitch * 2;
        const uint64_t d = dst_base + VP * Height * Pitch;
        const uint64_t ctrl =
            VectorCmd::Packed | VectorCmd::addresses(s, d) | VectorCmd::Sync | (signals::kPack256CBase + VP);
        tiiny::vector::issueSplit<VP>(VectorCmd::Pack, ctrl, DstShape, SrcShape, VectorCmd::buffers(s, d));
    }

    static TK_DEVICE_INLINE void issue(unsigned src_bytes,
                                       unsigned dst_bytes) {
        const uint64_t src_base = src_bytes / 16;
        const uint64_t dst_base = dst_bytes / 16;
        issue_one<0>(src_base, dst_base);
        issue_one<1>(src_base, dst_base);
        issue_one<2>(src_base, dst_base);
        issue_one<3>(src_base, dst_base);
    }

    static TK_DEVICE_INLINE void wait() {
        tiiny::sync::waitAll<signals::kPack256CBase, 4>();
    }
};

template<unsigned Rows, unsigned Width>
TK_DEVICE_INLINE void pack256C_vp4_issue(unsigned src_bytes,
                                         unsigned dst_bytes) {
    PackVp4<Rows, Width>::issue(src_bytes, dst_bytes);
}

TK_DEVICE_INLINE void pack256C_vp4_wait() {
    tiiny::sync::waitAll<signals::kPack256CBase, 4>();
}

template<unsigned Rows, unsigned Width>
TK_DEVICE_INLINE void pack256C_fast(Context &ctx, unsigned src_bytes,
                                    unsigned dst_bytes) {
    if (ctx.compatVersion >= 2) {
        pack256C_vp4_issue<Rows, Width>(src_bytes, dst_bytes);
        pack256C_vp4_wait();
    } else {
#ifdef TIINY_PACK_VPS
        // Native TIINY_PACK_VPS packing requires ECO2+; reject legacy hardware explicitly.
        (void)src_bytes;
        (void)dst_bytes;
        tiiny::feature::packSupported(ctx);
#else
        tiiny::feature::pack256C<Rows, Width>(ctx, src_bytes, dst_bytes);
        tiiny::feature::sync(ctx);
#endif
    }
}
} // namespace tiiny::tile
