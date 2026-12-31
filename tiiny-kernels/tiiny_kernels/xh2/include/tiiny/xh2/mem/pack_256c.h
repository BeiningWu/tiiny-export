#pragma once
// One tile owns 64 of each 256 channels. All groups are complete, so packing uses
// the same RNE, saturation and 64 valid lanes as the attention probability path.
#include <cstdint>
#include <tiiny/xh2/core/signals.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#ifndef TIINY_HOST_MOCK
#include <tiiny/xh2/core/barrier.h>
#endif

namespace tiiny::feature {
#ifdef TIINY_PACK_VPS
constexpr unsigned PackVPs = TIINY_PACK_VPS;
#endif

template<unsigned Rows, unsigned Width, unsigned VPs>
struct Pack256C {
    static_assert((Rows == 256 || Rows == 512) && Width && Width % 256 == 0);
    static_assert(VPs == 2 || VPs == 4);
    static constexpr unsigned Height = Rows / VPs;
    static constexpr unsigned Pitch  = Width / 64; // Packed row in 16-byte SM units.
    static constexpr unsigned Signal = tiiny::signals::kPack256CBase;

    template<unsigned I>
    static TK_DEVICE_INLINE void issue(uint64_t src, uint64_t dst) {
        using namespace tiiny::cmd;
        static_assert(I < VPs);
        constexpr unsigned vp = I * (4 / VPs);
        src += I * Height * Pitch * 2;
        dst += I * Height * Pitch;
        const auto control = VectorCmd::Packed | VectorCmd::addresses(src, dst) | VectorCmd::Sync | (Signal + I);
        tiiny::vector::issueSplit<vp>(VectorCmd::Pack, control, VectorLayout<1, Height, Pitch, Pitch>::bits,
                                      VectorLayout<1, Height, Pitch * 2, Pitch * 2>::bits, VectorCmd::buffers(src, dst));
    }
};

HDPL_KEYWORD_DEVICE inline bool packSupported(Context &ctx) {
    // Earlier silicon needs the SDK's add-sub workaround before signaling completion.
    if (ctx.compatVersion < 2) {
        ctx.unsupported("256C vector packing requires XH2 ECO2 or later");
        return false;
    }
    return true;
}

template<unsigned Rows, unsigned Width>
TK_DEVICE_INLINE void pack256C(Context &, unsigned src, unsigned dst) {
    using Pack = Pack256C<Rows, Width, PackVPs>;
    Pack::template issue<0>(src / 16, dst / 16);
    Pack::template issue<1>(src / 16, dst / 16);
    if constexpr (PackVPs == 4) {
        Pack::template issue<2>(src / 16, dst / 16);
        Pack::template issue<3>(src / 16, dst / 16);
    }
    tiiny::sync::waitAll<Pack::Signal, PackVPs>();
}
} // namespace tiiny::feature
