#include <tiiny/xh2/core/lookup.h>

namespace stripe {
using tiiny::cmd::VectorCmd;
using tiiny::cmd::VectorLayout;
// One stripe holds 32 queries x 1024 keys in FP16. SM addresses use 16-byte units.
constexpr uint64_t First      = 250;
constexpr unsigned StripeSize = 4096, ExpBase = 12 * StripeSize, SumBase = 190976;

HDPL_KEYWORD_DEVICE void exponent(unsigned start, uint64_t signal) {
    const uint64_t in = start * StripeSize, out = ExpBase + in;
    tiiny::nl::apply_grouped(in, out, 1024, signal);
}

template<unsigned VP>
HDPL_KEYWORD_DEVICE void reduce(unsigned row) {
    const uint64_t src = ExpBase + row * StripeSize, dst = SumBase + row * 4;
    uint64_t control = VectorCmd::FP16;
    // The parent waits on 211..214. Each VP completes three reductions in FIFO order.
    if (row % 3 == 2) {
        control |= VectorCmd::Sync | (211 + VP);
    }
    control |= VectorCmd::addresses(src, dst);
    const uint64_t buffers = VectorCmd::buffers(src, dst);
    tiiny::vector::issue<VP>(VectorCmd::Sum, control, VectorLayout<1, 1, 4>::bits, VectorLayout<1, 1024, 4, 4>::bits, buffers);
}

HDPL_KEYWORD_DEVICE void run(Context &) {
    // Round-robin issue lets the four VPs start before NL finishes the full window.
    for (unsigned i = 0; i < 12; ++i) {
        exponent((i % 4) * 3 + i / 4, First + i);
    }
    for (unsigned j = 0; j < 3; ++j) {
        for (unsigned t = 0; t < 4; ++t) {
            tiiny::sync::wait(First + j * 4 + t);
            switch (t) {
            case 0:
                reduce<0>(j);
                break;
            case 1:
                reduce<1>(j + 3);
                break;
            case 2:
                reduce<2>(j + 6);
                break;
            case 3:
                reduce<3>(j + 9);
                break;
            }
        }
    }
}
} // namespace stripe
