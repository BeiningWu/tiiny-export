#include <tiiny/xh2/core/bit.h>
#include <tiiny/xh2/isa/vector_cmd.h>

namespace tiles {
using Half                   = _Float16;
constexpr unsigned Nonlinear = 2;

TK_DEVICE TensorDesc expTable() {
    return TensorDesc{{384}, {2}, Layout::getFromEncoding(0), 0, tiiny::nl::kLutMemSpace, Dtype::FP16, AddrMode::UNIVERSAL};
}

TK_DEVICE void loadExp(Context &ctx) {
    primitive_xh2_load_lut_table(ctx, expTable(), 0);
    syncUnit(ctx, Nonlinear);
    barrier::rvWaitForSyncCmdDone(ctx);
}

TK_DEVICE void exponentiate(Context &ctx, unsigned rows) {
    // The two extra 32C groups hold the rescaling factors. Q has already been packed.
    unsigned groups = rows * 4 + 2;
    const Layout layout(std::array<Component, 1>{Component({7, -1})});
    TensorDesc x{{1, groups, C}, {groups * 64, 64, 64}, layout, Sm::Scores, sm, Dtype::FP16, AddrMode::UNIVERSAL};
    std::array<TensorDesc, 3> tensors{x, x, expTable()};
    primitive_xh2_lut(ctx, KernelConfig{}, tensors, {}, 1, false);
    syncUnit(ctx, Nonlinear);
    barrier::rvWaitForSyncCmdDone(ctx);
}

// Xh2Softmax::reduceSum1d for a contiguous 128-element row. The installed
// SDK exports only the generic reduction, which assumes a distributed layout.
TK_DEVICE void rowSum(Context &ctx, uint64_t src, uint64_t dst) {
    using Cmd                  = tiiny::cmd::VectorCmd;
    constexpr uint64_t control = VectorProcessor | Cmd::Sync | Cmd::FP16;
    const uint64_t buffers     = Cmd::buffers(src / 16, dst / 16);
    tiiny::vector::issue<0>(Cmd::whole_row_sum(32), control, tiiny::cmd::linearLayout(4),
                            tiiny::cmd::linearLayout(16), buffers);
    syncUnit(ctx, VectorProcessor);
}

TK_DEVICE Half first(vfloat16m1_t x) {
    uint32_t bits;
    const size_t vector_length = __riscv_vsetvl_e16m1(32);
    asm volatile("vget.x.s %0, %1, %2" : "=r"(bits) : "vr"(x), "r"(0), "r"(vector_length));
    return tiiny::bit_cast<Half>(static_cast<uint16_t>(bits));
}

TK_DEVICE void normalize(Context &ctx, int rows, int size, bool continued, Half *maxima, Half *sums,
                         Half *factors) {
    constexpr Half floor = -65504;
    auto *shift          = reinterpret_cast<Half *>(Sm::Scores + rows * 256);
    __riscv_vse16_v_f16m2(shift, __riscv_vfmv_v_f_f16m2(0, 64), 64);
    auto mask = __riscv_vle16_v_f16m4(reinterpret_cast<Half *>(Sm::Bias), C);
    for (int row = 0; row < rows; ++row) {
        auto *scores  = reinterpret_cast<Half *>(Sm::Scores + row * 256);
        auto x        = __riscv_vle16_v_f16m4(scores, C);
        x             = __riscv_vfmax(__riscv_vfadd(__riscv_vfadd(x, mask, C), mask, C), floor, C);
        Half old      = continued ? maxima[row] : floor;
        auto previous = __riscv_vfmv_v_f_f16m1(old, 32);
        Half peak     = first(__riscv_vfredmax(x, previous, size));
        maxima[row]   = peak;
        auto delta    = __riscv_vfsub_tu(__riscv_vfmv_v_f_f16m4(floor, C), x, peak, size);
        __riscv_vse16_v_f16m4(scores, delta, C);
        __riscv_vse16_v_f16m1(shift + row, __riscv_vfsub(previous, peak, 1), 1);
    }
    barrier::rvWaitForRvvDone(ctx);
    exponentiate(ctx, rows);
    for (int row = 0; row < rows; ++row) {
        rowSum(ctx, Sm::Scores + row * 256, Sm::RowSums + row * 64);
    }
    barrier::rvWaitForSyncCmdDone(ctx);
    for (int row = 0; row < rows; ++row) {
        auto sum = __riscv_vle16_v_f16m1(reinterpret_cast<Half *>(Sm::RowSums + row * 64), 32);
        if (continued) {
            Half factor  = first(__riscv_vle16_v_f16m1(shift + row, 1));
            factors[row] = factor;
            auto carry   = __riscv_vfmul(__riscv_vfmv_v_f_f16m1(sums[row], 32), factor, 32);
            sum          = __riscv_vfadd(sum, carry, 32);
        }
        sums[row] = first(sum);
        if (ctx.tileId < 2) {
            auto *src = reinterpret_cast<Half *>(Sm::Scores + row * 256 + ctx.tileId * 128);
            __riscv_vse16_v_f16m2(reinterpret_cast<Half *>(Sm::Probability + row * 128), __riscv_vle16_v_f16m2(src, 64), 64);
        }
    }
    barrier::rvWaitForRvvDone(ctx);
}
} // namespace tiles
