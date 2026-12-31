// Compute per-1024-token block means over active FP16 prefix Keys:
//   input  [1, kv_heads, in_capacity, 128] FP16 (128C) + past_seq_length [1] int32
//   output [1, kv_heads, out_capacity // 1024, 128] FP16 (128C)
#include "prefix_k_mean_fp16_config_gen.h"
#ifdef HDPL_CC
#include <hmipu_vector.h>
#endif
#include <tiiny/entry.h>
#include <cstdint>
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/dma.h>
#include <tiiny/xh2/isa/local_dma.h>

#include "load.h"

namespace prefix_kmean {

using Config = tiiny::attention::prefix_k_mean_fp16::Config;
using Sm     = Config::Sm;
static_assert(Config::KvHeads >= 1);
static_assert(Config::InCapacity > 0 && Config::InCapacity % 128 == 0);
static_assert(Config::OutCapacity > 0 && Config::OutCapacity % 1024 == 0);
static_assert(Config::InCapacity <= Config::OutCapacity);

constexpr unsigned kOutBlocks           = Config::OutCapacity / 1024u;
constexpr uint64_t kSmIn                = Sm::Input / 16;
constexpr uint64_t kSmOut               = Sm::Output / 16;
constexpr tiiny::mem::SmRange BUFFERS[] = {{Sm::Input, 128 * 64}, {Sm::Output, 64}};
static_assert(tiiny::mem::isValidLayout(BUFFERS));

// XH2 RVV lacks vfwcvt/vfncvt/e32 FP32 widening (hangs ASIC), and RVV loads/stores address tile SM rather than the
// RV stack (sp) or .rodata: accumulate in pure e16/m1 pre-scaled by 1/16 (0x2C00) and keep leaf RVV helpers
// noinline with integer-splatted constants so clang emits zero .LCPI vlse16 loads or vs1r/vl1r stack spills.
TK_DEVICE_INLINE uint16_t u32ToFp16BitsDiv16(unsigned v) {
    unsigned msb = 0u;
    unsigned t   = v;
    while (t > 1u) {
        t >>= 1u;
        ++msb;
    }
    const uint16_t exp  = static_cast<uint16_t>(11u + msb);
    const uint16_t mant = static_cast<uint16_t>((v - (1u << msb)) << (10u - msb));
    return static_cast<uint16_t>((exp << 10u) | mant);
}

TK_DEVICE __attribute__((noinline)) static void zeroSmOut(_Float16 *smOutPtr) {
    auto zero16 = __riscv_vreinterpret_v_u16m1_f16m1(__riscv_vmv_v_x_u16m1(0u, 32));
    __riscv_vse16_v_f16m1(smOutPtr, zero16, 32);
}

TK_DEVICE __attribute__((noinline)) static void accumChunkToSmOut(
    const _Float16 *smInPtr, _Float16 *smOutPtr, unsigned rows, uint16_t validDiv16Bits) {
    auto vPreScale = __riscv_vreinterpret_v_u16m1_f16m1(__riscv_vmv_v_x_u16m1(0x2C00u, 32));
    auto vDiv      = __riscv_vreinterpret_v_u16m1_f16m1(__riscv_vmv_v_x_u16m1(validDiv16Bits, 32));
    auto chunkAcc  = __riscv_vreinterpret_v_u16m1_f16m1(__riscv_vmv_v_x_u16m1(0u, 32));
    for (unsigned r = 0u; r < rows; ++r) {
        auto v16 = __riscv_vle16_v_f16m1(smInPtr + r * 32u, 32);
        chunkAcc = __riscv_vfadd(chunkAcc, __riscv_vfmul(v16, vPreScale, 32), 32);
    }
    auto blockAcc = __riscv_vle16_v_f16m1(smOutPtr, 32);
    blockAcc      = __riscv_vfadd(blockAcc, __riscv_vfdiv(chunkAcc, vDiv, 32), 32);
    __riscv_vse16_v_f16m1(smOutPtr, blockAcc, 32);
}

} // namespace prefix_kmean

TK_KERNEL() {
    using namespace prefix_kmean;
    const int32_t rawPast     = static_cast<int32_t>(readScalarInGm(ctx, Config::MemSpaces::PastLength, 4, 0, true, 4, Config::InCapacity));
    const unsigned pastLen    = (rawPast > 0 && rawPast <= Config::InCapacity) ? static_cast<unsigned>(rawPast) : 0u;
    const unsigned hartInTile = ctx.hartId % 4u;
    if (hartInTile == 0u) {
        const uint64_t inBase   = ctx.variableMemSpaces[Config::PortSlots::Keys];
        const uint64_t outBase  = ctx.variableMemSpaces[Config::PortSlots::Output];
        using OutStore          = tiiny::cmd::StoreCmd<tiiny::cmd::LocalDma64<1, 256, 64>>;
        const _Float16 *smInPtr = reinterpret_cast<const _Float16 *>(Sm::Input);
        _Float16 *smOutPtr      = reinterpret_cast<_Float16 *>(Sm::Output);

        for (unsigned h = ctx.coreId; h < static_cast<unsigned>(Config::KvHeads); h += 2u) {
            const uint64_t headInBase  = inBase + uint64_t(h) * (uint64_t(Config::InCapacity) * 256ULL) + uint64_t(ctx.tileId) * 64ULL;
            const uint64_t headOutBase = outBase + uint64_t(h) * (uint64_t(kOutBlocks) * 256ULL) + uint64_t(ctx.tileId) * 64ULL;
            for (unsigned b = 0u; b < kOutBlocks; ++b) {
                const unsigned blockStart = b * 1024u;
                const unsigned validTotal = pastLen > blockStart ? ((pastLen - blockStart) < 1024u ? (pastLen - blockStart) : 1024u) : 0u;
                zeroSmOut(smOutPtr);
                device::barrier::rvWaitForRvvDone(ctx);
                if (validTotal > 0u) {
                    const uint16_t validDiv16Bits = u32ToFp16BitsDiv16(validTotal);
                    for (unsigned off = 0u; off < validTotal; off += 128u) {
                        const unsigned rem  = validTotal - off;
                        const unsigned rows = rem < 128u ? rem : 128u;
                        tiiny::attention::load_prefix_rows<1>(ctx, headInBase + uint64_t(blockStart + off) * 256ULL, kSmIn, rows, 210ULL);
                        tiiny::sync::wait(210ULL);
                        device::barrier::rvWaitForSyncCmdDone(ctx);
                        accumChunkToSmOut(smInPtr, smOutPtr, rows, validDiv16Bits);
                        device::barrier::rvWaitForRvvDone(ctx);
                    }
                }
                OutStore::issue(ctx, kSmOut, headOutBase + uint64_t(b) * 256ULL, 211ULL);
                tiiny::sync::wait(211ULL);
                device::barrier::rvWaitForSyncCmdDone(ctx);
            }
        }
        device::barrier::rvWaitForAllCmd(ctx);
    }
    device::barrierForTilesInAllCores(ctx);
    device::epilogAfterKernelExecution(ctx);
}
