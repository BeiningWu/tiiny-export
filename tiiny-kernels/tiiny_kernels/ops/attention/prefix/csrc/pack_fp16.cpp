// Pack FP16 [1, kv_heads, in_capacity, 128] (128C) prefix K/V into HMFP8 256W [1, out_heads, out_capacity, 128].
// Active tokens [0..past_len) are double-buffered across SM ping/pong slots and transposed in parallel by 4 RVV harts.
#include "prefix_pack_fp16_config_gen.h"
#ifdef HDPL_CC
#include <hmipu_vector.h>
#endif
#include <tiiny/entry.h>
#include <cstdint>
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/dma.h>
#include <tiiny/xh2/isa/local_dma.h>

#include <tiiny/xh2/isa/vector_cmd.h>

#include "load.h"

namespace prefix_pack {

using Config = tiiny::attention::prefix_pack_fp16::Config;
using Sm     = Config::Sm;
static_assert(Config::KvHeads >= 1);
static_assert(Config::OutHeads >= Config::KvHeads && Config::OutHeads % Config::KvHeads == 0);
static_assert(Config::InCapacity > 0 && Config::InCapacity % 128 == 0);
static_assert(Config::OutCapacity > 0 && Config::OutCapacity % 1024 == 0);
static_assert(Config::InCapacity <= Config::OutCapacity);
static_assert(Config::Axis == 2 || Config::Axis == 3);

// K packs 128 x 64 before the transpose. V transposes 256 x 32 FP16 before packing.
constexpr unsigned MID_BYTES            = Config::Axis == 3 ? 128 * 64 : 256 * 32 * 2;
constexpr tiiny::mem::SmRange BUFFERS[] = {
    {Sm::Input0, 16384},
    {Sm::Input1, 16384},
    {Sm::Mid0, MID_BYTES},
    {Sm::Mid1, MID_BYTES},
    {Sm::Output0, 8192},
    {Sm::Output1, 8192},
    {Sm::Zero, 8192},
};
static_assert(tiiny::mem::isValidLayout(BUFFERS));
static_assert(Sm::ZeroSeed == Sm::Input0);
constexpr uint64_t kSmIn[2]  = {Sm::Input0 / 16, Sm::Input1 / 16};
constexpr uint64_t kSmMid[2] = {Sm::Mid0 / 16, Sm::Mid1 / 16};
constexpr uint64_t kSmOut[2] = {Sm::Output0 / 16, Sm::Output1 / 16};
constexpr uint64_t kSmZero   = Sm::Zero / 16;

TK_DEVICE_INLINE void pack32x32V(
    Context &ctx, uint64_t src, uint64_t dst, uint64_t syncId) {
    using tiiny::cmd::VectorCmd;
    using tiiny::cmd::VectorLayout;
    constexpr uint64_t kInLayout  = VectorLayout<1, 32, 32, 32>::bits;
    constexpr uint64_t kOutLayout = VectorLayout<1, 32, 16, 16>::bits;
    tiiny::vector::issueSplit<0>(
        VectorCmd::Pack,
        VectorCmd::Packed | VectorCmd::Sync | VectorCmd::addresses(src, dst) | syncId,
        kOutLayout, kInLayout, VectorCmd::buffers(src, dst));
    tiiny::sync::wait(syncId);
}

TK_DEVICE_INLINE void pack128x64K(
    Context &ctx, uint64_t src, uint64_t dst, unsigned buf) {
    using tiiny::cmd::VectorCmd;
    using tiiny::cmd::VectorLayout;
    constexpr uint64_t kInLayout  = VectorLayout<1, 64, 8, 8>::bits;
    constexpr uint64_t kOutLayout = VectorLayout<1, 64, 4, 4>::bits;
    const uint64_t s0             = 212ULL + uint64_t(buf) * 2ULL;
    const uint64_t s1             = s0 + 1ULL;
    tiiny::vector::issueSplit<0>(
        VectorCmd::Pack,
        VectorCmd::Packed | VectorCmd::Sync | VectorCmd::addresses(src, dst) | s0,
        kOutLayout, kInLayout, VectorCmd::buffers(src, dst));
    tiiny::vector::issueSplit<2>(
        VectorCmd::Pack,
        VectorCmd::Packed | VectorCmd::Sync | VectorCmd::addresses(src + 512ULL, dst + 256ULL) | s1,
        kOutLayout, kInLayout, VectorCmd::buffers(src + 512ULL, dst + 256ULL));
    tiiny::sync::wait(s0);
    tiiny::sync::wait(s1);
}

TK_DEVICE_INLINE void waitStoreCols(unsigned buf, unsigned nCols) {
    const uint64_t baseSig = 220ULL + uint64_t(buf) * 4ULL;
    for (unsigned col = 0u; col < nCols; ++col) {
        tiiny::sync::wait(baseSig + col);
    }
}

TK_DEVICE_INLINE void storePacked256VAsync(
    Context &ctx, uint64_t smSrc, uint64_t outBase, unsigned kvHead, unsigned dg, unsigned s0, unsigned buf) {
    constexpr unsigned kRepeat = Config::OutHeads / Config::KvHeads;
    using OutStore             = tiiny::cmd::StoreCmd<tiiny::cmd::LocalDma64<32, Config::OutCapacity, 256>>;
    const uint64_t baseSig     = 220ULL + uint64_t(buf) * 4ULL;
    for (unsigned rep = 0u; rep < kRepeat; ++rep) {
        const unsigned outHead     = kvHead * kRepeat + rep;
        const uint64_t dstHeadBase = outBase +
                                     uint64_t(outHead) * (128ULL * uint64_t(Config::OutCapacity)) +
                                     uint64_t(dg * 32u) * uint64_t(Config::OutCapacity) +
                                     uint64_t(s0);
        for (unsigned col = 0u; col < 4u; ++col) {
            OutStore::issue(ctx, smSrc + uint64_t(col) * 4ULL, dstHeadBase + uint64_t(col) * 64ULL, baseSig + col);
        }
        if (rep + 1u < kRepeat) {
            waitStoreCols(buf, 4u);
            device::barrier::rvWaitForAllCmd(ctx);
        }
    }
}

TK_DEVICE_INLINE void storePacked128KAsync(
    Context &ctx, uint64_t smSrc, uint64_t outBase, unsigned kvHead, unsigned dg64, unsigned sChunk, unsigned buf) {
    constexpr unsigned kRepeat = Config::OutHeads / Config::KvHeads;
    using OutStore             = tiiny::cmd::StoreCmd<tiiny::cmd::LocalDma64<64, Config::OutCapacity, 128>>;
    const uint64_t baseSig     = 220ULL + uint64_t(buf) * 4ULL;
    for (unsigned rep = 0u; rep < kRepeat; ++rep) {
        const unsigned outHead     = kvHead * kRepeat + rep;
        const uint64_t dstHeadBase = outBase +
                                     uint64_t(outHead) * (128ULL * uint64_t(Config::OutCapacity)) +
                                     uint64_t(dg64 * 64u) * uint64_t(Config::OutCapacity) +
                                     uint64_t(sChunk);
        for (unsigned col = 0u; col < 2u; ++col) {
            OutStore::issue(ctx, smSrc + uint64_t(col) * 4ULL, dstHeadBase + uint64_t(col) * 64ULL, baseSig + col);
        }
        if (rep + 1u < kRepeat) {
            waitStoreCols(buf, 2u);
            device::barrier::rvWaitForAllCmd(ctx);
        }
    }
}

} // namespace prefix_pack

TK_KERNEL() {
    using namespace prefix_pack;
    const int32_t pastLen = static_cast<int32_t>(readScalarInGm(ctx, Config::MemSpaces::PastLength, 4, 0, true, 4, Config::InCapacity));
    if (pastLen > 0 && pastLen <= Config::InCapacity && pastLen <= Config::OutCapacity) {
        const unsigned hartInTile  = ctx.hartId % 4u;
        const uint64_t inBase      = ctx.variableMemSpaces[Config::PortSlots::Prefix];
        const uint64_t outBase     = ctx.variableMemSpaces[Config::PortSlots::Output];
        const unsigned activeLen   = static_cast<unsigned>(pastLen);
        const unsigned aligned1024 = ((activeLen + 1023u) / 1024u) * 1024u;

        if (activeLen < aligned1024 && hartInTile == 0u) {
            auto zeroRow = __riscv_vmv_v_x_u16m1(0u, 32);
            for (unsigned r = 0u; r < 256u; ++r) {
                __riscv_vse16_v_u16m1(reinterpret_cast<uint16_t *>(Sm::ZeroSeed + r * 64ULL), zeroRow, 32);
            }
            device::barrier::rvWaitForRvvDone(ctx);
            pack32x32V(ctx, Sm::ZeroSeed / 16, kSmZero, 212ULL);
            device::barrier::rvWaitForAllCmd(ctx);
        }

        if constexpr (Config::Axis == 3) {
            const unsigned dg64 = ctx.tileId & 1u;
            const unsigned half = ctx.tileId >> 1u;
            for (unsigned h = ctx.coreId; h < static_cast<unsigned>(Config::KvHeads); h += 2u) {
                const uint64_t headGmBase = inBase + uint64_t(h) * (uint64_t(Config::InCapacity) * 256ULL) + uint64_t(dg64) * 128ULL;
                const unsigned firstChunk = half * 128u;
                const unsigned nActive    = firstChunk < activeLen ? ((activeLen - firstChunk + 255u) / 256u) : 0u;
                bool storeBusy[2]         = {false, false};

                if (nActive > 0u && hartInTile == 0u) {
                    const unsigned rem0  = activeLen - firstChunk;
                    const unsigned rows0 = rem0 < 128u ? rem0 : 128u;
                    tiiny::attention::load_prefix_rows<2>(ctx, headGmBase + uint64_t(firstChunk) * 256ULL, kSmIn[0], rows0, 210ULL);
                }

                for (unsigned k = 0u; k < nActive; ++k) {
                    const unsigned b      = k & 1u;
                    const unsigned sChunk = firstChunk + k * 256u;
                    if (hartInTile == 0u) {
                        tiiny::sync::wait(210ULL + b);
                        const unsigned rem       = activeLen - sChunk;
                        const unsigned validRows = rem < 128u ? rem : 128u;
                        if (validRows < 128u) {
                            device::barrier::rvWaitForSyncCmdDone(ctx);
                            auto zeroRow = __riscv_vmv_v_x_u16m2(0u, 64);
                            for (unsigned r = validRows; r < 128u; ++r) {
                                __riscv_vse16_v_u16m2(reinterpret_cast<uint16_t *>(kSmIn[b] * 16ULL + r * 128ULL), zeroRow, 64);
                            }
                            device::barrier::rvWaitForRvvDone(ctx);
                        }
                        if (k + 1u < nActive) {
                            const unsigned nextChunk = firstChunk + (k + 1u) * 256u;
                            const unsigned nextRem   = activeLen - nextChunk;
                            const unsigned nextRows  = nextRem < 128u ? nextRem : 128u;
                            const unsigned nb        = 1u - b;
                            tiiny::attention::load_prefix_rows<2>(ctx, headGmBase + uint64_t(nextChunk) * 256ULL, kSmIn[nb], nextRows, 210ULL + nb);
                        }
                        pack128x64K(ctx, kSmIn[b], kSmMid[b], b);
                        if (storeBusy[b]) {
                            waitStoreCols(b, 2u);
                            storeBusy[b] = false;
                        }
                        device::barrier::rvWaitForSyncCmdDone(ctx);
                    }

                    device::barrier::alignRvInThisTile(ctx);
                    const unsigned dStart = hartInTile * 16u;
                    for (unsigned d = dStart; d < dStart + 16u; ++d) {
                        auto col = __riscv_vlse8_v_i8m2(reinterpret_cast<const int8_t *>(kSmMid[b] * 16ULL + d), 64, 128);
                        __riscv_vse8_v_i8m2(reinterpret_cast<int8_t *>(kSmOut[b] * 16ULL + d * 128ULL), col, 128);
                    }
                    device::barrier::rvWaitForRvvDone(ctx);
                    device::barrier::alignRvInThisTile(ctx);

                    if (hartInTile == 0u) {
                        storePacked128KAsync(ctx, kSmOut[b], outBase, h, dg64, sChunk, b);
                        storeBusy[b] = true;
                    }
                }

                if (hartInTile == 0u) {
                    for (unsigned b = 0u; b < 2u; ++b) {
                        if (storeBusy[b]) {
                            waitStoreCols(b, 2u);
                        }
                    }
                    if (storeBusy[0] || storeBusy[1]) {
                        device::barrier::rvWaitForAllCmd(ctx);
                    }
                    for (unsigned sChunk = firstChunk + nActive * 256u; sChunk < aligned1024; sChunk += 256u) {
                        storePacked128KAsync(ctx, kSmZero, outBase, h, dg64, sChunk, 0u);
                        waitStoreCols(0u, 2u);
                        device::barrier::rvWaitForAllCmd(ctx);
                    }
                }
            }
        } else {
            const unsigned dg = ctx.tileId;
            for (unsigned h = ctx.coreId; h < static_cast<unsigned>(Config::KvHeads); h += 2u) {
                const uint64_t headGmBase = inBase + uint64_t(h) * (uint64_t(Config::InCapacity) * 256ULL) + uint64_t(dg) * 64ULL;
                const unsigned nActive    = (activeLen + 255u) / 256u;
                bool storeBusy[2]         = {false, false};

                if (nActive > 0u && hartInTile == 0u) {
                    const unsigned rows0 = activeLen < 256u ? activeLen : 256u;
                    tiiny::attention::load_prefix_rows<1>(ctx, headGmBase, kSmIn[0], rows0, 210ULL);
                }

                for (unsigned k = 0u; k < nActive; ++k) {
                    const unsigned b  = k & 1u;
                    const unsigned s0 = k * 256u;
                    if (hartInTile == 0u) {
                        tiiny::sync::wait(210ULL + b);
                        device::barrier::rvWaitForSyncCmdDone(ctx);
                        const unsigned rem       = activeLen - s0;
                        const unsigned validRows = rem < 256u ? rem : 256u;
                        if (validRows < 256u) {
                            auto zeroRow = __riscv_vmv_v_x_u16m1(0u, 32);
                            for (unsigned r = validRows; r < 256u; ++r) {
                                __riscv_vse16_v_u16m1(reinterpret_cast<uint16_t *>(kSmIn[b] * 16ULL + r * 64ULL), zeroRow, 32);
                            }
                            device::barrier::rvWaitForRvvDone(ctx);
                        }
                        if (k + 1u < nActive) {
                            const unsigned nextS0   = (k + 1u) * 256u;
                            const unsigned nextRem  = activeLen - nextS0;
                            const unsigned nextRows = nextRem < 256u ? nextRem : 256u;
                            const unsigned nb       = 1u - b;
                            tiiny::attention::load_prefix_rows<1>(ctx, headGmBase + uint64_t(nextS0) * 256ULL, kSmIn[nb], nextRows, 210ULL + nb);
                        }
                    }

                    device::barrier::alignRvInThisTile(ctx);
                    const unsigned dStart = hartInTile * 8u;
                    for (unsigned d = dStart; d < dStart + 8u; ++d) {
                        auto lo = __riscv_vlse16_v_u16m4(reinterpret_cast<const uint16_t *>(kSmIn[b] * 16ULL + d * 2u), 64, 128);
                        auto hi = __riscv_vlse16_v_u16m4(
                            reinterpret_cast<const uint16_t *>(kSmIn[b] * 16ULL + 128u * 64u + d * 2u), 64, 128);
                        __riscv_vse16_v_u16m4(reinterpret_cast<uint16_t *>(kSmMid[b] * 16ULL + d * 512ULL), lo, 128);
                        __riscv_vse16_v_u16m4(reinterpret_cast<uint16_t *>(kSmMid[b] * 16ULL + d * 512ULL + 256ULL), hi, 128);
                    }
                    device::barrier::rvWaitForRvvDone(ctx);
                    device::barrier::alignRvInThisTile(ctx);

                    if (hartInTile == 0u) {
                        if (storeBusy[b]) {
                            waitStoreCols(b, 4u);
                            storeBusy[b] = false;
                        }
                        pack32x32V(ctx, kSmMid[b], kSmOut[b], 212ULL + uint64_t(b));
                        storePacked256VAsync(ctx, kSmOut[b], outBase, h, dg, s0, b);
                        storeBusy[b] = true;
                    }
                }

                if (hartInTile == 0u) {
                    for (unsigned b = 0u; b < 2u; ++b) {
                        if (storeBusy[b]) {
                            waitStoreCols(b, 4u);
                        }
                    }
                    if (storeBusy[0] || storeBusy[1]) {
                        device::barrier::rvWaitForAllCmd(ctx);
                    }
                    for (unsigned s0 = nActive * 256u; s0 < aligned1024; s0 += 256u) {
                        storePacked256VAsync(ctx, kSmZero, outBase, h, dg, s0, 0u);
                        waitStoreCols(0u, 4u);
                        device::barrier::rvWaitForAllCmd(ctx);
                    }
                }
            }
        }
    }
    device::barrierForTilesInAllCores(ctx);
    device::epilogAfterKernelExecution(ctx);
}
